"""
Modul pelatihan Word2Vec (CBOW 200d) per fold khusus pada train split
untuk mencegah data leakage pada jalur teks BiLSTM (Subbab 3.4 dan 3.8).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from gensim.models import Word2Vec

from configs.config import SEED, W2V_MIN_COUNT, W2V_SG, W2V_VECTOR_SIZE, W2V_WINDOW

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1


def tokenize_bilstm_texts(texts: Iterable[str]) -> List[List[str]]:
    """Memecah teks hasil clean_ocr_text_bilstm menjadi daftar token kata."""
    tokenized: List[List[str]] = []
    for t in texts:
        s = "" if t is None else str(t).strip()
        toks = s.split() if s else []
        tokenized.append(toks)
    return tokenized


def build_fold_word2vec(
    train_texts: Iterable[str],
    vector_size: int = W2V_VECTOR_SIZE,
    window: int = W2V_WINDOW,
    min_count: int = W2V_MIN_COUNT,
    sg: int = W2V_SG,
    epochs: int = 20,
    seed: int = SEED,
) -> Tuple[Dict[str, int], torch.Tensor]:
    """
    Melatih Word2Vec (CBOW 200d) HANYA pada teks data latih (train split) tiap fold.
    Mengembalikan:
      - word2idx: kamus kata -> indeks (0=<PAD>, 1=<UNK>, 2..V-1=kata korpus latih)
      - embedding_matrix: FloatTensor berukuran (vocab_size, vector_size)
    """
    sentences = [toks for toks in tokenize_bilstm_texts(train_texts) if len(toks) > 0]

    # workers=1 menjamin determinisme penuh bersama seed=42
    w2v = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=1,
        seed=seed,
        epochs=epochs,
    )

    word2idx: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for word in w2v.wv.index_to_key:
        word2idx[word] = len(word2idx)

    vocab_size = len(word2idx)
    rng = np.random.default_rng(seed)
    emb_matrix = np.zeros((vocab_size, vector_size), dtype=np.float32)

    if len(w2v.wv.index_to_key) > 0:
        all_vecs = np.stack([w2v.wv[w] for w in w2v.wv.index_to_key], axis=0)
        emb_matrix[UNK_IDX] = all_vecs.mean(axis=0)
        for word, idx in word2idx.items():
            if idx >= 2:
                emb_matrix[idx] = w2v.wv[word]
    else:
        emb_matrix[UNK_IDX] = rng.normal(0.0, 0.05, size=(vector_size,)).astype(np.float32)

    return word2idx, torch.tensor(emb_matrix, dtype=torch.float32)


def encode_bilstm_text(
    text: str,
    word2idx: Dict[str, int],
    max_len: int = 128,
) -> Tuple[List[int], List[int]]:
    """
    Mengonversi teks ke urutan indeks token dan attention_mask.
    Menjamin minimal 1 token aktif (<UNK>) bila teks kosong agar BiLSTM
    dan Cross-Modal Attention tidak pernah mengalami NaN.
    """
    s = "" if text is None else str(text).strip()
    tokens = s.split()[:max_len] if s else []

    if len(tokens) == 0:
        ids = [UNK_IDX]
        mask = [1]
    else:
        ids = [word2idx.get(tok, UNK_IDX) for tok in tokens]
        mask = [1] * len(ids)

    pad_len = max_len - len(ids)
    if pad_len > 0:
        ids = ids + [PAD_IDX] * pad_len
        mask = mask + [0] * pad_len

    return ids, mask


def save_vocab(word2idx: Dict[str, int], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(word2idx, f, ensure_ascii=False)


def load_vocab(path: Path) -> Dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
