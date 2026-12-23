"""
Modul inferensi in-memory untuk Prototipe Demo Streamlit (Tahap 6).
- Memproses citra PIL sepenuhnya di memori tanpa menulis berkas citra pengguna ke disk (Subbab 3.9 & U-06).
- Mendukung seluruh checkpoint `.pt` yang dihasilkan `src/trainer.py`
  (Unimodal maupun Multimodal: Swin+IndoBERT dan Swin+BiLSTM, Concatenation & Cross-Modal Attention).
- Menangani citra tanpa teks OCR (U-05) secara aman tanpa crash/NaN.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from configs.config import ID2LABEL, INDOBERT_MODEL_NAME, OCR_LANGUAGES
from src.datasets import get_image_transforms
from src.models import build_model
from src.utils import clean_ocr_text_bilstm, clean_ocr_text_indobert
from src.w2v_vocab import encode_bilstm_text, load_vocab


def discover_checkpoints(search_dirs: List[Path]) -> List[Path]:
    """Mencari seluruh berkas checkpoint `.pt` pada daftar folder yang diberikan."""
    found: List[Path] = []
    seen = set()
    for d in search_dirs:
        d = Path(d)
        if not d.exists() or not d.is_dir():
            continue
        for p in sorted(d.glob("*.pt")):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def run_ocr_in_memory(
    img_rgb: Image.Image,
    ocr_reader: Any,
) -> Dict[str, Any]:
    """
    Menjalankan EasyOCR langsung pada array NumPy RGB di memori (tanpa menyimpan ke disk).
    Mengurutkan blok teks dari atas ke bawah lalu kiri ke kanan agar konsisten dengan Tahap 1.
    """
    img_np = np.array(img_rgb)
    t0 = time.perf_counter()
    try:
        results = ocr_reader.readtext(img_np, detail=1, paragraph=False)
    except Exception:
        results = []
    ocr_sec = time.perf_counter() - t0

    def _sort_key(item: Any) -> Tuple[int, float]:
        bbox = item[0]
        y_center = sum(pt[1] for pt in bbox) / 4.0
        x_left = min(pt[0] for pt in bbox)
        return (int(y_center // 20), float(x_left))

    results_sorted = sorted(results, key=_sort_key)
    texts = [str(item[1]).strip() for item in results_sorted if str(item[1]).strip()]
    confs = [float(item[2]) for item in results_sorted if str(item[1]).strip()]

    raw_text = " ".join(texts)
    text_indobert = clean_ocr_text_indobert(raw_text)
    text_bilstm = clean_ocr_text_bilstm(raw_text)

    return {
        "ocr_text_raw": raw_text,
        "ocr_text_indobert": text_indobert,
        "ocr_text_bilstm": text_bilstm,
        "ocr_word_count": len(text_indobert.split()) if text_indobert else 0,
        "ocr_box_count": len(texts),
        "ocr_mean_conf": float(np.mean(confs)) if confs else 0.0,
        "ocr_is_empty": len(text_indobert) == 0,
        "ocr_time_sec": round(ocr_sec, 4),
    }


class HoaxInferenceEngine:
    """Wrapper inferensi siap pakai untuk satu checkpoint model terlatih."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.run_id: str = str(ckpt.get("run_id", self.checkpoint_path.stem))
        self.scenario_id: str = str(ckpt.get("scenario_id", "unknown"))
        self.mode: str = str(ckpt["mode"])
        self.fusion_type: str = str(ckpt.get("fusion_type", "none"))
        self.fold: Any = ckpt.get("fold", "-")
        self.hparams: Dict[str, Any] = dict(ckpt["hparams"])
        self.best_metrics: Dict[str, Any] = dict(ckpt.get("best_metrics", {}))

        self.use_image = self.mode in ("unimodal_swin", "multimodal_indobert", "multimodal_bilstm")
        self.text_mode = (
            "indobert"
            if "indobert" in self.mode
            else ("bilstm" if "bilstm" in self.mode else "none")
        )

        self.hf_tokenizer = None
        self.w2v_word2idx = None
        vocab_size = ckpt.get("vocab_size", None)

        if self.text_mode == "indobert":
            from transformers import AutoTokenizer

            self.hf_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)
        elif self.text_mode == "bilstm":
            vocab_path = self.checkpoint_path.with_name(f"{self.checkpoint_path.stem}_vocab.json")
            if not vocab_path.exists():
                raise FileNotFoundError(
                    f"Berkas kosakata Word2Vec tidak ditemukan: {vocab_path}. "
                    "Pastikan berkas `<run_id>_vocab.json` berada di folder yang sama dengan `.pt`."
                )
            self.w2v_word2idx = load_vocab(vocab_path)
            vocab_size = len(self.w2v_word2idx)

        self.model = build_model(
            mode=self.mode,
            hparams=self.hparams,
            fusion_type=self.fusion_type,
            embedding_matrix=None,
            vocab_size=vocab_size,
            pretrained_visual=False,  # Bobot akan langsung dimuat dari checkpoint
        )
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.eval_transform = get_image_transforms(is_train=False)

    @torch.no_grad()
    def predict(
        self,
        img_rgb: Image.Image,
        ocr_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Menjalankan inferensi klasifikasi ASLI vs. HOAKS secara in-memory."""
        inputs: Dict[str, torch.Tensor] = {}

        if self.use_image:
            pixel_values = self.eval_transform(img_rgb).unsqueeze(0).to(self.device)
            inputs["pixel_values"] = pixel_values

        if self.text_mode == "indobert":
            max_len = int(self.hparams.get("indobert_max_len", 128))
            encoded = self.hf_tokenizer(
                ocr_info["ocr_text_indobert"],
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
            inputs["input_ids"] = encoded["input_ids"].to(self.device)
            inputs["attention_mask"] = encoded["attention_mask"].to(self.device)
        elif self.text_mode == "bilstm":
            max_len = int(self.hparams.get("bilstm_max_len", 128))
            ids, mask = encode_bilstm_text(
                ocr_info["ocr_text_bilstm"],
                word2idx=self.w2v_word2idx,
                max_len=max_len,
            )
            inputs["input_ids"] = torch.tensor([ids], dtype=torch.long, device=self.device)
            inputs["attention_mask"] = torch.tensor([mask], dtype=torch.long, device=self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        logits = self.model(**inputs)
        probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec = time.perf_counter() - t0

        prob_asli = float(probs[0])
        prob_hoaks = float(probs[1])
        pred_id = int(prob_hoaks >= 0.5)
        pred_label = ID2LABEL[pred_id]
        confidence = prob_hoaks if pred_id == 1 else prob_asli

        return {
            "pred_id": pred_id,
            "pred_label": pred_label,
            "prob_asli": prob_asli,
            "prob_hoaks": prob_hoaks,
            "confidence": confidence,
            "model_infer_sec": round(infer_sec, 4),
        }
