"""
Utilitas inti: seed deterministik, ekstraksi arsip dataset (.rar/.zip),
pembersihan teks OCR, perhitungan metrik evaluasi, dan pencatatan log eksperimen
sesuai Tabel L1.1 Lampiran 1 Proposal.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from configs.config import EXPERIMENT_LOG_COLUMNS, SEED


def set_seed(seed: int = SEED) -> None:
    """Mengunci seluruh random seed untuk menjamin reprodusibilitas eksperimen."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def find_dataset_root(search_dir: Path) -> Path:
    """
    Mencari direktori akar dataset yang memuat file `dataset.csv`
    beserta folder `real/` dan `fake/`.
    """
    search_dir = Path(search_dir)
    candidates = list(search_dir.rglob("dataset.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"File 'dataset.csv' tidak ditemukan di dalam {search_dir}. "
            "Periksa struktur isi arsip Dataset.rar Anda."
        )
    # Prioritaskan path terdangkal yang juga memiliki folder real & fake
    candidates.sort(key=lambda p: len(p.parts))
    for csv_path in candidates:
        parent = csv_path.parent
        if (parent / "real").is_dir() and (parent / "fake").is_dir():
            return parent
    return candidates[0].parent


def extract_dataset_archive(
    archive_path: Path,
    extract_dir: Path,
    force: bool = False,
) -> Path:
    """
    Mengekstrak arsip dataset (.rar atau .zip) dari Google Drive ke SSD lokal Colab
    agar proses pembacaan citra cepat dan tidak terkena bottleneck I/O Drive.
    Mengembalikan Path direktori akar yang berisi `dataset.csv`, `real/`, dan `fake/`.
    """
    archive_path = Path(archive_path)
    extract_dir = Path(extract_dir)

    if not archive_path.exists():
        raise FileNotFoundError(f"Arsip dataset tidak ditemukan di: {archive_path}")

    if extract_dir.exists() and not force:
        try:
            existing_root = find_dataset_root(extract_dir)
            print(f"[INFO] Dataset sudah diekstrak sebelumnya di: {existing_root}")
            return existing_root
        except FileNotFoundError:
            pass

    if force and extract_dir.exists():
        shutil.rmtree(extract_dir)

    extract_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()

    print(f"[INFO] Mengekstrak {archive_path.name} ke {extract_dir} ...")
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    elif suffix == ".rar":
        # Pastikan utilitas unrar tersedia di Colab/Linux
        if shutil.which("unrar") is None:
            print("[INFO] Menginstal unrar...")
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "-y", "-qq", "unrar"], check=True)
        subprocess.run(
            ["unrar", "x", "-o+", "-idq", str(archive_path), str(extract_dir) + "/"],
            check=True,
        )
    else:
        raise ValueError(f"Format arsip tidak didukung: {suffix} (gunakan .rar atau .zip)")

    dataset_root = find_dataset_root(extract_dir)
    print(f"[OK] Dataset siap digunakan di: {dataset_root}")
    return dataset_root


def normalize_relative_path(raw_path: str) -> str:
    """Menormalkan path relatif dari dataset.csv (misal './real/authentic-1.jpg' -> 'real/authentic-1.jpg')."""
    cleaned = str(raw_path).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def infer_source_subset(rel_path: str) -> str:
    """
    Mengidentifikasi subset asal citra untuk stratifikasi dan analisis S8:
    - 'real'      : citra berita asli (kompas/antara/dll)
    - 'fake_find' : hoaks timpa teks organik dari Facebook
    - 'fake_make' : hoaks timpa teks sintetis buatan Figma/Grok
    """
    norm = normalize_relative_path(rel_path).lower()
    if norm.startswith("real/"):
        return "real"
    if norm.startswith("fake/find/"):
        return "fake_find"
    if norm.startswith("fake/make/"):
        return "fake_make"
    return "unknown"


def clean_ocr_text_indobert(text: Optional[str]) -> str:
    """
    Pra-pemrosesan ringan untuk IndoBERT (sesuai Subbab 3.5):
    Menghapus karakter kontrol dan merapikan spasi berlebih tanpa menghapus stopword
    atau mengubah struktur kontekstual kalimat pendek secara agresif.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_ocr_text_bilstm(text: Optional[str]) -> str:
    """
    Pra-pemrosesan teks untuk BiLSTM + Word2Vec (sesuai Subbab 3.5):
    Case folding, pembersihan karakter non-alfanumerik, dan normalisasi spasi.
    """
    s = clean_ocr_text_indobert(text).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob_hoaks: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Menghitung seluruh metrik klasifikasi biner (kelas positif = 1 / HOAKS)
    sesuai Subbab 2.2.8 dan Subbab 3.7.
    """
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_prob_hoaks = np.asarray(y_prob_hoaks, dtype=float)
    y_pred = (y_prob_hoaks >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    try:
        auc = float(roc_auc_score(y_true, y_prob_hoaks))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


class ExperimentLogger:
    """
    Pencatat log eksperimen otomatis dalam format CSV dan JSONL
    mengikuti struktur atribut standar Tabel L1.1 Lampiran 1.
    """

    def __init__(self, csv_path: Path, jsonl_path: Optional[Path] = None) -> None:
        self.csv_path = Path(csv_path)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else self.csv_path.with_suffix(".jsonl")
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.csv_path.exists():
            with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=EXPERIMENT_LOG_COLUMNS)
                writer.writeheader()

    def log_run(
        self,
        run_id: str,
        scenario_id: str,
        text_encoder: str,
        fusion_type: str,
        tuning_status: str,
        fold: Any,
        hyperparams: Dict[str, Any],
        best_epoch: int,
        metrics: Dict[str, Any],
        ocr_failure_rate: float,
        inference_time_sec: float,
        seed: int = SEED,
    ) -> Dict[str, Any]:
        row = {
            "run_id": run_id,
            "scenario_id": scenario_id,
            "text_encoder": text_encoder,
            "fusion_type": fusion_type,
            "tuning_status": tuning_status,
            "fold": str(fold),
            "seed": int(seed),
            "hyperparams_json": json.dumps(hyperparams, sort_keys=True),
            "best_epoch": int(best_epoch),
            "accuracy": round(float(metrics["accuracy"]), 6),
            "precision": round(float(metrics["precision"]), 6),
            "recall": round(float(metrics["recall"]), 6),
            "f1_score": round(float(metrics["f1_score"]), 6),
            "auc_roc": round(float(metrics["auc_roc"]), 6),
            "ocr_failure_rate": round(float(ocr_failure_rate), 6),
            "inference_time_sec": round(float(inference_time_sec), 6),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EXPERIMENT_LOG_COLUMNS)
            writer.writerow(row)

        with open(self.jsonl_path, mode="a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return row
