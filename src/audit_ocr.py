"""
Modul Tahap 1:
1. Audit integritas citra (berkas hilang/rusak, dimensi, ukuran).
2. Audit duplikasi eksak (MD5) dan near-duplicate (perceptual hash / pHash).
3. Pembentukan Stratified Hold-Out Split 80:20 (mengunci 480 data uji)
   dan 5-Fold Stratified CV pada 1.920 data pengembangan (group-aware bila ada duplikasi).
4. Ekstraksi teks EasyOCR (['id', 'en']) satu kali dengan fitur checkpoint resume-safe.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from tqdm.auto import tqdm

from configs.config import (
    LABEL_MAP,
    NUM_FOLDS,
    OCR_LANGUAGES,
    PHASH_HAMMING_THRESHOLD,
    SEED,
    TEST_SIZE,
)
from src.utils import (
    clean_ocr_text_bilstm,
    clean_ocr_text_indobert,
    infer_source_subset,
    normalize_relative_path,
)


def compute_md5(file_path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_images_and_hashes(dataset_root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Memeriksa integritas seluruh citra pada dataset.csv, menghitung MD5 dan pHash,
    serta mendeteksi pasangan duplikat eksak dan near-duplicate.
    """
    csv_path = dataset_root / "dataset.csv"
    df_raw = pd.read_csv(csv_path)

    records: List[Dict[str, Any]] = []
    phash_objs: List[Any] = []

    for idx, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Audit Citra & Hash"):
        rel_path = normalize_relative_path(row["File Path"])
        abs_path = dataset_root / rel_path
        label_str = str(row["Label"]).strip()
        label_id = LABEL_MAP.get(label_str, -1)
        subset = infer_source_subset(rel_path)
        source_url = "" if pd.isna(row.get("Source")) else str(row.get("Source")).strip()

        is_valid = True
        err_msg = ""
        width, height, file_size = 0, 0, 0
        md5_val, phash_str = "", ""
        ph_obj = None

        if not abs_path.exists():
            is_valid = False
            err_msg = "file_not_found"
        else:
            file_size = abs_path.stat().st_size
            try:
                md5_val = compute_md5(abs_path)
                with Image.open(abs_path) as img:
                    img_rgb = img.convert("RGB")
                    width, height = img_rgb.size
                    ph_obj = imagehash.phash(img_rgb)
                    phash_str = str(ph_obj)
            except Exception as e:
                is_valid = False
                err_msg = f"corrupt_image: {e}"

        records.append(
            {
                "sample_id": f"IMG_{idx + 1:04d}",
                "rel_path": rel_path,
                "source_url": source_url,
                "label_str": label_str,
                "label_id": label_id,
                "source_subset": subset,
                "is_valid": is_valid,
                "error_msg": err_msg,
                "width": width,
                "height": height,
                "file_size_bytes": file_size,
                "md5": md5_val,
                "phash": phash_str,
            }
        )
        phash_objs.append(ph_obj)

    df = pd.DataFrame(records)

    # 1. Deteksi pasangan duplikat eksak (MD5) dan near-duplicate (pHash <= threshold)
    duplicate_pairs: List[Dict[str, Any]] = []
    valid_indices = df.index[df["is_valid"]].tolist()

    # Matrix perbandingan pHash berbasis numpy bit array (2400x2400 sangat cepat < 1 detik)
    hash_bits = np.stack([phash_objs[i].hash.flatten() for i in valid_indices]).astype(np.uint8)
    n_valid = len(valid_indices)

    # Union-Find untuk mengelompokkan duplikat berlabel sama (mencegah kebocoran split)
    parent = {i: i for i in valid_indices}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    md5_exact_same = 0
    md5_exact_cross = 0
    phash_near_same = 0
    phash_near_cross = 0

    md5_arr = df.loc[valid_indices, "md5"].values
    label_arr = df.loc[valid_indices, "label_id"].values
    subset_arr = df.loc[valid_indices, "source_subset"].values
    path_arr = df.loc[valid_indices, "rel_path"].values
    id_arr = df.loc[valid_indices, "sample_id"].values

    for pos_i in range(n_valid):
        if pos_i + 1 >= n_valid:
            break
        # Hitung jarak Hamming terhadap semua elemen setelah pos_i secara vektorisasi
        dists = np.sum(hash_bits[pos_i] != hash_bits[pos_i + 1 :], axis=1)
        matches = np.where(dists <= PHASH_HAMMING_THRESHOLD)[0]
        for offset in matches:
            pos_j = pos_i + 1 + int(offset)
            dist = int(dists[offset])
            is_md5_same = bool(md5_arr[pos_i] == md5_arr[pos_j])
            same_label = bool(label_arr[pos_i] == label_arr[pos_j])

            if is_md5_same:
                match_type = "md5_exact"
                if same_label:
                    md5_exact_same += 1
                    union(valid_indices[pos_i], valid_indices[pos_j])
                else:
                    md5_exact_cross += 1
            else:
                match_type = "phash_near"
                if same_label:
                    phash_near_same += 1
                    union(valid_indices[pos_i], valid_indices[pos_j])
                else:
                    phash_near_cross += 1

            duplicate_pairs.append(
                {
                    "sample_id_a": id_arr[pos_i],
                    "sample_id_b": id_arr[pos_j],
                    "rel_path_a": path_arr[pos_i],
                    "rel_path_b": path_arr[pos_j],
                    "subset_a": subset_arr[pos_i],
                    "subset_b": subset_arr[pos_j],
                    "same_label": same_label,
                    "match_type": match_type,
                    "phash_hamming_dist": dist,
                }
            )

    # Tetapkan dup_group_id untuk semua baris valid
    df["dup_group_id"] = [find(i) if i in parent else -1 for i in df.index]

    df_dups = pd.DataFrame(duplicate_pairs)

    n_unique_groups = int(df.loc[df["is_valid"], "dup_group_id"].nunique())
    audit_summary = {
        "total_rows_csv": int(len(df)),
        "valid_images": int(df["is_valid"].sum()),
        "corrupt_or_missing_images": int((~df["is_valid"]).sum()),
        "label_counts": df["label_str"].value_counts().to_dict(),
        "subset_counts": df["source_subset"].value_counts().to_dict(),
        "phash_threshold": PHASH_HAMMING_THRESHOLD,
        "md5_exact_pairs_same_label": md5_exact_same,
        "md5_exact_pairs_cross_label": md5_exact_cross,
        "phash_near_pairs_same_label": phash_near_same,
        "phash_near_pairs_cross_label": phash_near_cross,
        "unique_same_label_groups": n_unique_groups,
        "same_label_duplicate_samples": int(df["is_valid"].sum() - n_unique_groups),
        "width_min_median_max": [
            int(df.loc[df["is_valid"], "width"].min()),
            int(df.loc[df["is_valid"], "width"].median()),
            int(df.loc[df["is_valid"], "width"].max()),
        ],
        "height_min_median_max": [
            int(df.loc[df["is_valid"], "height"].min()),
            int(df.loc[df["is_valid"], "height"].median()),
            int(df.loc[df["is_valid"], "height"].max()),
        ],
    }

    return df, df_dups, audit_summary


def create_leakage_free_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Membentuk:
    1. Stratified Hold-Out Split 80% Development vs 20% Hold-Out Test (seed=42)
       dengan stratifikasi pada `source_subset` (real, fake_find, fake_make).
    2. 5-Fold Stratified Cross-Validation pada subset Development (fold 1..5, holdout = -1).

    Jika ditemukan grup duplikat berlabel sama, pembagian otomatis menggunakan
    StratifiedGroupKFold agar citra identik/sangat mirip tidak pernah bocor antar split/fold.
    """
    df = df.copy()
    valid_mask = df["is_valid"]
    df_valid = df.loc[valid_mask].copy()

    has_same_label_dups = df_valid["dup_group_id"].nunique() < len(df_valid)
    strat_target = df_valid["source_subset"].values
    groups = df_valid["dup_group_id"].values

    if has_same_label_dups:
        split_method = "StratifiedGroupKFold (group-aware anti-leakage)"
        # 5-split pada total data: 1 split (20%) sebagai Hold-Out Test, 4 split (80%) sebagai Development
        outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        dev_pos, test_pos = next(outer_sgkf.split(df_valid, strat_target, groups))
        dev_idx = df_valid.index[dev_pos]
        test_idx = df_valid.index[test_pos]
    else:
        split_method = "Stratified Split (exact 80:20) + 5-Fold StratifiedKFold"
        dev_idx, test_idx = train_test_split(
            df_valid.index,
            test_size=TEST_SIZE,
            stratify=strat_target,
            random_state=SEED,
        )

    df["split"] = "invalid"
    df.loc[dev_idx, "split"] = "development"
    df.loc[test_idx, "split"] = "holdout_test"

    df["fold"] = -1
    df_dev = df.loc[dev_idx]

    if has_same_label_dups:
        inner_cv = StratifiedGroupKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
        cv_iter = inner_cv.split(
            df_dev, df_dev["source_subset"].values, df_dev["dup_group_id"].values
        )
    else:
        inner_cv = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
        cv_iter = inner_cv.split(df_dev, df_dev["source_subset"].values)

    for fold_num, (_, val_pos) in enumerate(cv_iter, start=1):
        val_idx = df_dev.index[val_pos]
        df.loc[val_idx, "fold"] = fold_num

    # Verifikasi zero group overlap antara development dan holdout_test
    dev_groups = set(df.loc[df["split"] == "development", "dup_group_id"])
    test_groups = set(df.loc[df["split"] == "holdout_test", "dup_group_id"])
    group_overlap = len(dev_groups.intersection(test_groups))

    # Verifikasi zero group overlap antar fold
    fold_group_sets = [
        set(df.loc[df["fold"] == f, "dup_group_id"]) for f in range(1, NUM_FOLDS + 1)
    ]
    cross_fold_overlap = 0
    for i in range(NUM_FOLDS):
        for j in range(i + 1, NUM_FOLDS):
            cross_fold_overlap += len(fold_group_sets[i].intersection(fold_group_sets[j]))

    split_summary = {
        "split_method": split_method,
        "seed": SEED,
        "development_count": int((df["split"] == "development").sum()),
        "holdout_test_count": int((df["split"] == "holdout_test").sum()),
        "dev_vs_test_group_overlap": int(group_overlap),
        "cross_fold_group_overlap": int(cross_fold_overlap),
        "split_by_subset": pd.crosstab(df["split"], df["source_subset"]).to_dict(),
        "fold_by_subset": pd.crosstab(
            df.loc[df["split"] == "development", "fold"],
            df.loc[df["split"] == "development", "source_subset"],
        ).to_dict(),
    }

    return df, split_summary


def run_easyocr_extraction(
    df: pd.DataFrame,
    dataset_root: Path,
    checkpoint_csv: Path,
    save_every: int = 200,
    use_gpu: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Menjalankan EasyOCR (['id', 'en']) satu kali pada seluruh citra valid,
    dengan auto-checkpoint berkala ke Google Drive agar aman dari disconnect Colab.
    """
    import easyocr
    import torch

    gpu_available = bool(use_gpu and torch.cuda.is_available())
    print(f"[INFO] Inisialisasi EasyOCR languages={OCR_LANGUAGES} | GPU={gpu_available}")
    reader = easyocr.Reader(OCR_LANGUAGES, gpu=gpu_available, verbose=False)

    # Muat progress sebelumnya jika checkpoint sudah ada
    completed: Dict[str, Dict[str, Any]] = {}
    if checkpoint_csv.exists():
        df_ckpt = pd.read_csv(checkpoint_csv, keep_default_na=False)
        for _, r in df_ckpt.iterrows():
            completed[str(r["sample_id"])] = r.to_dict()
        print(f"[RESUME] Memuat {len(completed)} hasil OCR dari checkpoint: {checkpoint_csv}")

    checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
    processed_since_save = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Ekstraksi EasyOCR"):
        sid = str(row["sample_id"])
        if sid in completed:
            continue

        if not row["is_valid"]:
            completed[sid] = {
                "sample_id": sid,
                "ocr_text_raw": "",
                "ocr_text_indobert": "",
                "ocr_text_bilstm": "",
                "ocr_char_count": 0,
                "ocr_word_count": 0,
                "ocr_box_count": 0,
                "ocr_mean_conf": 0.0,
                "ocr_is_empty": True,
                "ocr_time_sec": 0.0,
            }
            continue

        img_path = str(dataset_root / row["rel_path"])
        t0 = time.perf_counter()
        try:
            # detail=1 mengembalikan list of (bbox, text, confidence)
            results = reader.readtext(img_path, detail=1, paragraph=False)
        except Exception as e:
            print(f"[WARN] EasyOCR gagal pada {row['rel_path']}: {e}")
            results = []
        elapsed = time.perf_counter() - t0

        # Urutkan blok teks dari atas ke bawah (koordinat y rata-rata), lalu kiri ke kanan
        def sort_key(item: Any) -> Tuple[int, float]:
            bbox = item[0]
            y_center = sum(pt[1] for pt in bbox) / 4.0
            x_left = min(pt[0] for pt in bbox)
            # Kuantisasi baris setiap 20 piksel agar teks satu baris tetap urut kiri->kanan
            return (int(y_center // 20), float(x_left))

        results_sorted = sorted(results, key=sort_key)
        texts = [str(item[1]).strip() for item in results_sorted if str(item[1]).strip()]
        confs = [float(item[2]) for item in results_sorted if str(item[1]).strip()]

        raw_text = " ".join(texts)
        text_indobert = clean_ocr_text_indobert(raw_text)
        text_bilstm = clean_ocr_text_bilstm(raw_text)
        word_count = len(text_indobert.split()) if text_indobert else 0
        mean_conf = float(np.mean(confs)) if confs else 0.0

        completed[sid] = {
            "sample_id": sid,
            "ocr_text_raw": raw_text,
            "ocr_text_indobert": text_indobert,
            "ocr_text_bilstm": text_bilstm,
            "ocr_char_count": len(text_indobert),
            "ocr_word_count": word_count,
            "ocr_box_count": len(texts),
            "ocr_mean_conf": round(mean_conf, 4),
            "ocr_is_empty": len(text_indobert) == 0,
            "ocr_time_sec": round(elapsed, 4),
        }

        processed_since_save += 1
        if processed_since_save >= save_every:
            pd.DataFrame(list(completed.values())).to_csv(checkpoint_csv, index=False)
            processed_since_save = 0

    # Simpan final checkpoint
    df_ocr = pd.DataFrame(list(completed.values()))
    df_ocr.to_csv(checkpoint_csv, index=False)

    df_merged = df.merge(df_ocr, on="sample_id", how="left")

    # Ringkasan statistik OCR (termasuk ocr_failure_rate)
    valid_df = df_merged[df_merged["is_valid"]]
    ocr_summary = {
        "total_processed": int(len(valid_df)),
        "ocr_empty_count": int(valid_df["ocr_is_empty"].sum()),
        "ocr_failure_rate": round(float(valid_df["ocr_is_empty"].mean()), 6),
        "ocr_failure_rate_by_split": {
            k: round(float(v), 6)
            for k, v in valid_df.groupby("split")["ocr_is_empty"].mean().to_dict().items()
        },
        "ocr_failure_rate_by_subset": {
            k: round(float(v), 6)
            for k, v in valid_df.groupby("source_subset")["ocr_is_empty"].mean().to_dict().items()
        },
        "ocr_short_text_lt5_words_count": int((valid_df["ocr_word_count"] < 5).sum()),
        "word_count_stats": {
            "mean": round(float(valid_df["ocr_word_count"].mean()), 2),
            "std": round(float(valid_df["ocr_word_count"].std()), 2),
            "median": float(valid_df["ocr_word_count"].median()),
            "p90": float(np.percentile(valid_df["ocr_word_count"], 90)),
            "p95": float(np.percentile(valid_df["ocr_word_count"], 95)),
            "max": int(valid_df["ocr_word_count"].max()),
        },
        "mean_ocr_confidence": round(
            float(valid_df.loc[~valid_df["ocr_is_empty"], "ocr_mean_conf"].mean()), 4
        ),
        "avg_ocr_time_sec_per_image": round(float(valid_df["ocr_time_sec"].mean()), 4),
    }

    return df_merged, ocr_summary
