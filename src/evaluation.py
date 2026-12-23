"""
Modul Evaluasi Final Tahap 5:
1. Evaluasi Hold-Out Test Set (479 citra terkunci) berbasis 5-Fold Ensemble & Best Single Fold.
2. Skenario S7: Ablation Study + Uji Signifikansi Statistik (Paired t-test, Wilcoxon, McNemar).
3. Skenario S8: Analisis per subset sumber (`real`, `fake_find`, `fake_make`) & Error Analysis (FP/FN).
4. Skenario S9: Analisis Sensitivitas Kualitas OCR (confidence, panjang kata, dan simulasi OCR kosong).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from configs.config import (
    DRIVE_CHECKPOINTS_DIR,
    INDOBERT_MODEL_NAME,
    NUM_FOLDS,
)
from src.datasets import HoaxDataset
from src.models import build_model
from src.utils import compute_classification_metrics
from src.w2v_vocab import load_vocab


@torch.no_grad()
def predict_holdout_single_checkpoint(
    ckpt_path: Path,
    df_holdout: pd.DataFrame,
    dataset_root: Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 2,
    mask_ocr_empty: bool = False,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """
    Menjalankan inferensi satu checkpoint `.pt` pada 479 citra Hold-Out Test.
    Jika `mask_ocr_empty=True`, teks OCR dikosongkan untuk simulasi stress-test S9.
    Mengembalikan: (prob_hoaks_array, avg_infer_sec_per_image, ckpt_meta).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mode = str(ckpt["mode"])
    fusion_type = str(ckpt.get("fusion_type", "none"))
    hparams = dict(ckpt["hparams"])
    vocab_size = ckpt.get("vocab_size", None)

    use_image = mode in ("unimodal_swin", "multimodal_indobert", "multimodal_bilstm")
    text_mode = (
        "indobert"
        if "indobert" in mode
        else ("bilstm" if "bilstm" in mode else "none")
    )

    df_eval = df_holdout.copy().reset_index(drop=True)
    if mask_ocr_empty:
        df_eval["ocr_text_indobert"] = ""
        df_eval["ocr_text_bilstm"] = ""

    hf_tokenizer = None
    w2v_word2idx = None
    if text_mode == "indobert":
        hf_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)
        max_len = int(hparams.get("indobert_max_len", 128))
    elif text_mode == "bilstm":
        vocab_path = ckpt_path.with_name(f"{ckpt_path.stem}_vocab.json")
        w2v_word2idx = load_vocab(vocab_path)
        vocab_size = len(w2v_word2idx)
        max_len = int(hparams.get("bilstm_max_len", 128))
    else:
        max_len = 128

    ds = HoaxDataset(
        df=df_eval,
        dataset_root=dataset_root,
        use_image=use_image,
        text_mode=text_mode,
        is_train=False,
        hf_tokenizer=hf_tokenizer,
        w2v_word2idx=w2v_word2idx,
        max_len=max_len,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        mode=mode,
        hparams=hparams,
        fusion_type=fusion_type,
        embedding_matrix=None,
        vocab_size=vocab_size,
        pretrained_visual=False,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()

    amp_enabled = device.type == "cuda"
    probs_list: List[float] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in loader:
        inputs: Dict[str, torch.Tensor] = {}
        if "pixel_values" in batch:
            inputs["pixel_values"] = batch["pixel_values"].to(device, non_blocking=True)
        if "input_ids" in batch:
            inputs["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
            inputs["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(**inputs)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        probs_list.extend(probs.cpu().numpy().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_sec = time.perf_counter() - t0
    avg_infer_sec = total_sec / max(1, len(df_eval))

    meta = {
        "run_id": ckpt.get("run_id", ckpt_path.stem),
        "scenario_id": ckpt.get("scenario_id", ""),
        "mode": mode,
        "fusion_type": fusion_type,
        "fold": ckpt.get("fold", -1),
        "best_epoch": ckpt.get("best_epoch", 0),
        "val_f1": float(ckpt.get("best_metrics", {}).get("f1_score", 0.0)),
        "hparams": hparams,
    }

    del model, loader, ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return np.array(probs_list, dtype=float), avg_infer_sec, meta


def evaluate_scenario_on_holdout(
    scenario_id: str,
    df_holdout: pd.DataFrame,
    dataset_root: Path,
    device: torch.device,
    checkpoints_dir: Path = DRIVE_CHECKPOINTS_DIR,
    mask_ocr_empty: bool = False,
) -> Dict[str, Any]:
    """
    Mengevaluasi seluruh 5 fold checkpoint suatu skenario pada 479 citra Hold-Out Test.
    Mengembalikan hasil:
      - 5-Fold Probability Ensemble (rata-rata probabilitas 5 model fold)
      - Best Single Fold (fold dengan Val F1 tertinggi pada pengembangan)
      - DataFrame prediksi per sampel untuk analisis S7/S8/S9 & McNemar.
    """
    ckpt_files = sorted(checkpoints_dir.glob(f"{scenario_id}_*_fold*.pt"))
    if len(ckpt_files) == 0:
        raise FileNotFoundError(f"Tidak ditemukan checkpoint untuk skenario {scenario_id} di {checkpoints_dir}")

    fold_probs: List[np.ndarray] = []
    fold_times: List[float] = []
    fold_metas: List[Dict[str, Any]] = []

    for ckpt_p in ckpt_files:
        probs, inf_sec, meta = predict_holdout_single_checkpoint(
            ckpt_path=ckpt_p,
            df_holdout=df_holdout,
            dataset_root=dataset_root,
            device=device,
            mask_ocr_empty=mask_ocr_empty,
        )
        fold_probs.append(probs)
        fold_times.append(inf_sec)
        fold_metas.append(meta)

    y_true = df_holdout["label_id"].values.astype(int)

    # 1. 5-Fold Probability Ensemble
    ens_prob = np.mean(np.stack(fold_probs, axis=0), axis=0)
    ens_metrics = compute_classification_metrics(y_true, ens_prob)

    # 2. Best Single Fold (berdasarkan Val F1 tertinggi di development, bukan mengintip test!)
    best_idx = int(np.argmax([m["val_f1"] for m in fold_metas]))
    best_prob = fold_probs[best_idx]
    best_metrics = compute_classification_metrics(y_true, best_prob)
    best_meta = fold_metas[best_idx]

    pred_df = df_holdout[
        ["sample_id", "rel_path", "label_id", "source_subset", "ocr_word_count", "ocr_mean_conf", "ocr_is_empty", "ocr_text_indobert"]
    ].copy().reset_index(drop=True)
    pred_df["prob_hoaks_ens"] = np.round(ens_prob, 6)
    pred_df["pred_ens"] = (ens_prob >= 0.5).astype(int)
    pred_df["prob_hoaks_bestfold"] = np.round(best_prob, 6)
    pred_df["pred_bestfold"] = (best_prob >= 0.5).astype(int)

    return {
        "scenario_id": scenario_id,
        "mode": best_meta["mode"],
        "fusion_type": best_meta["fusion_type"],
        "n_folds_loaded": len(ckpt_files),
        "best_fold_num": best_meta["fold"],
        "best_fold_ckpt": ckpt_files[best_idx].name,
        "avg_single_model_infer_sec": float(np.mean(fold_times)),
        "ens_metrics": ens_metrics,
        "best_fold_metrics": best_metrics,
        "pred_df": pred_df,
        "hparams": best_meta["hparams"],
    }


def run_cv_paired_tests(
    df_logs: pd.DataFrame,
    pairs: List[Tuple[str, str, str]],
    metric: str = "f1_score",
) -> pd.DataFrame:
    """
    Menjalankan Paired t-test dan Wilcoxon signed-rank test lintas 5 fold CV
    untuk pasangan skenario yang diuji (Subbab 3.7).
    """
    df_clean = df_logs.drop_duplicates(subset=["run_id"], keep="last").copy()
    df_clean["fold_num"] = pd.to_numeric(df_clean["fold"], errors="coerce")
    df_cv = df_clean[df_clean["fold_num"].isin(range(1, NUM_FOLDS + 1))]

    rows = []
    for scen_a, scen_b, desc in pairs:
        ga = df_cv[df_cv["scenario_id"] == scen_a].sort_values("fold_num")
        gb = df_cv[df_cv["scenario_id"] == scen_b].sort_values("fold_num")
        if len(ga) != NUM_FOLDS or len(gb) != NUM_FOLDS:
            continue

        va = ga[metric].values.astype(float)
        vb = gb[metric].values.astype(float)
        diff = va - vb

        t_stat, p_ttest = stats.ttest_rel(va, vb)
        try:
            w_stat, p_wilcoxon = stats.wilcoxon(va, vb)
        except ValueError:
            w_stat, p_wilcoxon = float("nan"), 1.0

        rows.append(
            {
                "comparison": f"{scen_a} vs {scen_b}",
                "description": desc,
                "metric": metric,
                "mean_a": round(float(va.mean()), 4),
                "mean_b": round(float(vb.mean()), 4),
                "delta_a_minus_b": round(float(diff.mean()), 4),
                "t_stat": round(float(t_stat), 4),
                "p_value_ttest": round(float(p_ttest), 5),
                "wilcoxon_stat": round(float(w_stat), 4) if not np.isnan(w_stat) else None,
                "p_value_wilcoxon": round(float(p_wilcoxon), 5),
                "significant_alpha_0.05_ttest": bool(p_ttest < 0.05),
            }
        )

    return pd.DataFrame(rows)


def run_holdout_mcnemar_tests(
    holdout_preds: Dict[str, pd.DataFrame],
    pairs: List[Tuple[str, str, str]],
    pred_col: str = "pred_ens",
) -> pd.DataFrame:
    """
    Menjalankan uji McNemar pada 479 sampel Hold-Out Test untuk menguji
    signifikansi perbedaan kesalahan prediksi antar dua model.
    """
    rows = []
    for scen_a, scen_b, desc in pairs:
        if scen_a not in holdout_preds or scen_b not in holdout_preds:
            continue
        da = holdout_preds[scen_a]
        db = holdout_preds[scen_b]
        y = da["label_id"].values
        ca = da[pred_col].values == y
        cb = db[pred_col].values == y

        n11 = int(np.sum(ca & cb))
        n10 = int(np.sum(ca & ~cb))  # A benar, B salah
        n01 = int(np.sum(~ca & cb))  # A salah, B benar
        n00 = int(np.sum(~ca & ~cb))

        table = [[n11, n10], [n01, n00]]
        exact_mode = (n10 + n01) < 25
        res = mcnemar(table, exact=exact_mode, correction=not exact_mode)

        rows.append(
            {
                "comparison": f"{scen_a} vs {scen_b}",
                "description": desc,
                "both_correct": n11,
                "a_correct_b_wrong": n10,
                "a_wrong_b_correct": n01,
                "both_wrong": n00,
                "mcnemar_p_value": round(float(res.pvalue), 5),
                "significant_alpha_0.05": bool(res.pvalue < 0.05),
            }
        )

    return pd.DataFrame(rows)


def analyze_subset_performance(
    pred_df: pd.DataFrame,
    scenario_id: str,
    pred_col: str = "pred_ens",
    prob_col: str = "prob_hoaks_ens",
) -> pd.DataFrame:
    """
    Skenario S8: Evaluasi kinerja per subset sumber (`real`, `fake_find`, `fake_make`).
    """
    rows = []
    for subset in ["real", "fake_find", "fake_make"]:
        sub = pred_df[pred_df["source_subset"] == subset]
        if len(sub) == 0:
            continue
        acc = float((sub[pred_col] == sub["label_id"]).mean())
        mean_prob_hoaks = float(sub[prob_col].mean())
        n_err = int((sub[pred_col] != sub["label_id"]).sum())
        rows.append(
            {
                "scenario_id": scenario_id,
                "source_subset": subset,
                "n_samples": int(len(sub)),
                "correct": int(len(sub) - n_err),
                "errors": n_err,
                "subset_accuracy": round(acc, 4),
                "mean_prob_hoaks": round(mean_prob_hoaks, 4),
            }
        )
    return pd.DataFrame(rows)


def analyze_ocr_sensitivity(
    pred_df: pd.DataFrame,
    scenario_id: str,
    pred_col: str = "pred_ens",
    prob_col: str = "prob_hoaks_ens",
) -> pd.DataFrame:
    """
    Skenario S9: Evaluasi sensitivitas kinerja terhadap:
      1. Tingkat confidence EasyOCR (`<0.60`, `0.60-0.75`, `>=0.75`)
      2. Panjang teks EasyOCR (`<=12 kata`, `13-22 kata`, `>=23 kata`)
    """
    df = pred_df.copy()
    df["conf_bin"] = pd.cut(
        df["ocr_mean_conf"],
        bins=[-0.01, 0.60, 0.75, 1.01],
        labels=["Rendah (<0.60)", "Sedang (0.60-0.75)", "Tinggi (>=0.75)"],
    )
    df["word_bin"] = pd.cut(
        df["ocr_word_count"],
        bins=[-1, 12, 22, 10000],
        labels=["Pendek (<=12 kata)", "Sedang (13-22 kata)", "Panjang (>=23 kata)"],
    )

    rows = []
    for group_type, col in [("ocr_confidence", "conf_bin"), ("ocr_word_length", "word_bin")]:
        for bucket, grp in df.groupby(col, observed=False):
            if len(grp) == 0:
                continue
            m = compute_classification_metrics(grp["label_id"].values, grp[prob_col].values)
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "dimension": group_type,
                    "bucket": str(bucket),
                    "n_samples": int(len(grp)),
                    "accuracy": round(m["accuracy"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "auc_roc": round(m["auc_roc"], 4) if not np.isnan(m["auc_roc"]) else None,
                }
            )
    return pd.DataFrame(rows)
