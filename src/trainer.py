"""
Mesin pelatihan & evaluasi terpadu (AMP FP16, AdamW + differential LR,
warmup + cosine scheduler, early stopping patience=5 berbasis F1 validasi,
penyimpanan checkpoint + OOF predictions, dan logging otomatis Tabel L1.1).
"""

from __future__ import annotations

import copy
import gc
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs.config import (
    DRIVE_CHECKPOINTS_DIR,
    DRIVE_LOGS_DIR,
    EXPERIMENT_LOG_CSV,
    EXPERIMENT_LOG_JSONL,
    INDOBERT_MODEL_NAME,
    NUM_FOLDS,
    SEED,
)
from src.datasets import HoaxDataset
from src.models import build_model
from src.utils import ExperimentLogger, compute_classification_metrics, set_seed
from src.w2v_vocab import build_fold_word2vec, save_vocab


def _get_amp_tools(use_amp: bool, device: torch.device):
    """Kompatibilitas AMP FP16 untuk PyTorch 2.x dan versi sebelumnya."""
    amp_enabled = bool(use_amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        autocast_fn = lambda: torch.amp.autocast("cuda", enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=amp_enabled)
    return scaler, autocast_fn


def build_optimizer_param_groups(model: nn.Module, mode: str, hparams: dict) -> List[Dict[str, Any]]:
    """
    Menyusun parameter groups AdamW dengan differential learning rate
    dan weight_decay=0 pada bias serta LayerNorm.
    """
    wd = float(hparams.get("weight_decay", 1e-2))
    swin_lr = float(hparams.get("swin_lr", 1e-4))
    indobert_lr = float(hparams.get("indobert_lr", 2e-5))
    bilstm_lr = float(hparams.get("bilstm_lr", 1e-3))

    if mode == "unimodal_indobert":
        head_lr = max(indobert_lr * 5.0, 1e-4)
    elif mode == "unimodal_bilstm":
        head_lr = bilstm_lr
    elif mode == "unimodal_swin":
        head_lr = swin_lr * 2.0
    elif mode == "multimodal_indobert":
        head_lr = max(swin_lr, 1e-4)
    else:  # multimodal_bilstm
        head_lr = max(swin_lr, bilstm_lr * 0.5)

    no_decay_keywords = ("bias", "LayerNorm.weight", "norm", "bn")
    grouped: Dict[Tuple[float, float], List[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("visual_encoder."):
            lr = swin_lr
        elif name.startswith("text_encoder."):
            lr = indobert_lr if "indobert" in mode else bilstm_lr
        else:
            lr = head_lr

        param_wd = 0.0 if any(k in name for k in no_decay_keywords) else wd
        key = (lr, param_wd)
        grouped.setdefault(key, []).append(param)

    return [{"params": params, "lr": lr, "weight_decay": p_wd} for (lr, p_wd), params in grouped.items()]


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[Dict[str, Any], float, pd.DataFrame, float]:
    """
    Mengevaluasi model pada DataLoader dan mengembalikan:
      - metrics dict (accuracy, precision, recall, f1_score, auc_roc, tn, fp, fn, tp)
      - avg_loss
      - DataFrame prediksi per sampel (sample_id, label_id, prob_hoaks, pred_label)
      - avg_inference_time_sec_per_image
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    _, autocast_fn = _get_amp_tools(use_amp, device)

    all_ids: List[str] = []
    all_labels: List[int] = []
    all_probs: List[float] = []
    total_loss = 0.0
    total_samples = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    for batch in loader:
        labels = batch["label"].to(device, non_blocking=True)
        inputs = {}
        if "pixel_values" in batch:
            inputs["pixel_values"] = batch["pixel_values"].to(device, non_blocking=True)
        if "input_ids" in batch:
            inputs["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
            inputs["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

        with autocast_fn():
            logits = model(**inputs)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_ids.extend(batch["sample_id"])
        all_labels.extend(labels.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_infer_sec = time.perf_counter() - t_start
    avg_infer_sec = total_infer_sec / max(1, total_samples)

    y_true = np.array(all_labels, dtype=int)
    y_prob = np.array(all_probs, dtype=float)
    metrics = compute_classification_metrics(y_true, y_prob)

    pred_df = pd.DataFrame(
        {
            "sample_id": all_ids,
            "label_id": y_true,
            "prob_hoaks": np.round(y_prob, 6),
            "pred_label": (y_prob >= 0.5).astype(int),
        }
    )
    return metrics, total_loss / max(1, total_samples), pred_df, avg_infer_sec


def train_one_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    mode: str,
    hparams: dict,
    device: torch.device,
    trial_callback: Optional[Callable[[int, float], None]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Melatih satu fold dengan AMP FP16, AdamW, cosine warmup, gradient clipping,
    dan early stopping berbasis F1-Score validasi.
    """
    epochs = int(hparams.get("epochs", 25))
    patience = int(hparams.get("early_stopping_patience", 5))
    use_amp = bool(hparams.get("use_amp", True))

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    param_groups = build_optimizer_param_groups(model, mode=mode, hparams=hparams)
    optimizer = torch.optim.AdamW(param_groups)
    total_steps = epochs * max(1, len(train_loader))
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=0.1)
    scaler, autocast_fn = _get_amp_tools(use_amp, device)

    best_f1 = -1.0
    best_epoch = 0
    best_state_dict = None
    no_improve = 0
    history: List[Dict[str, Any]] = []

    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            labels = batch["label"].to(device, non_blocking=True)
            inputs = {}
            if "pixel_values" in batch:
                inputs["pixel_values"] = batch["pixel_values"].to(device, non_blocking=True)
            if "input_ids" in batch:
                inputs["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
                inputs["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_fn():
                logits = model(**inputs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        train_loss = running_loss / max(1, n_seen)
        val_metrics, val_loss, _, _ = evaluate_model(model, val_loader, device=device, use_amp=use_amp)
        val_f1 = val_metrics["f1_score"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_metrics["accuracy"], 5),
                "val_f1": round(val_f1, 5),
                "val_auc": round(val_metrics["auc_roc"], 5),
            }
        )

        if verbose:
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | val_f1={val_f1:.4f} | "
                f"val_auc={val_metrics['auc_roc']:.4f}"
            )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if trial_callback is not None:
            trial_callback(epoch, val_f1)

        if no_improve >= patience:
            if verbose:
                print(f"  [Early Stopping] Tidak ada peningkatan F1 selama {patience} epoch. Best epoch={best_epoch} (F1={best_f1:.4f})")
            break

    train_elapsed_sec = time.perf_counter() - t_train_start

    # Muat kembali bobot terbaik lalu evaluasi final untuk prediksi OOF & waktu inferensi akurat
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    best_metrics, best_val_loss, val_pred_df, avg_infer_sec = evaluate_model(
        model, val_loader, device=device, use_amp=use_amp
    )

    return {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_val_loss": best_val_loss,
        "val_pred_df": val_pred_df,
        "avg_infer_sec": avg_infer_sec,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "history": history,
        "best_state_dict": best_state_dict,
    }


def _load_completed_run_ids(log_csv: Path) -> set:
    if not log_csv.exists():
        return set()
    df_log = pd.read_csv(log_csv)
    if "run_id" not in df_log.columns:
        return set()
    return set(df_log["run_id"].astype(str).tolist())


def run_5fold_experiment(
    df_master: pd.DataFrame,
    dataset_root: Path,
    scenario_id: str,
    mode: str,
    text_encoder_name: str,
    fusion_type: str,
    tuning_status: str,
    hparams: dict,
    device: Optional[torch.device] = None,
    save_checkpoints: bool = True,
    resume_if_logged: bool = True,
    num_workers: int = 2,
    log_csv: Path = EXPERIMENT_LOG_CSV,
    log_jsonl: Path = EXPERIMENT_LOG_JSONL,
    checkpoints_dir: Path = DRIVE_CHECKPOINTS_DIR,
    oof_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Menjalankan eksperimen 5-Fold Stratified CV secara penuh pada subset `development`
    (479 citra `holdout_test` TIDAK disentuh sama sekali).
    Mendukung skip/resume otomatis per fold bila sesi Colab sempat terputus.
    """
    from transformers import AutoTokenizer

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_dev = df_master[df_master["split"] == "development"].copy().reset_index(drop=True)
    use_image = mode in ("unimodal_swin", "multimodal_indobert", "multimodal_bilstm")
    text_mode = (
        "indobert"
        if "indobert" in mode
        else ("bilstm" if "bilstm" in mode else "none")
    )

    hf_tokenizer = (
        AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME) if text_mode == "indobert" else None
    )
    max_len = (
        int(hparams.get("indobert_max_len", 128))
        if text_mode == "indobert"
        else int(hparams.get("bilstm_max_len", 128))
    )
    batch_size = int(hparams.get("batch_size", 16))

    logger = ExperimentLogger(log_csv, log_jsonl)
    completed_runs = _load_completed_run_ids(log_csv) if resume_if_logged else set()

    oof_dir = oof_dir or (DRIVE_LOGS_DIR / "oof_preds")
    oof_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 72}")
    print(f"SKENARIO {scenario_id} | mode={mode} | fusion={fusion_type} | status={tuning_status}")
    print(f"Device={device} | batch_size={batch_size} | max_len={max_len}")
    print(f"{'=' * 72}")

    fold_rows: List[Dict[str, Any]] = []

    for fold in range(1, NUM_FOLDS + 1):
        run_id = f"{scenario_id}_{mode}_{fusion_type}_{tuning_status}_fold{fold}"
        ckpt_path = checkpoints_dir / f"{run_id}.pt"
        oof_path = oof_dir / f"{run_id}_oof.csv"

        if resume_if_logged and run_id in completed_runs and oof_path.exists():
            print(f"[SKIP] {run_id} sudah tercatat di log dan file OOF tersedia.")
            df_existing = pd.read_csv(log_csv)
            row_match = df_existing[df_existing["run_id"] == run_id].iloc[-1].to_dict()
            fold_rows.append(row_match)
            continue

        print(f"\n--- Fold {fold}/{NUM_FOLDS} ({run_id}) ---")
        set_seed(SEED + fold)

        train_df = df_dev[df_dev["fold"] != fold].reset_index(drop=True)
        val_df = df_dev[df_dev["fold"] == fold].reset_index(drop=True)

        w2v_word2idx = None
        emb_matrix = None
        if text_mode == "bilstm":
            w2v_word2idx, emb_matrix = build_fold_word2vec(
                train_df["ocr_text_bilstm"].fillna("").tolist(),
                seed=SEED + fold,
            )
            print(f"  [Word2Vec Fold {fold}] Vocab size (train only): {len(w2v_word2idx)}")
            if save_checkpoints:
                save_vocab(w2v_word2idx, checkpoints_dir / f"{run_id}_vocab.json")

        train_ds = HoaxDataset(
            df=train_df,
            dataset_root=dataset_root,
            use_image=use_image,
            text_mode=text_mode,
            is_train=True,
            hf_tokenizer=hf_tokenizer,
            w2v_word2idx=w2v_word2idx,
            max_len=max_len,
        )
        val_ds = HoaxDataset(
            df=val_df,
            dataset_root=dataset_root,
            use_image=use_image,
            text_mode=text_mode,
            is_train=False,
            hf_tokenizer=hf_tokenizer,
            w2v_word2idx=w2v_word2idx,
            max_len=max_len,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

        model = build_model(
            mode=mode,
            hparams=hparams,
            fusion_type=fusion_type,
            embedding_matrix=emb_matrix,
            pretrained_visual=True,
        )

        res = train_one_fold(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            mode=mode,
            hparams=hparams,
            device=device,
            verbose=True,
        )

        # Simpan prediksi OOF lengkap dengan metadata subset & OCR confidence (untuk S8 & S9)
        oof_df = res["val_pred_df"].merge(
            val_df[["sample_id", "source_subset", "ocr_word_count", "ocr_mean_conf", "ocr_is_empty"]],
            on="sample_id",
            how="left",
        )
        oof_df["fold"] = fold
        oof_df["run_id"] = run_id
        oof_df.to_csv(oof_path, index=False)

        if save_checkpoints and res["best_state_dict"] is not None:
            torch.save(
                {
                    "run_id": run_id,
                    "scenario_id": scenario_id,
                    "mode": mode,
                    "fusion_type": fusion_type,
                    "fold": fold,
                    "hparams": hparams,
                    "best_epoch": res["best_epoch"],
                    "best_metrics": res["best_metrics"],
                    "vocab_size": len(w2v_word2idx) if w2v_word2idx is not None else None,
                    "state_dict": res["best_state_dict"],
                },
                ckpt_path,
            )

        ocr_fail_rate = float(val_df["ocr_is_empty"].mean()) if "ocr_is_empty" in val_df.columns else 0.0
        logged_row = logger.log_run(
            run_id=run_id,
            scenario_id=scenario_id,
            text_encoder=text_encoder_name,
            fusion_type=fusion_type,
            tuning_status=tuning_status,
            fold=fold,
            hyperparams=hparams,
            best_epoch=res["best_epoch"],
            metrics=res["best_metrics"],
            ocr_failure_rate=ocr_fail_rate,
            inference_time_sec=res["avg_infer_sec"],
            seed=SEED,
        )
        fold_rows.append(logged_row)

        m = res["best_metrics"]
        print(
            f"  [DONE Fold {fold}] BestEp={res['best_epoch']} | "
            f"Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | "
            f"AUC={m['auc_roc']:.4f} | Infer={res['avg_infer_sec']*1000:.2f} ms/img | "
            f"TrainTime={res['train_elapsed_sec']}s"
        )

        # Bebaskan memori GPU setiap selesai 1 fold
        del model, train_loader, val_loader, train_ds, val_ds, res
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_res = pd.DataFrame(fold_rows)
    print(f"\n>>> RINGKASAN 5-FOLD CV [{scenario_id} - {mode}] <<<")
    for metric_col in ["accuracy", "precision", "recall", "f1_score", "auc_roc"]:
        mu = df_res[metric_col].mean()
        sd = df_res[metric_col].std(ddof=1)
        print(f"  {metric_col:10s}: {mu:.4f} +/- {sd:.4f}")

    return df_res
