"""
Modul Hyperparameter Tuning Bertahap menggunakan Optuna (Skenario S6, Subbab 3.7 & Tabel 3.5):
- TPE Sampler (seed=42) + MedianPruner (n_startup_trials=5, n_warmup_steps=3)
- Penyimpanan SQLite persisten di Google Drive (resume-safe bila Colab terputus)
- 5 Tahap x 15 trial:
    1. stage1_swin                 (Unimodal Swin-Tiny)
    2. stage2a_indobert            (Unimodal IndoBERT)
    3. stage2b_bilstm              (Unimodal BiLSTM + Word2Vec)
    4. stage3a_multimodal_indobert (Multimodal Swin + IndoBERT: Fusi & Head)
    5. stage3b_multimodal_bilstm   (Multimodal Swin + BiLSTM: Fusi & Head)
- Seluruh trial hanya menggunakan Fold 1 dari subset `development` (479 hold-out test tetap terkunci).
"""

from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any, Dict, Optional

import optuna
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from configs.config import (
    DEFAULT_HPARAMS,
    DRIVE_LOGS_DIR,
    DRIVE_OPTUNA_DIR,
    INDOBERT_MODEL_NAME,
    OPTUNA_STARTUP_TRIALS,
    OPTUNA_TRIALS_PER_STAGE,
    SEED,
)
from src.datasets import HoaxDataset
from src.models import build_model
from src.trainer import train_one_fold
from src.utils import set_seed
from src.w2v_vocab import build_fold_word2vec


OPTUNA_DB_PATH = DRIVE_OPTUNA_DIR / "optuna_staged_s6.db"
BEST_HPARAMS_JSON = DRIVE_LOGS_DIR / "optuna_best_hparams.json"


def get_optuna_storage(db_path: Path = OPTUNA_DB_PATH) -> optuna.storages.RDBStorage:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{db_path.as_posix()}"
    return optuna.storages.RDBStorage(
        url=url,
        engine_kwargs={"connect_args": {"timeout": 60}},
    )


def load_saved_best_hparams(json_path: Path = BEST_HPARAMS_JSON) -> Dict[str, Any]:
    if Path(json_path).exists():
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_best_hparams(stage_key: str, payload: Dict[str, Any], json_path: Path = BEST_HPARAMS_JSON) -> None:
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_saved_best_hparams(json_path)
    data[stage_key] = payload
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _count_finished_trials(study: optuna.Study) -> int:
    return sum(
        1
        for t in study.trials
        if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    )


def _suggest_params_for_stage(
    trial: optuna.Trial,
    stage_name: str,
    base_hparams: Dict[str, Any],
) -> tuple[Dict[str, Any], str]:
    """
    Menyusun kandidat hiperparameter sesuai ruang pencarian Tabel 3.5 Bab III.
    Mengembalikan (hparams_dict, fusion_type).
    """
    hp = copy.deepcopy(base_hparams)
    fusion_type = "none"

    if stage_name == "stage1_swin":
        hp["swin_lr"] = trial.suggest_float("swin_lr", 1e-5, 5e-4, log=True)
        hp["swin_freeze_stages"] = trial.suggest_categorical("swin_freeze_stages", [1, 2, 3])
        hp["visual_dropout"] = trial.suggest_float("visual_dropout", 0.1, 0.4)
        hp["batch_size"] = trial.suggest_categorical("batch_size", [16, 32])
        hp["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)

    elif stage_name == "stage2a_indobert":
        hp["indobert_lr"] = trial.suggest_float("indobert_lr", 1e-5, 5e-5, log=True)
        hp["indobert_max_len"] = trial.suggest_categorical("indobert_max_len", [64, 128])
        hp["text_dropout"] = trial.suggest_float("text_dropout", 0.1, 0.4)
        hp["batch_size"] = trial.suggest_categorical("batch_size", [16, 32])
        hp["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)

    elif stage_name == "stage2b_bilstm":
        hp["bilstm_lr"] = trial.suggest_float("bilstm_lr", 1e-4, 3e-3, log=True)
        hp["bilstm_hidden_dim"] = trial.suggest_categorical("bilstm_hidden_dim", [64, 128, 256])
        hp["bilstm_num_layers"] = trial.suggest_categorical("bilstm_num_layers", [1, 2])
        hp["bilstm_dropout"] = trial.suggest_float("bilstm_dropout", 0.1, 0.5)
        hp["batch_size"] = trial.suggest_categorical("batch_size", [16, 32])
        hp["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)

    elif stage_name in ("stage3a_multimodal_indobert", "stage3b_multimodal_bilstm"):
        fusion_type = trial.suggest_categorical("fusion_type", ["concatenation", "cross_attention"])
        hp["proj_dim"] = trial.suggest_categorical("proj_dim", [256, 512])
        if fusion_type == "cross_attention":
            hp["cross_attn_heads"] = trial.suggest_categorical("cross_attn_heads", [4, 8])
        else:
            hp["cross_attn_heads"] = 4
        hp["head_dropout"] = trial.suggest_float("head_dropout", 0.2, 0.5)
        hp["batch_size"] = trial.suggest_categorical("batch_size", [16, 32])
        hp["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)

    else:
        raise ValueError(f"stage_name tidak dikenal: {stage_name}")

    return hp, fusion_type


def run_optuna_stage(
    stage_name: str,
    mode: str,
    df_master: pd.DataFrame,
    dataset_root: Path,
    base_hparams: Optional[Dict[str, Any]] = None,
    n_trials: int = OPTUNA_TRIALS_PER_STAGE,
    val_fold: int = 1,
    max_epochs_per_trial: int = 15,
    early_stopping_patience: int = 4,
    num_workers: int = 2,
    device: Optional[torch.device] = None,
    db_path: Path = OPTUNA_DB_PATH,
) -> Dict[str, Any]:
    """
    Menjalankan satu tahap Optuna (resume-safe) hingga total `n_trials` (COMPLETE + PRUNED) tercapai.
    Mengembalikan ringkasan study dan konfigurasi terbaik.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hp_base = copy.deepcopy(base_hparams if base_hparams is not None else DEFAULT_HPARAMS)
    hp_base["epochs"] = int(max_epochs_per_trial)
    hp_base["early_stopping_patience"] = int(early_stopping_patience)

    # Gunakan HANYA subset development (holdout_test dikunci penuh)
    df_dev = df_master[df_master["split"] == "development"].copy().reset_index(drop=True)
    train_df = df_dev[df_dev["fold"] != val_fold].reset_index(drop=True)
    val_df = df_dev[df_dev["fold"] == val_fold].reset_index(drop=True)

    use_image = mode in ("unimodal_swin", "multimodal_indobert", "multimodal_bilstm")
    text_mode = (
        "indobert"
        if "indobert" in mode
        else ("bilstm" if "bilstm" in mode else "none")
    )

    hf_tokenizer = (
        AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME) if text_mode == "indobert" else None
    )
    w2v_word2idx, emb_matrix = (None, None)
    if text_mode == "bilstm":
        w2v_word2idx, emb_matrix = build_fold_word2vec(
            train_df["ocr_text_bilstm"].fillna("").tolist(),
            seed=SEED + val_fold,
        )

    storage = get_optuna_storage(db_path)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=OPTUNA_STARTUP_TRIALS,
        n_warmup_steps=3,
    )
    study = optuna.create_study(
        study_name=stage_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    finished_now = _count_finished_trials(study)
    remaining = max(0, int(n_trials) - finished_now)

    print(f"\n{'=' * 74}")
    print(f"OPTUNA STAGE: {stage_name} | mode={mode} | val_fold={val_fold}")
    print(f"Target trials={n_trials} | Sudah selesai={finished_now} | Sisa={remaining}")
    print(f"{'=' * 74}")

    def objective(trial: optuna.Trial) -> float:
        set_seed(SEED + val_fold)
        hp, fusion_type = _suggest_params_for_stage(trial, stage_name, hp_base)
        batch_size = int(hp["batch_size"])
        max_len = (
            int(hp.get("indobert_max_len", 128))
            if text_mode == "indobert"
            else int(hp.get("bilstm_max_len", 128))
        )

        print(
            f"\n[Trial {trial.number + 1}/{n_trials} | {stage_name}] "
            f"params={trial.params}"
        )

        model = None
        train_loader = None
        val_loader = None
        try:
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
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=batch_size * 2,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )

            model = build_model(
                mode=mode,
                hparams=hp,
                fusion_type=fusion_type,
                embedding_matrix=emb_matrix,
                pretrained_visual=True,
            )

            def _prune_cb(epoch: int, val_f1: float) -> None:
                trial.report(val_f1, step=epoch)
                if trial.should_prune():
                    print(f"  [PRUNED] Trial {trial.number + 1} dipangkas pada epoch {epoch} (val_f1={val_f1:.4f})")
                    raise optuna.TrialPruned()

            res = train_one_fold(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                mode=mode,
                hparams=hp,
                device=device,
                trial_callback=_prune_cb,
                verbose=False,
            )
            m = res["best_metrics"]
            trial.set_user_attr("best_epoch", int(res["best_epoch"]))
            trial.set_user_attr("val_accuracy", round(float(m["accuracy"]), 6))
            trial.set_user_attr("val_precision", round(float(m["precision"]), 6))
            trial.set_user_attr("val_recall", round(float(m["recall"]), 6))
            trial.set_user_attr("val_auc_roc", round(float(m["auc_roc"]), 6))
            trial.set_user_attr("train_elapsed_sec", float(res["train_elapsed_sec"]))

            print(
                f"  [COMPLETE] Trial {trial.number + 1} | best_ep={res['best_epoch']} | "
                f"F1={m['f1_score']:.4f} | Acc={m['accuracy']:.4f} | "
                f"AUC={m['auc_roc']:.4f} | time={res['train_elapsed_sec']}s"
            )
            return float(m["f1_score"])
        finally:
            del model, train_loader, val_loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    else:
        print(f"[SKIP] Stage {stage_name} sudah memenuhi {n_trials} trial.")

    # Ekspor riwayat seluruh trial ke CSV di Drive logs
    DRIVE_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    df_trials = study.trials_dataframe()
    trials_csv = DRIVE_LOGS_DIR / f"optuna_trials_{stage_name}.csv"
    df_trials.to_csv(trials_csv, index=False)

    best_trial = study.best_trial
    best_payload = {
        "stage_name": stage_name,
        "mode": mode,
        "best_trial_number": int(best_trial.number),
        "best_val_f1": round(float(best_trial.value), 6),
        "best_params": best_trial.params,
        "best_user_attrs": best_trial.user_attrs,
        "n_total_trials": len(study.trials),
        "n_complete": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
        "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
    }
    save_best_hparams(stage_name, best_payload)

    print(f"\n>>> BEST [{stage_name}] Trial #{best_trial.number + 1} | Val F1 = {best_trial.value:.4f}")
    print(f"    Params: {best_trial.params}")
    print(f"    Trials CSV: {trials_csv}")
    return best_payload
