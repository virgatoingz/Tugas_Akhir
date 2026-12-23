"""
Konfigurasi pusat untuk eksperimen Deteksi Hoaks Timpa Teks Berbahasa Indonesia.
Seluruh nilai parameter, arsitektur, dan ruang pencarian Optuna diselaraskan dengan Bab III Proposal.
"""

from pathlib import Path

# ==============================================================================
# 1. REPRODUCIBILITY & SPLIT PROTOCOL
# ==============================================================================
SEED = 42
TEST_SIZE = 0.20           # 20% Hold-Out Test (480 citra dari 2.400) - DIKUNCI hingga evaluasi akhir
NUM_FOLDS = 5              # 5-Fold Stratified Cross-Validation pada 80% Development (1.920 citra)
LABEL_MAP = {"Real": 0, "Fake": 1}
ID2LABEL = {0: "ASLI", 1: "HOAKS"}

# ==============================================================================
# 2. GOOGLE DRIVE & COLAB PATHS
# ==============================================================================
DRIVE_BASE_DIR = Path("/content/drive/MyDrive/Tugas Akhir")
DRIVE_DATA_DIR = DRIVE_BASE_DIR / "data"
DRIVE_CHECKPOINTS_DIR = DRIVE_BASE_DIR / "checkpoints"
DRIVE_LOGS_DIR = DRIVE_BASE_DIR / "logs"
DRIVE_OPTUNA_DIR = DRIVE_BASE_DIR / "optuna_db"
DRIVE_SRC_DIR = DRIVE_BASE_DIR / "src"

# Arsip dataset bersih yang diunggah ke Google Drive
DATASET_ARCHIVE_PATH = DRIVE_DATA_DIR / "Dataset.rar"

# Lokasi ekstraksi lokal cepat (SSD runtime Colab)
LOCAL_EXTRACT_DIR = Path("/content/dataset_raw")

# File keluaran utama Tahap 1 & Logging
MASTER_CSV_PATH = DRIVE_DATA_DIR / "dataset_ocr_split.csv"
AUDIT_REPORT_PATH = DRIVE_LOGS_DIR / "audit_report.json"
DUPLICATES_CSV_PATH = DRIVE_LOGS_DIR / "audit_duplicates.csv"
EXPERIMENT_LOG_CSV = DRIVE_LOGS_DIR / "experiment_logs.csv"
EXPERIMENT_LOG_JSONL = DRIVE_LOGS_DIR / "experiment_logs.jsonl"

# ==============================================================================
# 3. MODEL BACKBONES & PREPROCESSING
# ==============================================================================
SWIN_MODEL_NAME = "swin_tiny_patch4_window7_224"
INDOBERT_MODEL_NAME = "indobenchmark/indobert-base-p1"

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

OCR_LANGUAGES = ["id", "en"]
PHASH_HAMMING_THRESHOLD = 4  # Ambang batas near-duplicate pHash (<=4 dianggap sangat mirip)

# Word2Vec (CBOW 200d - WAJIB dilatih per-fold khusus train split)
W2V_VECTOR_SIZE = 200
W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_SG = 0  # 0 = CBOW, 1 = Skip-gram

# ==============================================================================
# 4. DEFAULT HYPERPARAMETERS (Skenario S1 - S5)
# ==============================================================================
DEFAULT_HPARAMS = {
    "epochs": 25,
    "early_stopping_patience": 5,
    "batch_size": 16,
    "weight_decay": 1e-2,
    "use_amp": True,
    # Visual (Swin-Tiny)
    "swin_lr": 1e-4,
    "swin_freeze_stages": 2,
    "visual_dropout": 0.2,
    # Text Varian 1 (IndoBERT)
    "indobert_lr": 2e-5,
    "indobert_max_len": 128,
    "text_dropout": 0.2,
    # Text Varian 2 (BiLSTM + Word2Vec)
    "bilstm_lr": 1e-3,
    "bilstm_hidden_dim": 128,
    "bilstm_num_layers": 2,
    "bilstm_dropout": 0.3,
    "bilstm_max_len": 128,
    # Fusion & Classification Head
    "proj_dim": 256,
    "cross_attn_heads": 4,
    "head_dropout": 0.3,
}

# ==============================================================================
# 5. OPTUNA STAGED HYPERPARAMETER SEARCH SPACE (Tabel 3.5 Bab III)
# ==============================================================================
OPTUNA_TRIALS_PER_STAGE = 15
OPTUNA_STARTUP_TRIALS = 5  # MedianPruner n_startup_trials = 5

OPTUNA_SEARCH_SPACE = {
    "swin": {
        "swin_lr": (1e-5, 5e-4, "log"),
        "swin_freeze_stages": [1, 2, 3],
        "visual_dropout": (0.1, 0.4, "uniform"),
    },
    "indobert": {
        "indobert_lr": (1e-5, 5e-5, "log"),
        "indobert_max_len": [64, 128],
        "text_dropout": (0.1, 0.4, "uniform"),
    },
    "bilstm": {
        "bilstm_lr": (1e-4, 3e-3, "log"),
        "bilstm_hidden_dim": [64, 128, 256],
        "bilstm_num_layers": [1, 2],
        "bilstm_dropout": (0.1, 0.5, "uniform"),
    },
    "fusion_head": {
        "proj_dim": [256, 512],
        "cross_attn_heads": [4, 8],
        "head_dropout": (0.2, 0.5, "uniform"),
    },
    "general": {
        "batch_size": [16, 32],
        "weight_decay": (1e-4, 5e-2, "log"),
    },
}

# ==============================================================================
# 6. STANDAR KOLOM LOG EKSPERIMEN (Tabel L1.1 Lampiran 1)
# ==============================================================================
EXPERIMENT_LOG_COLUMNS = [
    "run_id",
    "scenario_id",
    "text_encoder",
    "fusion_type",
    "tuning_status",
    "fold",
    "seed",
    "hyperparams_json",
    "best_epoch",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "auc_roc",
    "ocr_failure_rate",
    "inference_time_sec",
    "timestamp",
]
