# Deteksi Hoaks Timpa Teks Berbahasa Indonesia Menggunakan Swin Transformer, IndoBERT, dan BiLSTM dengan Hyperparameter Tuning

Repositori kode sumber Tugas Akhir S1 Teknik Informatika, Fakultas Ilmu Komputer, Universitas Esa Unggul.

- **Peneliti**: Muhammad Virga Mulia (`20230801126`)
- **Dataset**: *Kalau Nimpa Dipikir Mas* (2.400 citra: 1.200 Asli, 600 Hoaks Organik `find`, 600 Hoaks Sintetis `make`)
- **Arsitektur**:
  - Encoder Visual: `swin_tiny_patch4_window7_224` (`timm`)
  - Encoder Teks: `indobenchmark/indobert-base-p1` vs. BiLSTM + Word2Vec CBOW 200d (dilatih per-fold khusus train split)
  - Fusi Lintas Modal: `Concatenation` vs. `Cross-Modal Attention` (level token: 49 visual patch tokens x L text tokens)
  - Optimasi Hiperparameter: Optuna bertahap (TPE Sampler + MedianPruner, 15 trial per tahap)

## Struktur Direktori

```text
Project/
├── configs/
│   └── config.py                  # Konfigurasi pusat, path Drive, default hparams, ruang Optuna
├── src/
│   ├── __init__.py
│   └── utils.py                   # Seed deterministik, ekstraksi arsip, pembersihan teks, logger Tabel L1.1
├── notebooks/
│   └── 01_audit_split_ocr.ipynb   # Tahap 1: Audit MD5/pHash, Stratified Split 80:20 + 5-Fold, EasyOCR
├── results/                       # Ringkasan tabel/JSON kecil untuk dokumentasi repo
├── requirements.txt
└── README.md
```

## Sinkronisasi Google Drive (Colab)

Seluruh file berat disimpan pada Google Drive di `/content/drive/MyDrive/Tugas Akhir/`:

```text
MyDrive/Tugas Akhir/
├── data/          # Dataset.rar, dataset_ocr_split.csv
├── checkpoints/   # Bobot model terbaik (.pt)
├── logs/          # experiment_logs.csv, audit_report.json, kurva & confusion matrix
├── optuna_db/     # Database SQLite Optuna (resume-safe)
└── src/           # Salinan/backup skrip atau artefak bantu
```

## Tahapan Eksperimen (Sesuai Bab III)

1. **Tahap 1 (`01_audit_split_ocr.ipynb`)**: Audit integritas & duplikasi citra (MD5 + perceptual hash), Stratified Split 80:20 (`seed=42`, mengunci 480 hold-out test), pembentukan 5-Fold Stratified CV pada 1.920 data development, dan ekstraksi EasyOCR (`['id', 'en']`) satu kali ke CSV.
2. **Tahap 2 (`02_unimodal_baseline.ipynb`)**: Skenario S1 (IndoBERT), S2 (BiLSTM + Word2Vec), S3 (Swin-Tiny) konfigurasi default.
3. **Tahap 3 (`03_multimodal_default.ipynb`)**: Skenario S4 (Swin + IndoBERT) dan S5 (Swin + BiLSTM) varian Concatenation & Cross-Modal Attention konfigurasi default.
4. **Tahap 4 (`04_optuna_staged_tuning.ipynb`)**: Skenario S6 (Hyperparameter tuning bertahap Optuna 3 tahap x 15 trial).
5. **Tahap 5 (`05_eval_holdout_ablation_error.ipynb`)**: Evaluasi 5-Fold CV & Hold-Out Test 480 citra, uji signifikansi, S7 (Ablation Study), S8 (Error Analysis & subset `find` vs `make`), S9 (Analisis Sensitivitas OCR).
6. **Tahap 6 (`app_streamlit.py`)**: Prototipe demo Streamlit untuk uji citra berita baru di luar dataset.
