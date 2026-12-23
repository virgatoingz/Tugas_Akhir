"""
Prototipe Web Demonstrasi Deteksi Hoaks Timpa Teks Berbahasa Indonesia (Tahap 6).
Dirancang memenuhi seluruh skenario uji fungsional U-01 hingga U-06 (Lampiran 2)
dan prinsip Etika Penelitian (Subbab 3.9: pemrosesan in-memory tanpa penyimpanan permanen).

Cara menjalankan secara lokal:
    streamlit run app_streamlit.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import List

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

# Pastikan akar proyek masuk ke sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OCR_LANGUAGES
from src.inference import HoaxInferenceEngine, discover_checkpoints, run_ocr_in_memory

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==============================================================================
# KONFIGURASI HALAMAN & CACHING RESOURCE
# ==============================================================================
st.set_page_config(
    page_title="Deteksi Hoaks Timpa Teks Berbahasa Indonesia",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model EasyOCR (Bahasa Indonesia & Inggris)...")
def load_ocr_reader(use_gpu: bool):
    import easyocr

    return easyocr.Reader(OCR_LANGUAGES, gpu=use_gpu, verbose=False)


@st.cache_resource(show_spinner="Memuat bobot model deteksi hoaks...")
def load_inference_engine(ckpt_path_str: str) -> HoaxInferenceEngine:
    return HoaxInferenceEngine(Path(ckpt_path_str))


def validate_and_open_image(uploaded_file) -> Image.Image:
    """
    Validasi berkas unggahan (U-01, U-02, U-03):
    - Menolak ekstensi selain JPG/JPEG/PNG.
    - Memverifikasi isi biner berkas melalui PIL secara in-memory (tanpa tulis ke disk).
    """
    filename = uploaded_file.name or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Format berkas '{ext or 'tidak dikenal'}' tidak didukung. "
            "Harap unggah citra berita berformat .jpg, .jpeg, atau .png."
        )

    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError("Berkas yang diunggah kosong.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_check.verify()
        img_rgb = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return img_rgb
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Berkas tidak dapat dibaca sebagai citra yang valid atau berkas rusak. "
            "Pastikan Anda mengunggah citra JPG/PNG asli."
        ) from exc


# ==============================================================================
# SIDEBAR: KONFIGURASI MODEL & INFORMASI SISTEM
# ==============================================================================
st.sidebar.title("Pengaturan Model")

cuda_ok = torch.cuda.is_available()
device_label = (
    f"GPU: {torch.cuda.get_device_name(0)}" if cuda_ok else "CPU (Tanpa CUDA)"
)
st.sidebar.info(f"**Perangkat Komputasi:**\n{device_label}")

# Direktori pencarian checkpoint (.pt): lokal `checkpoints_demo/` & Google Drive (bila di Colab)
default_ckpt_dirs: List[Path] = [
    PROJECT_ROOT / "checkpoints_demo",
    PROJECT_ROOT / "checkpoints",
    Path("/content/drive/MyDrive/Tugas Akhir/checkpoints"),
]

custom_dir_input = st.sidebar.text_input(
    "Folder Checkpoint Tambahan (opsional)",
    value="",
    placeholder="Misal: D:\\TA\\checkpoints",
)
if custom_dir_input.strip():
    default_ckpt_dirs.insert(0, Path(custom_dir_input.strip()))

available_ckpts = discover_checkpoints(default_ckpt_dirs)

selected_ckpt: Path | None = None
if available_ckpts:
    ckpt_labels = {p.name: p for p in available_ckpts}
    chosen_name = st.sidebar.selectbox(
        "Pilih Checkpoint Model (.pt)",
        options=list(ckpt_labels.keys()),
        index=0,
    )
    selected_ckpt = ckpt_labels[chosen_name]
else:
    st.sidebar.warning(
        "Belum ada berkas checkpoint `.pt` ditemukan.\n\n"
        "Unduh salah satu berkas `.pt` (dan `<nama>_vocab.json` jika memilih BiLSTM) "
        "dari Google Drive `MyDrive/Tugas Akhir/checkpoints/` lalu taruh di folder:\n"
        f"`{PROJECT_ROOT / 'checkpoints_demo'}`"
    )

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Prinsip Privasi & Etika Data (Subbab 3.9)**\n\n"
    "Seluruh citra yang diunggah diproses sementara pada memori (RAM) "
    "dan **tidak disimpan secara permanen** ke disk maupun basis data eksternal."
)


# ==============================================================================
# HALAMAN UTAMA
# ==============================================================================
st.title("Deteksi Hoaks Timpa Teks Berbahasa Indonesia")
st.caption(
    "Prototipe Demonstrasi Inferensi Multimodal (Swin Transformer + IndoBERT / BiLSTM + EasyOCR) "
    "| Tugas Akhir S1 Teknik Informatika, Universitas Esa Unggul"
)

if selected_ckpt is not None:
    try:
        engine = load_inference_engine(str(selected_ckpt))
        with st.sidebar.expander("Detail Model Aktif", expanded=True):
            st.write(f"**Run ID:** `{engine.run_id}`")
            st.write(f"**Skenario:** `{engine.scenario_id}` (Fold {engine.fold})")
            st.write(f"**Mode:** `{engine.mode}`")
            st.write(f"**Fusi:** `{engine.fusion_type}`")
            if engine.best_metrics:
                f1_val = engine.best_metrics.get("f1_score")
                auc_val = engine.best_metrics.get("auc_roc")
                if f1_val is not None:
                    st.write(f"**Val F1 (Fold):** `{f1_val:.4f}`")
                if auc_val is not None:
                    st.write(f"**Val AUC-ROC:** `{auc_val:.4f}`")
    except Exception as e:
        st.error(f"Gagal memuat checkpoint `{selected_ckpt.name}`: {e}")
        engine = None
else:
    engine = None

st.markdown("### Unggah Citra Berita untuk Diuji")
# Sengaja tidak membatasi `type` secara kaku di widget agar skenario uji U-03
# (penolakan berkas non-citra seperti .pdf atau .txt) dapat didemonstrasikan secara eksplisit.
uploaded_file = st.file_uploader(
    "Pilih berkas citra berita (.jpg, .jpeg, atau .png)",
    accept_multiple_files=False,
    help="Unggah tangkapan layar/postingan berita berbahasa Indonesia di luar dataset.",
)

if uploaded_file is not None:
    try:
        img_rgb = validate_and_open_image(uploaded_file)
    except ValueError as err:
        st.error(f"**Validasi Berkas Gagal (U-03):** {err}")
        st.stop()

    col_left, col_right = st.columns([1, 1.15], gap="large")

    with col_left:
        st.subheader("Pratinjau Citra Masukan")
        st.image(img_rgb, caption=f"{uploaded_file.name} ({img_rgb.width} x {img_rgb.height} px)", use_container_width=True)

    with col_right:
        st.subheader("Hasil Ekstraksi OCR & Prediksi Model")

        if engine is None:
            st.warning(
                "Model belum dimuat. Letakkan berkas checkpoint `.pt` pada folder "
                f"`{PROJECT_ROOT / 'checkpoints_demo'}` lalu muat ulang halaman."
            )
            st.stop()

        run_btn = st.button("Jalankan Deteksi Hoaks", type="primary", use_container_width=True)

        if run_btn:
            with st.spinner("Mengekstrak teks dengan EasyOCR dan menjalankan inferensi model..."):
                ocr_reader = load_ocr_reader(use_gpu=cuda_ok)
                ocr_info = run_ocr_in_memory(img_rgb, ocr_reader)
                pred_info = engine.predict(img_rgb, ocr_info)

            # Tampilkan hasil prediksi utama (U-04)
            is_hoaks = pred_info["pred_id"] == 1
            if is_hoaks:
                st.error(
                    f"### Prediksi: **HOAKS (Manipulasi Timpa Teks)**  \n"
                    f"Skor Kepercayaan: **{pred_info['confidence'] * 100:.2f}%**"
                )
            else:
                st.success(
                    f"### Prediksi: **ASLI (Berita Autentik)**  \n"
                    f"Skor Kepercayaan: **{pred_info['confidence'] * 100:.2f}%**"
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas ASLI", f"{pred_info['prob_asli'] * 100:.2f}%")
            m2.metric("Probabilitas HOAKS", f"{pred_info['prob_hoaks'] * 100:.2f}%")
            total_ms = (ocr_info["ocr_time_sec"] + pred_info["model_infer_sec"]) * 1000
            m3.metric("Total Waktu Proses", f"{total_ms:.0f} ms")

            # Grafik bar probabilitas sederhana
            st.progress(
                min(max(pred_info["prob_hoaks"], 0.0), 1.0),
                text=f"Indikasi Manipulasi Timpa Teks: {pred_info['prob_hoaks'] * 100:.2f}%",
            )

            # Tampilkan hasil EasyOCR dan penanganan OCR kosong (U-05)
            st.markdown("#### Teks Hasil Ekstraksi EasyOCR")
            if ocr_info["ocr_is_empty"]:
                st.warning(
                    "Teks tidak terbaca oleh EasyOCR (citra polos atau teks sangat kabur). "
                    "Sistem tetap menjalankan inferensi dengan token padding dan bertumpu pada fitur visual (U-05)."
                )
            else:
                st.text_area(
                    label="Teks Terbaca (Bersih)",
                    value=ocr_info["ocr_text_indobert"],
                    height=130,
                    disabled=True,
                )
                st.caption(
                    f"Jumlah kata: {ocr_info['ocr_word_count']} | "
                    f"Blok teks: {ocr_info['ocr_box_count']} | "
                    f"Rata-rata confidence OCR: {ocr_info['ocr_mean_conf'] * 100:.1f}% | "
                    f"Waktu OCR: {ocr_info['ocr_time_sec'] * 1000:.0f} ms | "
                    f"Waktu Model: {pred_info['model_infer_sec'] * 1000:.1f} ms"
                )

            st.caption(
                "Catatan Validitas (Subbab 3.8): Prediksi mengindikasikan pola manipulasi timpa teks "
                "secara visual-tekstual sesuai data latih, bukan verifikasi kebenaran faktual terhadap sumber luar."
            )
else:
    st.info(
        "Silakan unggah citra berita berformat JPG atau PNG di atas untuk melihat "
        "hasil ekstraksi teks EasyOCR beserta prediksi ASLI/HOAKS dan probabilitasnya."
    )
