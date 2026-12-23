from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf

# =========================================================
# KONFIGURASI TRAFFICVISION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_cnn_pelanggaran_lalu_lintas.keras"
IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Terobos lampu merah",
    "Tidak memakai helm",
    "Tidak memakai plat",
    "Tidak memakai spion",
]

st.set_page_config(
    page_title="TrafficVision - Deteksi Pelanggaran",
    page_icon="🚦",
    layout="wide",
)

# Model notebook menerima gambar RGB 224x224 dalam rentang 0-255.
# Normalisasi MobileNetV2 (-1 sampai 1) sudah berada DI DALAM model.
@st.cache_resource
def load_trafficvision_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}. "
            "Pastikan file .keras berada di folder models."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(uploaded_file):
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    # Jangan membagi 255 atau memakai mobilenet_v2.preprocess_input.
    # Model sudah memiliki layer Rescaling(1/127.5, offset=-1).
    image_array = np.asarray(image, dtype=np.float32)
    return image, np.expand_dims(image_array, axis=0)


# =========================================================
# TAMPILAN
# =========================================================
st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102a43, #176b87);
        color: white;
        margin-bottom: 1.3rem;
    }
    .hero h1 { color: white; margin: 0; }
    .hero p { color: #e5f3f8; margin-bottom: 0; }
    .result-box {
        padding: 1.2rem;
        border-radius: 14px;
        background: #eef6ff;
        border: 1px solid #cfe4ff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🚦 TrafficVision</h1>
      <p>Sistem Deteksi Pelanggaran Lalu Lintas Berbasis CNN MobileNetV2</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "Unggah foto untuk memperoleh prediksi kategori pelanggaran lalu lintas. "
    "Gunakan gambar yang jelas dan objek terlihat."
)

with st.sidebar:
    st.header("Tentang Sistem")
    st.write("TrafficVision mengklasifikasikan gambar ke dalam empat kategori.")
    st.caption("Model: CNN Transfer Learning MobileNetV2")
    st.caption("Ukuran input: 224 × 224 piksel")
    st.warning(
        "Hasil merupakan prediksi model dan bukan bukti resmi pelanggaran. "
        "Periksa hasil secara manual."
    )

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Unggah Gambar")
    uploaded_file = st.file_uploader(
        "Pilih gambar kendaraan",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Format yang didukung: JPG, JPEG, PNG, WEBP, BMP.",
    )

    if uploaded_file is not None:
        try:
            preview = Image.open(uploaded_file)
            preview = ImageOps.exif_transpose(preview).convert("RGB")
            st.image(preview, caption="Gambar yang diunggah", use_container_width=True)
        except Exception as exc:
            st.error(f"Gambar tidak dapat dibuka: {exc}")
            uploaded_file = None

with right:
    st.subheader("2. Hasil Deteksi")
    if uploaded_file is None:
        st.info("Silakan unggah gambar terlebih dahulu.")
    else:
        if st.button("🔍 Mulai Deteksi", type="primary", use_container_width=True):
            try:
                with st.spinner("Memuat model dan menganalisis gambar..."):
                    model = load_trafficvision_model()
                    uploaded_file.seek(0)
                    _, input_tensor = prepare_image(uploaded_file)
                    predictions = model.predict(input_tensor, verbose=0)[0]

                if len(predictions) != len(CLASS_NAMES):
                    st.error(
                        f"Model menghasilkan {len(predictions)} output, "
                        f"sedangkan aplikasi mengharapkan {len(CLASS_NAMES)} kelas. "
                        "Periksa urutan dan jumlah kelas model."
                    )
                else:
                    best_index = int(np.argmax(predictions))
                    best_score = float(predictions[best_index])
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.success("Prediksi selesai")
                    st.markdown(f"### {CLASS_NAMES[best_index]}")
                    st.metric("Skor keyakinan model", f"{best_score * 100:.2f}%")
                    st.markdown("</div>", unsafe_allow_html=True)

                    st.write("**Skor untuk setiap kelas**")
                    for class_name, score in zip(CLASS_NAMES, predictions):
                        st.write(f"{class_name}: {float(score) * 100:.2f}%")
                        st.progress(float(np.clip(score, 0.0, 1.0)))

                    st.caption(
                        "Skor keyakinan bukan jaminan akurasi. "
                        "Performa model perlu diuji pada gambar baru yang beragam."
                    )
            except Exception as exc:
                st.error(f"Deteksi gagal: {exc}")
                st.exception(exc)

st.divider()
st.caption("TrafficVision | Sistem pendukung deteksi pelanggaran lalu lintas")
