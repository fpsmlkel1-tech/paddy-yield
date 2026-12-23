# =============================================================================
# DASHBOARD PREDIKSI HASIL PANEN PADI - SEMUA TAMPILAN BISA DIKUSTOMISASI
# Jalankan: streamlit run app.py
#
# Dua cara mengubah tampilan:
#   1. Dari web : buka halaman "Kustomisasi Tampilan" lalu ubah langsung.
#   2. Dari kode: ubah nilai bawaan di BAGIAN 1 (TEMA, SPEC, TEKS, SEKSI).
# Agar permanen: unduh tampilan.json dari web, letakkan di folder yang sama
# dengan app.py. File itu dibaca otomatis saat aplikasi dibuka.
# =============================================================================
import html
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import gpytorch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from tabdpt import TabDPTRegressor
from tabm import TabM
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
# BAGIAN 1. PUSAT PENGATURAN TAMPILAN
# =============================================================================
# Ubah ke False saat dipublikasikan agar pengunjung tidak melihat halaman kustomisasi
TAMPILKAN_HALAMAN_KUSTOMISASI = True

SHEET_ID = "1iju2bPCwPx1i2EOz57ac4IAxV4bcipCBwE4nN7nGpk0"
FILE_TAMPILAN = Path(__file__).with_name("tampilan.json")
# Hasil resmi dari notebook (opsional): parameter terbaik, tabel evaluasi, SHAP TabDPT
FILE_HASIL = Path(__file__).with_name("hasil_notebook.json")

ALL_MODEL_NAMES = [
    "LGBM Baseline",
    "LGBM Tuned",
    "DKL Baseline",
    "DKL Tuned",
    "TabM Baseline",
    "TabM Tuned",
    "TabDPT",
]

# ---- 1a. Tema siap pakai (tambah tema sendiri dengan menyalin satu blok) -----
KUNCI_WARNA = [
    "c_bg", "c_card", "c_sidebar", "c_border", "c_text",
    "c_dark", "c_primary", "c_second", "c_accent", "c_neutral",
    "c_low", "c_negative", "c_head_text",
]
TEMA = {
    "Padi Hijau": ["#F9FBF7", "#FFFFFF", "#EEF4EA", "#C8E6C9", "#263228",
                   "#1B5E20", "#2E7D32", "#558B2F", "#D4AF37", "#8D6E63",
                   "#B7DDB9", "#C62828", "#FFFFFF"],
    "Emas Panen": ["#FFFBF0", "#FFFFFF", "#FBF1D5", "#EBD9A5", "#3A2E12",
                   "#6B4E00", "#9A7200", "#B8860B", "#5E7D2B", "#8D6E63",
                   "#F0DCA0", "#B3261E", "#FFFFFF"],
    "Biru Irigasi": ["#F6FAFD", "#FFFFFF", "#E6F1F8", "#BFDCEC", "#1C2B36",
                     "#0B3C5D", "#1F6F9F", "#3A8F8B", "#E0A526", "#7A6F66",
                     "#B5D8EC", "#C0392B", "#FFFFFF"],
    "Tanah Terakota": ["#FDF8F5", "#FFFFFF", "#F7E9E1", "#E6C9BA", "#33231C",
                       "#6E2C14", "#A9471F", "#7A6A2F", "#D79A2B", "#5D7052",
                       "#F0C9B5", "#8E1B1B", "#FFFFFF"],
    "Monokrom": ["#FAFAFA", "#FFFFFF", "#F0F0F0", "#D6D6D6", "#222222",
                 "#1F1F1F", "#4A4A4A", "#767676", "#A0A0A0", "#8A8178",
                 "#D0D0D0", "#B3261E", "#FFFFFF"],
}
TEMA_AWAL = "Padi Hijau"

FONT = {
    "Bawaan Streamlit": None,
    "Poppins": "Poppins",
    "Inter": "Inter",
    "Nunito": "Nunito",
    "Roboto Slab": "Roboto Slab",
    "Merriweather": "Merriweather",
}
PERAN_WARNA = {  # pilihan warna untuk tiap grafik, mengikuti tema aktif
    "Utama": "c_primary",
    "Tua": "c_dark",
    "Kedua": "c_second",
    "Aksen": "c_accent",
    "Netral": "c_neutral",
}
_PERAN = list(PERAN_WARNA)
_w = dict(zip(KUNCI_WARNA, TEMA[TEMA_AWAL]))

# ---- 1b. Semua pengaturan: kunci -> (jenis, label, nilai bawaan, opsi) -------
# jenis: warna | angka (min, maks, langkah) | pilih (daftar) | saklar | teks | area
SPEC_GRUP = {
    "Warna": {
        "c_primary": ("warna", "Warna utama", _w["c_primary"], None),
        "c_dark": ("warna", "Warna tua (judul, angka)", _w["c_dark"], None),
        "c_second": ("warna", "Warna kedua", _w["c_second"], None),
        "c_accent": ("warna", "Warna aksen", _w["c_accent"], None),
        "c_neutral": ("warna", "Warna netral/kategorikal", _w["c_neutral"], None),
        "c_bg": ("warna", "Latar halaman", _w["c_bg"], None),
        "c_card": ("warna", "Latar kartu & grafik", _w["c_card"], None),
        "c_sidebar": ("warna", "Latar sidebar", _w["c_sidebar"], None),
        "c_border": ("warna", "Garis tepi", _w["c_border"], None),
        "c_text": ("warna", "Teks isi", _w["c_text"], None),
        "c_head_text": ("warna", "Teks di header & tombol utama", _w["c_head_text"], None),
        "c_low": ("warna", "SHAP: nilai fitur rendah", _w["c_low"], None),
        "c_negative": ("warna", "Korelasi negatif", _w["c_negative"], None),
    },
    "Font & Layout": {
        "font": ("pilih", "Jenis font", "Bawaan Streamlit", list(FONT)),
        "font_size": ("angka", "Ukuran teks isi (px)", 16, (12, 22, 1)),
        "sub_size": ("angka", "Ukuran judul bagian (px)", 24, (16, 40, 1)),
        "layout": ("pilih", "Lebar halaman", "wide", ["wide", "centered"]),
        "sidebar_width": ("angka", "Lebar sidebar (px)", 300, (220, 480, 10)),
        "sidebar_line": ("angka", "Tebal garis sidebar (px)", 3, (0, 10, 1)),
        "radius": ("angka", "Kelengkungan sudut (px)", 10, (0, 30, 1)),
        "shadow": ("saklar", "Tampilkan bayangan", True, None),
    },
    "Header": {
        "head_show": ("saklar", "Tampilkan header judul", True, None),
        "head_icon": ("teks", "Ikon/emoji header", "🌾", None),
        "head_icon_size": ("angka", "Ukuran ikon (px)", 45, (0, 100, 1)),
        "head_title_size": ("angka", "Ukuran judul (px)", 29, (16, 60, 1)),
        "head_sub_size": ("angka", "Ukuran subjudul (px)", 15, (10, 30, 1)),
        "head_pad": ("angka", "Jarak dalam header (px)", 20, (6, 80, 2)),
        "head_align": ("pilih", "Posisi judul", "Kiri", ["Kiri", "Tengah"]),
        "head_style": ("pilih", "Gaya latar", "Gradasi", ["Gradasi", "Polos", "Gambar"]),
        "head_img": ("teks", "URL gambar latar (untuk gaya Gambar)", "", None),
        "head_line": ("angka", "Tebal garis kiri (px)", 8, (0, 20, 1)),
    },
    "Sidebar": {
        "side_img_show": ("saklar", "Tampilkan gambar", True, None),
        "side_img": (
            "teks",
            "Gambar sidebar (URL atau nama file)",
            "https://images.unsplash.com/photo-1500382017468-9049fed747ef"
            "?auto=format&fit=crop&w=600&q=80",
            None,
        ),
        "side_info_show": ("saklar", "Tampilkan info dataset", True, None),
    },
    "Kartu & Tombol": {
        "kpi_size": ("angka", "Ukuran angka KPI (px)", 30, (14, 60, 1)),
        "kpi_line": ("angka", "Tebal garis kiri KPI (px)", 5, (0, 15, 1)),
        "kpi_align": ("pilih", "Posisi isi KPI", "Kiri", ["Kiri", "Tengah"]),
        "btn_style": ("pilih", "Gaya tombol utama", "Gradasi", ["Gradasi", "Polos"]),
        "btn_full": ("saklar", "Tombol selebar halaman", False, None),
    },
    "Grafik": {
        "g_font": ("angka", "Ukuran teks grafik", 13, (8, 24, 1)),
        "g_title": ("angka", "Ukuran judul grafik", 16, (10, 32, 1)),
        "g_scale": ("angka", "Skala tinggi grafik (%)", 100, (60, 200, 5)),
        "g_grid": ("saklar", "Tampilkan garis bantu", True, None),
        "g_label": ("saklar", "Tampilkan angka pada batang", True, None),
        "g_legend": ("saklar", "Tampilkan legenda", True, None),
        "g_bins": ("angka", "Jumlah batang histogram", 30, (5, 100, 5)),
        "g_point": ("angka", "Ukuran titik", 7, (2, 20, 1)),
        "g_opacity": ("angka", "Kepekatan titik (%)", 70, (10, 100, 5)),
        "g_marginal": ("pilih", "Grafik kecil di atas histogram", "box", ["box", "violin", "rug", "tidak ada"]),
        "g_kategori": ("pilih", "Bentuk grafik kategori", "Box", ["Box", "Violin"]),
        "w_hist": ("pilih", "Warna: distribusi panen", "Utama", _PERAN),
        "w_rmse": ("pilih", "Warna: RMSE", "Utama", _PERAN),
        "w_mae": ("pilih", "Warna: MAE", "Aksen", _PERAN),
        "w_r2": ("pilih", "Warna: R²", "Kedua", _PERAN),
        "w_scatter": ("pilih", "Warna: aktual vs prediksi", "Utama", _PERAN),
        "w_line": ("pilih", "Warna: garis ideal", "Aksen", _PERAN),
        "w_resid": ("pilih", "Warna: residual", "Kedua", _PERAN),
        "w_shap": ("pilih", "Warna: batang SHAP", "Utama", _PERAN),
        "w_dep": ("pilih", "Warna: telusur prediktor", "Utama", _PERAN),
    },
    "Isi Halaman": {
        "n_rows": ("angka", "Baris pratinjau data", 15, (5, 200, 5)),
        "n_top": ("angka", "Jumlah prediktor teratas (SHAP)", 12, (3, 40, 1)),
        "n_cols": ("angka", "Jumlah kolom form simulasi", 3, (1, 5, 1)),
        "model_awal": ("pilih", "Model yang terpilih pertama", "LGBM Tuned", ALL_MODEL_NAMES),
    },
    "CSS Tambahan": {
        "css": ("area", "CSS bebas (untuk hal yang belum ada pengaturannya)", "", None),
    },
}

# ---- 1c. Semua teks. {model}, {target}, {fitur} diisi otomatis ---------------
TEKS = {
    "Umum": {
        "tab": "Dashboard Prediksi Hasil Panen Padi",
        "judul": "Dashboard Analisis & Prediksi Hasil Panen Padi",
        "subjudul": "Eksplorasi Data (EDA) • Pipeline Grouped PCA • Evaluasi 4 Model "
        "(LightGBM, DKL, TabM, TabDPT) • Interpretasi SHAP • Simulasi Prediksi",
        "side_caption": "🌾 Analitik Produksi Padi",
        "side_menu": "🧭 Menu Navigasi",
        "side_info": "🌱 Info Dataset & Pipeline",
        "menu_eda": "📊 1. Gambaran Dataset & EDA",
        "menu_model": "🤖 2. Model & Evaluasi",
        "menu_shap": "🧠 3. Interpretasi SHAP",
        "menu_sim": "🧮 4. Simulasi Prediksi",
        "menu_custom": "🎨 5. Kustomisasi Tampilan",
        "footer": "",
    },
    "Halaman 1: EDA": {
        "kpi_awal": "📄 Baris Awal",
        "kpi_bersih": "✨ Baris Bersih",
        "kpi_fitur": "🧩 Jumlah Fitur Asli",
        "kpi_mean": "🌾 Rata-rata Panen",
        "pratinjau": "📋 Pratinjau Data Bersih",
        "g_hist": "Distribusi {target}",
        "pilih_kat": "Pilih Fitur Kategorikal:",
        "g_box": "{target} vs {fitur}",
        "uji": "📐 Uji Statistik Fitur Kategorikal (ANOVA, Kruskal-Wallis & Eta-squared)",
        "korelasi": "🔗 Korelasi Pearson Fitur Numerik terhadap Target",
        "g_corr": "Korelasi Fitur Numerik terhadap {target}",
    },
    "Halaman 2: Model": {
        "banding": "🏆 Perbandingan Final 4 Model (7 Skenario Baseline & Tuned)",
        "g_rmse": "RMSE (Kg) — Lebih kecil lebih baik",
        "g_mae": "MAE (Kg) — Lebih kecil lebih baik",
        "g_r2": "R² — Lebih besar lebih baik",
        "loading": "🌿 Grouped PCA — Loadings PC_Agronomi",
        "diag": "🔍 Diagnostik Prediksi pada Data Uji",
        "diag_pilih": "Pilih Model Diagnostik:",
        "diag_ket": "LightGBM langsung tersedia. DKL, TabM, dan TabDPT dijalankan saat tombol "
        "ditekan, lalu disimpan di cache.",
        "diag_tombol": "📈 Tampilkan Diagnostik: {model}",
        "g_scatter": "Aktual vs Prediksi — {model}",
        "g_resid": "Distribusi Residual — {model}",
    },
    "Halaman 3: SHAP": {
        "shap": "🧠 Prediktor Apa yang Paling Penting?",
        "shap_intro": "Nilai **SHAP** menunjukkan berapa Kg sebuah fitur menaikkan atau menurunkan "
        "prediksi panen dibanding rata-rata prediksi. SHAP komponen PCA dikembalikan ke "
        "**prediktor asli** sesuai bobot loading.",
        "shap_pilih": "Pilih model yang dijelaskan:",
        "shap_ket": "SHAP untuk DKL, TabM, dan TabDPT butuh waktu lebih lama karena model dilatih "
        "dulu. TabDPT paling lama dan memakai sampel lebih kecil.",
        "shap_tombol": "🧠 Hitung SHAP: {model}",
        "shap_kpi1": "🥇 Kelompok terpenting",
        "shap_kpi2": "🥈 Kelompok berikutnya",
        "shap_kpi3": "🌱 Fitur teratas di luar skala lahan",
        "shap_grup": "1️⃣ Kepentingan per kelompok prediktor",
        "g_grup": "Kepentingan per Kelompok — {model}",
        "shap_fitur": "2️⃣ Kepentingan per prediktor asli",
        "shap_tab1": "Semua prediktor",
        "shap_tab2": "Di luar skala lahan",
        "g_top": "Prediktor Teratas",
        "g_bee": "Arah Pengaruh (1 titik = 1 data uji)",
        "shap_inter": "3️⃣ Interpretasi",
        "shap_telusur": "4️⃣ Telusuri satu prediktor",
        "shap_telusur_pilih": "Pilih prediktor:",
        "g_dep": "Pengaruh {fitur} terhadap Prediksi — {model}",
        "shap_tabel": "📋 Tabel lengkap SHAP semua prediktor",
    },
    "Halaman 4: Simulasi": {
        "sim": "🌾 Simulasi Prediksi Hasil Panen Padi (Kg)",
        "sim_1": "Langkah 1: Pilih Model Prediksi",
        "sim_2": "Langkah 2: Masukkan Nilai Variabel Prediktor",
        "sim_ket": "Nilai awal: median (numerik) dan modus (kategorikal).",
        "sim_3": "Langkah 3: Jalankan Prediksi",
        "sim_tombol": "🌾 Prediksi Paddy Yield (Kg)",
        "sim_hasil": "🌾 Estimasi Total Hasil Panen ({model})",
    },
}

# ---- 1d. Bagian yang bisa ditampilkan/disembunyikan --------------------------
SEKSI = {
    "Menu": {
        "p_eda": "Halaman 1: EDA",
        "p_model": "Halaman 2: Model",
        "p_shap": "Halaman 3: SHAP",
        "p_sim": "Halaman 4: Simulasi",
    },
    "Halaman 1: EDA": {
        "s_kpi": "Kartu KPI",
        "s_pratinjau": "Pratinjau data",
        "s_dist": "Grafik distribusi & kategori",
        "s_uji": "Tabel uji statistik",
        "s_korelasi": "Grafik korelasi",
    },
    "Halaman 2: Model": {
        "s_banding": "Tabel perbandingan",
        "s_metrik": "Grafik RMSE, MAE, R²",
        "s_loading": "Loadings PCA",
        "s_diag": "Diagnostik prediksi",
    },
    "Halaman 3: SHAP": {
        "s_shap_kpi": "Kartu ringkasan",
        "s_shap_grup": "Grafik kelompok",
        "s_shap_fitur": "Grafik per prediktor",
        "s_shap_inter": "Interpretasi",
        "s_shap_telusur": "Telusur prediktor",
        "s_shap_tabel": "Tabel lengkap",
    },
}

# Gabungkan semuanya menjadi satu daftar pengaturan
SPEC = {k: v for grup in SPEC_GRUP.values() for k, v in grup.items()}
for _grup in TEKS.values():
    for _k, _v in _grup.items():
        SPEC["t_" + _k] = ("area" if len(_v) > 90 else "teks", _k, _v, None)
for _grup in SEKSI.values():
    for _k, _v in _grup.items():
        SPEC[_k] = ("saklar", _v, True, None)


# =============================================================================
# BAGIAN 2. MESIN PENGATURAN (BACA, SIMPAN, TERAPKAN)
# =============================================================================
def nilai_valid(key, val):
    """Nilai dari file JSON dicek dulu; yang tidak cocok diganti nilai bawaan."""
    jenis, _, bawaan, opsi = SPEC[key]
    if jenis == "warna":
        ok = isinstance(val, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", val)
    elif jenis == "angka":
        ok = type(val) is int and opsi[0] <= val <= opsi[1]
    elif jenis == "pilih":
        ok = val in opsi
    elif jenis == "saklar":
        ok = isinstance(val, bool)
    else:
        ok = isinstance(val, str)
    return val if ok else bawaan


def susun_pengaturan(data):
    data = data if isinstance(data, dict) else {}
    return {k: nilai_valid(k, data.get(k, s[2])) for k, s in SPEC.items()}


def baca_file_tampilan():
    try:
        return json.loads(FILE_TAMPILAN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


if "cfg" not in st.session_state:
    st.session_state["cfg"] = susun_pengaturan(baca_file_tampilan())
C = st.session_state["cfg"]  # C["kunci"] = nilai pengaturan yang sedang aktif


def T(key, **isi):
    """Ambil teks yang bisa dikustomisasi dan isi {model}, {target}, {fitur}."""
    teks = C["t_" + key]
    for k, v in isi.items():
        teks = teks.replace("{" + k + "}", str(v))
    return teks


def warna(key):
    return C[PERAN_WARNA[C[key]]]


def terapkan(baru):
    C.update(baru)
    for k in baru:  # samakan juga isi widget di halaman kustomisasi
        st.session_state["ui_" + k] = baru[k]


def _sinkron(key):
    C[key] = st.session_state["ui_" + key]


def kontrol(key):
    """Buat satu widget pengaturan sesuai jenisnya di SPEC."""
    jenis, label, _, opsi = SPEC[key]
    ui = "ui_" + key
    st.session_state.setdefault(ui, C[key])
    kw = dict(key=ui, on_change=_sinkron, args=(key,))
    if jenis == "warna":
        st.color_picker(label, **kw)
    elif jenis == "angka":
        st.slider(label, min_value=opsi[0], max_value=opsi[1], step=opsi[2], **kw)
    elif jenis == "pilih":
        st.selectbox(label, opsi, **kw)
    elif jenis == "saklar":
        st.toggle(label, **kw)
    elif jenis == "area":
        st.text_area(label, **kw)
    else:
        st.text_input(label, **kw)


st.set_page_config(
    page_title=C["t_tab"] or "Dashboard",
    page_icon="🌾",
    layout=C["layout"],
    initial_sidebar_state="expanded",
)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Nama parameter lebar berubah di Streamlit baru
_versi = tuple(int(x) for x in st.__version__.split(".")[:2])
LEBAR = {"width": "stretch"} if _versi >= (1, 50) else {"use_container_width": True}


# =============================================================================
# BAGIAN 3. CSS (WARNA & UKURAN DIAMBIL DARI PENGATURAN)
# =============================================================================
def buat_css():
    font = FONT[C["font"]]
    impor = (
        "@import url('https://fonts.googleapis.com/css2?family="
        f"{font.replace(' ', '+')}:wght@400;600;700&display=swap');"
        if font
        else ""
    )
    aturan_font = (
        ".stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,"
        ".stApp h1, .stApp h2, .stApp h3, .stApp h4, div[data-testid='stMetricValue']"
        f"{{font-family: '{font}', sans-serif !important;}}"
        if font
        else ""
    )

    latar_head = "linear-gradient(135deg, var(--dark) 0%, var(--primary) 65%, var(--second) 100%)"
    if C["head_style"] == "Polos":
        latar_head = "var(--primary)"
    elif C["head_style"] == "Gambar" and re.fullmatch(r"https?://[^\s'\"()<>\\]+", C["head_img"]):
        latar_head = (
            "linear-gradient(rgba(0,0,0,.45), rgba(0,0,0,.45)), "
            f"url('{C['head_img']}') center/cover"
        )
    latar_btn = (
        "linear-gradient(90deg, var(--dark), var(--primary))"
        if C["btn_style"] == "Gradasi"
        else "var(--primary)"
    )
    tengah_head = C["head_align"] == "Tengah"
    tengah_kpi = C["kpi_align"] == "Tengah"

    variabel = f"""
    :root {{
        --bg: {C['c_bg']}; --card: {C['c_card']}; --sidebar: {C['c_sidebar']};
        --border: {C['c_border']}; --text: {C['c_text']}; --dark: {C['c_dark']};
        --primary: {C['c_primary']}; --second: {C['c_second']}; --accent: {C['c_accent']};
        --head-text: {C['c_head_text']}; --radius: {C['radius']}px;
        --shadow: {'0 3px 10px rgba(0,0,0,.10)' if C['shadow'] else 'none'};
        --head-bg: {latar_head}; --btn-bg: {latar_btn};
        --head-pad: {C['head_pad']}px; --head-line: {C['head_line']}px;
        --head-title: {C['head_title_size']}px; --head-sub: {C['head_sub_size']}px;
        --head-icon: {C['head_icon_size']}px;
        --head-justify: {'center' if tengah_head else 'flex-start'};
        --head-text-align: {'center' if tengah_head else 'left'};
        --kpi-size: {C['kpi_size']}px; --kpi-line: {C['kpi_line']}px;
        --kpi-align: {'center' if tengah_kpi else 'left'};
        --kpi-justify: {'center' if tengah_kpi else 'flex-start'};
        --font-size: {C['font_size']}px; --sub-size: {C['sub_size']}px;
        --side-line: {C['sidebar_line']}px; --side-width: {C['sidebar_width']}px;
        --btn-width: {'100%' if C['btn_full'] else 'auto'};
    }}
    """

    aturan = """
    /* Halaman & teks */
    .stApp { background-color: var(--bg); color: var(--text); }
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li { font-size: var(--font-size); }
    .stApp label, .stApp label p { color: var(--text) !important; }
    .stApp h2, .stApp h3, .stApp h4 { color: var(--dark) !important; }
    .stApp h3 { font-size: var(--sub-size) !important; }
    header[data-testid="stHeader"] {
        background-color: var(--bg); border-bottom: 1px solid var(--border);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar);
        border-right: var(--side-line) solid var(--accent);
    }
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: var(--side-width) !important; min-width: var(--side-width) !important;
    }
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label p {
        color: var(--dark) !important; font-weight: 600;
    }
    section[data-testid="stSidebar"] img { border-radius: var(--radius); }

    /* Tombol buka/tutup sidebar (beberapa versi Streamlit) */
    button[data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="collapsedControl"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    button[data-testid="stExpandSidebarButton"] {
        background-color: var(--primary) !important;
        border: 1.5px solid var(--accent) !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebarCollapseButton"] span,
    [data-testid="collapsedControl"] span,
    [data-testid="stSidebarCollapsedControl"] span,
    [data-testid="stExpandSidebarButton"] span { color: var(--head-text) !important; }

    /* Header judul */
    .paddy-header {
        background: var(--head-bg); padding: var(--head-pad);
        border-radius: var(--radius); border-left: var(--head-line) solid var(--accent);
        box-shadow: var(--shadow); display: flex; align-items: center;
        justify-content: var(--head-justify); text-align: var(--head-text-align);
        gap: 16px; margin-bottom: 20px;
    }
    .paddy-header .ikon { font-size: var(--head-icon); line-height: 1; }
    .paddy-header .judul {
        font-size: var(--head-title); font-weight: 700; line-height: 1.25;
        color: var(--head-text);
    }
    .paddy-header .sub {
        font-size: var(--head-sub); margin-top: 4px; color: var(--head-text); opacity: .9;
    }

    /* Kartu KPI */
    div[data-testid="stMetric"] {
        background-color: var(--card); border: 1px solid var(--border);
        border-left: var(--kpi-line) solid var(--primary); padding: 14px 16px;
        border-radius: var(--radius); box-shadow: var(--shadow);
        text-align: var(--kpi-align);
    }
    [data-testid="stMetricLabel"] { justify-content: var(--kpi-justify); }
    [data-testid="stMetricLabel"] p { color: var(--second) !important; font-weight: 600; }
    [data-testid="stMetricValue"] {
        color: var(--dark) !important; font-size: var(--kpi-size) !important;
    }
    .stApp [data-testid="stMetricValue"] p { font-size: var(--kpi-size); line-height: 1.3; }

    /* Tombol */
    div.stButton button, div.stDownloadButton button {
        border-radius: var(--radius); width: var(--btn-width);
        border: 1px solid var(--primary); background: var(--card);
    }
    div.stButton button p, div.stDownloadButton button p {
        color: var(--dark); font-weight: 600;
    }
    div.stButton button[kind="primary"] {
        background: var(--btn-bg); border-color: var(--accent);
    }
    div.stButton button[kind="primary"] p { color: var(--head-text); }
    div.stButton button:hover, div.stDownloadButton button:hover {
        border-color: var(--accent); filter: brightness(.94);
    }

    /* Radio, tab, saklar, dan slider mengikuti warna utama */
    [data-testid="stRadio"] label[data-selected="true"] > div > div:first-child,
    [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child,
    [data-testid="stCheckbox"] label[data-selected="true"] > div:not([data-testid]),
    [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type:not([data-testid]) {
        background-color: var(--primary) !important; border-color: var(--primary) !important;
    }
    [role="tab"][aria-selected="true"] p { color: var(--primary) !important; font-weight: 600; }
    .react-aria-SelectionIndicator, [data-baseweb="tab-highlight"] {
        background-color: var(--primary) !important;
    }
    [data-testid="stSlider"] div[data-rac][data-orientation] > div:first-child:not([data-rac]) {
        background: var(--border) !important;
    }
    [data-testid="stSlider"] div[data-rac]:has(> div > input[type="range"]),
    [data-testid="stSlider"] [role="slider"] { background-color: var(--primary) !important; }
    [data-testid="stSliderThumbValue"] p { color: var(--primary) !important; }

    /* Kotak info di sidebar */
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] {
        background-color: var(--card); border: 1px solid var(--border);
        border-radius: var(--radius); color: var(--text);
    }
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] * { color: var(--text); }

    /* Input, grafik, dan tabel */
    div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
    div[data-baseweb="textarea"], [data-testid="stSelectbox"] div[role="group"],
    .stApp input[type="text"], .stApp input[type="number"], .stApp textarea { background-color: var(--card) !important; }
    div[data-baseweb="select"] *, .stApp input, .stApp textarea { color: var(--text) !important; }
    div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
        border-radius: var(--radius); overflow: hidden; border: 1px solid var(--border);
    }
    """
    # "<" dibuang supaya CSS tambahan tidak bisa menutup tag <style>
    return impor + variabel + aturan + aturan_font + C["css"].replace("<", "")


st.markdown(f"<style>{buat_css()}</style>", unsafe_allow_html=True)


# =============================================================================
# BAGIAN 4. ALAT BANTU GRAFIK
# =============================================================================
def tampil(fig, wadah=st, key=None, tinggi=450):
    """Terapkan gaya yang sama ke semua grafik lalu tampilkan."""
    font = FONT[C["font"]] or "Source Sans Pro"
    fig.update_layout(
        height=int((fig.layout.height or tinggi) * C["g_scale"] / 100),
        paper_bgcolor=C["c_card"],
        plot_bgcolor=C["c_card"],
        font=dict(family=f"{font}, sans-serif", size=C["g_font"], color=C["c_text"]),
        title_font=dict(size=C["g_title"], color=C["c_dark"]),
        title_x=0.02,
        title_xanchor="left",
        xaxis_title_font_size=C["g_font"],
        yaxis_title_font_size=C["g_font"],
        margin=dict(t=60, l=20, b=65, r=fig.layout.margin.r or 20),
    )
    if not C["g_legend"]:
        fig.update_layout(showlegend=False)
    fig.update_xaxes(showgrid=C["g_grid"], gridcolor=C["c_border"], zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=C["g_grid"], gridcolor=C["c_border"], zeroline=False, automargin=True)
    wadah.plotly_chart(fig, theme=None, key=key, **LEBAR)


def plot_importance(names, values, title, color, fmt=",.0f", satuan="Rata-rata |SHAP| (Kg)"):
    names, values = list(names)[::-1], list(values)[::-1]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=color,
            text=[format(v, fmt) for v in values] if C["g_label"] else None,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:" + fmt + "}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title, height=150 + 30 * len(names), margin=dict(r=70), bargap=0.3, xaxis_title=satuan
    )
    return fig


def plot_beeswarm(res, feat, title):
    """Satu titik = satu data uji; warna = nilai fitur (rendah -> tinggi)."""
    rng = np.random.default_rng(42)
    fig = go.Figure()
    order = feat.iloc[::-1].reset_index(drop=True)
    op = C["g_opacity"] / 100
    for i, row in order.iterrows():
        x_raw, s = res["X"][row["kolom"]], res["shap"][row["kolom"]]
        y = i + rng.uniform(-0.28, 0.28, len(s))
        if isinstance(x_raw.dtype, pd.CategoricalDtype):
            marker = dict(size=C["g_point"], color=C["c_neutral"], opacity=op)
        else:
            span = x_raw.max() - x_raw.min()
            marker = dict(
                size=C["g_point"],
                opacity=op,
                color=(x_raw - x_raw.min()) / (span if span > 0 else 1),
                colorscale=[[0, C["c_low"]], [1, C["c_dark"]]],
                cmin=0,
                cmax=1,
                showscale=False,
            )
        fig.add_trace(
            go.Scatter(
                x=s,
                y=y,
                mode="markers",
                marker=marker,
                customdata=x_raw.astype(str),
                hovertemplate=row["Fitur"] + " = %{customdata}<br>SHAP: %{x:+,.0f} Kg<extra></extra>",
                showlegend=False,
            )
        )
    for nm, col in [
        ("Nilai rendah", C["c_low"]),
        ("Nilai tinggi", C["c_dark"]),
        ("Kategorikal", C["c_neutral"]),
    ]:
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="markers", name=nm, marker=dict(size=9, color=col))
        )
    fig.add_vline(x=0, line_color="#9E9E9E", line_width=1)
    fig.update_layout(
        title=title,
        height=210 + 34 * len(order),
        legend=dict(orientation="h", y=-0.22 if len(order) < 12 else -0.16),
        xaxis_title="← turun | SHAP (Kg) | naik →",
        yaxis=dict(tickvals=list(range(len(order))), ticktext=order["Fitur"].tolist()),
    )
    return fig


# =============================================================================
# BAGIAN 5. LOAD DATA & UJI STATISTIK
# =============================================================================
def clean_col_name(col):
    return re.sub(r"[^A-Za-z0-9_]+", "_", col).strip("_")


@st.cache_data
def load_and_clean_data():
    url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv"
    df = pd.read_csv(url)
    df.columns = df.columns.str.strip()

    categorical_cols = [
        "Agriblock",
        "Variety",
        "Soil Types",
        "Nursery",
        "Wind Direction_D1_D30",
        "Wind Direction_D31_D60",
        "Wind Direction_D61_D90",
        "Wind Direction_D91_D120",
    ]
    for col in df.columns:
        if col in categorical_cols:
            df[col] = df[col].astype("category")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Target tetap total hasil panen (Hectares dipertahankan)
    target_col = "Paddy yield(in Kg)"
    df_clean = df.drop(columns=["Agriblock", "Variety", "Trash(in bundles)"], errors="ignore")
    constant_cols = [c for c in df_clean.columns if df_clean[c].nunique(dropna=False) <= 1]
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.drop(columns=constant_cols)
    return df, df_clean, target_col


@st.cache_data
def compute_cat_stats(df_clean, target_col):
    y_all = df_clean[target_col]
    ss_total = ((y_all - y_all.mean()) ** 2).sum()
    results = []
    for col in df_clean.select_dtypes(include="category").columns:
        groups = [g[target_col].dropna().values for _, g in df_clean.groupby(col, observed=False)]
        f_stat, p_anova = stats.f_oneway(*groups)
        h_stat, p_kruskal = stats.kruskal(*groups)
        ss_between = sum(len(g) * (g.mean() - y_all.mean()) ** 2 for g in groups if len(g) > 0)
        results.append(
            {
                "Fitur": col,
                "Jumlah Kategori": len(groups),
                "F-stat (ANOVA)": round(float(f_stat), 3),
                "p-value (ANOVA)": round(float(p_anova), 4),
                "H-stat (Kruskal)": round(float(h_stat), 3),
                "p-value (Kruskal)": round(float(p_kruskal), 4),
                "Eta-squared": round(float(ss_between / ss_total if ss_total > 0 else 0), 4),
                "Signifikan (p<0.05)": "Ya" if (p_anova < 0.05 or p_kruskal < 0.05) else "Tidak",
            }
        )
    return pd.DataFrame(results).sort_values("Eta-squared", ascending=False)


# =============================================================================
# BAGIAN 6. PIPELINE GROUPED PCA (ANTI-DATA LEAKAGE)
# =============================================================================
@st.cache_resource
def build_shared_pca_pipeline(df_clean, target_col):
    X = df_clean.drop(columns=[target_col]).copy()
    y = df_clean[target_col].copy()
    X.columns = [clean_col_name(c) for c in X.columns]
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    def bersih(cols):
        return [clean_col_name(c) for c in cols]

    agronomi_cols = bersih(
        [
            "Seedrate(in Kg)",
            "LP_Mainfield(in Tonnes)",
            "Nursery area (Cents)",
            "LP_nurseryarea(in Tonnes)",
            "DAP_20days",
            "Weed28D_thiobencarb",
            "Urea_40Days",
            "Potassh_50Days",
            "Micronutrients_70Days",
            "Pest_60Day(in ml)",
        ]
    )
    rain_ai_cols = bersih(
        [
            "30DRain( in mm)",
            "30DAI(in mm)",
            "30_50DRain( in mm)",
            "30_50DAI(in mm)",
            "51_70DRain(in mm)",
            "51_70AI(in mm)",
            "71_105DRain(in mm)",
            "71_105DAI(in mm)",
        ]
    )
    periode = ["D1_D30", "D31_D60", "D61_D90", "D91_D120"]
    temp_cols = [f"{m}_temp_{p}" for p in periode for m in ("Min", "Max")]
    wind_speed_cols = bersih([f"Inst Wind Speed_{p}(in Knots)" for p in periode])
    humidity_cols = bersih([f"Relative Humidity_{p}" for p in periode])
    pca_cat_cols = [
        c
        for c in ["Soil_Types", "Nursery"] + [f"Wind_Direction_{p}" for p in periode]
        if c in X.columns
    ]

    def make_pca_pipe(n_components):
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=42)),
            ]
        )

    hectares_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
    )
    pca_transformer_num = ColumnTransformer(
        transformers=[
            ("hectares", hectares_pipe, ["Hectares"]),
            ("pca_agronomi", make_pca_pipe(1), agronomi_cols),
            ("pca_air", make_pca_pipe(0.95), rain_ai_cols),
            ("pca_suhu", make_pca_pipe(0.95), temp_cols),
            ("pca_angin", make_pca_pipe(0.95), wind_speed_cols),
            ("pca_rh", make_pca_pipe(0.95), humidity_cols),
        ],
        remainder="drop",
    )
    # fit HANYA pada data latih
    X_train_num_pca = pca_transformer_num.fit_transform(X_train)
    X_test_num_pca = pca_transformer_num.transform(X_test)

    pca_num_names = []
    for name, pipe, _ in pca_transformer_num.transformers_:
        if name == "remainder":
            continue
        if name == "hectares":
            pca_num_names.append("Hectares_scaled")
        else:
            n_comp = pipe.named_steps["pca"].n_components_
            pca_num_names += [f"{name}_PC{i + 1}" for i in range(n_comp)]

    def gabung(num, X_part):
        return pd.concat(
            [pd.DataFrame(num, columns=pca_num_names, index=X_part.index), X_part[pca_cat_cols]],
            axis=1,
        )

    # One-hot (DKL & TabDPT)
    ohe_pca = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if pca_cat_cols:
        tr_ohe = ohe_pca.fit_transform(X_train[pca_cat_cols])
        te_ohe = ohe_pca.transform(X_test[pca_cat_cols])
    else:
        tr_ohe, te_ohe = np.empty((len(X_train), 0)), np.empty((len(X_test), 0))

    # Ordinal (TabM)
    cat_encoder_tabm, tr_ord, te_ord, cat_cardinalities = None, None, None, []
    if pca_cat_cols:
        cat_encoder_tabm = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        tr_ord = cat_encoder_tabm.fit_transform(X_train[pca_cat_cols].astype(str)).astype(np.int64)
        te_ord = cat_encoder_tabm.transform(X_test[pca_cat_cols].astype(str)).astype(np.int64)
        te_ord = np.clip(te_ord, 0, None)
        cat_cardinalities = [len(c) for c in cat_encoder_tabm.categories_]

    agro = pca_transformer_num.named_transformers_["pca_agronomi"].named_steps["pca"]
    return {
        "pca_transformer_num": pca_transformer_num,
        "ohe_pca": ohe_pca,
        "cat_encoder_tabm": cat_encoder_tabm,
        "cat_cardinalities": cat_cardinalities,
        "pca_num_names": pca_num_names,
        "pca_cat_cols": pca_cat_cols,
        "X_all": X,
        "X_train_pca_df": gabung(X_train_num_pca, X_train),
        "X_test_pca_df": gabung(X_test_num_pca, X_test),
        "X_train_num_pca": X_train_num_pca.astype(np.float32),
        "X_test_num_pca": X_test_num_pca.astype(np.float32),
        "X_train_pca_ohe": np.hstack([X_train_num_pca, tr_ohe]).astype(np.float32),
        "X_test_pca_ohe": np.hstack([X_test_num_pca, te_ohe]).astype(np.float32),
        "X_train_cat_ord": tr_ord,
        "X_test_cat_ord": te_ord,
        "y_train": y_train,
        "y_test": y_test,
        "loadings_agro": pd.DataFrame(
            {"Fitur Asli": agronomi_cols, "Loading PC1": np.round(agro.components_[0], 4)}
        ),
        "agro_var_pct": round(float(agro.explained_variance_ratio_[0] * 100), 2),
    }


# =============================================================================
# BAGIAN 7. ARSITEKTUR DKL
# =============================================================================
class FeatureExtractor(nn.Module):
    def __init__(self, input_dim, latent_dim=4, hidden1=64, hidden2=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


class DKLGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, feature_extractor, latent_dim=4):
        super().__init__(train_x, train_y, likelihood)
        self.feature_extractor = feature_extractor
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=latent_dim)
        )
        self.scale_to_bounds = gpytorch.utils.grid.ScaleToBounds(-1.0, 1.0)

    def forward(self, x):
        z = self.scale_to_bounds(self.feature_extractor(x))
        return gpytorch.distributions.MultivariateNormal(self.mean_module(z), self.covar_module(z))


# =============================================================================
# BAGIAN 8. TRAINING 4 MODEL (7 SKENARIO)
# =============================================================================
def baca_hasil_notebook():
    try:
        data = json.loads(FILE_HASIL.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


HASIL = baca_hasil_notebook()

# Parameter baseline = nilai bawaan fungsi di notebook.
# Parameter tuned = hasil RandomizedSearchCV / Optuna di notebook. Jika ada
# hasil_notebook.json, nilai "tuned" di bawah diganti dengan isi file itu.
PARAM = {
    "LGBM": {
        "tuned": dict(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=30,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
        )
    },
    "DKL": {
        "baseline": dict(
            latent_dim=4, hidden1=64, hidden2=32, dropout=0.1,
            lr_feat=0.005, lr_gp=0.01, weight_decay=1e-4,
        ),
        "tuned": dict(
            latent_dim=4, hidden1=64, hidden2=32, dropout=0.1,
            lr_feat=0.003, lr_gp=0.01, weight_decay=1e-3,
        ),
    },
    "TabM": {
        "baseline": dict(lr=2e-3, weight_decay=3e-4, batch_size=64, k=16, n_blocks=2, d_block=128),
        "tuned": dict(lr=2e-3, weight_decay=1e-3, batch_size=128, k=16, n_blocks=2, d_block=64),
    },
}
for _m, _p in HASIL.get("best_params", {}).items():
    PARAM[_m]["tuned"] = _p


@st.cache_resource
def train_lgbm_models(_pipe):
    cats = _pipe["pca_cat_cols"] or "auto"
    models = {
        "LGBM Baseline": LGBMRegressor(random_state=42, verbose=-1),
        "LGBM Tuned": LGBMRegressor(random_state=42, verbose=-1, **PARAM["LGBM"]["tuned"]),
    }
    hasil = {}
    for nama, m in models.items():
        m.fit(_pipe["X_train_pca_df"], _pipe["y_train"], categorical_feature=cats)
        hasil[nama] = (m, m.predict(_pipe["X_test_pca_df"]))
    return hasil


@st.cache_resource
def train_dkl_model(_pipe, variant="baseline"):
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(_pipe["y_train"].values.reshape(-1, 1)).ravel()
    train_x = torch.tensor(_pipe["X_train_pca_ohe"], dtype=torch.float32).to(device)
    train_y = torch.tensor(y_tr_s, dtype=torch.float32).to(device)
    test_x = torch.tensor(_pipe["X_test_pca_ohe"], dtype=torch.float32).to(device)

    p = PARAM["DKL"][variant]
    latent_dim, lr_gp, epochs = p["latent_dim"], p["lr_gp"], 100

    torch.manual_seed(42)
    lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
    fe = FeatureExtractor(
        train_x.shape[1], latent_dim, p["hidden1"], p["hidden2"], p["dropout"]
    ).to(device)
    mdl = DKLGPModel(train_x, train_y, lik, fe, latent_dim).to(device)
    mdl.train()
    lik.train()
    opt = torch.optim.Adam(
        [
            {
                "params": mdl.feature_extractor.parameters(),
                "lr": p["lr_feat"],
                "weight_decay": p["weight_decay"],
            },
            {"params": mdl.covar_module.parameters(), "lr": lr_gp},
            {"params": mdl.mean_module.parameters(), "lr": lr_gp},
            {"params": mdl.likelihood.parameters(), "lr": lr_gp},
        ]
    )
    mll_fn = gpytorch.mlls.ExactMarginalLogLikelihood(lik, mdl)
    for _ in range(epochs):
        opt.zero_grad()
        loss = -mll_fn(mdl(train_x), train_y)
        loss.backward()
        opt.step()

    mdl.eval()
    lik.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred_s = lik(mdl(test_x)).mean.cpu().numpy()
    return mdl, lik, y_scaler, y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()


@st.cache_resource
def train_tabm_model(_pipe, variant="baseline"):
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(_pipe["y_train"].values.reshape(-1, 1)).ravel()
    X_tr_cat, X_te_cat = _pipe["X_train_cat_ord"], _pipe["X_test_cat_ord"]
    ada_cat = X_tr_cat is not None

    p, epochs = PARAM["TabM"][variant], 100

    torch.manual_seed(42)
    tensors = [torch.tensor(_pipe["X_train_num_pca"], dtype=torch.float32)]
    if ada_cat:
        tensors.append(torch.tensor(X_tr_cat, dtype=torch.long))
    tensors.append(torch.tensor(y_tr_s, dtype=torch.float32))
    loader = DataLoader(TensorDataset(*tensors), batch_size=p["batch_size"], shuffle=True)

    model = TabM.make(
        n_num_features=_pipe["X_train_num_pca"].shape[1],
        cat_cardinalities=_pipe["cat_cardinalities"] or None,
        d_out=1,
        k=p["k"],
        n_blocks=p["n_blocks"],
        d_block=p["d_block"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    for _ in range(epochs):
        model.train()
        for *bx, by in loader:
            optimizer.zero_grad()
            preds = model(*[b.to(device) for b in bx]).squeeze(-1)
            loss = F.mse_loss(preds, by.to(device).unsqueeze(-1).expand_as(preds))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    te = [torch.tensor(_pipe["X_test_num_pca"], dtype=torch.float32, device=device)]
    if ada_cat:
        te.append(torch.tensor(X_te_cat, dtype=torch.long, device=device))
    with torch.no_grad():
        pred_s = model(*te).squeeze(-1).mean(dim=1).cpu().numpy()
    return model, y_scaler, y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()


@st.cache_resource
def train_tabdpt_model(_pipe):
    mdl = TabDPTRegressor(device="cpu")  # sama seperti notebook
    mdl.fit(_pipe["X_train_pca_ohe"], _pipe["y_train"].to_numpy(dtype=np.float32))
    return mdl, np.asarray(mdl.predict(_pipe["X_test_pca_ohe"])).ravel()


def varian(model_name):
    return "baseline" if model_name.endswith("Baseline") else "tuned"


def prediksi_uji(model_name, pipe_res, lgbm_models):
    """Prediksi data uji untuk model mana pun."""
    if model_name in lgbm_models:
        return lgbm_models[model_name][1]
    if model_name.startswith("DKL"):
        return train_dkl_model(pipe_res, varian(model_name))[-1]
    if model_name.startswith("TabM"):
        return train_tabm_model(pipe_res, varian(model_name))[-1]
    return train_tabdpt_model(pipe_res)[-1]


def prepare_batch_input(in_df, pipe_res):
    """Ubah prediktor ASLI menjadi input siap pakai untuk tiap model."""
    in_df = in_df.reset_index(drop=True)
    cat_cols = pipe_res["pca_cat_cols"]
    num = pipe_res["pca_transformer_num"].transform(in_df)
    cat_df = in_df[cat_cols].copy()
    for c in cat_cols:
        cat_df[c] = pd.Categorical(cat_df[c], categories=pipe_res["X_all"][c].cat.categories)
    X_df = pd.concat([pd.DataFrame(num, columns=pipe_res["pca_num_names"]), cat_df], axis=1)

    X_ord, ohe = None, np.empty((len(in_df), 0))
    if cat_cols:
        ohe = pipe_res["ohe_pca"].transform(in_df[cat_cols])
        X_ord = pipe_res["cat_encoder_tabm"].transform(in_df[cat_cols].astype(str))
        X_ord = np.clip(X_ord.astype(np.int64), 0, None)
    return X_df, num.astype(np.float32), np.hstack([num, ohe]).astype(np.float32), X_ord


def make_batch_predictor(model_name, pipe_res, lgbm_models):
    """Kembalikan fungsi: DataFrame prediktor asli -> prediksi (Kg)."""
    if model_name in lgbm_models:
        mdl = lgbm_models[model_name][0]
        return lambda d: mdl.predict(prepare_batch_input(d, pipe_res)[0])

    if model_name.startswith("DKL"):
        mdl, _, y_scaler, _ = train_dkl_model(pipe_res, varian(model_name))

        def predict_dkl(d):
            x_t = torch.tensor(prepare_batch_input(d, pipe_res)[2]).to(device)
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                p = mdl(x_t).mean.cpu().numpy()
            return y_scaler.inverse_transform(p.reshape(-1, 1)).ravel()

        return predict_dkl

    if model_name.startswith("TabM"):
        mdl, y_scaler, _ = train_tabm_model(pipe_res, varian(model_name))

        def predict_tabm(d):
            _, x_num, _, x_cat = prepare_batch_input(d, pipe_res)
            args = [torch.tensor(x_num, device=device)]
            if x_cat is not None:
                args.append(torch.tensor(x_cat, dtype=torch.long, device=device))
            with torch.no_grad():
                p = mdl(*args).squeeze(-1).mean(dim=1).cpu().numpy()
            return y_scaler.inverse_transform(p.reshape(-1, 1)).ravel()

        return predict_tabm

    mdl, _ = train_tabdpt_model(pipe_res)

    return lambda d: np.asarray(mdl.predict(prepare_batch_input(d, pipe_res)[2])).ravel()


# =============================================================================
# BAGIAN 9. SHAP 2 TINGKAT (SAMA SEPERTI NOTEBOOK: PCA -> FITUR ASLI)
# =============================================================================
# 1. KernelExplainer dihitung pada input model (Hectares, komponen PCA, kategori)
#    dengan 10 data latar k-means dan 30 data uji pertama.
# 2. Tingkat 1: SHAP dijumlah per kelompok fitur.
# 3. Tingkat 2: SHAP tiap PC dibagi ke fitur asli sesuai proporsi |loading|.
N_LATAR = 10
SHAP_SETTING = {  # (jumlah data uji, nsamples KernelExplainer)
    "LGBM": (30, "auto"),
    "DKL": (30, "auto"),
    "TabM": (30, "auto"),
    # Hanya dipakai jika SHAP TabDPT tidak ada di hasil_notebook.json. Angkanya
    # diperkecil karena TabDPT di CPU sangat lambat; isi (30, "auto") = notebook.
    "TabDPT": (10, 200),
}
GRUP_LABEL = {
    "hectares": "Hectares",
    "pca_agronomi": "Agronomi (PCA)",
    "pca_air": "Hujan & irigasi (PCA)",
    "pca_suhu": "Suhu (PCA)",
    "pca_angin": "Kecepatan angin (PCA)",
    "pca_rh": "Kelembapan (PCA)",
}
GRUP_SKALA = ("Hectares", "Agronomi (PCA)")  # keduanya sebanding dengan luas lahan
COL_IMP, COL_HA = "Rata-rata |SHAP| (Kg)", "Setara per hektar (Kg/Ha)"


def get_feature_groups(pipe_res):
    groups = {}
    for name, _, cols in pipe_res["pca_transformer_num"].transformers_:
        if name in GRUP_LABEL:
            groups.update({c: GRUP_LABEL[name] for c in cols})
    groups.update({c: c.replace("_", " ") for c in pipe_res["pca_cat_cols"]})
    return groups


def siapkan_input_shap(model_name, pipe, lgbm_models):
    """Matriks input tiap model + fungsi prediksinya (hasil dalam Kg)."""
    num_names, cat_cols = pipe["pca_num_names"], pipe["pca_cat_cols"]
    n_num = len(num_names)

    if model_name.startswith("DKL") or model_name == "TabDPT":  # PCA + one-hot
        ohe_names = pipe["ohe_pca"].get_feature_names_out(cat_cols).tolist() if cat_cols else []
        X_tr, X_te, names = pipe["X_train_pca_ohe"], pipe["X_test_pca_ohe"], num_names + ohe_names
        if model_name == "TabDPT":
            mdl, _ = train_tabdpt_model(pipe)

            def f(a):
                return mdl.predict(np.asarray(a, dtype=np.float32), n_ensembles=1, seed=42)

        else:
            mdl, _, y_scaler, _ = train_dkl_model(pipe, varian(model_name))

            def f(a):
                hasil = []
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    for x in torch.tensor(np.asarray(a, dtype=np.float32)).split(2048):
                        hasil.append(mdl(x.to(device)).mean.cpu().numpy())
                return y_scaler.inverse_transform(np.concatenate(hasil).reshape(-1, 1))

    else:  # LGBM & TabM: PCA + kode kategori
        names = num_names + cat_cols
        if model_name.startswith("LGBM"):
            mdl = lgbm_models[model_name][0]
            dtr, dte = pipe["X_train_pca_df"], pipe["X_test_pca_df"]
            kode_tr = np.column_stack([dtr[c].cat.codes for c in cat_cols])
            kode_te = np.column_stack([dte[c].cat.codes for c in cat_cols])

            def f(a):
                d = pd.DataFrame(a[:, :n_num], columns=num_names)
                for j, c in enumerate(cat_cols):
                    d[c] = pd.Categorical.from_codes(
                        a[:, n_num + j].astype(int), dtype=dtr[c].dtype
                    )
                return mdl.predict(d)

        else:
            mdl, y_scaler, _ = train_tabm_model(pipe, varian(model_name))
            kode_tr, kode_te = pipe["X_train_cat_ord"], pipe["X_test_cat_ord"]

            def f(a):
                hasil = []
                with torch.no_grad():
                    for i in range(0, len(a), 8192):
                        b = a[i : i + 8192]
                        x_num = torch.tensor(b[:, :n_num], dtype=torch.float32, device=device)
                        x_cat = torch.tensor(b[:, n_num:], dtype=torch.long, device=device)
                        hasil.append(mdl(x_num, x_cat).squeeze(-1).mean(dim=1).cpu().numpy())
                return y_scaler.inverse_transform(np.concatenate(hasil).reshape(-1, 1))

        X_tr = np.hstack([pipe["X_train_num_pca"], kode_tr]).astype(np.float64)
        X_te = np.hstack([pipe["X_test_num_pca"], kode_te]).astype(np.float64)
    return X_tr, X_te, names, lambda a: np.asarray(f(np.asarray(a))).ravel()


def urai_ke_fitur_asli(sv, names, pipe):
    """Tingkat 2: kembalikan SHAP komponen PCA & one-hot ke fitur asli."""
    asli = {"Hectares": sv[:, names.index("Hectares_scaled")].copy()}
    for c in pipe["pca_cat_cols"]:
        idx = [i for i, n in enumerate(names) if n == c or n.startswith(c + "_")]
        asli[c] = sv[:, idx].sum(axis=1)
    for name, pp, cols in pipe["pca_transformer_num"].transformers_:
        if name not in GRUP_LABEL or name == "hectares":
            continue
        for c in cols:
            asli[c] = np.zeros(len(sv))
        for k, load in enumerate(np.abs(pp.named_steps["pca"].components_)):
            pc = sv[:, names.index(f"{name}_PC{k + 1}")]
            for c, w in zip(cols, load / load.sum()):
                asli[c] += pc * w
    return pd.DataFrame(asli)


@st.cache_resource(show_spinner=False)
def compute_shap_original(model_name, _pipe, _lgbm_models):
    X_te_asli = _pipe["X_all"].loc[_pipe["y_test"].index]
    n_uji, nsamples = SHAP_SETTING[model_name.split()[0]]
    simpan = HASIL.get("shap_tabdpt") if model_name == "TabDPT" else None
    if simpan and simpan["feature_names"][: len(_pipe["pca_num_names"])] != _pipe["pca_num_names"]:
        simpan = None  # file berasal dari data/pipeline yang berbeda

    if simpan:  # SHAP TabDPT resmi dari notebook
        sv, names = np.asarray(simpan["values"], dtype=float), simpan["feature_names"]
        base = float(simpan["base"])
    else:
        X_tr, X_te, names, f = siapkan_input_shap(model_name, _pipe, _lgbm_models)
        np.random.seed(42)
        explainer = shap.KernelExplainer(f, shap.kmeans(X_tr, N_LATAR))
        sv = np.asarray(explainer.shap_values(X_te[:n_uji], nsamples=nsamples, silent=True))
        base = float(np.ravel(explainer.expected_value)[0])
    return {
        "shap": urai_ke_fitur_asli(sv, names, _pipe),
        "X": X_te_asli.iloc[: len(sv)].reset_index(drop=True),
        "base": base,
        "n_bg": N_LATAR,
    }


def describe_direction(x, s):
    """Arah pengaruh satu fitur dari pasangan (nilai fitur, nilai SHAP)."""
    if s.abs().max() < 1e-6:
        return "Tidak dipakai model"
    if isinstance(x.dtype, pd.CategoricalDtype):
        m = s.groupby(x.astype(str)).mean()
        if m.max() - m.min() < 0.5 * s.abs().mean():
            return "Arah berubah-ubah (tergantung fitur lain)"
        return (
            f"Tertinggi: {m.idxmax()} ({m.max():+,.0f} Kg), "
            f"terendah: {m.idxmin()} ({m.min():+,.0f} Kg)"
        )
    r = stats.spearmanr(x, s)[0]
    if np.isnan(r) or abs(r) < 0.3:
        return "Tidak searah (non-linear)"
    return "Nilai naik → prediksi naik" if r > 0 else "Nilai naik → prediksi turun"


def summarize_shap(res, groups, label_map):
    sv, X = res["shap"], res["X"]
    ha = X["Hectares"].to_numpy()
    feat = pd.DataFrame(
        [
            {
                "kolom": c,
                "Fitur": label_map.get(c, c),
                "Kelompok": groups.get(c, "Lainnya"),
                COL_IMP: sv[c].abs().mean(),
                COL_HA: (sv[c].abs() / ha).mean(),
                "Arah pengaruh": describe_direction(X[c], sv[c]),
            }
            for c in sv.columns
        ]
    ).sort_values(COL_IMP, ascending=False, ignore_index=True)
    # Kelompok: SHAP dijumlah dulu per baris, baru dimutlakkan
    by_group = sv.T.groupby(lambda c: groups.get(c, "Lainnya")).sum().T
    return feat, by_group.abs().mean().sort_values(ascending=False)


# =============================================================================
# BAGIAN 10. SIAPKAN DATA & HASIL BENCHMARK
# =============================================================================
df_raw, df_clean, target_col = load_and_clean_data()
pipe_res = build_shared_pca_pipeline(df_clean, target_col)
lgbm_models = train_lgbm_models(pipe_res)

# Angka hasil eksperimen notebook (diganti otomatis jika ada hasil_notebook.json)
final_comparison = pd.DataFrame(
    [
        {"Model": "TabDPT", "RMSE": 1058.08, "MAE": 731.86, "R2": 0.9876},
        {"Model": "TabM Baseline", "RMSE": 1063.24, "MAE": 756.28, "R2": 0.9875},
        {"Model": "LGBM Tuned", "RMSE": 1064.31, "MAE": 745.10, "R2": 0.9875},
        {"Model": "TabM Tuned", "RMSE": 1064.55, "MAE": 772.97, "R2": 0.9875},
        {"Model": "LGBM Baseline", "RMSE": 1085.15, "MAE": 761.86, "R2": 0.9870},
        {"Model": "DKL Baseline", "RMSE": 1136.95, "MAE": 850.73, "R2": 0.9857},
        {"Model": "DKL Tuned", "RMSE": 1249.58, "MAE": 922.24, "R2": 0.9827},
    ]
)
if HASIL.get("final_comparison"):
    final_comparison = pd.DataFrame(HASIL["final_comparison"])
IDX_MODEL = ALL_MODEL_NAMES.index(C["model_awal"])


# =============================================================================
# BAGIAN 11. HALAMAN 1 - EDA
# =============================================================================
def halaman_eda():
    if C["s_kpi"]:
        k = st.columns(4)
        k[0].metric(T("kpi_awal"), f"{df_raw.shape[0]:,}")
        k[1].metric(T("kpi_bersih"), f"{df_clean.shape[0]:,}")
        k[2].metric(T("kpi_fitur"), df_clean.shape[1] - 1)
        k[3].metric(T("kpi_mean"), f"{df_clean[target_col].mean():,.1f} Kg")

    if C["s_pratinjau"]:
        st.subheader(T("pratinjau"))
        st.dataframe(df_clean.head(C["n_rows"]), **LEBAR)

    if C["s_dist"]:
        kiri, kanan = st.columns(2)
        with kiri:
            fig = px.histogram(
                df_clean,
                x=target_col,
                nbins=C["g_bins"],
                marginal=None if C["g_marginal"] == "tidak ada" else C["g_marginal"],
                title=T("g_hist", target=target_col),
                color_discrete_sequence=[warna("w_hist")],
            )
            tampil(fig, key="eda_hist")
        with kanan:
            sel = st.selectbox(
                T("pilih_kat"),
                df_clean.select_dtypes(include="category").columns.tolist(),
                key="eda_cat",
            )
            buat = px.box if C["g_kategori"] == "Box" else px.violin
            fig = buat(
                df_clean,
                x=sel,
                y=target_col,
                color=sel,
                title=T("g_box", target=target_col, fitur=sel),
                color_discrete_sequence=[C[w] for w in PERAN_WARNA.values()],
            )
            tampil(fig, key="eda_box")

    if C["s_uji"]:
        st.subheader(T("uji"))
        st.dataframe(compute_cat_stats(df_clean, target_col), hide_index=True, **LEBAR)

    if C["s_korelasi"]:
        st.subheader(T("korelasi"))
        num = df_clean.select_dtypes(include="float64")
        corr = num.corr()[target_col].drop(target_col).sort_values()
        fig = px.bar(
            x=corr.values,
            y=corr.index,
            orientation="h",
            color=corr.values,
            range_color=(-1, 1),
            color_continuous_scale=[C["c_negative"], C["c_bg"], C["c_primary"]],
            labels={"x": "Korelasi Pearson", "y": "Fitur", "color": "r"},
            title=T("g_corr", target=target_col),
        )
        tampil(fig, key="eda_corr", tinggi=140 + 20 * len(corr))


# =============================================================================
# BAGIAN 12. HALAMAN 2 - MODEL & EVALUASI
# =============================================================================
def halaman_model():
    if C["s_banding"]:
        st.subheader(T("banding"))
        st.dataframe(final_comparison, hide_index=True, **LEBAR)

    if C["s_metrik"]:
        for kol, (m, naik, fmt) in zip(
            st.columns(3), [("RMSE", True, ",.0f"), ("MAE", True, ",.0f"), ("R2", False, ".4f")]
        ):
            d = final_comparison.sort_values(m, ascending=naik)
            kunci = m.lower()
            fig = plot_importance(d["Model"], d[m], T("g_" + kunci), warna("w_" + kunci), fmt, m)
            tampil(fig, kol, key=f"cmp_{kunci}")

    if C["s_loading"]:
        st.subheader(f"{T('loading')} (Explained Variance: {pipe_res['agro_var_pct']}%)")
        st.dataframe(pipe_res["loadings_agro"], hide_index=True, **LEBAR)

    if not C["s_diag"]:
        return
    st.subheader(T("diag"))
    nama = st.selectbox(T("diag_pilih"), ALL_MODEL_NAMES, index=IDX_MODEL, key="diag_mdl")
    st.caption(T("diag_ket"))
    if not st.button(T("diag_tombol", model=nama), key="btn_diag"):
        return
    y_true = pipe_res["y_test"].values
    with st.spinner(f"Menjalankan evaluasi {nama}..."):
        y_pred = prediksi_uji(nama, pipe_res, lgbm_models)

    m = st.columns(3)
    m[0].metric("RMSE (Live Run)", f"{np.sqrt(mean_squared_error(y_true, y_pred)):,.2f} Kg")
    m[1].metric("MAE (Live Run)", f"{mean_absolute_error(y_true, y_pred):,.2f} Kg")
    m[2].metric("R² (Live Run)", f"{r2_score(y_true, y_pred):.4f}")

    kiri, kanan = st.columns(2)
    fig = px.scatter(
        x=y_true,
        y=y_pred,
        opacity=C["g_opacity"] / 100,
        labels={"x": "Aktual (Kg)", "y": "Prediksi (Kg)"},
        title=T("g_scatter", model=nama),
        color_discrete_sequence=[warna("w_scatter")],
    )
    fig.update_traces(marker_size=C["g_point"])
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig.add_shape(
        type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=warna("w_line"), dash="dash", width=2)
    )
    tampil(fig, kiri, key="diag_scatter")
    fig = px.histogram(
        x=y_true - y_pred,
        nbins=C["g_bins"],
        labels={"x": "Residual (Kg)"},
        title=T("g_resid", model=nama),
        color_discrete_sequence=[warna("w_resid")],
    )
    tampil(fig, kanan, key="diag_resid")


# =============================================================================
# BAGIAN 13. HALAMAN 3 - INTERPRETASI SHAP
# =============================================================================
def halaman_shap():
    st.subheader(T("shap"))
    st.markdown(T("shap_intro"))
    nama = st.selectbox(T("shap_pilih"), ALL_MODEL_NAMES, index=IDX_MODEL, key="shap_mdl")

    siap = st.session_state.setdefault("shap_ready", set())
    if nama not in lgbm_models and nama not in siap:
        st.caption(T("shap_ket"))
        if not st.button(T("shap_tombol", model=nama), type="primary", key="btn_shap"):
            return
        siap.add(nama)

    with st.spinner(f"Menghitung SHAP {nama}..."):
        res = compute_shap_original(nama, pipe_res, lgbm_models)

    label_map = {clean_col_name(c): c for c in df_clean.columns}
    groups = get_feature_groups(pipe_res)
    feat, grp = summarize_shap(res, groups, label_map)
    is_scale = feat["Kelompok"].isin(GRUP_SKALA)
    other = feat[~is_scale].reset_index(drop=True)
    grp_other = grp.drop(list(GRUP_SKALA))
    kolom_skala = feat.loc[is_scale, "kolom"]
    kg_skala = res["shap"][kolom_skala].sum(axis=1).abs().mean()

    if C["s_shap_kpi"]:
        k = st.columns(3)
        k[0].metric(f"{T('shap_kpi1')} (±{grp.iloc[0]:,.0f} Kg)", grp.index[0].split(" (")[0])
        k[1].metric(f"{T('shap_kpi2')} (±{grp.iloc[1]:,.0f} Kg)", grp.index[1].split(" (")[0])
        k[2].metric(f"{T('shap_kpi3')} (±{other.loc[0, COL_IMP]:,.0f} Kg)", other.loc[0, "Fitur"])

    if C["s_shap_grup"]:
        st.subheader(T("shap_grup"))
        tampil(
            plot_importance(grp.index, grp.values, T("g_grup", model=nama), warna("w_shap")),
            key="shap_grp",
        )

    if C["s_shap_fitur"]:
        st.subheader(T("shap_fitur"))
        for i, (tab, data) in enumerate(
            zip(st.tabs([T("shap_tab1") or "1", T("shap_tab2") or "2"]), [feat, other])
        ):
            top = data[data[COL_IMP] > 1e-6].head(C["n_top"])
            with tab:
                a, b = st.columns(2)
                tampil(
                    plot_importance(top["Fitur"], top[COL_IMP], T("g_top"), warna("w_shap")),
                    a,
                    key=f"shap_bar_{i}",
                )
                tampil(plot_beeswarm(res, top, T("g_bee")), b, key=f"shap_bee_{i}")

    if C["s_shap_inter"]:
        st.subheader(T("shap_inter"))
        tulis_interpretasi(nama, feat, other, kg_skala, grp_other, groups, is_scale)

    if C["s_shap_telusur"]:
        st.subheader(T("shap_telusur"))
        opsi = feat.loc[feat[COL_IMP] > 1e-6, "Fitur"].tolist()
        awal = opsi.index(other.loc[0, "Fitur"]) if other.loc[0, "Fitur"] in opsi else 0
        pilih = st.selectbox(T("shap_telusur_pilih"), opsi, index=awal, key=f"shap_dep_{nama}")
        row = feat[feat["Fitur"] == pilih].iloc[0]
        x = res["X"][row["kolom"]]
        d = pd.DataFrame({"nilai": x.astype(str), "SHAP": res["shap"][row["kolom"]]})
        if isinstance(x.dtype, pd.CategoricalDtype):
            urut = sorted(d["nilai"].unique())
        else:
            urut = [str(v) for v in sorted(x.unique())]
        fig = px.box(
            d,
            x="nilai",
            y="SHAP",
            points="all",
            category_orders={"nilai": urut},
            labels={"nilai": pilih, "SHAP": "Nilai SHAP (Kg)"},
            title=T("g_dep", fitur=pilih, model=nama),
            color_discrete_sequence=[warna("w_dep")],
        )
        fig.add_hline(y=0, line_color="#9E9E9E", line_width=1)
        fig.update_xaxes(type="category")
        tampil(fig, key="shap_dep_fig")
        st.caption(
            f"{row['Arah pengaruh']}. Di atas garis 0 menaikkan prediksi, di bawahnya menurunkan."
        )

    if C["s_shap_tabel"]:
        with st.expander(T("shap_tabel")):
            st.dataframe(feat.drop(columns="kolom").round(1), hide_index=True, **LEBAR)
    st.caption(
        f"Metode: Kernel SHAP pada {len(res['X'])} data uji, {res['n_bg']} data latar k-means dari "
        f"data latih; SHAP komponen PCA dibagi ke fitur asli sesuai |loading|. Rata-rata prediksi (nilai dasar): {res['base']:,.0f} Kg."
    )


def tulis_interpretasi(nama, feat, other, kg_skala, grp_other, groups, is_scale):
    X_all = pipe_res["X_all"]
    scale_cols = [c for c, g in groups.items() if g in GRUP_SKALA and c != "Hectares"]
    scale_corr = X_all[scale_cols].corrwith(X_all["Hectares"]).abs().min()
    env_cols = [
        c for c, g in groups.items() if g not in GRUP_SKALA and c not in ("Soil_Types", "Nursery")
    ]
    n_env = len(X_all[env_cols].drop_duplicates())
    mae = final_comparison.set_index("Model").loc[nama, "MAE"]
    kg_lain, nama_lain = grp_other.iloc[0], grp_other.index[0]

    if kg_skala >= kg_lain:
        rasio = f"{kg_skala / kg_lain:,.1f} kali" if kg_lain > 0 else "jauh di atas"
        pembuka = (
            f"**Skala lahan adalah penentu utama prediksi {nama}.** Hectares + Agronomi menggeser "
            f"prediksi rata-rata ±{kg_skala:,.0f} Kg, {rasio} kelompok berikutnya ({nama_lain}, "
            f"±{kg_lain:,.0f} Kg). Wajar, karena targetnya total panen (Kg)."
        )
    else:
        pembuka = (
            f"**Kelompok terpenting pada {nama} adalah {nama_lain}** (±{kg_lain:,.0f} Kg), "
            f"di atas skala lahan (±{kg_skala:,.0f} Kg)."
        )
    daftar = "\n".join(
        f"{i + 1}. **{r['Fitur']}**: ±{r[COL_IMP]:,.0f} Kg per data "
        f"(setara ±{r[COL_HA]:,.0f} Kg/Ha). {r['Arah pengaruh']}."
        for i, r in other.head(5).iterrows()
    )
    st.success(f"{pembuka}\n\n**Di luar skala lahan, lima prediktor terpenting:**\n\n{daftar}")

    if kg_lain < mae:
        efek = (
            f"Pengaruh terbesar di luar skala lahan (±{kg_lain:,.0f} Kg) lebih kecil daripada "
            f"error rata-rata model (MAE {mae:,.0f} Kg), jadi peringkatnya lemah dan bisa "
            f"berubah antarmodel."
        )
    else:
        efek = (
            f"Pengaruh terbesar di luar skala lahan (±{kg_lain:,.0f} Kg) setara atau melebihi "
            f"error rata-rata model (MAE {mae:,.0f} Kg). Bandingkan dengan model lain sebelum "
            f"menyimpulkan."
        )
    st.warning(
        f"**Batas pembacaan**\n\n"
        f"- **Luas lahan dan input pertanian sulit dipisahkan.** Korelasi terendah input dengan "
        f"Hectares: {scale_corr:.3f}. Urutan di dalam kelompok ini (tertinggi: "
        f"{feat[is_scale].iloc[0]['Fitur']}) tidak membuktikan bahwa menambah pupuk per hektar "
        f"menaikkan panen.\n"
        f"- **Cuaca hanya punya {n_env} kombinasi unik** dari {len(X_all):,} baris, sehingga "
        f"peringkat antarfitur cuaca bersifat indikatif.\n"
        f"- **Ukuran efek.** {efek}\n"
        f"- SHAP menjelaskan **cara model memprediksi**, bukan hubungan sebab-akibat."
    )


# =============================================================================
# BAGIAN 14. HALAMAN 4 - SIMULASI PREDIKSI
# =============================================================================
def halaman_simulasi():
    st.subheader(T("sim"))
    st.markdown(f"**{T('sim_1')}**")
    nama = st.selectbox("Model (Pipeline Grouped PCA):", ALL_MODEL_NAMES, index=IDX_MODEL, key="pred_mdl")

    st.markdown(f"**{T('sim_2')}**")
    st.caption(T("sim_ket"))
    masukan = {}
    kolom = st.columns(C["n_cols"])
    for i, col in enumerate([c for c in df_clean.columns if c != target_col]):
        cl = clean_col_name(col)
        with kolom[i % C["n_cols"]]:
            if isinstance(df_clean[col].dtype, pd.CategoricalDtype):
                opsi = df_clean[col].cat.categories.tolist()
                modus = df_clean[col].mode()[0]
                masukan[cl] = st.selectbox(col, opsi, index=opsi.index(modus), key=f"inp_{cl}")
            else:
                masukan[cl] = st.number_input(
                    col, value=float(df_clean[col].median()), key=f"inp_{cl}"
                )

    st.markdown(f"**{T('sim_3')}**")
    if st.button(T("sim_tombol"), type="primary", key="btn_sim"):
        with st.spinner(f"Menghitung prediksi dengan {nama}..."):
            f = make_batch_predictor(nama, pipe_res, lgbm_models)
            y_hat = float(f(pd.DataFrame([masukan]))[0])
        st.success(f"### {T('sim_hasil', model=nama)}: **{y_hat:,.2f} Kg**")


# =============================================================================
# BAGIAN 15. HALAMAN 5 - KUSTOMISASI TAMPILAN
# =============================================================================
def _pakai_tema():
    terapkan(dict(zip(KUNCI_WARNA, TEMA[st.session_state["pilih_tema"]])))


def _reset():
    terapkan(susun_pengaturan({}))


def _muat_file():
    berkas = st.session_state.get("unggah_tampilan")
    if berkas is None:
        return
    try:
        data = json.loads(berkas.getvalue().decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError
    except ValueError:
        st.session_state["pesan_unggah"] = "File bukan pengaturan tampilan yang valid."
        return
    terapkan(susun_pengaturan(data))


def grid_kontrol(keys, n):
    kolom = st.columns(n)
    for i, k in enumerate(keys):
        with kolom[i % n]:
            kontrol(k)


def halaman_kustomisasi():
    st.subheader("🎨 Kustomisasi Tampilan")
    st.caption("Perubahan langsung berlaku di semua halaman.")

    a, b = st.columns([3, 1], vertical_alignment="bottom")
    a.selectbox("Tema siap pakai", list(TEMA), key="pilih_tema")
    b.button("Terapkan tema", type="primary", on_click=_pakai_tema, key="btn_tema")

    tabs = st.tabs(list(SPEC_GRUP) + ["Teks", "Tampil/Sembunyi", "Simpan & Muat"])
    for tab, (nama, isi) in zip(tabs, SPEC_GRUP.items()):
        with tab:
            grid_kontrol(isi, {"Warna": 4, "CSS Tambahan": 1}.get(nama, 3))

    with tabs[-3]:
        st.caption("{model}, {target}, dan {fitur} diisi otomatis; boleh dihapus.")
        for nama, isi in TEKS.items():
            with st.expander(nama):
                grid_kontrol(["t_" + k for k in isi], 2)

    with tabs[-2]:
        for nama, isi in SEKSI.items():
            st.markdown(f"**{nama}**")
            grid_kontrol(isi, 3)

    with tabs[-1]:
        st.markdown(
            "Pengaturan hilang saat halaman dimuat ulang. Agar permanen, unduh file ini lalu "
            "letakkan di folder yang sama dengan `app.py`."
        )
        st.download_button(
            "⬇️ Unduh tampilan.json",
            json.dumps(C, ensure_ascii=False, indent=2),
            "tampilan.json",
            "application/json",
            key="btn_unduh",
        )
        st.file_uploader(
            "Muat pengaturan (tampilan.json)", type="json", key="unggah_tampilan", on_change=_muat_file
        )
        pesan = st.session_state.pop("pesan_unggah", None)
        if pesan:
            st.error(pesan)
        st.button("↩️ Kembalikan ke bawaan", on_click=_reset, key="btn_reset")
        if st.button("🧹 Bersihkan cache data & model", key="btn_cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    st.subheader("👀 Pratinjau")
    k = st.columns(3)
    k[0].metric("Contoh KPI", "12.345 Kg")
    k[1].metric("Contoh R²", "0,9875")
    k[2].button("Tombol utama", type="primary", key="demo_1")
    k[2].button("Tombol biasa", key="demo_2")
    kiri, kanan = st.columns(2)
    d = final_comparison.sort_values("RMSE")
    tampil(plot_importance(d["Model"], d["RMSE"], T("g_rmse"), warna("w_rmse"), ",.0f", "RMSE"), kiri, key="demo_bar")
    fig = px.histogram(
        df_clean,
        x=target_col,
        nbins=C["g_bins"],
        title=T("g_hist", target=target_col),
        color_discrete_sequence=[warna("w_hist")],
    )
    tampil(fig, kanan, key="demo_hist", tinggi=360)


# =============================================================================
# BAGIAN 16. SIDEBAR, HEADER, DAN NAVIGASI
# =============================================================================
HALAMAN = {
    "eda": halaman_eda,
    "model": halaman_model,
    "shap": halaman_shap,
    "sim": halaman_simulasi,
}
menu_aktif = [k for k in HALAMAN if C["p_" + k]]
if TAMPILKAN_HALAMAN_KUSTOMISASI:
    HALAMAN["custom"] = halaman_kustomisasi
    menu_aktif.append("custom")
menu_aktif = menu_aktif or ["eda"]

with st.sidebar:
    if C["side_img_show"] and C["side_img"].strip():
        try:
            st.image(C["side_img"].strip(), caption=T("side_caption") or None, **LEBAR)
        except Exception:
            st.caption("Gambar sidebar tidak ditemukan. Periksa URL atau nama filenya.")
    st.markdown(f"### {T('side_menu')}")
    # Ditulis ulang tiap run supaya pilihan tidak hilang saat nama menu diubah
    pilihan = st.session_state.get("menu")
    st.session_state["menu"] = pilihan if pilihan in menu_aktif else menu_aktif[0]
    menu = st.radio(
        "Pilih Halaman:",
        menu_aktif,
        key="menu",
        format_func=lambda k: T("menu_" + k) or k,
        label_visibility="collapsed",
    )
    if C["side_info_show"]:
        st.markdown("---")
        st.info(
            f"**{T('side_info')}**\n"
            f"- Baris awal: {df_raw.shape[0]:,}\n"
            f"- Baris bersih: {df_clean.shape[0]:,}\n"
            f"- Fitur asli: {df_clean.shape[1] - 1}\n"
            f"- Target: `{target_col}`\n"
            f"- Model: **4 Model (7 Skenario)**"
        )

if C["head_show"]:
    st.markdown(
        '<div class="paddy-header">'
        f'<div class="ikon">{html.escape(C["head_icon"])}</div>'
        f'<div><div class="judul">{html.escape(T("judul"))}</div>'
        f'<div class="sub">{html.escape(T("subjudul"))}</div></div></div>',
        unsafe_allow_html=True,
    )

HALAMAN[menu]()

if T("footer"):
    st.markdown("---")
    st.caption(T("footer"))
