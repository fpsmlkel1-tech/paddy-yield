# =============================================================================
# DASHBOARD PREDIKSI HASIL PANEN PADI
# Warna, ukuran, dan teks diatur di BAGIAN 1 (WARNA, SPEC, TEKS, SEKSI).
# =============================================================================
import base64
import html
import io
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
from plotly.offline import get_plotlyjs_version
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
SHEET_ID = "1iju2bPCwPx1i2EOz57ac4IAxV4bcipCBwE4nN7nGpk0"
# Hasil resmi dari notebook: parameter terbaik, tabel evaluasi, predictions, shap_all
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

# ---- 1a. Warna: gradasi sawah hijau sampai padi menguning --------------------
WARNA = {
    "c_dark": "#14391F",  # hijau daun tua: panel & judul
    "c_primary": "#2F7D32",  # hijau padi
    "c_second": "#A5B92E",  # hijau kekuningan, padi mulai masak
    "c_accent": "#F0B429",  # kuning gabah
    "c_neutral": "#9A5B3D",  # cokelat tanah
    "c_bg": "#F8F9EC",
    "c_card": "#FFFFFF",
    "c_sidebar": "#14391F",
    "c_border": "#DCE3C4",
    "c_text": "#24331F",
    "c_head_text": "#FFFFFF",
    "c_low": "#A9CDA0",
    "c_negative": "#C2483B",
}
# Warna grafik di atas panel gelap
WARNA_GRAFIK = {
    "c_primary": "#4FAE57",
    "c_second": "#C3D544",
    "c_accent": "#F5C542",
    "c_neutral": "#D58F6B",
    "c_low": "#3F9E4D",
    "c_negative": "#E0705F",
}
# Warna grafik di atas panel terang (bawaan). Warna lain mengikuti WARNA di atas.
WARNA_GRAFIK_TERANG = {
    "c_card": "#EDF4DC",  # latar grafik: hijau padi muda
    "c_border": "#D3DFB9",  # garis bantu
    "c_low": "#7DB86F",
}

FONT = {
    "Bawaan Streamlit": None,
    "Bricolage Grotesque": "Bricolage Grotesque",
    "Instrument Sans": "Instrument Sans",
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

# ---- 1b. Semua pengaturan: kunci -> (jenis, label, nilai bawaan, opsi) -------
SPEC_GRUP = {
    "Warna": {
        "c_primary": ("warna", "Warna utama", WARNA["c_primary"], None),
        "c_dark": ("warna", "Warna tua (judul, angka)", WARNA["c_dark"], None),
        "c_second": ("warna", "Warna kedua", WARNA["c_second"], None),
        "c_accent": ("warna", "Warna aksen", WARNA["c_accent"], None),
        "c_neutral": ("warna", "Warna netral/kategorikal", WARNA["c_neutral"], None),
        "c_bg": ("warna", "Latar halaman", WARNA["c_bg"], None),
        "c_card": ("warna", "Latar kartu & grafik", WARNA["c_card"], None),
        "c_sidebar": ("warna", "Latar sidebar", WARNA["c_sidebar"], None),
        "c_border": ("warna", "Garis tepi", WARNA["c_border"], None),
        "c_text": ("warna", "Teks isi", WARNA["c_text"], None),
        "c_head_text": ("warna", "Teks di header & tombol utama", WARNA["c_head_text"], None),
        "c_low": ("warna", "SHAP: nilai fitur rendah", WARNA["c_low"], None),
        "c_negative": ("warna", "Korelasi negatif", WARNA["c_negative"], None),
    },
    "Font & Layout": {
        "font": ("pilih", "Font teks isi & grafik", "Poppins", list(FONT)),
        "font_judul": ("pilih", "Font judul & angka", "Poppins", list(FONT)),
        "font_size": ("angka", "Ukuran teks isi (px)", 16, (12, 22, 1)),
        "sub_size": ("angka", "Ukuran judul bagian (px)", 30, (16, 40, 1)),
        "nav": ("pilih", "Posisi menu", "Atas", ["Atas", "Samping"]),
        "layout": ("pilih", "Lebar halaman", "wide", ["wide", "centered"]),
        "sidebar_width": ("angka", "Lebar sidebar (px)", 300, (220, 480, 10)),
        "sidebar_line": ("angka", "Tebal garis sidebar (px)", 0, (0, 10, 1)),
        "radius": ("angka", "Kelengkungan sudut (px)", 20, (0, 30, 1)),
        "shadow": ("saklar", "Tampilkan bayangan", True, None),
    },
    "Header": {
        "head_show": ("saklar", "Tampilkan header judul", True, None),
        "head_icon": ("teks", "Ikon/emoji header (kosong = tanpa ikon)", "", None),
        "head_icon_size": ("angka", "Ukuran ikon (px)", 45, (0, 100, 1)),
        "head_title_size": ("angka", "Ukuran judul (px)", 44, (16, 60, 1)),
        "head_sub_size": ("angka", "Ukuran subjudul (px)", 17, (10, 30, 1)),
        "head_pad": ("angka", "Jarak dalam header (px)", 52, (6, 80, 2)),
        "head_align": ("pilih", "Posisi judul", "Kiri", ["Kiri", "Tengah"]),
        "head_style": ("pilih", "Gaya latar", "Terasering", ["Terasering", "Gradasi", "Polos", "Gambar"]),
        "head_img": ("teks", "URL gambar latar (untuk gaya Gambar)", "", None),
        "head_line": ("angka", "Tebal garis kiri (px)", 0, (0, 20, 1)),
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
        "panel": ("pilih", "Warna kartu", "Gelap", ["Gelap", "Terang"]),
        "kpi_size": ("angka", "Ukuran angka KPI (px)", 38, (14, 60, 1)),
        "kpi_line": ("angka", "Tebal garis kiri KPI (px)", 0, (0, 15, 1)),
        "kpi_align": ("pilih", "Posisi isi KPI", "Tengah", ["Kiri", "Tengah"]),
        "btn_style": ("pilih", "Gaya tombol utama", "Polos", ["Gradasi", "Polos"]),
        "btn_full": ("saklar", "Tombol selebar halaman", False, None),
    },
    "Grafik": {
        "panel_grafik": ("pilih", "Latar grafik", "Terang", ["Terang", "Gelap"]),
        "g_sorot": ("saklar", "Beri warna beda pada batang tertinggi", True, None),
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
        "w_mae": ("pilih", "Warna: MAE", "Utama", _PERAN),
        "w_r2": ("pilih", "Warna: R²", "Utama", _PERAN),
        "w_scatter": ("pilih", "Warna: aktual vs prediksi", "Utama", _PERAN),
        "w_line": ("pilih", "Warna: garis ideal", "Netral", _PERAN),
        "w_resid": ("pilih", "Warna: residual", "Utama", _PERAN),
        "w_shap": ("pilih", "Warna: batang SHAP", "Utama", _PERAN),
        "w_dep": ("pilih", "Warna: telusur prediktor", "Utama", _PERAN),
    },
    "Isi Halaman": {
        "n_rows": ("angka", "Baris pratinjau data", 15, (5, 200, 5)),
        "n_top": ("angka", "Jumlah prediktor teratas (SHAP)", 12, (3, 40, 1)),
        "n_cols": ("angka", "Jumlah kolom form simulasi", 3, (1, 5, 1)),
        "model_awal": ("pilih", "Model yang terpilih pertama", "TabDPT", ALL_MODEL_NAMES),
    },
    "CSS Tambahan": {
        "css": ("area", "CSS bebas (untuk hal yang belum ada pengaturannya)", "", None),
    },
}

# ---- 1c. Semua teks. {model}, {target}, {fitur} diisi otomatis ---------------
TEKS = {
    "Umum": {
        "tab": "Dashboard Prediksi Hasil Panen Padi",
        "judul": "Prediksi Hasil Panen Padi",
        "subjudul": "Jelajahi data panen, bandingkan LightGBM, DKL, TabM, dan TabDPT, "
        "lalu simulasikan hasil panen dari kondisi lahan.",
        "side_caption": "Analitik produksi padi",
        "side_menu": "Menu",
        "side_info": "Info dataset",
        "merek": "Prediksi Hasil Panen Padi",
        "lencana": "Analisis data produksi padi",
        "menu_intro": "Pengantar",
        "menu_kamus": "Kamus Variabel",
        "menu_dash": "Eksplorasi Data",
        "menu_export": "Ekspor",
        "menu_eda": "Analisis Data",
        "menu_model": "Evaluasi Model",
        "menu_shap": "SHAP",
        "menu_sim": "Prediksi Panen",
        "footer": "",
    },
    "Introduction": {
        "kpi_data": "Baris data bersih",
        "kpi_prediktor": "Variabel prediktor",
        "kpi_model": "Model dibandingkan",
        "kpi_r2": "R² model terbaik ({model})",
        "latar": "Latar Belakang Masalah",
        "latar_isi": "Padi adalah sumber pangan pokok di Indonesia. Perkiraan hasil panen membantu petani "
        "merencanakan kebutuhan pupuk, tenaga kerja, dan penjualan sebelum masa panen tiba.\n\n"
        "Masalahnya, hasil panen dipengaruhi banyak hal sekaligus: luas lahan, benih, pupuk, hujan, suhu, "
        "angin, dan kelembapan. Pengaruh gabungannya sulit diperkirakan hanya dari pengalaman.\n\n"
        "Dashboard ini memakai machine learning untuk mempelajari pola dari data budidaya padi, lalu "
        "memperkirakan total hasil panen (Kg) dan menjelaskan variabel yang paling berpengaruh.",
        "tujuan": "Tujuan Analisis",
        "tujuan_isi": "- Mengenali pola hasil panen lewat eksplorasi data.\n"
        "- Membandingkan empat model dalam tujuh skenario (baseline dan tuned).\n"
        "- Menjelaskan prediksi model dengan SHAP sampai ke variabel asli.\n"
        "- Menyediakan simulasi hasil panen dari kondisi lahan yang dimasukkan pengguna.",
        "alur": "Alur Analisis",
        "model_judul": "Model yang Dibandingkan",
    },
    "Kamus Variabel": {
        "kamus": "Kamus Variabel dan Arti Kategori",
        "kamus_ket": "Arti variabel dibaca dari nama kolomnya. Rentang, rata-rata, dan jumlah data dihitung langsung dari data bersih.",
    },
    "Dashboard": {
        "dash": "Eksplorasi Data",
        "kpi_jumlah": "Jumlah data",
        "kpi_rata": "Rata-rata panen (Kg)",
        "kpi_luas": "Rata-rata luas lahan (Ha)",
        "kpi_perha": "Rata-rata panen (Kg/Ha)",
        "g_komposisi": "Komposisi {fitur}",
        "g_sebar": "{fitur} terhadap {target}",
    },
    "Export": {
        "ekspor": "Ekspor Data dan Hasil",
        "ekspor_ket": "Unduh data dan hasil analisis dalam format CSV.",
        "ekspor_sim": "Hasil Simulasi",
        "ekspor_sim_ket": "Tiap kolom adalah satu simulasi. Riwayat hilang saat halaman dimuat ulang, jadi unduh dulu.",
        "ekspor_sim_kosong": "Belum ada simulasi. Buka menu **Prediksi Panen**, isi nilainya, lalu klik "
        "**Prediksi hasil panen**. Setiap prediksi otomatis masuk ke sini sebagai kolom baru.",
    },
    "Data Analysis": {
        "pratinjau": "Pratinjau Data Bersih",
        "g_hist": "Distribusi {target}",
        "pilih_kat": "Pilih Fitur Kategorikal:",
        "g_box": "{target} vs {fitur}",
        "uji": "Uji Statistik Fitur Kategorikal (ANOVA, Kruskal-Wallis & Eta-squared)",
        "korelasi": "Korelasi Pearson Fitur Numerik terhadap Target",
        "g_corr": "Korelasi Fitur Numerik terhadap {target}",
    },
    "Evaluasi Model": {
        "banding": "Best Parameter dan Perbandingan 4 Model (7 Skenario)",
        "juara_rmse": "RMSE terendah",
        "juara_mae": "MAE terendah",
        "juara_r2": "R² tertinggi",
        "g_rmse": "RMSE (Kg), lebih kecil lebih baik",
        "g_mae": "MAE (Kg), lebih kecil lebih baik",
        "g_r2": "R², lebih besar lebih baik",
        "loading": "Grouped PCA — Loadings per Kelompok",
        "loading_pilih": "Pilih kelompok variabel:",
        "diag": "Diagnostik Prediksi pada Data Uji",
        "diag_pilih": "Pilih Model Diagnostik:",
        "diag_ket": "Jika hasil_notebook.json tersedia, prediksi diambil langsung dari notebook. "
        "Jika tidak, LightGBM langsung tersedia sementara DKL, TabM, dan TabDPT dijalankan saat tombol ditekan.",
        "diag_tombol": ":material/query_stats: Tampilkan Diagnostik: {model}",
        "g_scatter": "Aktual vs Prediksi — {model}",
        "g_resid": "Distribusi Residual — {model}",
    },
    "Interpretasi SHAP": {
        "shap": "Prediktor Apa yang Paling Penting?",
        "shap_intro": "Nilai **SHAP** menunjukkan berapa Kg sebuah fitur menaikkan atau menurunkan "
        "prediksi panen dibanding rata-rata prediksi. SHAP komponen PCA dikembalikan ke "
        "**prediktor asli** memakai loading (termasuk tandanya) dan nilai fitur pada tiap data.",
        "shap_pilih": "Pilih model yang dijelaskan:",
        "shap_ket": "SHAP untuk DKL, TabM, dan TabDPT butuh waktu lebih lama jika hasil_notebook.json "
        "tidak tersedia karena model dilatih dulu.",
        "shap_tombol": ":material/psychology: Hitung SHAP: {model}",
        "shap_kpi1": "Kelompok terpenting",
        "shap_kpi2": "Kelompok berikutnya",
        "shap_kpi3": "Fitur teratas di luar skala lahan",
        "shap_grup": "Kepentingan per kelompok prediktor",
        "g_grup": "Kepentingan per Kelompok — {model}",
        "shap_fitur": "Kepentingan per prediktor asli",
        "shap_tab1": "Semua prediktor",
        "shap_tab2": "Di luar skala lahan",
        "g_top": "Prediktor Teratas",
        "g_bee": "Arah Pengaruh (1 titik = 1 data uji)",
        "shap_air": "Rincian satu prediksi (waterfall)",
        "shap_air_ket": "Mulai dari rata-rata prediksi, tiap batang menambah atau mengurangi Kg sampai "
        "ke prediksi akhir data yang dipilih.",
        "shap_air_pilih": "Pilih data uji:",
        "g_air": "Waterfall Data Uji ke-{nomor} — {model}",
        "shap_inter": "Interpretasi",
        "shap_telusur": "Telusuri satu prediktor",
        "shap_telusur_pilih": "Pilih prediktor:",
        "g_dep": "Pengaruh {fitur} terhadap Prediksi — {model}",
        "shap_tabel": "Tabel lengkap SHAP semua prediktor",
    },
    "ML Prediction": {
        "sim": "Simulasi Prediksi Hasil Panen Padi (Kg)",
        "sim_1": "Langkah 1: Pilih Model Prediksi",
        "sim_2": "Langkah 2: Masukkan Nilai Variabel Prediktor",
        "sim_ket": "Isi semua variabel di setiap tab. Nilai numerik dibatasi sesuai minimum dan maksimum "
        "yang ada di data. Isian tetap tersimpan, jadi simulasi berikutnya cukup mengubah yang perlu.",
        "sim_3": "Langkah 3: Jalankan Prediksi",
        "sim_tombol": ":material/calculate: Prediksi hasil panen",
        "sim_hasil": "Perkiraan total hasil panen ({model})",
        "g_posisi": "Posisi prediksi di antara data panen yang ada",
    },
}

# ---- 1d. Bagian yang bisa ditampilkan/disembunyikan --------------------------
SEKSI = {
    "Menu": {
        "p_intro": "Pengantar",
        "p_kamus": "Kamus Variabel",
        "p_dash": "Eksplorasi Data",
        "p_export": "Ekspor",
        "p_eda": "Analisis Data",
        "p_model": "Evaluasi Model",
        "p_shap": "SHAP",
        "p_sim": "Prediksi Panen",
    },
    "Dashboard": {
        "s_kpi": "Kartu angka",
        "s_dist": "Grafik distribusi & kategori",
        "s_sebar": "Grafik sebar",
    },
    "Data Analysis": {
        "s_pratinjau": "Pratinjau data",
        "s_uji": "Tabel uji statistik",
        "s_korelasi": "Grafik korelasi",
        "s_loading": "Loadings PCA",
    },
    "Evaluasi Model": {
        "s_juara": "Kartu model terbaik",
        "s_banding": "Tabel perbandingan",
        "s_metrik": "Grafik RMSE, MAE, R²",
        "s_diag": "Diagnostik prediksi",
    },
    "Interpretasi SHAP": {
        "s_shap_kpi": "Kartu ringkasan",
        "s_shap_grup": "Grafik kelompok",
        "s_shap_fitur": "Grafik per prediktor",
        "s_shap_air": "Waterfall satu prediksi",
        "s_shap_inter": "Interpretasi",
        "s_shap_telusur": "Telusur prediktor",
        "s_shap_tabel": "Tabel lengkap",
    },
}

SPEC = {k: v for grup in SPEC_GRUP.values() for k, v in grup.items()}
for _grup in TEKS.values():
    for _k, _v in _grup.items():
        SPEC["t_" + _k] = ("area" if len(_v) > 90 else "teks", _k, _v, None)
for _grup in SEKSI.values():
    for _k, _v in _grup.items():
        SPEC[_k] = ("saklar", _v, True, None)


# =============================================================================
# BAGIAN 2. PENGATURAN AKTIF & ALAT WARNA
# =============================================================================
C = {kunci: s[2] for kunci, s in SPEC.items()}


def T(key, **isi):
    teks = C["t_" + key]
    for k, v in isi.items():
        teks = teks.replace("{" + k + "}", str(v))
    return teks


def GW(kunci):
    """Warna grafik. Pada latar gelap, warna tema dicerahkan agar kontras."""
    if C["panel_grafik"] == "Terang":
        return WARNA_GRAFIK_TERANG.get(kunci, C[kunci])
    d = C["c_dark"]
    if kunci in ("c_card", "c_bg"):
        return d
    if kunci == "c_dark":  # penekanan: judul, garis prediksi, nilai fitur tinggi
        return "#FFFFFF"
    if kunci in ("c_text", "c_border"):
        return campur(d, "#FFFFFF", 0.88 if kunci == "c_text" else 0.17)
    return WARNA_GRAFIK[kunci]


def warna(key):
    return GW(PERAN_WARNA[C[key]])


def campur(a, b, t):
    """Campuran dua warna hex: t=0 -> a, t=1 -> b."""
    pa, pb = (([int(h[i : i + 2], 16) for i in (1, 3, 5)]) for h in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def teks_di_atas(latar):
    """Warna teks yang terbaca di atas latar (terang atau gelap)."""
    r, g, b = (int(latar[i : i + 2], 16) for i in (1, 3, 5))
    return C["c_dark"] if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "#FFFFFF"


st.set_page_config(
    page_title=C["t_tab"] or "Dashboard",
    page_icon="🌾",
    layout=C["layout"],
    initial_sidebar_state="expanded" if C["nav"] == "Samping" else "collapsed",
)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_versi = tuple(int(x) for x in st.__version__.split(".")[:2])
LEBAR = {"width": "stretch"} if _versi >= (1, 50) else {"use_container_width": True}


def wadah_bernama(nama, induk=st):
    """Container dengan key agar bisa diberi gaya khusus lewat CSS (.st-key-nama)."""
    return induk.container(key=nama) if _versi >= (1, 39) else induk.container()


# =============================================================================
# BAGIAN 3. CSS (WARNA & UKURAN DIAMBIL DARI PENGATURAN)
# =============================================================================
def svg_terasering():
    """Ilustrasi sawah terasering untuk header; warnanya mengikuti tema aktif."""
    lapis = 7
    isi = [f'<circle cx="1040" cy="70" r="36" fill="{C["c_accent"]}"/>']
    tahap = [campur(C["c_dark"], C["c_primary"], 0.45), C["c_primary"], C["c_second"], C["c_accent"]]
    x = np.linspace(0, 1200, 61)
    for i in range(lapis):
        t = i / (lapis - 1)
        # makin dekat (bawah), petak makin tinggi dan makin hijau muda
        y = 96 + 200 * t**1.15 + (26 - 10 * t) * np.sin(x / (150 + 34 * i) + 1.7 * i)
        y -= (1 - t) * 34 * np.exp(-(((x - 760 - 60 * i) / 210) ** 2))
        # dari hijau (jauh) sampai menguning (dekat)
        ke = min(int(t * 3), 2)
        petak = campur(tahap[ke], tahap[ke + 1], t * 3 - ke)
        garis = " ".join(f"{a:.0f},{b:.1f}" for a, b in zip(x, y))
        isi.append(f'<polygon points="0,340 {garis} 1200,340" fill="{petak}"/>')
        isi.append(
            f'<polyline points="{garis}" fill="none" stroke="{campur(petak, "#FFFFFF", 0.42)}" '
            f'stroke-width="{1.4 + 1.6 * t:.1f}"/>'
        )
        for baris in range(1, 3):  # barisan rumpun padi
            jalur = " ".join(f"{a:.0f},{b + baris * (7 + 5 * t):.1f}" for a, b in zip(x, y))
            isi.append(
                f'<polyline points="{jalur}" fill="none" stroke="{campur(petak, C["c_dark"], 0.28)}" '
                f'stroke-width="{1.6 + 1.4 * t:.1f}" stroke-linecap="round" '
                f'stroke-dasharray="0.1 {7 + 4 * t:.1f}"/>'
            )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" '
        f'preserveAspectRatio="xMaxYMid slice">{"".join(isi)}</svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def buat_css():
    font, font_judul = FONT[C["font"]], FONT[C["font_judul"]]
    keluarga = "&".join(
        f"family={f.replace(' ', '+')}:wght@400;600;700" for f in dict.fromkeys([font, font_judul]) if f
    )
    impor = (
        f"@import url('https://fonts.googleapis.com/css2?{keluarga}&display=swap');" if keluarga else ""
    )
    aturan_font = ""
    if font:
        aturan_font += (
            ".stApp, .stApp p, .stApp li, .paddy-header .sub, .hasil, .hasil div, .kartu-angka, .kartu-angka div, .lencana, .chip, .nama-var, .pita, .stApp td, .stApp th, .stApp label, .stApp input, .stApp textarea"
            f"{{font-family: '{font}', sans-serif !important;}}"
        )
    if font_judul:
        aturan_font += (
            ".stApp h1, .stApp h2, .stApp h3, .stApp h4, .paddy-header .judul, .hasil .angka, .kartu-angka .angka, .navbar-merek,"
            ".stApp [data-testid='stMetricValue'], .stApp [data-testid='stMetricValue'] p"
            f"{{font-family: '{font_judul}', sans-serif !important;}}"
        )

    terang = campur(C["c_second"], "#FFFFFF", 0.22)
    latar_head = (
        f"radial-gradient(circle at 86% 22%, {terang}CC 0%, {terang}00 46%), "
        f"linear-gradient(110deg, var(--dark) 0%, var(--primary) 70%, {campur(C['c_primary'], terang, 0.6)} 100%)"
    )
    if C["head_style"] == "Terasering":
        d = C["c_dark"]
        latar_head = (
            f"linear-gradient(90deg, {d} 24%, {campur(d, C['c_primary'], 0.35)}E0 46%, {C['c_primary']}00 80%), "
            f"url('{svg_terasering()}') right center/cover {d}"
        )
    elif C["head_style"] == "Polos":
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
        --side-text: {teks_di_atas(C['c_sidebar'])}; --on-primary: {teks_di_atas(C['c_primary'])};
        --dark-2: {campur(C['c_dark'], C['c_primary'], 0.45)}; --on-dark: {teks_di_atas(C['c_dark'])};
        --primary-2: {campur(C['c_primary'], '#FFFFFF', 0.16)};
        --second-2: {campur(C['c_second'], '#FFFFFF', 0.22)}; --on-second: {teks_di_atas(C['c_second'])};
        --accent-2: {campur(C['c_accent'], '#FFC145', 0.35)}; --on-accent: {teks_di_atas(C['c_accent'])};
        --tint-2: {campur(C['c_card'], C['c_primary'], 0.13)};
        --tint: {campur(C['c_card'], C['c_primary'], 0.09)};
        --shadow: {'0 6px 18px ' + C['c_dark'] + '1F' if C['shadow'] else 'none'};
        --head-bg: {latar_head}; --btn-bg: {latar_btn};
        --head-pad: {C['head_pad']}px; --head-line: {C['head_line']}px;
        --head-title: {C['head_title_size']}px; --head-sub: {C['head_sub_size']}px;
        --head-icon: {C['head_icon_size']}px;
        --head-justify: {'center' if tengah_head else 'flex-start'};
        --head-text-align: {'center' if tengah_head else 'left'};
        --kpi-size: {C['kpi_size']}px; 
        --kpi-border: {str(C['kpi_line']) + 'px solid ' + C['c_primary'] if C['kpi_line'] else '1px solid ' + C['c_border']};
        --kpi-align: {'center' if tengah_kpi else 'left'};
        --kpi-justify: {'center' if tengah_kpi else 'flex-start'};
        --font-size: {C['font_size']}px; --sub-size: {C['sub_size']}px;
        --side-line: {C['sidebar_line']}px; --side-width: {C['sidebar_width']}px;
        --btn-width: {'100%' if C['btn_full'] else 'auto'};
    }}
    """

    aturan = """
    .stApp { background-color: var(--bg); color: var(--text); }
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li { font-size: var(--font-size); }
    .stApp label, .stApp label p { color: var(--text) !important; }
    .stApp h2, .stApp h3, .stApp h4 { color: var(--dark) !important; }
    .stApp h3 { font-size: var(--sub-size) !important; }
    header[data-testid="stHeader"] {
        background-color: var(--bg); border-bottom: 1px solid var(--border);
    }

    section[data-testid="stSidebar"] {
        background-color: var(--sidebar);
        border-right: var(--side-line) solid var(--accent);
    }
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: var(--side-width) !important; min-width: var(--side-width) !important;
    }
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label p,
    section[data-testid="stSidebar"] label span,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stImageCaption"] {
        color: var(--side-text) !important;
    }
    section[data-testid="stSidebar"] h3 { font-size: 17px !important; padding-bottom: 0; }
    section[data-testid="stSidebar"] hr {
        border-color: color-mix(in srgb, var(--side-text) 20%, transparent); margin: 8px 0;
    }
    section[data-testid="stSidebar"] img {
        border-radius: var(--radius); height: 130px; object-fit: cover;
    }

    /* Menu: radio ditampilkan sebagai daftar navigasi */
    section[data-testid="stSidebar"] [data-testid="stRadio"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div,
    section[data-testid="stSidebar"] [role="radiogroup"] { width: 100%; }
    section[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; margin-top: 8px; }
    section[data-testid="stSidebar"] [role="radiogroup"] > div,
    section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([role="radiogroup"]) {
        width: 100% !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child,
    section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display: none; }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%; padding: 10px 12px; margin: 0; cursor: pointer;
        border-radius: calc(var(--radius) * .7);
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: color-mix(in srgb, var(--side-text) 10%, transparent);
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: var(--primary);
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) span {
        color: var(--on-primary) !important; font-weight: 600;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
        outline: 2px solid var(--accent); outline-offset: 2px;
    }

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

    .paddy-header {
        background: var(--head-bg); padding: var(--head-pad);
        border-radius: var(--radius); border-left: var(--head-line) solid var(--accent);
        box-shadow: var(--shadow); display: flex; align-items: center;
        justify-content: var(--head-justify); text-align: var(--head-text-align);
        gap: 20px; margin-bottom: 20px; min-height: 210px;
    }
    .paddy-header .ikon { font-size: var(--head-icon); line-height: 1; }
    .paddy-header .judul {
        font-size: var(--head-title); font-weight: 700; line-height: 1.1;
        color: var(--head-text); max-width: 15em; letter-spacing: -.015em; text-wrap: balance;
    }
    .paddy-header .sub {
        font-size: var(--head-sub); margin-top: 12px; color: var(--head-text); opacity: .92;
        max-width: 34em; line-height: 1.5;
    }
    @media (max-width: 640px) {
        .paddy-header {
            padding: 24px; min-height: 0;
            /* gambar digelapkan karena teks menutupi seluruh lebar */
            box-shadow: inset 0 0 0 999px color-mix(in srgb, var(--dark) 62%, transparent);
        }
        .paddy-header .judul { font-size: calc(var(--head-title) * .7); }
        .paddy-header .sub { font-size: 15px; }
    }

    div[data-testid="stMetric"] {
        background-color: var(--card); border: 1px solid var(--border);
        border-left: var(--kpi-border); padding: 18px 20px;
        border-radius: var(--radius); box-shadow: var(--shadow);
        text-align: var(--kpi-align);
    }
    [data-testid="stMetricLabel"] { justify-content: var(--kpi-justify); }
    [data-testid="stMetricLabel"] p {
        color: var(--text) !important; font-size: 15px; white-space: normal;
    }
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"],
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
        color: color-mix(in srgb, var(--text) 85%, var(--bg)) !important; opacity: 1;
    }
    [data-testid="stMetricValue"] {
        color: var(--dark) !important; font-size: var(--kpi-size) !important; font-weight: 600;
    }
    .stApp [data-testid="stMetricValue"] p { font-size: var(--kpi-size); line-height: 1.3; }

    /* Kartu angka bergradasi */
    .kartu-angka {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 28px; margin: 4px 0 24px;
    }
    .kartu-angka > div {
        border-radius: var(--radius); padding: 22px 20px; box-shadow: var(--shadow);
        text-align: var(--kpi-align);
    }
    .kartu-angka .angka { font-size: var(--kpi-size); font-weight: 600; line-height: 1.25; }
    .k-tua { background: linear-gradient(135deg, var(--dark), var(--dark-2)); color: var(--on-dark); }
    .k-utama { background: linear-gradient(135deg, var(--primary), var(--primary-2)); color: var(--on-primary); }
    .k-kedua { background: linear-gradient(135deg, var(--second), var(--second-2)); color: var(--on-second); }
    .k-aksen { background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: var(--on-accent); }

    /* Judul bagian dengan garis kiri */
    .stApp [data-testid="stMain"] h3 {
        border-left: 7px solid; border-image: linear-gradient(var(--primary), var(--accent)) 1; padding: 2px 0 2px 16px; margin: 16px 0 4px;
        line-height: 1.3;
    }

    /* Kartu putih bergaris atas: teks, panel filter, dan grafik */
    [class*="st-key-kartu_"], .stApp div[data-testid="stPlotlyChart"] {
        background: var(--card); border: 0; border-top: 6px solid var(--primary);
        border-radius: var(--radius); box-shadow: var(--shadow);
    }
    [class*="st-key-kartu_"] { padding: 24px 30px 28px; }
    [class*="st-key-kartu_kedua"] { border-top-color: var(--second); }
    .pita {
        background: linear-gradient(90deg, var(--dark), var(--primary) 50%, var(--second) 82%, var(--accent));
        color: var(--head-text); border-radius: calc(var(--radius) * .75); padding: 12px 22px; margin: 16px 0 4px;
        font-size: 21px; font-weight: 600;
    }
    .chip {
        display: inline-block; background: var(--tint-2); color: var(--dark); font-weight: 600;
        font-size: 13px; border-radius: 99px; padding: 3px 13px; margin: 0 8px 4px 0;
    }
    .nama-var { font-size: 19px; font-weight: 600; color: var(--dark); margin-bottom: 6px; overflow-wrap: anywhere; }
    .lencana {
        display: inline-block; background: rgba(255,255,255,.2); color: var(--head-text);
        font-weight: 600; font-size: 18px; border-radius: 99px; padding: 6px 20px; margin-bottom: 18px;
    }

    /* Menu di atas */
    .st-key-navbar {
        position: fixed; top: 0; left: 0; right: 0; z-index: 999990; height: 64px;
        width: 100% !important; max-width: none;
        background: linear-gradient(90deg, var(--dark), var(--primary) 58%, #568A24 80%, var(--second) 92%, var(--accent));
        box-shadow: 0 3px 12px rgba(0,0,0,.25); padding: 0 28px;
        display: flex; flex-direction: row; flex-wrap: nowrap; align-items: center; gap: 24px;
        overflow-x: auto; overflow-y: hidden; scrollbar-width: none;
    }
    .st-key-navbar > div { width: auto !important; flex: 0 0 auto; }
    .st-key-navbar [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
    .navbar-merek { color: var(--head-text); font-size: 21px; font-weight: 500; white-space: nowrap; }
    .st-key-navbar [role="radiogroup"] { flex-wrap: nowrap; gap: 4px; }
    .st-key-navbar [role="radiogroup"] label {
        height: 64px; margin: 0; padding: 0 9px; display: flex; align-items: center;
        cursor: pointer; border-bottom: 4px solid transparent; border-top: 4px solid transparent;
    }
    .st-key-navbar [role="radiogroup"] label p {
        color: var(--head-text) !important; font-size: 15px !important; white-space: nowrap;
    }
    .st-key-navbar [role="radiogroup"] label:hover { background: rgba(255,255,255,.1); }
    .st-key-navbar [role="radiogroup"] label:has(input:checked) { border-bottom-color: #FFC145; }
    .st-key-navbar [role="radiogroup"] label:has(input:focus-visible) {
        outline: 2px solid #FFC145; outline-offset: -4px;
    }
    .st-key-navbar [data-testid="stRadioOption"] > div > div:first-child,
    .st-key-navbar label[data-baseweb="radio"] > div:first-child { display: none; }
    @media (max-width: 640px) {
        .st-key-navbar {
            padding: 0 14px; gap: 10px;
            background: linear-gradient(90deg, var(--dark), var(--primary));
        }
        .navbar-merek { display: none; }
        [class*="st-key-kartu_"] { padding: 18px; }
        .kartu-angka { gap: 14px; }
    }

    /* Panel isian gelap: form simulasi & filter dashboard */
    .st-key-kartu_form, .st-key-kartu_filter {
        --neon: color-mix(in srgb, var(--second) 62%, #FFFFFF);
        --isian: color-mix(in srgb, var(--dark) 78%, #000000);
        --tepi: color-mix(in srgb, var(--neon) 42%, transparent);
        background:
            linear-gradient(115deg, transparent 45%, color-mix(in srgb, var(--primary) 62%, transparent) 78%, color-mix(in srgb, var(--second) 55%, transparent) 108%),
            var(--dark);
        border: 1px solid var(--tepi); border-top: 6px solid var(--second);
        border-image: none;
        box-shadow: 0 0 0 4px color-mix(in srgb, var(--second) 12%, transparent), var(--shadow);
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) :is(label, label p, [data-testid="stMarkdownContainer"] p) {
        color: #FFFFFF !important;
    }
    .stApp [data-testid="stMain"] :is(.st-key-kartu_form, .st-key-kartu_filter) [data-testid="stCaptionContainer"] p {
        color: color-mix(in srgb, var(--neon) 72%, #FFFFFF) !important;
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) :is(
        [data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] div[role="group"],
        div[data-baseweb="select"] > div
    ) {
        background: var(--isian) !important; border: 1px solid var(--tepi) !important;
        border-radius: 10px; overflow: hidden;
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) :is(
        [data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] div[role="group"],
        div[data-baseweb="select"] > div
    ):is(:hover, :focus-within) {
        border-color: var(--neon) !important;
        box-shadow: 0 0 12px color-mix(in srgb, var(--second) 70%, transparent);
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) [data-testid="stNumberInputContainer"] div {
        background: transparent !important; border-color: transparent !important;
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) :is(input[type="text"], input[type="number"], input) {
        background: transparent !important; color: #FFFFFF !important; caret-color: var(--neon);
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) div[data-baseweb="select"] * { color: #FFFFFF !important; }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) [data-testid="stSelectbox"] :is(button, svg) {
        background: transparent !important; color: var(--neon) !important;
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) [data-testid="stNumberInputContainer"] button {
        background: color-mix(in srgb, var(--second) 26%, transparent) !important; color: #FFFFFF !important;
        border-left: 1px solid var(--tepi) !important;
    }
    .stApp :is(.st-key-kartu_form, .st-key-kartu_filter) [data-testid="stNumberInputContainer"] button:hover {
        background: var(--second) !important;
    }
    .stApp .st-key-kartu_form [role="tab"] p { color: rgba(255,255,255,.78) !important; }
    .stApp .st-key-kartu_form [role="tab"][aria-selected="true"] p { color: var(--neon) !important; }
    .stApp .st-key-kartu_form :is(.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"]) {
        background-color: var(--neon) !important; box-shadow: 0 0 10px var(--second);
    }
    .stApp .st-key-kartu_filter [data-testid="stSliderThumbValue"] p { color: var(--neon) !important; }
    .stApp .st-key-kartu_filter [data-testid="stSlider"] :is(
        div[data-rac]:has(> div > input[type="range"]), [role="slider"]
    ) { background-color: var(--neon) !important; box-shadow: 0 0 10px var(--second); }
    .stApp .st-key-kartu_filter [data-testid="stSlider"] div[data-rac][data-orientation] > div:first-child:not([data-rac]) {
        background: var(--tepi) !important;
    }
    .stApp .st-key-kartu_form div.stButton button[kind="primary"] {
        background: linear-gradient(90deg, var(--primary), #568A24); border-color: var(--accent);
        box-shadow: 0 0 16px color-mix(in srgb, var(--second) 60%, transparent);
    }

    /* Tabel panel gelap */
    .tabel {
        --neon: color-mix(in srgb, var(--second) 62%, #FFFFFF);
        --garis: color-mix(in srgb, var(--neon) 16%, transparent);
        overflow: auto; margin: 6px 0 22px; border-radius: var(--radius);
        background:
            linear-gradient(115deg, transparent 45%, color-mix(in srgb, var(--primary) 55%, transparent) 80%, color-mix(in srgb, var(--second) 40%, transparent) 110%),
            var(--dark);
        border: 1px solid color-mix(in srgb, var(--neon) 45%, transparent);
        box-shadow: 0 0 0 4px color-mix(in srgb, var(--second) 12%, transparent), var(--shadow);
        scrollbar-color: var(--second) transparent; scrollbar-width: thin;
    }
    .tabel:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
    .stApp .tabel table { width: 100%; margin: 0; border-collapse: separate; border-spacing: 0; border: 0; }
    .stApp .tabel th, .stApp .tabel td {
        border: 0; border-bottom: 1px solid var(--garis); padding: 11px 18px;
        color: #FFFFFF; font-size: 14px; text-align: left; white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }
    .stApp .tabel th {
        position: sticky; top: 0; z-index: 2; font-weight: 600;
        background: linear-gradient(180deg, var(--primary), color-mix(in srgb, var(--primary) 72%, var(--dark)));
        color: var(--on-primary); border-bottom: 2px solid var(--neon);
    }
    .stApp .tabel .n { text-align: right; }
    .stApp .tabel td.no { color: color-mix(in srgb, var(--neon) 80%, transparent); }
    .stApp .tabel td.utama { font-weight: 600; }
    .stApp .tabel td.bebas { white-space: normal; min-width: 380px; line-height: 2; }
    .stApp .tabel td.bebas .nilai { display: block; text-align: right; line-height: 1.4; }
    .stApp .tabel td.bebas:has(.nilai) { min-width: 130px; }
    .tabel .par {
        display: inline-block; white-space: nowrap; margin: 0 6px 0 0; padding: 0 10px; line-height: 1.7;
        font-size: 13px; border-radius: 8px; background: rgba(255,255,255,.10);
    }
    .tabel .par b { color: var(--accent); font-weight: 600; }
    .tabel .redup { color: rgba(255,255,255,.75); }
    .stApp .tabel td.n { position: relative; }
    .tabel td i {
        position: absolute; right: 18px; bottom: 5px; height: 3px; border-radius: 3px;
        max-width: calc(100% - 36px);
        background: linear-gradient(270deg, var(--accent), var(--second));
        box-shadow: 0 0 8px var(--second);
    }
    .stApp .tabel tbody tr:hover td { background: color-mix(in srgb, var(--neon) 14%, transparent); }
    .stApp .tabel tr.juara td {
        background: color-mix(in srgb, var(--accent) 24%, transparent); font-weight: 600;
    }
    .stApp .tabel tr.juara td:first-child { box-shadow: inset 4px 0 0 var(--accent); }
    .stApp .tabel tbody tr:last-child td { border-bottom: 0; }
    .tabel .tanda {
        display: inline-block; border: 1px solid color-mix(in srgb, var(--neon) 60%, transparent);
        background: color-mix(in srgb, var(--second) 24%, transparent);
        border-radius: 99px; padding: 1px 12px; font-size: 13px;
    }
    .tabel .t-ya { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 34%, transparent); }
    .tabel .t-tidak { border-color: transparent; background: rgba(255,255,255,.10); }

    /* Kartu hasil simulasi */
    .hasil {
        background: var(--dark); color: #FFFFFF; border-radius: var(--radius);
        padding: 28px 32px; margin: 8px 0 16px; display: flex; flex-wrap: wrap;
        gap: 24px 56px; align-items: flex-end;
    }
    .hasil .angka { font-size: 52px; font-weight: 700; line-height: 1.1; color: var(--accent); }
    .hasil .angka small { font-size: 24px; }
    .hasil .rinci { display: flex; flex-wrap: wrap; gap: 16px 40px; }
    .hasil .rinci b { display: block; font-size: 20px; }

    /* Kotak penjelasan SHAP */
    .st-key-kotak_temuan [data-testid="stAlertContainer"] { background: var(--tint); }
    .st-key-kotak_batas [data-testid="stAlertContainer"] {
        background: color-mix(in srgb, var(--accent) 13%, var(--card));
    }
    .st-key-kotak_temuan [data-testid="stAlertContainer"],
    .st-key-kotak_batas [data-testid="stAlertContainer"] {
        border-radius: var(--radius); padding: 20px 24px;
    }
    .st-key-kotak_temuan [data-testid="stAlertContainer"] *,
    .st-key-kotak_batas [data-testid="stAlertContainer"] * { color: var(--text); }

    .stApp button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    div.stButton button, div.stDownloadButton button {
        padding: 10px 20px; border-radius: calc(var(--radius) * .7); width: var(--btn-width);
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

    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] {
        background: transparent; padding: 0;
    }
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] * {
        color: var(--side-text); font-size: 14px;
    }
    section[data-testid="stSidebar"] [data-testid="stAlertContainer"] code { background: transparent; }

    div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
    div[data-baseweb="textarea"], [data-testid="stSelectbox"] div[role="group"],
    .stApp input[type="text"], .stApp input[type="number"], .stApp textarea { background-color: var(--card) !important; }
    div[data-baseweb="select"] *, .stApp input, .stApp textarea { color: var(--text) !important; }
    div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
        border-radius: var(--radius); overflow: hidden;
    }
    div[data-testid="stDataFrame"] { border: 1px solid var(--border); box-shadow: var(--shadow); }

    .stApp .st-key-kartu_form input::placeholder {
        color: rgba(255,255,255,.62) !important; -webkit-text-fill-color: rgba(255,255,255,.62); opacity: 1;
    }

    /* Menu Pengantar: tata letak ringkas */
    .st-key-hal_intro { gap: 16px; }
    .st-key-hal_intro [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
    .st-key-hal_intro [class*="st-key-kartu_"] [data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0; }
    .st-key-hal_intro .paddy-header { min-height: 0; padding: 30px 40px; margin-bottom: 0; background-position: 0 0, right 12%; }
    .st-key-hal_intro .paddy-header .judul { font-size: calc(var(--head-title) * .86); }
    .st-key-hal_intro .paddy-header .sub { font-size: 16px; margin-top: 8px; }
    .st-key-hal_intro .lencana { font-size: 14px; padding: 4px 16px; margin-bottom: 12px; }
    .st-key-hal_intro .kartu-angka { gap: 16px; margin: 0; }
    .st-key-hal_intro .kartu-angka > div { padding: 13px 16px; }
    .st-key-hal_intro .kartu-angka .angka { font-size: calc(var(--kpi-size) * .8); }
    .stApp .st-key-hal_intro h3 { font-size: calc(var(--sub-size) * .76) !important; margin: 10px 0 0 !important; padding: 0 0 0 12px !important; }
    .st-key-hal_intro [class*="st-key-kartu_"] { padding: 18px 26px 20px; }
    .st-key-hal_intro [class*="st-key-kartu_"] :is(p, li) { font-size: 15px !important; line-height: 1.6; }
    .st-key-hal_intro [class*="st-key-kartu_"] li { margin-bottom: 4px; }
    .st-key-hal_intro [class*="st-key-kartu_kedua"] p { margin-bottom: 6px; }
    .st-key-hal_intro [data-testid="stColumn"] > [data-testid="stVerticalBlock"] { height: 100%; gap: 14px; }
    .st-key-hal_intro [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > :last-child,
    .st-key-hal_intro [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > :last-child > [class*="st-key-kartu_"] { flex-grow: 1; }
    /* Diagram alur analisis */
    .alur, .alur * { font-family: 'Poppins', sans-serif !important; }
    .alur { --panah: var(--dark); font-size: 13.5px; line-height: 1.4; color: var(--text); }
    .alur .baris { display: grid; gap: 34px; }
    .alur .b1 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .alur .b3 { grid-template-columns: minmax(0, 2.1fr) minmax(0, 1fr) minmax(0, 1.4fr) minmax(0, 1fr); }
    .alur .langkah {
        position: relative; display: flex; flex-direction: column; background: var(--card);
        border: 2px solid var(--w); border-radius: 14px; box-shadow: var(--shadow);
    }
    .alur .kepala {
        display: flex; align-items: center; gap: 10px; padding: 8px 14px; background: var(--w); color: var(--tw);
        border-radius: 10px 10px 0 0; font-size: 15px; font-weight: 600;
    }
    .alur .kepala b {
        flex: none; width: 27px; height: 27px; line-height: 27px; text-align: center; border-radius: 50%;
        background: #FFFFFF; color: var(--dark); font-size: 14px;
    }
    .alur .kepala em { margin-left: auto; font-size: 13px; font-weight: 400; }
    .alur .isi { flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 7px; padding: 12px; }
    .alur .kotak {
        flex: 1 1 auto; display: flex; flex-direction: column; align-items: center; justify-content: center;
        text-align: center; padding: 6px 8px; border-radius: 8px;
        background: color-mix(in srgb, var(--w) 10%, var(--card));
        border: 1px solid color-mix(in srgb, var(--w) 48%, var(--card));
    }
    .alur .tebal { background: color-mix(in srgb, var(--w) 26%, var(--card)); }
    .alur .dua { flex: 1; display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
    .alur img { height: 74px; margin: 2px auto; }
    .alur .total {
        align-self: center; padding: 4px 26px; border-radius: 8px; background: var(--w); color: var(--tw); font-weight: 600;
    }
    .alur .cabang {
        height: 16px; margin: -7px 25% 0; border: solid var(--w); border-width: 2px 2px 0; border-radius: 4px 4px 0 0;
        transform: translateY(9px);
    }
    .alur .praproses .isi { flex-direction: row; gap: 34px; padding: 14px; }
    .alur .tahap { position: relative; flex: 1; display: flex; flex-direction: column; gap: 7px; }
    .alur .tahap.lebar { flex: 3.4; }
    .alur .pca { width: 100%; display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px; margin-top: 7px; }
    .alur .pca .kotak { background: var(--card); }
    .alur .model { flex: 1; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; }
    .alur .model > div { display: flex; flex-direction: column; gap: 7px; }
    .alur .model .tebal { flex-grow: 0; min-height: 52px; }
    /* panah ke langkah berikutnya, digambar di celah antarkotak */
    .alur .langkah + .langkah::before, .alur .tahap + .tahap::before {
        content: ""; position: absolute; left: -31px; top: calc(50% - 9px); width: 24px; height: 18px; background: var(--panah);
        clip-path: polygon(0 34%, 52% 34%, 52% 0, 100% 50%, 52% 100%, 52% 66%, 0 66%);
    }
    .alur .tahap + .tahap::before { background: var(--w); left: -29px; }
    .alur .belok { position: relative; height: 36px; margin: 0 12% 0 12%; }
    .alur .belok::before {
        content: ""; position: absolute; inset: 4px 0 auto 0; height: 13px; border: solid var(--panah); border-width: 0 4px 4px 0;
    }
    .alur .belok::after {
        content: ""; position: absolute; left: -8px; top: 13px; width: 18px; height: 20px; background: var(--panah);
        clip-path: polygon(38% 0, 62% 0, 62% 45%, 100% 45%, 50% 100%, 0 45%, 38% 45%);
    }
    @media (max-width: 1050px) {  /* layar sempit: langkah berurutan ke bawah */
        .alur .baris { grid-template-columns: minmax(0, 1fr) !important; }
        .alur .praproses .isi { flex-direction: column; }
        .alur .langkah + .langkah::before, .alur .tahap + .tahap::before {
            left: calc(50% - 12px); top: -27px; transform: rotate(90deg);
        }
        .alur .belok { height: 34px; }
        .alur .belok::before { display: none; }
        .alur .belok::after { left: calc(50% - 9px); top: 7px; }
    }
    @media (max-width: 640px) {
        .alur .pca, .alur .model { grid-template-columns: 1fr 1fr; }
        .alur .kepala em { display: none; }
    }
    @media (min-width: 900px) {  /* tujuan dua kolom */
        .st-key-hal_intro .st-key-kartu_tujuan ul { display: grid; grid-template-columns: 1fr 1fr; gap: 0 40px; }
    }
    @media (min-width: 900px) {  /* tiga paragraf latar belakang berdampingan */
        .st-key-kartu_latar [data-testid="stMarkdownContainer"] {
            display: grid; grid-template-columns: repeat(3, 1fr); gap: 0 40px;
        }
        .st-key-kartu_latar [data-testid="stMarkdownContainer"] p { margin: 0; }
        .st-key-kartu_latar [data-testid="stMarkdownContainer"] p + p {
            border-left: 1px solid var(--tepi); padding-left: 40px; margin-left: -20px;
        }
    }
    @media (max-width: 640px) {
        .st-key-hal_intro .paddy-header { padding: 22px; }
        .st-key-hal_intro .paddy-header .judul { font-size: calc(var(--head-title) * .66); }
        .st-key-hal_intro .kartu-angka { grid-template-columns: 1fr 1fr; gap: 10px; }
    }

    /* Tab form turun ke baris berikutnya bila tidak muat, bukan digeser */
    .st-key-kartu_form [role="tablist"] { flex-wrap: wrap; row-gap: 4px; height: auto; }

    /* Simbol unduh di pojok kanan atas grafik; menu bawaan Plotly digeser ke kirinya */
    [class*="st-key-grafik_"] { position: relative; }
    [class*="st-key-grafik_"] > :has(iframe) {
        position: absolute; top: 14px; right: 14px; width: auto !important; z-index: 5;
    }
    [class*="st-key-grafik_"] iframe { display: block; width: 34px; height: 34px; }
    [class*="st-key-grafik_"] .modebar-container { transform: translateX(-46px); }
    """
    aturan += """
    /* Kartu yang sebaris dibuat sama tinggi */
    [data-testid="stColumn"]:has(> [data-testid="stVerticalBlock"] > * > [class*="st-key-kartu_"]:only-child)
        > [data-testid="stVerticalBlock"],
    [data-testid="stColumn"] > [data-testid="stVerticalBlock"]
        > :only-child:has(> [class*="st-key-kartu_"]),
    [data-testid="stColumn"] > [data-testid="stVerticalBlock"]
        > :only-child > [class*="st-key-kartu_"] { height: 100%; flex-grow: 1; }
    """
    if C["panel"] == "Gelap":
        semua = '[class*="st-key-kartu_"]'
        aturan = aturan.replace(":is(.st-key-kartu_form, .st-key-kartu_filter)", semua)
        aturan = aturan.replace(
            ".st-key-kartu_form, .st-key-kartu_filter {",
            '[class*="st-key-kartu_"], .stApp div[data-testid="stMetric"],'
            + ('.stApp div[data-testid="stPlotlyChart"],' if C["panel_grafik"] == "Gelap" else "")
            +
            '[class*="st-key-kotak_"] [data-testid="stAlertContainer"] {',
        )
        aturan += """
        .stApp [class*="st-key-kartu_"] :is(li, strong, .nama-var) { color: #FFFFFF; }
        .stApp [class*="st-key-kartu_"] li::marker { color: var(--neon); }
        [class*="st-key-kartu_"] .chip {
            background: color-mix(in srgb, var(--second) 28%, transparent); color: #FFFFFF;
            border: 1px solid var(--tepi);
        }
        [class*="st-key-kartu_"] .tabel { margin: 4px 0 0; box-shadow: none; border-radius: 12px; }
        [class*="st-key-kartu_"] :is(div.stDownloadButton, div.stButton) button:not([kind="primary"]) {
            background: color-mix(in srgb, var(--second) 30%, transparent); border-color: var(--neon);
        }
        .stApp [data-testid="stMetric"] :is([data-testid="stMetricLabel"], [data-testid="stMetricValue"]),
        .stApp [data-testid="stMetric"] p { color: #FFFFFF !important; }
        .stApp [class*="st-key-kotak_"] [data-testid="stAlertContainer"] {
            background:
                linear-gradient(115deg, transparent 45%, color-mix(in srgb, var(--primary) 62%, transparent) 78%, color-mix(in srgb, var(--second) 55%, transparent) 108%),
                var(--dark);
        }
        .stApp .st-key-kotak_batas [data-testid="stAlertContainer"] { border-top-color: var(--accent); }
        .stApp [class*="st-key-kotak_"] [data-testid="stAlertContainer"] * { color: #FFFFFF; }
        """
    if C["panel_grafik"] == "Terang":
        aturan += f"""
        .stApp div[data-testid="stPlotlyChart"] {{
            background: {GW("c_card")}; border: 1px solid {GW("c_border")}; border-top: 6px solid var(--second);
        }}
        """
    if C["nav"] == "Atas":  # menu atas menggantikan sidebar dan bilah bawaan Streamlit
        aturan += """
        section[data-testid="stSidebar"], header[data-testid="stHeader"] { display: none; }
        [data-testid="stMainBlockContainer"] { padding: 72px 30px 60px; }
        @media (max-width: 640px) { [data-testid="stMainBlockContainer"] { padding: 68px 14px 40px; } }
        """
    return impor + variabel + aturan + aturan_font + C["css"].replace("<", "")


st.markdown(f"<style>{buat_css()}</style>", unsafe_allow_html=True)


# =============================================================================
# BAGIAN 4. ALAT BANTU GRAFIK
# =============================================================================
def warna_cetak(teks_json):
    """Ganti warna panel grafik pada JSON menjadi warna untuk latar putih."""
    peta = {GW(k): C[k] for k in ("c_card", "c_dark", "c_text", "c_border", *WARNA_GRAFIK)}
    for k in WARNA_GRAFIK:  # batang redup hasil campuran dengan warna kartu
        for t in (0.38, 0.45):
            peta[campur(GW("c_card"), GW(k), t)] = campur(C["c_card"], C[k], t)
    peta = {a.upper(): b for a, b in peta.items()}
    return re.sub(r"#[0-9A-Fa-f]{6}\b", lambda m: peta.get(m[0].upper(), m[0]), teks_json)


def tombol_unduh(fig, nama_file=None):
    """Simbol unduh di pojok grafik dengan pilihan PNG atau JPG.

    Gambar dibuat di browser, berlatar putih agar siap dipakai di paper.
    """
    cetak = go.Figure(fig)
    cetak.update_layout(paper_bgcolor=GW("c_card"), plot_bgcolor=GW("c_card"))
    data = warna_cetak(cetak.to_json()).replace("</", "<\\/")
    nama = re.sub(r"[^A-Za-z0-9]+", "-", nama_file or fig.layout.title.text or "grafik").strip("-").lower()
    teks, latar = GW("c_dark"), GW("c_card")
    sorot, tepi = campur(latar, GW("c_primary"), 0.45), campur(latar, GW("c_second"), 0.5)
    kode = f"""
    <style>
      body {{ margin: 0; font: 14px Poppins, 'Segoe UI', sans-serif; overflow: hidden; }}
      button {{ font: inherit; color: {teks}; background: none; border: 0; cursor: pointer; }}
      button:focus-visible {{ outline: 2px solid {C["c_accent"]}; outline-offset: -2px; }}
      #buka {{ position: absolute; top: 0; right: 0; width: 34px; height: 34px; padding: 7px; border-radius: 9px; }}
      #buka:hover, #buka[aria-expanded=true] {{ background: {sorot}; }}
      #buka svg {{ display: block; width: 20px; height: 20px; }}
      #menu {{ position: absolute; top: 40px; right: 0; width: 146px; box-sizing: border-box; padding: 5px;
               background: {latar}; border: 1px solid {tepi}; border-radius: 12px; }}
      #menu button {{ display: block; width: 100%; padding: 7px 10px; text-align: left; border-radius: 8px; }}
      #menu button:hover {{ background: {sorot}; }}
      #ket {{ color: {teks}; padding: 0 10px; font-size: 12px; }}
      #ket:not(:empty) {{ padding: 5px 10px; }}
    </style>
    <button id="buka" title="Unduh grafik" aria-label="Unduh grafik" aria-haspopup="true" aria-expanded="false">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"
           stroke-linejoin="round"><path d="M12 4v11M7 10.5l5 5 5-5M5 20h14"/></svg>
    </button>
    <div id="menu" hidden>
      <button data-f="png">Unduh PNG</button><button data-f="jpeg">Unduh JPG</button>
      <div id="ket" role="status"></div>
    </div>
    <script>
      const fig = {data};
      const buka = document.getElementById("buka"), menu = document.getElementById("menu");
      const ket = document.getElementById("ket"), pilihan = [...menu.querySelectorAll("button")];
      const bingkai = window.frameElement;
      const atur = (tampil) => {{  // bingkai hanya membesar saat menu terbuka agar tidak menutupi grafik
        menu.hidden = !tampil; buka.setAttribute("aria-expanded", tampil);
        bingkai.style.width = tampil ? "150px" : "34px";
        bingkai.style.height = tampil ? (menu.offsetTop + menu.offsetHeight + 2) + "px" : "34px";
      }};
      const pesan = (t) => {{ ket.textContent = t; if (!menu.hidden) atur(true); }};
      buka.onclick = () => {{ pesan(""); atur(menu.hidden); }};
      window.addEventListener("blur", () => atur(false));
      document.addEventListener("keydown", e => {{ if (e.key === "Escape") {{ atur(false); buka.focus(); }} }});
      let pustaka;
      const muat = () => pustaka ??= new Promise((ok, gagal) => {{  // dimuat hanya saat pertama kali mengunduh
        const s = document.createElement("script");
        s.src = "https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js";
        s.onload = ok; s.onerror = () => {{ pustaka = null; gagal(); }};
        document.head.append(s);
      }});
      pilihan.forEach(b => b.onclick = async () => {{
        pilihan.forEach(t => t.disabled = true); pesan("Menyiapkan...");
        try {{
          await muat();
          const url = await Plotly.toImage(fig, {{format: b.dataset.f, width: 1000, height: fig.layout.height, scale: 3}});
          const a = document.createElement("a");
          a.href = url; a.download = "{nama}." + (b.dataset.f === "png" ? "png" : "jpg");
          document.body.append(a); a.click(); a.remove();
          pesan(""); atur(false);
        }} catch (e) {{ pesan("Gagal. Periksa internet, lalu coba lagi."); }}
        pilihan.forEach(t => t.disabled = false);
      }});
    </script>"""
    if hasattr(st, "iframe"):
        st.iframe(kode, width=34, height=34)
    else:  # Streamlit versi lama
        import streamlit.components.v1 as components

        components.html(kode, width=34, height=34)


def tampil(fig, wadah=st, key=None, tinggi=450, nama_file=None):
    font = FONT[C["font"]] or "Source Sans Pro"
    fig.update_layout(
        height=int((fig.layout.height or tinggi) * C["g_scale"] / 100),
        paper_bgcolor="rgba(0,0,0,0)",  # latar diambil dari kartu (CSS)
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=f"{font}, sans-serif", size=C["g_font"], color=GW("c_text")),
        title_font=dict(size=C["g_title"], color=GW("c_dark")),
        title_x=0,
        title_pad_l=20,
        title_xanchor="left",
        xaxis_title_font_size=C["g_font"],
        yaxis_title_font_size=C["g_font"],
        margin=dict(t=60, l=20, b=65, r=fig.layout.margin.r or 20),
    )
    fig.update_layout(
        hoverlabel=dict(bgcolor=C["c_primary"], bordercolor=C["c_accent"], font=dict(color=teks_di_atas(C["c_primary"]))),
        separators=".,",
    )
    try:  # sudut batang membulat (perlu plotly >= 5.19)
        fig.update_layout(barcornerradius=4)
    except ValueError:
        pass
    if not C["g_legend"]:
        fig.update_layout(showlegend=False)
    fig.update_xaxes(showgrid=C["g_grid"], gridcolor=GW("c_border"), zeroline=False, automargin=True)
    mendatar = any(t.type == "bar" and t.orientation == "h" for t in fig.data)
    fig.update_yaxes(showgrid=C["g_grid"] and not mendatar, gridcolor=GW("c_border"), zeroline=False, automargin=True)
    # tombol kamera bawaan disembunyikan: hasilnya PNG transparan dengan teks putih
    pengaturan = {"displaylogo": False, "modeBarButtonsToRemove": ["toImage"]}
    with wadah_bernama(f"grafik_{key}", wadah):
        st.plotly_chart(fig, theme=None, key=key, config=pengaturan, **LEBAR)
        tombol_unduh(fig, nama_file)


def warna_sorot(nilai, dasar):
    """Satu warna per batang: nilai tertinggi memakai warna aksen, sisanya warna dasar."""
    nilai = np.round(np.asarray(nilai, dtype=float), 6)  # nilai yang sama persis disorot bersama
    if not C["g_sorot"] or not len(nilai):
        return [dasar] * len(nilai)
    return [GW("c_accent") if v == nilai.max() else dasar for v in nilai]


def sorot_histogram(fig, nilai, n_bins, dasar):
    """Tetapkan batas batang histogram, lalu beri warna aksen pada batang tertinggi."""
    nilai = np.asarray(nilai, dtype=float)
    nilai = nilai[~np.isnan(nilai)]
    lo, hi = nilai.min(), nilai.max()
    kasar = (hi - lo) / n_bins if hi > lo else 1.0
    pangkat = 10.0 ** np.floor(np.log10(kasar))
    lebar = next(k * pangkat for k in (1, 2, 2.5, 5, 10) if k * pangkat >= kasar * 0.999)
    awal = np.floor(lo / lebar) * lebar
    n = int(np.floor((hi - awal) / lebar + 1e-9)) + 1
    ke = np.clip(np.floor((nilai - awal) / lebar + 1e-9).astype(int), 0, n - 1)
    jumlah = np.bincount(ke, minlength=n)
    fig.update_traces(
        autobinx=False,
        xbins=dict(start=awal, end=awal + n * lebar, size=lebar),
        marker=dict(color=warna_sorot(jumlah, dasar), line=dict(color=GW("c_card"), width=1)),
        selector=dict(type="histogram"),
    )


def plot_importance(names, values, title, color, fmt=",.0f", satuan="Rata-rata |SHAP| (Kg)", terbaik=False):
    names, values = list(names)[::-1], list(values)[::-1]
    if terbaik and C["g_sorot"]:  # evaluasi model: yang disorot model terbaik (paling atas)
        color = [color] * (len(names) - 1) + [GW("c_accent")]
    else:
        color = warna_sorot(values, color)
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
    rng = np.random.default_rng(42)
    fig = go.Figure()
    order = feat.iloc[::-1].reset_index(drop=True)
    op = C["g_opacity"] / 100
    for i, row in order.iterrows():
        x_raw, s = res["X"][row["kolom"]], res["shap"][row["kolom"]]
        y = i + rng.uniform(-0.28, 0.28, len(s))
        if isinstance(x_raw.dtype, pd.CategoricalDtype):
            marker = dict(size=C["g_point"], color=GW("c_neutral"), opacity=op)
        else:
            span = x_raw.max() - x_raw.min()
            marker = dict(
                size=C["g_point"],
                opacity=op,
                color=(x_raw - x_raw.min()) / (span if span > 0 else 1),
                colorscale=[[0, GW("c_low")], [1, GW("c_dark")]],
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
        ("Nilai rendah", GW("c_low")),
        ("Nilai tinggi", GW("c_dark")),
        ("Kategorikal", GW("c_neutral")),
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


def plot_waterfall(res, i, label_map, n_top, title):
    """Waterfall SHAP satu data: dari rata-rata prediksi (bawah) ke prediksi akhir (atas)."""
    s = res["shap"].iloc[i]
    urut = s.abs().sort_values(ascending=False).index
    utama, sisa = urut[:n_top], urut[n_top:]

    def isi(c):
        v = res["X"][c].iloc[i]
        return v if isinstance(v, str) else f"{v:,.6g}"

    nama = [f"{label_map.get(c, c)} = {isi(c)}" for c in utama]
    nilai = [float(s[c]) for c in utama]
    if len(sisa):
        nama.append(f"{len(sisa)} fitur lainnya")
        nilai.append(float(s[sisa].sum()))
    nama, nilai = nama[::-1], nilai[::-1]  # pengaruh terbesar di atas
    jalur = res["base"] + np.concatenate([[0], np.cumsum(nilai)])
    lo, hi = jalur.min(), jalur.max()
    ruang = max(hi - lo, 1) * 0.16  # tempat untuk angka di ujung batang
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            base=res["base"],
            x=nilai,
            y=nama,
            measure=["relative"] * len(nilai),
            text=[f"{v:+,.0f}" for v in nilai] if C["g_label"] else None,
            textposition="outside",
            cliponaxis=False,
            increasing_marker_color=GW("c_primary"),
            decreasing_marker_color=GW("c_negative"),
            connector_line=dict(color=GW("c_border"), width=1),
            customdata=jalur[1:],
            hovertemplate="%{y}<br>SHAP: %{text} Kg<br>Prediksi menjadi %{customdata:,.0f} Kg<extra></extra>"
            if C["g_label"]
            else "%{y}<br>Prediksi menjadi %{customdata:,.0f} Kg<extra></extra>",
        )
    )
    for x, teks, warna_garis, posisi in [
        (jalur[0], f"Rata-rata prediksi {jalur[0]:,.0f} Kg", GW("c_text"), -0.95),
        (jalur[-1], f"Prediksi {jalur[-1]:,.0f} Kg", GW("c_neutral"), len(nama) - 0.05),
    ]:
        fig.add_vline(x=x, line_color=warna_garis, line_width=1.5, line_dash="dot")
        fig.add_annotation(
            x=x, y=posisi, text=f"<b>{teks}</b>", showarrow=False, font_color=warna_garis,
            xanchor="left" if x < (lo + hi) / 2 else "right", xshift=6 if x < (lo + hi) / 2 else -6,
        )
    fig.update_layout(
        title=title,
        height=190 + 32 * len(nama),
        showlegend=False,
        waterfallgap=0.3,
        xaxis=dict(title="Prediksi panen (Kg)", range=[lo - ruang, hi + ruang]),
        yaxis_range=[-1.5, len(nama) + 0.4],
    )
    return fig


def kartu_angka(daftar):
    """Baris kartu bergradasi. daftar: [(angka, keterangan), ...]"""
    gaya = ["k-tua", "k-utama", "k-kedua", "k-aksen"]
    isi = "".join(
        f'<div class="{gaya[i % 4]}"><div class="angka">{html.escape(str(a))}</div>'
        f"<div>{html.escape(str(k))}</div></div>"
        for i, (a, k) in enumerate(daftar)
    )
    st.markdown(f'<div class="kartu-angka">{isi}</div>', unsafe_allow_html=True)


def format_sel(v, fmt=None):
    if pd.isna(v):
        return "–"
    if fmt:
        return format(v, fmt)
    teks = f"{v:,.4f}"
    return teks.rstrip("0").rstrip(".")


def tabel(df, batang=(), skala=None, fmt=None, nama=None, nomor=False, sorot_baris=None, tinggi=520, mentah=()):
    """Tabel bergaya panel gelap yang mengikuti tema.

    batang: kolom angka yang diberi garis nilai; skala: data acuan nilai maksimumnya.
    mentah: kolom yang isinya sudah berupa HTML aman.
    fmt: format angka per kolom; nama: judul kolom pengganti; sorot_baris: indeks baris yang ditonjolkan.
    """
    fmt, nama = fmt or {}, nama or {}
    skala = df if skala is None else skala
    angka = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    kanan = angka | {c for c in mentah if len(df) and 'class="nilai"' in str(df[c].iloc[0])}
    maks = {c: skala[c].abs().max() for c in batang if c in angka}
    kepala = "".join(
        f'<th class="{"n" if c in kanan else ""}">{html.escape(str(nama.get(c, c)))}</th>' for c in df.columns
    )
    if nomor:
        kepala = '<th class="n">No</th>' + kepala
    isi = []
    for i, (_, baris) in enumerate(df.iterrows()):
        sel = [f'<td class="n no">{i + 1}</td>'] if nomor else []
        for j, c in enumerate(df.columns):
            v = baris[c]
            if c in mentah:
                sel.append(f'<td class="bebas">{v}</td>')
            elif c in angka:
                garis = ""
                if maks.get(c, 0) > 0 and not pd.isna(v):
                    garis = f'<i style="width:calc((100% - 36px) * {min(abs(v) / maks[c], 1):.3f})"></i>'
                sel.append(f'<td class="n">{format_sel(v, fmt.get(c))}{garis}</td>')
            elif j == 0 and not nomor:
                sel.append(f'<td class="utama">{html.escape(str(v))}</td>')
            elif len(str(v)) <= 24:
                sel.append(f'<td><span class="tanda t-{html.escape(str(v)).lower()}">{html.escape(str(v))}</span></td>')
            else:
                sel.append(f"<td>{html.escape(str(v))}</td>")
        kelas = ' class="juara"' if sorot_baris == i else ""
        isi.append(f"<tr{kelas}>{''.join(sel)}</tr>")
    st.markdown(
        f'<div class="tabel" tabindex="0" style="max-height:{tinggi}px"><table><thead><tr>{kepala}</tr></thead>'
        f"<tbody>{''.join(isi)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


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

    ohe_pca = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if pca_cat_cols:
        tr_ohe = ohe_pca.fit_transform(X_train[pca_cat_cols])
        te_ohe = ohe_pca.transform(X_test[pca_cat_cols])
    else:
        tr_ohe, te_ohe = np.empty((len(X_train), 0)), np.empty((len(X_test), 0))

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
# BAGIAN 8. TRAINING 4 MODEL (7 SKENARIO) & LOAD HASIL NOTEBOOK
# =============================================================================
def baca_hasil_notebook():
    try:
        data = json.loads(FILE_HASIL.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


HASIL = baca_hasil_notebook()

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
            latent_dim=4, hidden1=32, hidden2=32, dropout=0.1, lr_feat=0.005, lr_gp=0.005, weight_decay=0.0001,
        ),
    },
    "TabM": {
        "baseline": dict(lr=2e-3, weight_decay=3e-4, batch_size=64, k=16, n_blocks=2, d_block=128),
        "tuned": dict(
            lr=0.001, weight_decay=0.0001, batch_size=128, k=32, n_blocks=3, d_block=256,
        ),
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
    mdl = TabDPTRegressor(device="cpu")
    mdl.fit(_pipe["X_train_pca_ohe"], _pipe["y_train"].to_numpy(dtype=np.float32))
    return mdl, np.asarray(mdl.predict(_pipe["X_test_pca_ohe"])).ravel()


def varian(model_name):
    return "baseline" if model_name.endswith("Baseline") else "tuned"


def prediksi_uji(model_name, pipe_res, lgbm_models):
    """Ambil prediksi data uji langsung dari hasil_notebook.json jika ada."""
    if HASIL.get("predictions") and model_name in HASIL["predictions"]:
        return np.asarray(HASIL["predictions"][model_name], dtype=float)
    if model_name in lgbm_models:
        return lgbm_models[model_name][1]
    if model_name.startswith("DKL"):
        return train_dkl_model(pipe_res, varian(model_name))[-1]
    if model_name.startswith("TabM"):
        return train_tabm_model(pipe_res, varian(model_name))[-1]
    return train_tabdpt_model(pipe_res)[-1]


def prepare_batch_input(in_df, pipe_res):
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
# BAGIAN 9. SHAP 2 TINGKAT (PCA -> FITUR ASLI)
# =============================================================================
N_LATAR = 10
SHAP_SETTING = {
    "LGBM": (30, "auto"),
    "DKL": (30, "auto"),
    "TabM": (30, "auto"),
    "TabDPT": (30, "auto"),
}
GRUP_LABEL = {
    "hectares": "Hectares",
    "pca_agronomi": "Agronomi (PCA)",
    "pca_air": "Hujan & irigasi (PCA)",
    "pca_suhu": "Suhu (PCA)",
    "pca_angin": "Kecepatan angin (PCA)",
    "pca_rh": "Kelembapan (PCA)",
}
GRUP_SKALA = ("Hectares", "Agronomi (PCA)")
COL_IMP, COL_HA = "Rata-rata |SHAP| (Kg)", "Setara per hektar (Kg/Ha)"


def get_feature_groups(pipe_res):
    groups = {}
    for name, _, cols in pipe_res["pca_transformer_num"].transformers_:
        if name in GRUP_LABEL:
            groups.update({c: GRUP_LABEL[name] for c in cols})
    groups.update({c: c.replace("_", " ") for c in pipe_res["pca_cat_cols"]})
    return groups


def siapkan_input_shap(model_name, pipe, lgbm_models):
    num_names, cat_cols = pipe["pca_num_names"], pipe["pca_cat_cols"]
    n_num = len(num_names)

    if model_name.startswith("DKL") or model_name == "TabDPT":
        ohe_names = pipe["ohe_pca"].get_feature_names_out(cat_cols).tolist() if cat_cols else []
        X_tr, X_te, names = pipe["X_train_pca_ohe"], pipe["X_test_pca_ohe"], num_names + ohe_names
        if model_name == "TabDPT":
            mdl, _ = train_tabdpt_model(pipe)

            def f(a):
                return mdl.predict(np.asarray(a, dtype=np.float32))

        else:
            mdl, _, y_scaler, _ = train_dkl_model(pipe, varian(model_name))

            def f(a):
                hasil = []
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    for x in torch.tensor(np.asarray(a, dtype=np.float32)).split(2048):
                        hasil.append(mdl(x.to(device)).mean.cpu().numpy())
                return y_scaler.inverse_transform(np.concatenate(hasil).reshape(-1, 1))

    else:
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


def pecah_shap_pc(shap_pc, skor, batas=0.1):
    """Pecah SHAP satu PC ke fitur asli memakai loading.

    skor[i, j] = loading_j x nilai terstandar fitur j pada data i, sehingga jumlah
    skor satu baris = nilai PC baris itu. Bagian tiap fitur = skor_j / nilai PC.
    Jumlah semua bagian selalu sama dengan SHAP PC.

    Jika skor positif dan negatif hampir saling menghapus (nilai PC mendekati 0),
    pembagian itu tidak stabil. Baris tersebut memakai |skor_j| / jumlah |skor|.
    """
    nilai_pc, total = skor.sum(axis=1), np.abs(skor).sum(axis=1)
    stabil = np.abs(nilai_pc) > batas * total
    porsi = np.full(skor.shape, 1.0 / skor.shape[1])  # hanya terpakai jika semua skor = 0
    ada = ~stabil & (total > 0)
    porsi[stabil] = skor[stabil] / nilai_pc[stabil, None]
    porsi[ada] = np.abs(skor[ada]) / total[ada, None]
    return shap_pc[:, None] * porsi, stabil


def urai_ke_fitur_asli(sv, names, pipe, X_asli):
    """SHAP PCA -> fitur asli. X_asli: nilai fitur asli untuk baris yang sama dengan sv."""
    asli = {"Hectares": sv[:, names.index("Hectares_scaled")].copy()}
    for c in pipe["pca_cat_cols"]:
        idx = [i for i, n in enumerate(names) if n == c or n.startswith(c + "_")]
        asli[c] = sv[:, idx].sum(axis=1)
    for name, pp, cols in pipe["pca_transformer_num"].transformers_:
        if name not in GRUP_LABEL or name == "hectares":
            continue
        z = np.asarray(pp[:-1].transform(X_asli[cols]))  # imputasi + standardisasi, tanpa PCA
        bagian = np.zeros_like(z)
        for k, loading in enumerate(pp.named_steps["pca"].components_):
            shap_pc = sv[:, names.index(f"{name}_PC{k + 1}")]
            bagian += pecah_shap_pc(shap_pc, z * loading)[0]
        asli.update({c: bagian[:, j] for j, c in enumerate(cols)})
    return pd.DataFrame(asli)


@st.cache_resource(show_spinner=False)
def compute_shap_original(model_name, _pipe, _lgbm_models):
    X_te_asli = _pipe["X_all"].loc[_pipe["y_test"].index]
    n_uji, nsamples = SHAP_SETTING[model_name.split()[0]]

    # Prioritas 1: ambil dari shap_all (semua model dari notebook)
    simpan = HASIL.get("shap_all", {}).get(model_name)
    # Prioritas 2: fallback ke shap_tabdpt jika modelnya TabDPT
    if not simpan and model_name == "TabDPT":
        simpan = HASIL.get("shap_tabdpt")

    if simpan and simpan["feature_names"][: len(_pipe["pca_num_names"])] != _pipe["pca_num_names"]:
        simpan = None

    if simpan:
        sv, names = np.asarray(simpan["values"], dtype=float), simpan["feature_names"]
        base = float(simpan["base"])
    else:
        X_tr, X_te, names, f = siapkan_input_shap(model_name, _pipe, _lgbm_models)
        np.random.seed(42)
        explainer = shap.KernelExplainer(f, shap.kmeans(X_tr, N_LATAR))
        sv = np.asarray(explainer.shap_values(X_te[:n_uji], nsamples=nsamples, silent=True))
        base = float(np.ravel(explainer.expected_value)[0])
    return {
        "shap": urai_ke_fitur_asli(sv, names, _pipe, X_te_asli.iloc[: len(sv)]),
        "X": X_te_asli.iloc[: len(sv)].reset_index(drop=True),
        "base": base,
        "n_bg": N_LATAR,
    }


def describe_direction(x, s):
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
    by_group = sv.T.groupby(lambda c: groups.get(c, "Lainnya")).sum().T
    return feat, by_group.abs().mean().sort_values(ascending=False)


# =============================================================================
# BAGIAN 10. SIAPKAN DATA & HASIL BENCHMARK
# =============================================================================
df_raw, df_clean, target_col = load_and_clean_data()
pipe_res = build_shared_pca_pipeline(df_clean, target_col)
lgbm_models = train_lgbm_models(pipe_res)

final_comparison = pd.DataFrame(
    [
        {"Model": "TabDPT", "RMSE": 1051.83, "MAE": 729.73, "R2": 0.9878},
        {"Model": "LGBM Tuned", "RMSE": 1064.26, "MAE": 745.73, "R2": 0.9875},
        {"Model": "TabM Baseline", "RMSE": 1074.82, "MAE": 787.47, "R2": 0.9872},
        {"Model": "TabM Tuned", "RMSE": 1075.08, "MAE": 796.72, "R2": 0.9872},
        {"Model": "LGBM Baseline", "RMSE": 1082.6, "MAE": 761.13, "R2": 0.987},
        {"Model": "DKL Tuned", "RMSE": 1120.01, "MAE": 829.83, "R2": 0.9861},
        {"Model": "DKL Baseline", "RMSE": 1243.57, "MAE": 944.1, "R2": 0.9829},
    ]
)
if HASIL.get("final_comparison"):
    final_comparison = pd.DataFrame(HASIL["final_comparison"])


def parameter_model(nama):
    """Parameter terbaik hasil tuning sebagai dict; None jika model tidak di-tuning."""
    return PARAM[nama.split()[0]]["tuned"] if nama.endswith("Tuned") else None


def kolom_parameter(nama, sebagai_html):
    param = parameter_model(nama)
    if param is None:
        teks = "Tanpa tuning (model siap pakai)" if nama == "TabDPT" else "Tanpa tuning (parameter awal)"
        return f'<span class="redup">{teks}</span>' if sebagai_html else teks
    if sebagai_html:
        return "".join(
            f'<span class="par">{html.escape(str(k))} = <b>{html.escape(str(v))}</b></span> ' for k, v in param.items()
        )
    return ", ".join(f"{k}={v}" for k, v in param.items())


def tabel_evaluasi(sebagai_html=False):
    """Tabel evaluasi dengan urutan kolom: Model, Best Parameter, lalu metrik."""
    hasil = final_comparison.sort_values("RMSE", ignore_index=True)
    hasil.insert(1, "Best Parameter", [kolom_parameter(m, sebagai_html) for m in hasil["Model"]])
    return hasil


IDX_MODEL = ALL_MODEL_NAMES.index(C["model_awal"])


# =============================================================================
# BAGIAN 11. HALAMAN 1 - EDA
# =============================================================================
def halaman_intro():
    with wadah_bernama("hal_intro"):  # tata letak ringkas, diatur di CSS
        isi_intro()


def html_alur():
    """Diagram alur analisis 9 langkah. Semua angka dihitung dari data dan pipeline."""
    n_bersih, n_latih, n_uji = len(df_clean), len(pipe_res["y_train"]), len(pipe_res["y_test"])
    n_kategori = len(pipe_res["pca_cat_cols"])
    pca = [
        (GRUP_LABEL[nama].replace(" (PCA)", ""), len(cols), pipa.named_steps["pca"].n_components_)
        for nama, pipa, cols in pipe_res["pca_transformer_num"].transformers_
        if nama in GRUP_LABEL and nama != "hectares"
    ]
    # gradasi sawah: hijau tua -> hijau -> menguning -> cokelat tanah
    d, p, k, a = C["c_dark"], C["c_primary"], C["c_second"], C["c_accent"]
    warna_langkah = [
        d, campur(d, p, 0.45), p, campur(p, k, 0.25), campur(p, k, 0.5), k, campur(k, a, 0.5), a, C["c_neutral"],
    ]

    def kotak(*isi, kelas=""):
        return "".join(f'<div class="kotak {kelas}">{teks}</div>' for teks in isi)

    def langkah(no, judul, isi, kelas="", catatan=""):
        w = warna_langkah[no - 1]
        return (
            f'<div class="langkah {kelas}" style="--w:{w};--tw:{teks_di_atas(w)}">'
            f'<div class="kepala"><b>{no}</b><span>{judul}</span><em>{catatan}</em></div>'
            f'<div class="isi">{isi}</div></div>'
        )

    def ikon(isi_svg, w):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80" fill="{campur(w, "#FFFFFF", 0.78)}" '
            f'stroke="{w}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round">{isi_svg}</svg>'
        )
        return f'<img alt="" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'

    tabung = (
        '<path d="M30 16v48c0 6 13 11 30 11s30-5 30-11V16"/><ellipse cx="60" cy="16" rx="30" ry="11"/>'
        '<path d="M30 32c0 6 13 11 30 11s30-5 30-11M30 48c0 6 13 11 30 11s30-5 30-11" fill="none"/>'
    )
    layar = (
        '<rect x="14" y="6" width="92" height="68" rx="6"/><path d="M14 20h92"/>'
        '<path d="M28 62V48M40 62V34M52 62V42" stroke-width="8" stroke-linecap="butt"/>'
        '<path d="M66 58l10-14 10 6 10-18" fill="none"/>'
    )
    baris_1 = (
        langkah(
            1, "Pengumpulan Data",
            ikon(tabung, warna_langkah[0])
            + kotak(f"UCI Paddy Dataset<br>{df_raw.shape[0]:,} baris, {df_raw.shape[1]} atribut"),
        )
        + langkah(
            2, "Eksplorasi Data",
            '<div class="dua">'
            + kotak("Tipe data", "Box plot", "Nilai hilang", "Duplikat", "Korelasi X dan Y", "Korelasi antar-X", "Pie chart", "Histogram")
            + "</div>",
        )
        + langkah(
            3, "Pembersihan Data",
            kotak(
                "Hapus Agriblock, Variety, Trash", f"Hapus {len(df_raw) - n_bersih:,} duplikat",
                f"{n_bersih:,} baris, {df_clean.shape[1] - 1} prediktor", "Target dalam Kg",
            ),
        )
        + langkah(
            4, "Pembagian Data",
            f'<div class="total">{n_bersih:,}</div><div class="cabang"></div><div class="dua">'
            + kotak(f"Latih (80%)<br>{n_latih:,} baris", f"Uji (20%)<br>{n_uji:,} baris")
            + "</div>",
        )
    )
    baris_2 = langkah(
        5, "Praproses",
        f'<div class="tahap">{kotak("One-hot encoding", "Penskalaan fitur")}</div>'
        f'<div class="tahap">{kotak("Diagnosis kolinearitas (VIF)")}</div>'
        '<div class="tahap lebar"><div class="kotak"><strong>Grouped PCA</strong><div class="pca">'
        + kotak(*[f"{html.escape(nama)}<br>{x} → {y}" for nama, x, y in pca])
        + "</div></div></div>"
        + '<div class="tahap">'
        + kotak(
            f"Luas lahan<br>+ {sum(y for *_, y in pca)} komponen<br>+ {n_kategori} prediktor kategorikal", kelas="tebal"
        )
        + "</div>",
        kelas="praproses", catatan="Dipelajari dari data latih",
    )
    model = [("LightGBM", "boosting"), ("DKL", "kernel, GP"), ("TabM", "neural net"), ("TabDPT", "foundation")]
    baris_3 = (
        langkah(
            6, "Pemodelan",
            '<div class="model">'
            + "".join(
                f'<div>{kotak(f"{nama}<br>({jenis})", kelas="tebal")}'
                + (kotak("Baseline") if nama == "TabDPT" else kotak("Baseline", "Tuned"))
                + "</div>"
                for nama, jenis in model
            )
            + "</div>",
        )
        + langkah(7, "Evaluasi", kotak("RMSE", "MAE", "R²"))
        + langkah(
            8, "SHAP Dua Tingkat",
            kotak("1. Kontribusi kelompok (PCA)", "2. Fitur asli")
            + f'<div class="dua">{kotak("Beeswarm", "Waterfall")}</div>',
        )
        + langkah(9, "Dashboard", ikon(layar, warna_langkah[8]) + kotak("Dashboard interaktif"))
    )
    return (
        f'<div class="alur"><div class="baris b1">{baris_1}</div><div class="belok"></div>'
        f'<div class="baris b2">{baris_2}</div><div class="belok"></div><div class="baris b3">{baris_3}</div></div>'
    )


def isi_intro():
    if C["head_show"]:
        ikon = f'<div class="ikon">{html.escape(C["head_icon"])}</div>' if C["head_icon"].strip() else ""
        lencana = f'<div class="lencana">{html.escape(T("lencana"))}</div>' if T("lencana").strip() else ""
        st.markdown(
            f'<div class="paddy-header">{ikon}<div>{lencana}'
            f'<div class="judul">{html.escape(T("judul"))}</div>'
            f'<div class="sub">{html.escape(T("subjudul"))}</div></div></div>',
            unsafe_allow_html=True,
        )
    terbaik = final_comparison.sort_values("R2", ascending=False).iloc[0]
    kartu_angka(
        [
            (f"{len(df_clean):,}", T("kpi_data")),
            (df_clean.shape[1] - 1, T("kpi_prediktor")),
            (4, T("kpi_model")),
            (f"{terbaik['R2']:.4f}", T("kpi_r2", model=terbaik["Model"])),
        ]
    )
    st.subheader(T("latar"))
    with wadah_bernama("kartu_latar"):
        st.markdown(T("latar_isi"))
    st.subheader(T("tujuan"))
    with wadah_bernama("kartu_tujuan"):
        st.markdown(T("tujuan_isi"))
    st.subheader(T("alur"))
    st.markdown(html_alur(), unsafe_allow_html=True)
    st.subheader(T("model_judul"))
    for i, (kol, (nama, isi)) in enumerate(zip(st.columns(4, gap="medium"), INFO_MODEL.items())):
        with kol, wadah_bernama(f"kartu_kedua_model_{i}"):
            st.markdown(f"**{nama}**\n\n{isi}")


INFO_MODEL = {
    "LightGBM": "Gabungan banyak pohon keputusan yang dibangun bertahap; tiap pohon memperbaiki kesalahan pohon sebelumnya.",
    "DKL": "Deep Kernel Learning: jaringan saraf meringkas variabel, lalu Gaussian Process membuat prediksi.",
    "TabM": "Jaringan saraf untuk data tabel yang meniru banyak model sekaligus dan merata-ratakan prediksinya.",
    "TabDPT": "Model yang sudah dilatih pada banyak data tabel, lalu memakai data latih sebagai contoh saat memprediksi.",
}

# Arti variabel: (pola nama kolom, penjelasan). Pola pertama yang cocok dipakai.
ARTI_VARIABEL = [
    (r"^hectares", "Luas lahan yang ditanami padi."),
    (r"^soil", "Jenis tanah pada lahan."),
    (r"^seedrate", "Jumlah benih yang dipakai."),
    (r"^lp_main", "Bahan untuk pengolahan lahan utama."),
    (r"^lp_nurs", "Bahan untuk pengolahan lahan persemaian."),
    (r"^nursery area", "Luas lahan persemaian. 1 cent sekitar 40,47 m²."),
    (r"^nursery$", "Cara persemaian bibit."),
    (r"^dap", "Pupuk DAP (diamonium fosfat) pada hari ke-20."),
    (r"^weed", "Herbisida thiobencarb untuk gulma pada hari ke-28."),
    (r"^urea", "Pupuk urea pada hari ke-40."),
    (r"^potas", "Pupuk kalium (potash) pada hari ke-50."),
    (r"^micro", "Pupuk unsur mikro pada hari ke-70."),
    (r"^pest", "Pestisida pada hari ke-60."),
    (r"rain", "Curah hujan pada periode {periode}."),
    (r"ai\(", "Air irigasi pada periode {periode}."),
    (r"^min temp", "Suhu minimum pada periode {periode}."),
    (r"^max temp", "Suhu maksimum pada periode {periode}."),
    (r"wind speed", "Kecepatan angin pada periode {periode}."),
    (r"wind direction", "Arah angin pada periode {periode}."),
    (r"humidity", "Kelembapan relatif udara pada periode {periode}."),
]


def arti_variabel(col):
    nama = col.lower()
    rentang = re.search(r"d(\d+)_d(\d+)", nama) or re.match(r"(\d+)_(\d+)d?", nama)
    if rentang:
        periode = f"hari ke-{rentang[1]} sampai ke-{rentang[2]}"
    else:
        awal = re.match(r"(\d+)d", nama)
        periode = f"{awal[1]} hari pertama" if awal else "tanam"
    arti = next((a for pola, a in ARTI_VARIABEL if re.search(pola, nama)), "Belum ada penjelasan.")
    return arti.replace("{periode}", periode)


def satuan_variabel(col):
    cocok = re.search(r"\(\s*(?:in\s+)?([^)]+?)\s*\)", col)
    return "hektar" if col == "Hectares" else (cocok[1] if cocok else None)


def kelompok_kamus():
    """Judul kelompok -> nama kolom asli, mengikuti kelompok fitur pada pipeline model."""
    nama_asli = {clean_col_name(c): c for c in df_clean.columns}
    hasil = {"Target": [target_col]}
    for name, _, cols in pipe_res["pca_transformer_num"].transformers_:
        if name in GRUP_LABEL:
            judul = "Luas lahan" if name == "hectares" else GRUP_LABEL[name].replace(" (PCA)", "")
            hasil[judul] = [nama_asli[c] for c in cols]
    hasil["Kategorikal"] = [nama_asli[c] for c in pipe_res["pca_cat_cols"]]
    return hasil


def halaman_kamus():
    st.subheader(T("kamus"))
    st.markdown(T("kamus_ket"))
    for grup, daftar in kelompok_kamus().items():
        st.markdown(f'<div class="pita">{html.escape(grup)}</div>', unsafe_allow_html=True)
        for awal in range(0, len(daftar), 3):
            for kol, col in zip(st.columns(3, gap="medium"), daftar[awal : awal + 3]):
                kategorik = isinstance(df_clean[col].dtype, pd.CategoricalDtype)
                jenis = "kartu_" if kategorik else "kartu_kedua_"
                with kol, wadah_bernama(jenis + "var_" + clean_col_name(col)):
                    satuan = satuan_variabel(col)
                    chip = f'<span class="chip">{"Kategorik" if kategorik else "Numerik"}</span>'
                    if satuan:
                        chip += f'<span class="chip">Satuan: {html.escape(satuan)}</span>'
                    st.markdown(
                        f'<div class="nama-var">{html.escape(col)}</div>{chip}', unsafe_allow_html=True
                    )
                    st.markdown("Total hasil panen padi." if col == target_col else arti_variabel(col))
                    if kategorik:
                        hitung = df_clean[col].value_counts()
                        hitung = hitung[hitung > 0]
                        tabel(
                            pd.DataFrame(
                                {
                                    "Kategori": hitung.index.astype(str),
                                    "Jumlah": hitung.values,
                                    "% data": hitung.values / len(df_clean),
                                }
                            ),
                            batang=["% data"],
                            fmt={"Jumlah": ",", "% data": ".1%"},
                        )
                    else:
                        v = df_clean[col]
                        st.caption(
                            f"Rentang {v.min():,.6g} sampai {v.max():,.6g}, "
                            f"rata-rata {v.mean():,.1f}, median {v.median():,.6g}."
                        )


def halaman_dashboard():
    st.subheader(T("dash"))
    num_cols = df_clean.select_dtypes(include="number").columns.tolist()
    cat_cols = df_clean.select_dtypes(include="category").columns.tolist()
    data = df_clean
    with wadah_bernama("kartu_filter"):
        k = st.columns(3, gap="medium")
        v_num = k[0].selectbox("Variabel numerik:", num_cols, index=num_cols.index(target_col), key="f_num")
        bins = k[1].slider("Jumlah bins:", 5, 100, C["g_bins"], key="f_bins")
        v_cat = k[2].selectbox(T("pilih_kat") or "Variabel kategorik:", cat_cols, key="f_cat")
        k = st.columns(3, gap="medium")
        tanah = "Soil Types" if "Soil Types" in cat_cols else cat_cols[0]
        saring = k[0].selectbox(
            f"Filter {tanah}:", ["Semua"] + df_clean[tanah].cat.categories.tolist(), key="f_saring"
        )
        v_x = k[1].selectbox("Grafik sebar, sumbu X:", num_cols, key="f_x")
        v_y = k[2].selectbox("Grafik sebar, sumbu Y:", num_cols, index=num_cols.index(target_col), key="f_y")
    if saring != "Semua":
        data = df_clean[df_clean[tanah] == saring]

    if C["s_kpi"]:
        kartu_angka(
            [
                (f"{len(data):,}", T("kpi_jumlah")),
                (f"{data[target_col].mean():,.0f}", T("kpi_rata")),
                (f"{data['Hectares'].mean():,.2f}", T("kpi_luas")),
                (f"{(data[target_col] / data['Hectares']).mean():,.0f}", T("kpi_perha")),
            ]
        )

    if C["s_dist"]:
        kiri, kanan = st.columns([2, 3], gap="medium")
        hitung = data[v_cat].value_counts()
        hitung = hitung[hitung > 0]
        judul = T("g_komposisi", fitur=v_cat)
        if len(hitung) <= 5:
            irisan = [GW(w) for w in ("c_primary", "c_second", "c_neutral", "c_low")]
            if C["g_sorot"]:  # kategori terbanyak (urutan pertama) memakai warna aksen
                irisan = [GW("c_accent")] + irisan
            fig = go.Figure(
                go.Pie(
                    labels=hitung.index.astype(str),
                    values=hitung.values,
                    hole=0.55,
                    sort=False,
                    texttemplate="<b>%{label}</b><br>%{value:,}<br>%{percent}",
                    textfont=dict(color=[teks_di_atas(w) for w in irisan], size=C["g_font"] + 1),
                    marker=dict(
                        colors=irisan,
                        line=dict(color=GW("c_card"), width=3),
                    ),
                )
            )
            fig.update_layout(title=judul, legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        else:
            fig = plot_importance(hitung.index.astype(str), hitung.values, judul, GW("c_primary"), ",.0f", "Jumlah data")
            fig.update_layout(height=450)
        tampil(fig, kiri, key="dash_komposisi")

        fig = px.histogram(
            data,
            x=v_num,
            nbins=bins,
            marginal=None if C["g_marginal"] == "tidak ada" else C["g_marginal"],
            title=T("g_hist", target=v_num),
            color_discrete_sequence=[warna("w_hist")],
        )
        rata = data[v_num].mean()
        sorot_histogram(fig, data[v_num], bins, warna("w_hist"))
        fig.add_vline(
            x=rata, line_color=GW("c_neutral"), line_width=2, row=1, col=1,
            annotation_text=f"Rata-rata {rata:,.1f}", annotation_position="top right",
        )
        fig.update_yaxes(title_text="Jumlah data", row=1, col=1)
        tampil(fig, kanan, key="dash_hist")

    kiri, kanan = st.columns(2, gap="medium")
    if C["s_dist"]:
        median = data.groupby(v_cat, observed=True)[v_num].median()
        buat = px.box if C["g_kategori"] == "Box" else px.violin
        fig = buat(
            data,
            x=v_cat,
            y=v_num,
            color=v_cat,
            title=T("g_box", target=v_num, fitur=v_cat),
            # kategori dengan median tertinggi disorot warna aksen
            color_discrete_map={
                k: GW("c_accent") if k == median.idxmax() else GW("c_primary") for k in median.index
            },
        )
        fig.update_layout(showlegend=False)
        tampil(fig, kiri, key="dash_box")
        kiri.caption(f"Warna aksen: median tertinggi ({median.idxmax()}, {median.max():,.1f}).")
    if C["s_sebar"]:
        fig = go.Figure(
            go.Scattergl(
                x=data[v_x],
                y=data[v_y],
                mode="markers",
                marker=dict(size=C["g_point"], opacity=C["g_opacity"] / 100, color=warna("w_scatter")),
                hovertemplate=f"{v_x}: %{{x:,}}<br>{v_y}: %{{y:,}}<extra></extra>",
            )
        )
        fig.update_layout(title=T("g_sebar", fitur=v_x, target=v_y), xaxis_title=v_x, yaxis_title=v_y)
        tampil(fig, kanan, key="dash_sebar")
        kanan.caption(f"Korelasi Pearson: {data[v_x].corr(data[v_y]):.3f}." if v_x != v_y else "Pilih dua variabel yang berbeda.")


def halaman_eda():
    if C["s_pratinjau"]:
        st.subheader(T("pratinjau"))
        pratinjau = df_clean.head(C["n_rows"])
        tabel(pratinjau, batang=pratinjau.columns, skala=df_clean, nomor=True)

    if C["s_uji"]:
        st.subheader(T("uji"))
        tabel(compute_cat_stats(df_clean, target_col), batang=["Eta-squared"])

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
            color_continuous_scale=[GW("c_negative"), GW("c_border"), GW("c_primary")],
            labels={"x": "Korelasi Pearson", "y": "Fitur", "color": "r"},
            title=T("g_corr", target=target_col),
        )
        fig.update_layout(coloraxis_showscale=False, yaxis_title=None)
        if C["g_sorot"]:  # korelasi tertinggi disorot; sisanya tetap gradasi negatif-positif
            skala = lambda r: campur(GW("c_border"), GW("c_primary" if r >= 0 else "c_negative"), 0.25 + 0.75 * abs(r))
            tinggi = corr.round(6) == corr.round(6).max()
            fig.update_traces(marker_color=[GW("c_accent") if t else skala(r) for r, t in zip(corr, tinggi)])
        tampil(fig, key="eda_corr", tinggi=140 + 24 * len(corr))

    if C["s_loading"]:
        st.subheader(T("loading"))
        pilihan_pca = {
            GRUP_LABEL[name].replace(" (PCA)", ""): (pipa.named_steps["pca"], cols)
            for name, pipa, cols in pipe_res["pca_transformer_num"].transformers_
            if name in GRUP_LABEL and name != "hectares"
        }
        with wadah_bernama("kartu_pilih_loading"):
            grup = st.selectbox(T("loading_pilih"), list(pilihan_pca), key="loading_grup")
        pca, cols = pilihan_pca[grup]
        nama_asli = {clean_col_name(c): c for c in df_clean.columns}
        porsi = pca.explained_variance_ratio_ * 100
        kolom_pc = [f"PC{k + 1} ({v:.1f}%)" for k, v in enumerate(porsi)]
        loading = pd.DataFrame(pca.components_.T, columns=kolom_pc)
        loading.insert(0, "Fitur Asli", [nama_asli[c] for c in cols])
        tabel(loading, batang=kolom_pc, fmt=dict.fromkeys(kolom_pc, ".4f"))
        st.caption(
            f"Persentase di judul kolom adalah explained variance tiap PC. {len(porsi)} PC pada kelompok "
            f"{grup} menjelaskan total {porsi.sum():.1f}% variansi. Makin besar nilai mutlak loading, "
            "makin besar peran fitur itu pada PC tersebut."
        )


def tabel_riwayat():
    """Baris = variabel (x lalu y), kolom = Simulasi 1, Simulasi 2, dan seterusnya."""
    riwayat = st.session_state.get("riwayat_sim", [])
    hasil = pd.DataFrame({"Variabel": list(riwayat[0])})
    for i, catatan in enumerate(riwayat, start=1):
        hasil[f"Simulasi {i}"] = pd.Series([catatan[v] for v in hasil["Variabel"]], dtype=object)
    return hasil


def ke_excel(df, lembar):
    """Isi file .xlsx, atau None jika openpyxl belum terpasang."""
    try:
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        return None
    memori = io.BytesIO()
    with pd.ExcelWriter(memori, engine="openpyxl") as penulis:
        df.to_excel(penulis, sheet_name=lembar, index=False)
        ws = penulis.sheets[lembar]
        ws.freeze_panes = "B2"
        for sel in ws[1]:
            sel.font = Font(bold=True, color="FFFFFF")
            sel.fill = PatternFill("solid", fgColor=C["c_primary"].lstrip("#"))
        for sel in ws[ws.max_row]:
            sel.font = Font(bold=True)
        for i in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(i)].width = 36 if i == 1 else 16
    return memori.getvalue()


def _hapus_simulasi(semua):
    riwayat = st.session_state.get("riwayat_sim", [])
    if semua:
        riwayat.clear()
    elif riwayat:
        riwayat.pop()


def halaman_export():
    st.subheader(T("ekspor"))
    st.markdown(T("ekspor_ket"))
    berkas = [
        ("Data bersih", f"{len(df_clean):,} baris setelah pembersihan.", df_clean, "data_bersih.csv"),
        ("Evaluasi model", "Best parameter, RMSE, MAE, dan R² untuk tujuh skenario.", tabel_evaluasi(), "evaluasi_model.csv"),
        ("Uji statistik", "ANOVA, Kruskal-Wallis, dan eta-squared.", compute_cat_stats(df_clean, target_col), "uji_statistik.csv"),
    ]
    for i, (kol, (nama, ket, data, file)) in enumerate(zip(st.columns(3, gap="medium"), berkas)):
        with kol, wadah_bernama(f"kartu_ekspor_{i}"):
            st.markdown(f"**{nama}**\n\n{ket}")
            st.download_button(
                ":material/download: Unduh CSV", data.to_csv(index=False).encode("utf-8-sig"),
                file, "text/csv", key=f"btn_ekspor_{i}",
            )

    st.subheader(T("ekspor_sim"))
    if not st.session_state.get("riwayat_sim"):
        with wadah_bernama("kartu_sim_kosong"):
            st.markdown(T("ekspor_sim_kosong"))
        return
    data = tabel_riwayat()
    with wadah_bernama("kartu_sim_unduh"):
        st.markdown(f"**{data.shape[1] - 1} simulasi tersimpan.** {T('ekspor_sim_ket')}")
        tombol = st.columns(4)
        excel = ke_excel(data, "Simulasi")
        if excel:
            tombol[0].download_button(
                ":material/table_view: Unduh Excel", excel, "hasil_simulasi.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="btn_sim_xlsx",
            )
        tombol[1].download_button(
            ":material/download: Unduh CSV", data.to_csv(index=False).encode("utf-8-sig"),
            "hasil_simulasi.csv", "text/csv", key="btn_sim_csv",
        )
        tombol[2].button(
            ":material/undo: Hapus terakhir", on_click=_hapus_simulasi, args=(False,), key="btn_sim_pop"
        )
        tombol[3].button(
            ":material/delete: Hapus semua", on_click=_hapus_simulasi, args=(True,), key="btn_sim_clear"
        )
    kolom_sim = [c for c in data.columns if c != "Variabel"]
    tampilan = data.copy()
    for c in kolom_sim:
        tampilan[c] = [
            f'<span class="nilai">{html.escape(v if isinstance(v, str) else format_sel(v))}</span>' for v in data[c]
        ]
    tabel(tampilan, mentah=kolom_sim, sorot_baris=len(data) - 1, tinggi=640)


# =============================================================================
# BAGIAN 12. HALAMAN 2 - MODEL & EVALUASI
# =============================================================================
def halaman_model():
    if C["s_juara"]:
        kartu = []
        for m, naik, fmt in [("RMSE", True, ",.0f"), ("MAE", True, ",.0f"), ("R2", False, ".4f")]:
            juara = final_comparison.sort_values(m, ascending=naik).iloc[0]
            satuan = "" if m == "R2" else " Kg"
            kartu.append((juara["Model"], f"{T('juara_' + m.lower())} ({juara[m]:{fmt}}{satuan})"))
        kartu_angka(kartu)

    if C["s_banding"]:
        st.subheader(T("banding"))
        tabel(
            tabel_evaluasi(sebagai_html=True),
            mentah=["Best Parameter"],
            batang=["RMSE", "MAE"],
            fmt={"RMSE": ",.2f", "MAE": ",.2f", "R2": ".4f"},
            nama={"RMSE": "RMSE (Kg)", "MAE": "MAE (Kg)", "R2": "R²"},
            sorot_baris=0,
        )

    if C["s_metrik"]:
        for kol, (m, naik, fmt) in zip(
            st.columns(3), [("RMSE", True, ",.0f"), ("MAE", True, ",.0f"), ("R2", False, ".4f")]
        ):
            d = final_comparison.sort_values(m, ascending=naik)
            kunci = m.lower()
            fig = plot_importance(d["Model"], d[m], T("g_" + kunci), warna("w_" + kunci), fmt, "R²" if m == "R2" else f"{m} (Kg)", terbaik=True)
            tampil(fig, kol, key=f"cmp_{kunci}")

    if not C["s_diag"]:
        return
    st.subheader(T("diag"))
    with wadah_bernama("kartu_pilih_diag"):
        nama = st.selectbox(T("diag_pilih"), ALL_MODEL_NAMES, index=IDX_MODEL, key="diag_mdl")
        st.caption(T("diag_ket"))
    if not st.button(T("diag_tombol", model=nama), key="btn_diag"):
        return

    y_true = (
        np.asarray(HASIL["y_test"], dtype=float)
        if HASIL.get("y_test")
        else pipe_res["y_test"].values
    )
    with st.spinner(f"Menjalankan evaluasi {nama}..."):
        y_pred = prediksi_uji(nama, pipe_res, lgbm_models)

    label_src = "Notebook" if (HASIL.get("predictions") and nama in HASIL["predictions"]) else "Live Run"
    kartu_angka(
        [
            (f"{np.sqrt(mean_squared_error(y_true, y_pred)):,.2f} Kg", f"RMSE ({label_src})"),
            (f"{mean_absolute_error(y_true, y_pred):,.2f} Kg", f"MAE ({label_src})"),
            (f"{r2_score(y_true, y_pred):.4f}", f"R² ({label_src})"),
        ]
    )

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
    sorot_histogram(fig, y_true - y_pred, C["g_bins"], warna("w_resid"))
    fig.update_yaxes(title_text="Jumlah data")
    tampil(fig, kanan, key="diag_resid")


# =============================================================================
# BAGIAN 13. HALAMAN 3 - INTERPRETASI SHAP
# =============================================================================
def halaman_shap():
    st.subheader(T("shap"))
    st.markdown(T("shap_intro"))
    with wadah_bernama("kartu_pilih_shap"):
        nama = st.selectbox(T("shap_pilih"), ALL_MODEL_NAMES, index=IDX_MODEL, key="shap_mdl")

    siap = st.session_state.setdefault("shap_ready", set())
    sudah_ada_json = bool(HASIL.get("shap_all", {}).get(nama)) or (
        nama == "TabDPT" and bool(HASIL.get("shap_tabdpt"))
    )
    if nama not in lgbm_models and nama not in siap and not sudah_ada_json:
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
        kartu_angka(
            [
                (grp.index[0].split(" (")[0], f"{T('shap_kpi1')} (±{grp.iloc[0]:,.0f} Kg)"),
                (grp.index[1].split(" (")[0], f"{T('shap_kpi2')} (±{grp.iloc[1]:,.0f} Kg)"),
                (other.loc[0, "Fitur"], f"{T('shap_kpi3')} (±{other.loc[0, COL_IMP]:,.0f} Kg)"),
            ]
        )

    if C["s_shap_grup"]:
        st.subheader(T("shap_grup"))
        tampil(
            plot_importance(grp.index, grp.values, T("g_grup", model=nama), warna("w_shap")),
            key="shap_grp",
        )

    if C["s_shap_fitur"]:
        st.subheader(T("shap_fitur"))
        bagian = ["semua prediktor", "di luar skala lahan"]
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
                    nama_file=f"importance {nama} {bagian[i]}",
                )
                tampil(plot_beeswarm(res, top, T("g_bee")), b, key=f"shap_bee_{i}", nama_file=f"beeswarm {nama} {bagian[i]}")

    if C["s_shap_air"]:
        st.subheader(T("shap_air"))
        st.markdown(T("shap_air_ket"))
        aktual = pipe_res["y_test"].to_numpy()
        prediksi = res["base"] + res["shap"].sum(axis=1)
        with wadah_bernama("kartu_pilih_air"):
            i = st.selectbox(
                T("shap_air_pilih"),
                range(len(res["X"])),
                format_func=lambda k: f"Data uji ke-{k + 1} ({res['X']['Hectares'].iloc[k]:g} hektar)",
                key="shap_air_idx",
            )
        tampil(plot_waterfall(res, i, label_map, C["n_top"], T("g_air", nomor=i + 1, model=nama)), key="shap_air_fig")
        st.caption(
            f"Hijau menaikkan prediksi, merah menurunkan. Prediksi {prediksi.iloc[i]:,.0f} Kg, "
            f"panen aktual {aktual[i]:,.0f} Kg (selisih {abs(prediksi.iloc[i] - aktual[i]):,.0f} Kg)."
        )

    if C["s_shap_inter"]:
        st.subheader(T("shap_inter"))
        tulis_interpretasi(nama, feat, other, kg_skala, grp_other, groups, is_scale)

    if C["s_shap_telusur"]:
        st.subheader(T("shap_telusur"))
        opsi = feat.loc[feat[COL_IMP] > 1e-6, "Fitur"].tolist()
        awal = opsi.index(other.loc[0, "Fitur"]) if other.loc[0, "Fitur"] in opsi else 0
        with wadah_bernama("kartu_pilih_fitur"):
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
            tabel(
                feat.drop(columns="kolom"), batang=[COL_IMP, COL_HA], fmt={COL_IMP: ",.1f", COL_HA: ",.1f"}
            )
    st.caption(
        f"Metode: Kernel SHAP pada {len(res['X'])} data uji, {res['n_bg']} data latar k-means dari "
        f"data latih; SHAP komponen PCA diurai ke fitur asli memakai loading × nilai terstandar. Rata-rata prediksi (nilai dasar): {res['base']:,.0f} Kg."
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
    loading_agro = pipe_res["loadings_agro"]["Loading PC1"].abs()
    catatan_kembar = ""
    if loading_agro.max() - loading_agro.min() < 1e-3:
        catatan_kembar = (
            f"- **SHAP {len(loading_agro)} input pertanian sama besar** karena nilainya selalu sebanding "
            f"satu sama lain (loading semuanya {loading_agro.iloc[0]:.3f}). Data ini tidak bisa menunjukkan "
            f"input mana yang lebih penting.\n"
        )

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
    wadah_bernama("kotak_temuan").success(f"{pembuka}\n\n**Di luar skala lahan, lima prediktor terpenting:**\n\n{daftar}")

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
    wadah_bernama("kotak_batas").warning(
        f"**Batas pembacaan**\n\n"
        f"- **Luas lahan dan input pertanian sulit dipisahkan.** Korelasi terendah input dengan "
        f"Hectares: {scale_corr:.3f}. Urutan di dalam kelompok ini (tertinggi: "
        f"{feat[is_scale].iloc[0]['Fitur']}) tidak membuktikan bahwa menambah pupuk per hektar "
        f"menaikkan panen.\n"
        f"{catatan_kembar}"
        f"- **Cuaca hanya punya {n_env} kombinasi unik** dari {len(X_all):,} baris, sehingga "
        f"peringkat antarfitur cuaca bersifat indikatif.\n"
        f"- **Ukuran efek.** {efek}\n"
        f"- SHAP menjelaskan **cara model memprediksi**, bukan hubungan sebab-akibat."
    )


# =============================================================================
# BAGIAN 14. HALAMAN 4 - SIMULASI PREDIKSI
# =============================================================================
IKON_KELOMPOK = {  # ikon tab form; nama kelompoknya sama dengan Kamus Variabel
    "Luas lahan": "landscape",
    "Agronomi": "compost",
    "Hujan & irigasi": "water_drop",
    "Suhu": "device_thermostat",
    "Kecepatan angin": "air",
    "Kelembapan": "humidity_percentage",
    "Kategorikal": "category",
}


def batas_numerik(col):
    """Batas isian dari data bersih: (minimum, maksimum, langkah tombol +/-)."""
    nilai = np.sort(df_clean[col].dropna().unique())
    langkah = float(np.diff(nilai).min()) if len(nilai) > 1 else 1.0
    return float(nilai[0]), float(nilai[-1]), round(langkah, 4)


def jaga_batas(kunci, lo, hi):
    """Dipanggil saat isian berubah: nilai di luar batas diubah ke batas terdekat.

    min_value/max_value bawaan Streamlit tidak dipakai karena angka yang ditolak tetap
    tampil di kotak, sementara prediksi diam-diam memakai nilai sebelumnya.
    """
    nilai = st.session_state[kunci]
    st.session_state.pop(f"pesan_{kunci}", None)
    if nilai is not None and not lo <= nilai <= hi:
        st.session_state[kunci] = min(max(nilai, lo), hi)
        st.session_state[f"pesan_{kunci}"] = f"{nilai:,.6g} di luar batas, diubah ke {st.session_state[kunci]:,.6g}"


def input_tak_sebanding(masukan):
    """Input pertanian yang takaran per hektarnya di luar takaran pada data."""
    hektar, hasil = masukan["Hectares"], []
    agronomi = pipe_res["loadings_agro"]["Fitur Asli"].tolist()
    for col in df_clean.columns:
        cl = clean_col_name(col)
        if cl not in agronomi:
            continue
        per_ha = df_clean[col] / df_clean["Hectares"]
        lo, hi = per_ha.min() * hektar, per_ha.max() * hektar
        if not lo - 0.011 <= masukan[cl] <= hi + 0.011:  # toleransi pembulatan 2 desimal
            seharusnya = f"{lo:,.6g}" if hi - lo < 0.011 else f"{lo:,.6g} sampai {hi:,.6g}"
            hasil.append(f"{col}: diisi {masukan[cl]:,.6g}, pada data {seharusnya}")
    return hasil


def tampil_hasil_simulasi(nama, y_hat, hektar):
    """Kartu hasil: total Kg, setara Kg/Ha, dan posisinya terhadap data yang ada."""
    panen = df_clean[target_col].dropna()
    beda = (y_hat / panen.mean() - 1) * 100
    rinci = (
        f"<div>Dibanding rata-rata data<b>{abs(beda):,.0f}% lebih {'tinggi' if beda >= 0 else 'rendah'}</b></div>"
        f"<div>Lebih tinggi dari<b>{(panen < y_hat).mean() * 100:,.0f}% data panen</b></div>"
    )
    if hektar > 0:
        rinci = f"<div>Setara per hektar<b>{y_hat / hektar:,.0f} Kg/Ha</b></div>" + rinci
    st.markdown(
        f'<div class="hasil"><div>{html.escape(T("sim_hasil", model=nama))}'
        f'<div class="angka">{y_hat:,.0f} <small>Kg</small></div></div>'
        f'<div class="rinci">{rinci}</div></div>',
        unsafe_allow_html=True,
    )
    fig = px.histogram(
        x=panen,
        nbins=C["g_bins"],
        labels={"x": target_col},
        title=T("g_posisi"),
        color_discrete_sequence=[campur(GW("c_card"), warna("w_hist"), 0.45)],
    )
    sorot_histogram(fig, panen, C["g_bins"], campur(GW("c_card"), warna("w_hist"), 0.45))
    fig.add_vline(
        x=y_hat, line_color=GW("c_dark"), line_width=3,
        annotation_text=f"Prediksi {y_hat:,.0f} Kg",
        annotation_position="top left" if y_hat > panen.median() else "top right",
    )
    fig.update_yaxes(title_text="Jumlah data")
    tampil(fig, key="sim_posisi", tinggi=320)


def halaman_simulasi():
    st.subheader(T("sim"))
    masukan = {}
    with wadah_bernama("kartu_form"):
        st.markdown(f"**{T('sim_1')}**")
        nama = st.selectbox("Model (Pipeline Grouped PCA):", ALL_MODEL_NAMES, index=IDX_MODEL, key="pred_mdl")

        st.markdown(f"**{T('sim_2')}**")
        st.caption(T("sim_ket"))
        kelompok = {k: isi for k, isi in kelompok_kamus().items() if k != "Target"}
        judul_tab = [f":material/{IKON_KELOMPOK.get(k, 'category')}: {k}" for k in kelompok]
        # Streamlit menghapus isian saat pindah menu, jadi salinannya disimpan sendiri
        isian = st.session_state.setdefault("isian_sim", {})
        for tab, daftar in zip(st.tabs(judul_tab), kelompok.values()):
            kolom = tab.columns(C["n_cols"])
            for i, col in enumerate(daftar):
                cl = clean_col_name(col)
                kunci = f"inp_{cl}"
                if kunci not in st.session_state and isian.get(cl) is not None:
                    st.session_state[kunci] = isian[cl]
                    st.session_state.pop(f"pesan_{kunci}", None)
                with kolom[i % C["n_cols"]]:
                    if isinstance(df_clean[col].dtype, pd.CategoricalDtype):
                        opsi = df_clean[col].cat.categories.tolist()
                        masukan[cl] = st.selectbox(col, opsi, index=None, placeholder="Pilih kategori", key=kunci)
                    else:
                        lo, hi, langkah = batas_numerik(col)
                        masukan[cl] = st.number_input(
                            col, value=None, step=langkah, placeholder="Isi angka", key=kunci,
                            on_change=jaga_batas, args=(kunci, lo, hi),
                        )
                        pesan = st.session_state.get(f"pesan_{kunci}")
                        st.caption(f"Batas: {lo:,.6g} sampai {hi:,.6g}" + (f". **:orange[{pesan}]**" if pesan else ""))
        isian.update(masukan)
        kosong = {k: [c for c in isi if masukan[clean_col_name(c)] is None] for k, isi in kelompok.items()}
        kosong = {k: isi for k, isi in kosong.items() if isi}
        n_kosong = sum(map(len, kosong.values()))

        st.markdown(f"**{T('sim_3')}**")
        status = f"Terisi {len(masukan) - n_kosong} dari {len(masukan)} variabel."
        if kosong:
            status += " Belum lengkap: " + ", ".join(f"{k} ({len(isi)})" for k, isi in kosong.items()) + "."
        st.caption(status)
        jalankan = st.button(T("sim_tombol"), type="primary", key="btn_sim")
    if jalankan and kosong:
        st.error(
            f"**Prediksi belum bisa dijalankan.** Masih ada {n_kosong} variabel yang kosong:\n\n"
            + "\n".join(f"- **{k}:** {', '.join(isi)}" for k, isi in kosong.items())
        )
    elif jalankan:
        with st.spinner(f"Menghitung prediksi dengan {nama}..."):
            f = make_batch_predictor(nama, pipe_res, lgbm_models)
            y_hat = float(f(pd.DataFrame([masukan]))[0])
        riwayat = st.session_state.setdefault("riwayat_sim", [])
        catatan = {"Model": nama}
        catatan.update({c: masukan[clean_col_name(c)] for c in df_clean.columns if c != target_col})
        catatan[f"Prediksi {target_col}"] = round(y_hat, 2)
        riwayat.append(catatan)
        tampil_hasil_simulasi(nama, y_hat, masukan.get("Hectares", 0))
        janggal = input_tak_sebanding(masukan)
        if janggal:
            st.warning(
                f"**Kombinasi ini tidak ada di data untuk lahan {masukan['Hectares']:g} hektar**, "
                "jadi prediksinya kurang bisa diandalkan:\n\n" + "\n".join(f"- {j}" for j in janggal)
            )
        st.caption(f"Tersimpan sebagai Simulasi {len(riwayat)}. Semua hasil simulasi bisa diunduh di menu Ekspor.")


# =============================================================================
# BAGIAN 15. SIDEBAR, HEADER, DAN NAVIGASI
# =============================================================================
HALAMAN = {
    "intro": halaman_intro,
    "kamus": halaman_kamus,
    "dash": halaman_dashboard,
    "eda": halaman_eda,
    "model": halaman_model,
    "shap": halaman_shap,
    "sim": halaman_simulasi,
    "export": halaman_export,
}
menu_aktif = [k for k in HALAMAN if C["p_" + k]]
menu_aktif = menu_aktif or ["intro"]


def pilih_menu(**kw):
    pilihan = st.session_state.get("menu")
    st.session_state["menu"] = pilihan if pilihan in menu_aktif else menu_aktif[0]
    return st.radio(
        "Pilih Halaman:",
        menu_aktif,
        key="menu",
        format_func=lambda k: T("menu_" + k) or k,
        label_visibility="collapsed",
        **kw,
    )


def isi_sidebar():
    if C["side_img_show"] and C["side_img"].strip():
        try:
            st.image(C["side_img"].strip(), caption=T("side_caption") or None, **LEBAR)
        except Exception:
            st.caption("Gambar sidebar tidak ditemukan. Periksa URL atau nama filenya.")
    st.markdown(f"### {T('side_menu')}")
    menu = pilih_menu()
    if C["side_info_show"]:
        st.markdown("---")
        status_json = "Aktif (hasil_notebook.json)" if HASIL else "Bawaan (tanpa JSON)"
        st.info(
            f"**{T('side_info')}**\n\n"
            f"- Baris awal: {df_raw.shape[0]:,}\n"
            f"- Baris bersih: {df_clean.shape[0]:,}\n"
            f"- Fitur asli: {df_clean.shape[1] - 1}\n"
            f"- Target: `{target_col}`\n"
            f"- Model: **4 Model (7 Skenario)**\n"
            f"- Sumber hasil: **{status_json}**"
        )
    return menu


if C["nav"] == "Atas":
    with wadah_bernama("navbar"):
        st.markdown(f'<div class="navbar-merek">{html.escape(T("merek"))}</div>', unsafe_allow_html=True)
        menu = pilih_menu(horizontal=True)
else:
    with st.sidebar:
        menu = isi_sidebar()

HALAMAN[menu]()

if T("footer"):
    st.markdown("---")
    st.caption(T("footer"))
