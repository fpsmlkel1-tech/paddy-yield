import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
from scipy import stats
import streamlit as st

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import gpytorch
from lightgbm import LGBMRegressor
from tabm import TabM
from tabdpt import TabDPTRegressor

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# =============================================================================
# 1. KONFIGURASI HALAMAN & DEVICE
# =============================================================================
st.set_page_config(
    page_title="Dashboard Prediksi Hasil Panen Padi",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# 2. CSS KUSTOM: TEMA PADI + POSISI TOMBOL SIDEBAR DI KIRI JUDUL
# =============================================================================
st.markdown(
    """
    <style>
        /* Latar belakang utama bernuansa krem hijau lembut */
        .stApp {
            background-color: #F9FBF7;
        }

        /* Sidebar kiri dengan warna hijau padi muda & aksen emas gabah */
        section[data-testid="stSidebar"] {
            background-color: #EEF4EA;
            border-right: 3px solid #D4AF37;
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] label {
            color: #1B5E20 !important;
            font-weight: 600;
        }

        /* Header atas agar menyatu rapi dengan tema */
        header[data-testid="stHeader"] {
            background-color: rgba(249, 251, 247, 0.92);
            border-bottom: 1px solid #C8E6C9;
        }

        /* Styling tombol buka/tutup sidebar di pojok kiri atas (sebelah kiri judul) */
        button[data-testid="stSidebarCollapseButton"],
        div[data-testid="collapsedControl"] button {
            background-color: #2E7D32 !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
            border: 1.5px solid #D4AF37 !important;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.15);
        }

        /* Kartu Header Judul Utama */
        .paddy-header {
            background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 65%, #558B2F 100%);
            padding: 20px 26px;
            border-radius: 14px;
            color: #FFFFFF;
            border-left: 8px solid #FBC02D;
            box-shadow: 0 4px 12px rgba(27, 94, 32, 0.18);
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 20px;
        }
        .paddy-header h1 {
            margin: 0;
            font-size: 1.8rem;
            color: #FFFFFF !important;
            font-weight: 700;
        }
        .paddy-header p {
            margin: 4px 0 0 0;
            font-size: 0.95rem;
            color: #E8F5E9;
        }

        /* Kartu KPI / Metric */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #C8E6C9;
            border-left: 5px solid #2E7D32;
            padding: 14px 16px;
            border-radius: 10px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        }
        div[data-testid="stMetricLabel"] {
            color: #33691E !important;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #1B5E20 !important;
        }

        /* Tombol Utama */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2E7D32, #388E3C);
            color: #FFFFFF;
            border: 1px solid #D4AF37;
            border-radius: 8px;
            font-weight: 600;
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #1B5E20, #2E7D32);
            border-color: #FBC02D;
        }

        /* Tombol Sekunder */
        div.stButton > button:not([kind="primary"]) {
            border: 1px solid #2E7D32;
            color: #1B5E20;
            background-color: #FFFFFF;
            border-radius: 8px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 3. HELPER & LOAD DATA (DENGAN CACHE)
# =============================================================================
def clean_col_name(col):
    return re.sub(r"[^A-Za-z0-9_]+", "_", col).strip("_")


@st.cache_data
def load_and_clean_data():
    sheet_id = "1iju2bPCwPx1i2EOz57ac4IAxV4bcipCBwE4nN7nGpk0"
    sheet_name = "paddydataset"
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={sheet_name}"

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

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    for col in df.columns:
        if col not in categorical_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Target tetap total hasil panen (Hectares DIPERTAHANKAN)
    target_col = "Paddy yield(in Kg)"
    df_clean = df.copy()
    cols_to_drop = ["Agriblock", "Variety", "Trash(in bundles)"]
    df_clean = df_clean.drop(columns=cols_to_drop, errors="ignore")

    df_clean = df_clean.drop_duplicates()
    constant_cols = [c for c in df_clean.columns if df_clean[c].nunique() <= 1]
    if constant_cols:
        df_clean = df_clean.drop(columns=constant_cols)

    return df, df_clean, target_col


@st.cache_data
def compute_cat_stats(df_clean, target_col):
    cat_cols_clean = df_clean.select_dtypes(include="category").columns.tolist()
    y_all = df_clean[target_col]
    ss_total = ((y_all - y_all.mean()) ** 2).sum()

    results = []
    for col in cat_cols_clean:
        groups = [
            group[target_col].dropna().values
            for _, group in df_clean.groupby(col, observed=False)
        ]
        f_stat, p_anova = stats.f_oneway(*groups)
        h_stat, p_kruskal = stats.kruskal(*groups)
        ss_between = sum(
            len(g) * (g.mean() - y_all.mean()) ** 2 for g in groups if len(g) > 0
        )
        eta_sq = ss_between / ss_total if ss_total > 0 else 0
        results.append(
            {
                "Fitur": col,
                "Jumlah Kategori": len(groups),
                "F-stat (ANOVA)": round(float(f_stat), 3),
                "p-value (ANOVA)": round(float(p_anova), 4),
                "H-stat (Kruskal)": round(float(h_stat), 3),
                "p-value (Kruskal)": round(float(p_kruskal), 4),
                "Eta-squared": round(float(eta_sq), 4),
                "Signifikan (p<0.05)": "Ya" if (p_anova < 0.05 or p_kruskal < 0.05) else "Tidak",
            }
        )
    return pd.DataFrame(results).sort_values("Eta-squared", ascending=False)


# =============================================================================
# 4. SHARED PIPELINE: GROUPED PCA (ANTI-DATA LEAKAGE)
# =============================================================================
@st.cache_resource
def build_shared_pca_pipeline(df_clean, target_col):
    X = df_clean.drop(columns=[target_col]).copy()
    y = df_clean[target_col].copy()
    X.columns = [clean_col_name(c) for c in X.columns]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        X[col] = X[col].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    hectares_col = ["Hectares"]
    agronomi_cols = [
        clean_col_name(c)
        for c in [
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
    ]
    rain_ai_cols = [
        clean_col_name(c)
        for c in [
            "30DRain( in mm)",
            "30DAI(in mm)",
            "30_50DRain( in mm)",
            "30_50DAI(in mm)",
            "51_70DRain(in mm)",
            "51_70AI(in mm)",
            "71_105DRain(in mm)",
            "71_105DAI(in mm)",
        ]
    ]
    temp_cols = [
        clean_col_name(c)
        for c in [
            "Min temp_D1_D30",
            "Max temp_D1_D30",
            "Min temp_D31_D60",
            "Max temp_D31_D60",
            "Min temp_D61_D90",
            "Max temp_D61_D90",
            "Min temp_D91_D120",
            "Max temp_D91_D120",
        ]
    ]
    wind_speed_cols = [
        clean_col_name(c)
        for c in [
            "Inst Wind Speed_D1_D30(in Knots)",
            "Inst Wind Speed_D31_D60(in Knots)",
            "Inst Wind Speed_D61_D90(in Knots)",
            "Inst Wind Speed_D91_D120(in Knots)",
        ]
    ]
    humidity_cols = [
        clean_col_name(c)
        for c in [
            "Relative Humidity_D1_D30",
            "Relative Humidity_D31_D60",
            "Relative Humidity_D61_D90",
            "Relative Humidity_D91_D120",
        ]
    ]
    pca_cat_cols = [
        c
        for c in [
            "Soil_Types",
            "Nursery",
            "Wind_Direction_D1_D30",
            "Wind_Direction_D31_D60",
            "Wind_Direction_D61_D90",
            "Wind_Direction_D91_D120",
        ]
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

    pca_transformer_num = ColumnTransformer(
        transformers=[
            (
                "hectares",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                hectares_col,
            ),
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
        elif name == "hectares":
            pca_num_names.append("Hectares_scaled")
        else:
            n_comp = pipe.named_steps["pca"].n_components_
            for i in range(n_comp):
                pca_num_names.append(f"{name}_PC{i+1}")

    X_train_pca_df = pd.concat(
        [
            pd.DataFrame(X_train_num_pca, columns=pca_num_names, index=X_train.index),
            X_train[pca_cat_cols],
        ],
        axis=1,
    )
    X_test_pca_df = pd.concat(
        [
            pd.DataFrame(X_test_num_pca, columns=pca_num_names, index=X_test.index),
            X_test[pca_cat_cols],
        ],
        axis=1,
    )

    for cc in pca_cat_cols:
        X_train_pca_df[cc] = X_train_pca_df[cc].astype("category")
        X_test_pca_df[cc] = X_test_pca_df[cc].astype("category")

    # One-Hot Encoding (untuk DKL & TabDPT)
    ohe_pca = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train_cat_ohe = (
        ohe_pca.fit_transform(X_train[pca_cat_cols])
        if pca_cat_cols
        else np.empty((len(X_train), 0))
    )
    X_test_cat_ohe = (
        ohe_pca.transform(X_test[pca_cat_cols])
        if pca_cat_cols
        else np.empty((len(X_test), 0))
    )
    X_train_pca_ohe = np.hstack([X_train_num_pca, X_train_cat_ohe]).astype(np.float32)
    X_test_pca_ohe = np.hstack([X_test_num_pca, X_test_cat_ohe]).astype(np.float32)

    # Ordinal Encoding (untuk TabM)
    if len(pca_cat_cols) > 0:
        cat_encoder_tabm = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        X_train_cat_ord = cat_encoder_tabm.fit_transform(
            X_train[pca_cat_cols].astype(str)
        ).astype(np.int64)
        X_test_cat_ord = cat_encoder_tabm.transform(
            X_test[pca_cat_cols].astype(str)
        ).astype(np.int64)
        X_test_cat_ord = np.clip(X_test_cat_ord, 0, None)
        cat_cardinalities = [len(cats) for cats in cat_encoder_tabm.categories_]
    else:
        cat_encoder_tabm = None
        X_train_cat_ord, X_test_cat_ord, cat_cardinalities = None, None, []

    agro_step = pca_transformer_num.named_transformers_["pca_agronomi"].named_steps["pca"]
    loadings_agro = pd.DataFrame(
        {
            "Fitur Asli": agronomi_cols,
            "Loading PC1": np.round(agro_step.components_[0], 4),
        }
    )
    agro_var_pct = round(float(agro_step.explained_variance_ratio_[0] * 100), 2)

    return {
        "pca_transformer_num": pca_transformer_num,
        "ohe_pca": ohe_pca,
        "cat_encoder_tabm": cat_encoder_tabm,
        "cat_cardinalities": cat_cardinalities,
        "pca_num_names": pca_num_names,
        "pca_cat_cols": pca_cat_cols,
        "X_all": X,
        "X_train_pca_df": X_train_pca_df,
        "X_test_pca_df": X_test_pca_df,
        "X_train_num_pca": X_train_num_pca.astype(np.float32),
        "X_test_num_pca": X_test_num_pca.astype(np.float32),
        "X_train_pca_ohe": X_train_pca_ohe,
        "X_test_pca_ohe": X_test_pca_ohe,
        "X_train_cat_ord": X_train_cat_ord,
        "X_test_cat_ord": X_test_cat_ord,
        "y_train": y_train,
        "y_test": y_test,
        "loadings_agro": loadings_agro,
        "agro_var_pct": agro_var_pct,
    }


# =============================================================================
# 5. ARSITEKTUR MODEL DKL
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
        projected_x = self.scale_to_bounds(self.feature_extractor(x))
        mean_x = self.mean_module(projected_x)
        covar_x = self.covar_module(projected_x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# =============================================================================
# 6. FUNGSI TRAINING & CACHE PER MODEL (4 MODEL / 7 SKENARIO)
# =============================================================================
@st.cache_resource
def train_lgbm_models(_pipe):
    X_tr = _pipe["X_train_pca_df"]
    X_te = _pipe["X_test_pca_df"]
    y_tr = _pipe["y_train"]
    cats = _pipe["pca_cat_cols"]

    lgbm_base = LGBMRegressor(random_state=42, verbose=-1)
    lgbm_base.fit(X_tr, y_tr, categorical_feature=cats if cats else "auto")
    pred_base = lgbm_base.predict(X_te)

    lgbm_tuned = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=30,
        reg_alpha=1.0,
        random_state=42,
        verbose=-1,
    )
    lgbm_tuned.fit(X_tr, y_tr, categorical_feature=cats if cats else "auto")
    pred_tuned = lgbm_tuned.predict(X_te)

    return {
        "LGBM Baseline": (lgbm_base, pred_base),
        "LGBM Tuned": (lgbm_tuned, pred_tuned),
    }


@st.cache_resource
def train_dkl_model(_pipe, variant="baseline"):
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(_pipe["y_train"].values.reshape(-1, 1)).ravel()

    train_x = torch.tensor(_pipe["X_train_pca_ohe"], dtype=torch.float32).to(device)
    train_y = torch.tensor(y_tr_s, dtype=torch.float32).to(device)
    test_x = torch.tensor(_pipe["X_test_pca_ohe"], dtype=torch.float32).to(device)

    if variant == "baseline":
        latent_dim, hidden1, hidden2, dropout, lr_feat, lr_gp, wd, epochs = (
            4, 64, 32, 0.1, 0.005, 0.01, 1e-4, 100
        )
    else:
        latent_dim, hidden1, hidden2, dropout, lr_feat, lr_gp, wd, epochs = (
            4, 64, 32, 0.1, 0.003, 0.01, 1e-3, 100
        )

    torch.manual_seed(42)
    lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
    fe = FeatureExtractor(train_x.shape[1], latent_dim, hidden1, hidden2, dropout).to(device)
    mdl = DKLGPModel(train_x, train_y, lik, fe, latent_dim).to(device)

    mdl.train()
    lik.train()
    opt = torch.optim.Adam(
        [
            {"params": mdl.feature_extractor.parameters(), "lr": lr_feat, "weight_decay": wd},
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
    y_pred = y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()
    return mdl, lik, y_scaler, y_pred


@st.cache_resource
def train_tabm_model(_pipe, variant="baseline"):
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(_pipe["y_train"].values.reshape(-1, 1)).ravel().astype(np.float32)

    X_tr_num = _pipe["X_train_num_pca"]
    X_te_num = _pipe["X_test_num_pca"]
    X_tr_cat = _pipe["X_train_cat_ord"]
    X_te_cat = _pipe["X_test_cat_ord"]
    cardinalities = _pipe["cat_cardinalities"]

    if variant == "baseline":
        lr, wd, bs, k, n_blocks, d_block, epochs = 2e-3, 3e-4, 64, 16, 2, 128, 100
    else:
        lr, wd, bs, k, n_blocks, d_block, epochs = 2e-3, 1e-3, 128, 16, 2, 64, 100

    torch.manual_seed(42)
    tr_num = torch.tensor(X_tr_num, dtype=torch.float32)
    tr_cat = torch.tensor(X_tr_cat, dtype=torch.long) if X_tr_cat is not None else None
    tr_y = torch.tensor(y_tr_s, dtype=torch.float32)
    te_num = torch.tensor(X_te_num, dtype=torch.float32, device=device)
    te_cat = torch.tensor(X_te_cat, dtype=torch.long, device=device) if X_te_cat is not None else None

    ds = TensorDataset(tr_num, tr_cat, tr_y) if tr_cat is not None else TensorDataset(tr_num, tr_y)
    loader = DataLoader(ds, batch_size=bs, shuffle=True)

    model = TabM.make(
        n_num_features=X_tr_num.shape[1],
        cat_cardinalities=cardinalities if cardinalities else None,
        d_out=1,
        k=k,
        n_blocks=n_blocks,
        d_block=d_block,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            if tr_cat is not None:
                bx_n, bx_c, by = batch
                preds = model(bx_n.to(device), bx_c.to(device)).squeeze(-1)
            else:
                bx_n, by = batch
                preds = model(bx_n.to(device)).squeeze(-1)
            by = by.to(device)
            loss = F.mse_loss(preds, by.unsqueeze(-1).expand_as(preds))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        raw_preds = model(te_num, te_cat).squeeze(-1) if te_cat is not None else model(te_num).squeeze(-1)
        y_pred_s = raw_preds.mean(dim=1).cpu().numpy()
    y_pred = y_scaler.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()
    return model, y_scaler, y_pred


@st.cache_resource
def train_tabdpt_model(_pipe):
    y_tr = _pipe["y_train"].to_numpy(dtype=np.float32)
    mdl = TabDPTRegressor()
    mdl.fit(_pipe["X_train_pca_ohe"], y_tr)
    y_pred = np.asarray(mdl.predict(_pipe["X_test_pca_ohe"])).ravel()
    return mdl, y_pred


def prepare_batch_input(in_df, pipe_res):
    """Ubah tabel prediktor ASLI (banyak baris) menjadi input siap pakai tiap model."""
    in_df = in_df.reset_index(drop=True)
    num_pca_arr = pipe_res["pca_transformer_num"].transform(in_df)
    pca_num_df = pd.DataFrame(num_pca_arr, columns=pipe_res["pca_num_names"])
    cat_df = in_df[pipe_res["pca_cat_cols"]].copy()
    for cc in pipe_res["pca_cat_cols"]:
        cat_df[cc] = pd.Categorical(
            cat_df[cc], categories=pipe_res["X_all"][cc].cat.categories
        )
    X_in_pca_df = pd.concat([pca_num_df, cat_df], axis=1)

    X_cat_ohe = (
        pipe_res["ohe_pca"].transform(in_df[pipe_res["pca_cat_cols"]])
        if pipe_res["pca_cat_cols"]
        else np.empty((len(in_df), 0))
    )
    X_in_pca_ohe = np.hstack([num_pca_arr, X_cat_ohe]).astype(np.float32)

    if pipe_res["cat_encoder_tabm"] is not None:
        X_in_cat_ord = pipe_res["cat_encoder_tabm"].transform(
            in_df[pipe_res["pca_cat_cols"]].astype(str)
        ).astype(np.int64)
        X_in_cat_ord = np.clip(X_in_cat_ord, 0, None)
    else:
        X_in_cat_ord = None

    return X_in_pca_df, num_pca_arr.astype(np.float32), X_in_pca_ohe, X_in_cat_ord


def prepare_single_input(input_dict, pipe_res):
    return prepare_batch_input(pd.DataFrame([input_dict]), pipe_res)


# =============================================================================
# 6B. SHAP PADA PREDIKTOR ASLI (BUKAN KOMPONEN PCA)
# =============================================================================
# Model + scaler + PCA + encoder dibungkus menjadi SATU fungsi:
#     f(prediktor asli) -> prediksi panen (Kg)
# SHAP mengacak kolom asli SEBELUM masuk PCA, sehingga kontribusinya langsung
# milik fitur asli dan tidak perlu diterjemahkan dari PC1, PC2, dst.
SHAP_SETTING = {  # jumlah data uji dijelaskan, data latar, jumlah permutasi
    "LGBM": (100, 30, 2),
    "DKL": (100, 30, 2),
    "TabM": (100, 30, 2),
    "TabDPT": (15, 8, 1),  # model besar -> sampel kecil agar tidak terlalu lama
}
GRUP_SKALA = "Skala lahan (luas + input pertanian)"
GRUP_LABEL = {
    "hectares": GRUP_SKALA,
    "pca_agronomi": GRUP_SKALA,
    "pca_air": "Hujan & irigasi",
    "pca_suhu": "Suhu",
    "pca_angin": "Kecepatan angin",
    "pca_rh": "Kelembapan",
}


def get_feature_groups(pipe_res):
    groups = {}
    for name, _, cols in pipe_res["pca_transformer_num"].transformers_:
        if name in GRUP_LABEL:
            for c in cols:
                groups[c] = GRUP_LABEL[name]
    for c in pipe_res["pca_cat_cols"]:
        if c.startswith("Wind_Direction"):
            groups[c] = "Arah angin"
        else:
            groups[c] = {"Soil_Types": "Jenis tanah", "Nursery": "Persemaian"}.get(c, c)
    return groups


def make_batch_predictor(model_name, pipe_res, lgbm_models):
    """Kembalikan fungsi: DataFrame prediktor asli -> array prediksi (Kg)."""
    if model_name in lgbm_models:
        mdl = lgbm_models[model_name][0]
        return lambda d: mdl.predict(prepare_batch_input(d, pipe_res)[0])

    variant = "baseline" if model_name.endswith("Baseline") else "tuned"
    if model_name.startswith("DKL"):
        mdl, lik, y_scaler, _ = train_dkl_model(pipe_res, variant)
        mdl.eval()
        lik.eval()

        def predict_dkl(d):
            x_t = torch.tensor(prepare_batch_input(d, pipe_res)[2]).to(device)
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                p = mdl(x_t).mean.cpu().numpy()
            return y_scaler.inverse_transform(p.reshape(-1, 1)).ravel()

        return predict_dkl

    if model_name.startswith("TabM"):
        mdl, y_scaler, _ = train_tabm_model(pipe_res, variant)
        mdl.eval()

        def predict_tabm(d):
            _, x_num, _, x_cat = prepare_batch_input(d, pipe_res)
            t_num = torch.tensor(x_num, device=device)
            with torch.no_grad():
                if x_cat is not None:
                    p = mdl(t_num, torch.tensor(x_cat, dtype=torch.long, device=device))
                else:
                    p = mdl(t_num)
            p = p.squeeze(-1).mean(dim=1).cpu().numpy()
            return y_scaler.inverse_transform(p.reshape(-1, 1)).ravel()

        return predict_tabm

    mdl, _ = train_tabdpt_model(pipe_res)

    def predict_tabdpt(d):
        x = prepare_batch_input(d, pipe_res)[2]
        try:  # 1 ensemble + seed tetap: lebih cepat dan hasilnya konsisten
            p = mdl.predict(x, n_ensembles=1, seed=42)
        except TypeError:  # versi tabdpt lama
            p = mdl.predict(x)
        return np.asarray(p).ravel()

    return predict_tabdpt


@st.cache_resource(show_spinner=False)
def compute_shap_original(model_name, _pipe, _lgbm_models):
    X_all = _pipe["X_all"]
    cols = X_all.columns.tolist()
    cat_maps = {c: X_all[c].cat.categories for c in _pipe["pca_cat_cols"]}

    n_explain, n_bg, n_perm = SHAP_SETTING[model_name.split()[0]]
    X_tr = X_all.loc[_pipe["y_train"].index]
    X_te = X_all.loc[_pipe["y_test"].index]
    X_bg = X_tr.sample(min(n_bg, len(X_tr)), random_state=42)
    X_ex = X_te.sample(min(n_explain, len(X_te)), random_state=42)

    # SHAP butuh matriks angka: kategori -> kode, lalu dikembalikan di dalam f()
    def encode(d):
        out = d.copy()
        for c in cat_maps:
            out[c] = out[c].cat.codes
        return out.to_numpy(dtype=np.float64)

    def decode(arr):
        d = pd.DataFrame(arr, columns=cols)
        for c, cats in cat_maps.items():
            d[c] = np.asarray(cats, dtype=object)[d[c].astype(int)]
        return d

    predict = make_batch_predictor(model_name, _pipe, _lgbm_models)
    explainer = shap.PermutationExplainer(
        lambda arr: np.asarray(predict(decode(arr)), dtype=np.float64),
        shap.maskers.Independent(encode(X_bg), max_samples=len(X_bg)),
        seed=42,
    )
    exp = explainer(
        encode(X_ex), max_evals=n_perm * (2 * len(cols) + 1), silent=True
    )
    return {
        "shap": pd.DataFrame(exp.values, columns=cols),
        "X": X_ex.reset_index(drop=True),
        "base": float(np.ravel(exp.base_values)[0]),
        "n_bg": len(X_bg),
    }


def describe_direction(x, s):
    """Arah pengaruh satu fitur, dibaca dari pasangan (nilai fitur, nilai SHAP)."""
    if s.abs().max() < 1e-6:
        return "Tidak dipakai model"
    if isinstance(x.dtype, pd.CategoricalDtype):
        m = s.groupby(x.astype(str)).mean()
        if m.max() - m.min() < 0.5 * s.abs().mean():
            return "Arah berubah-ubah (tergantung fitur lain)"
        return f"Tertinggi: {m.idxmax()} ({m.max():+,.0f} Kg), terendah: {m.idxmin()} ({m.min():+,.0f} Kg)"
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
                "Rata-rata |SHAP| (Kg)": sv[c].abs().mean(),
                "Setara per hektar (Kg/Ha)": (sv[c].abs() / ha).mean(),
                "Arah pengaruh": describe_direction(X[c], sv[c]),
            }
            for c in sv.columns
        ]
    ).sort_values("Rata-rata |SHAP| (Kg)", ascending=False, ignore_index=True)
    # Kelompok: SHAP dijumlah dulu per baris, baru dimutlakkan
    by_group = sv.T.groupby(lambda c: groups.get(c, "Lainnya")).sum().T
    grp = by_group.abs().mean().sort_values(ascending=False)
    return feat, grp


def plot_importance(names, values, title, color="#2E7D32"):
    names, values = list(names)[::-1], list(values)[::-1]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=color,
            text=[f"{v:,.0f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,.1f} Kg<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=130 + 30 * len(names),
        margin=dict(r=60),
        bargap=0.3,
        paper_bgcolor="#F9FBF7",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(title="Rata-rata |SHAP| (Kg)", gridcolor="#E8EDE4"),
        yaxis=dict(automargin=True),
    )
    return fig


def plot_beeswarm(res, feat, title):
    """Satu titik = satu petak data uji; warna = nilai fitur (rendah -> tinggi)."""
    rng = np.random.default_rng(42)
    fig = go.Figure()
    order = feat.iloc[::-1].reset_index(drop=True)
    for i, row in order.iterrows():
        x_raw, s = res["X"][row["kolom"]], res["shap"][row["kolom"]]
        y = i + rng.uniform(-0.28, 0.28, len(s))
        if isinstance(x_raw.dtype, pd.CategoricalDtype):
            marker = dict(size=7, color="#8D6E63", opacity=0.6)
        else:
            span = x_raw.max() - x_raw.min()
            marker = dict(
                size=7,
                opacity=0.8,
                color=(x_raw - x_raw.min()) / (span if span > 0 else 1),
                colorscale=[[0, "#B7DDB9"], [1, "#0F4A17"]],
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
                hovertemplate=row["Fitur"]
                + " = %{customdata}<br>SHAP: %{x:+,.0f} Kg<extra></extra>",
                showlegend=False,
            )
        )
    for nm, col in [
        ("Nilai rendah", "#B7DDB9"),
        ("Nilai tinggi", "#0F4A17"),
        ("Kategorikal", "#8D6E63"),
    ]:
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="markers", name=nm, marker=dict(size=9, color=col))
        )
    fig.add_vline(x=0, line_color="#9E9E9E", line_width=1)
    fig.update_layout(
        title=title,
        height=190 + 34 * len(order),
        paper_bgcolor="#F9FBF7",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", y=-0.22 if len(order) < 12 else -0.16),
        xaxis=dict(title="← menurunkan | SHAP (Kg) | menaikkan →", gridcolor="#E8EDE4"),
        yaxis=dict(tickvals=list(range(len(order))), ticktext=order["Fitur"].tolist(), automargin=True),
    )
    return fig


# =============================================================================
# 7. LOAD DATA AWAL & BENCHMARK 4 MODEL (7 SKENARIO)
# =============================================================================
df_raw, df_clean, target_col = load_and_clean_data()
stat_df = compute_cat_stats(df_clean, target_col)
pipe_res = build_shared_pca_pipeline(df_clean, target_col)
lgbm_models = train_lgbm_models(pipe_res)

ALL_MODEL_NAMES = [
    "LGBM Baseline",
    "LGBM Tuned",
    "DKL Baseline",
    "DKL Tuned",
    "TabM Baseline",
    "TabM Tuned",
    "TabDPT",
]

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

# =============================================================================
# 8. SIDEBAR KIRI DENGAN GAMBAR & IKON TEMA PADI
# =============================================================================
with st.sidebar:
    st.image(
        "https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=600&q=80",
        caption="🌾 Analitik Produksi Padi",
        use_container_width=True,
    )
    st.markdown("### 🧭 Menu Navigasi")
    menu = st.radio(
        "Pilih Halaman:",
        [
            "📊 1. Gambaran Dataset & EDA",
            "🤖 2. Model & Evaluasi",
            "🧠 3. Interpretasi SHAP",
            "🧮 4. Simulasi Prediksi",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.info(
        f"🌱 **Info Dataset & Pipeline**\n"
        f"- Baris awal: {df_raw.shape[0]:,}\n"
        f"- Baris bersih: {df_clean.shape[0]:,}\n"
        f"- Fitur asli: {df_clean.shape[1] - 1}\n"
        f"- Target: `{target_col}`\n"
        f"- Model: **4 Model (7 Skenario)**"
    )

# =============================================================================
# 9. HEADER JUDUL UTAMA (DI SEBELAH KANAN TOMBOL TOGGLE SIDEBAR)
# =============================================================================
st.markdown(
    """
    <div class="paddy-header">
        <div style="font-size: 2.8rem; line-height: 1;">🌾</div>
        <div>
            <h1>Dashboard Analisis & Prediksi Hasil Panen Padi</h1>
            <p>Eksplorasi Data (EDA) • Pipeline Grouped PCA • Evaluasi 4 Model (LightGBM, DKL, TabM, TabDPT) • Interpretasi SHAP • Simulasi Prediksi</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# HALAMAN 1: GAMBARAN DATASET & EDA
# =============================================================================
if menu == "📊 1. Gambaran Dataset & EDA":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Baris Awal", f"{df_raw.shape[0]:,}")
    c2.metric("✨ Baris Bersih", f"{df_clean.shape[0]:,}")
    c3.metric("🧩 Jumlah Fitur Asli", df_clean.shape[1] - 1)
    c4.metric("🌾 Rata-rata Panen", f"{df_clean[target_col].mean():,.1f} Kg")

    st.subheader("📋 Pratinjau Data Bersih (`df_clean`)")
    st.dataframe(df_clean.head(15), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_hist = px.histogram(
            df_clean,
            x=target_col,
            nbins=30,
            marginal="box",
            title=f"Distribusi {target_col}",
            color_discrete_sequence=["#2E7D32"],
        )
        fig_hist.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        cat_clean = df_clean.select_dtypes(include="category").columns.tolist()
        sel_cat = st.selectbox("Pilih Fitur Kategorikal:", cat_clean, key="eda_cat")
        fig_box = px.box(
            df_clean,
            x=sel_cat,
            y=target_col,
            color=sel_cat,
            title=f"{target_col} vs {sel_cat}",
            color_discrete_sequence=["#2E7D32", "#D4AF37", "#558B2F", "#8D6E63", "#AFB42B", "#388E3C"],
        )
        fig_box.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("📐 Uji Statistik Fitur Kategorikal (ANOVA, Kruskal-Wallis & Eta-squared)")
    st.dataframe(stat_df, use_container_width=True, hide_index=True)

    st.subheader("🔗 Korelasi Pearson Fitur Numerik terhadap Target")
    num_clean = df_clean.select_dtypes(include="float64").columns.tolist()
    target_corr = df_clean[num_clean].corr()[target_col].drop(target_col).sort_values()
    fig_corr = px.bar(
        x=target_corr.values,
        y=target_corr.index,
        orientation="h",
        color=target_corr.values,
        color_continuous_scale=["#C62828", "#F9FBF7", "#2E7D32"],
        labels={"x": "Korelasi Pearson", "y": "Fitur"},
        title=f"Korelasi Fitur Numerik terhadap {target_col}",
    )
    fig_corr.update_layout(height=600, paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig_corr, use_container_width=True)

# =============================================================================
# HALAMAN 2: MODEL & EVALUASI
# =============================================================================
elif menu == "🤖 2. Model & Evaluasi":
    st.subheader("🏆 Perbandingan Final 4 Model (7 Skenario Baseline & Tuned)")
    st.dataframe(final_comparison, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        fig_rmse = px.bar(
            final_comparison.sort_values("RMSE", ascending=False),
            x="RMSE",
            y="Model",
            orientation="h",
            title="RMSE (Kg) — Lebih kecil lebih baik",
            color_discrete_sequence=["#2E7D32"],
        )
        fig_rmse.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_rmse, use_container_width=True)
    with c2:
        fig_mae = px.bar(
            final_comparison.sort_values("MAE", ascending=False),
            x="MAE",
            y="Model",
            orientation="h",
            title="MAE (Kg) — Lebih kecil lebih baik",
            color_discrete_sequence=["#D4AF37"],
        )
        fig_mae.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_mae, use_container_width=True)
    with c3:
        fig_r2 = px.bar(
            final_comparison.sort_values("R2", ascending=True),
            x="R2",
            y="Model",
            orientation="h",
            title="R² — Lebih besar lebih baik",
            color_discrete_sequence=["#558B2F"],
        )
        fig_r2.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_r2, use_container_width=True)

    st.subheader(
        f"🌿 Grouped PCA — Loadings PC_Agronomi (Explained Variance: {pipe_res['agro_var_pct']}%)"
    )
    st.dataframe(pipe_res["loadings_agro"], use_container_width=True, hide_index=True)

    st.subheader("🔍 Diagnostik Prediksi pada Data Uji (Semua 4 Model / 7 Skenario)")
    diag_choice = st.selectbox(
        "Pilih Model Diagnostik:", ALL_MODEL_NAMES, index=1, key="diag_mdl"
    )
    st.caption(
        "Model LightGBM langsung tersedia. Model **DKL**, **TabM**, dan **TabDPT** akan "
        "dilatih/diinferensi otomatis saat Anda menekan tombol di bawah (di-cache agar cepat dipakai ulang)."
    )

    if st.button(f"📈 Tampilkan Diagnostik: {diag_choice}", key="btn_diag"):
        y_test_v = pipe_res["y_test"].values
        with st.spinner(f"Menjalankan evaluasi {diag_choice}..."):
            if diag_choice in lgbm_models:
                _, y_pred_v = lgbm_models[diag_choice]
            elif diag_choice == "DKL Baseline":
                _, _, _, y_pred_v = train_dkl_model(pipe_res, "baseline")
            elif diag_choice == "DKL Tuned":
                _, _, _, y_pred_v = train_dkl_model(pipe_res, "tuned")
            elif diag_choice == "TabM Baseline":
                _, _, y_pred_v = train_tabm_model(pipe_res, "baseline")
            elif diag_choice == "TabM Tuned":
                _, _, y_pred_v = train_tabm_model(pipe_res, "tuned")
            else:
                _, y_pred_v = train_tabdpt_model(pipe_res)

        rmse_v = np.sqrt(mean_squared_error(y_test_v, y_pred_v))
        mae_v = mean_absolute_error(y_test_v, y_pred_v)
        r2_v = r2_score(y_test_v, y_pred_v)
        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE (Live Run)", f"{rmse_v:,.2f} Kg")
        m2.metric("MAE (Live Run)", f"{mae_v:,.2f} Kg")
        m3.metric("R² (Live Run)", f"{r2_v:.4f}")

        d1, d2 = st.columns(2)
        with d1:
            fig_scat = px.scatter(
                x=y_test_v,
                y=y_pred_v,
                opacity=0.65,
                labels={"x": "Aktual (Kg)", "y": "Prediksi (Kg)"},
                title=f"Aktual vs Prediksi — {diag_choice}",
                color_discrete_sequence=["#2E7D32"],
            )
            min_v = float(min(y_test_v.min(), y_pred_v.min()))
            max_v = float(max(y_test_v.max(), y_pred_v.max()))
            fig_scat.add_shape(
                type="line",
                x0=min_v,
                y0=min_v,
                x1=max_v,
                y1=max_v,
                line=dict(color="#D4AF37", dash="dash", width=2),
            )
            fig_scat.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
            st.plotly_chart(fig_scat, use_container_width=True)

        with d2:
            res_v = y_test_v - y_pred_v
            fig_res = px.histogram(
                x=res_v,
                nbins=30,
                labels={"x": "Residual (Kg)"},
                title=f"Distribusi Residual — {diag_choice}",
                color_discrete_sequence=["#558B2F"],
            )
            fig_res.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
            st.plotly_chart(fig_res, use_container_width=True)

# =============================================================================
# HALAMAN 3: INTERPRETASI SHAP (PREDIKTOR ASLI)
# =============================================================================
elif menu == "🧠 3. Interpretasi SHAP":
    st.subheader("🧠 Prediktor Apa yang Paling Penting?")
    st.markdown(
        "Nilai **SHAP** menunjukkan berapa Kg sebuah fitur menaikkan atau menurunkan "
        "prediksi panen dibanding rata-rata prediksi. Semua hasil di halaman ini memakai "
        "**prediktor asli** (sebelum PCA), bukan PC1, PC2, dst."
    )

    shap_choice = st.selectbox(
        "Pilih model yang dijelaskan:", ALL_MODEL_NAMES, index=1, key="shap_mdl"
    )
    st.session_state.setdefault("shap_ready", set())
    if shap_choice not in lgbm_models and shap_choice not in st.session_state["shap_ready"]:
        st.caption(
            "SHAP untuk DKL, TabM, dan TabDPT butuh waktu lebih lama (model dilatih dulu). "
            "TabDPT paling lama dan memakai sampel lebih kecil. Hasilnya disimpan di cache."
        )
        if st.button(f"🧠 Hitung SHAP: {shap_choice}", type="primary", key="btn_shap"):
            st.session_state["shap_ready"].add(shap_choice)
        else:
            st.stop()

    with st.spinner(f"Menghitung SHAP {shap_choice}..."):
        shap_res = compute_shap_original(shap_choice, pipe_res, lgbm_models)

    label_map = {clean_col_name(c): c for c in df_clean.columns}
    feat_groups = get_feature_groups(pipe_res)
    feat_imp, grp_imp = summarize_shap(shap_res, feat_groups, label_map)
    is_scale = feat_imp["Kelompok"] == GRUP_SKALA
    feat_other = feat_imp[~is_scale].reset_index(drop=True)
    grp_other = grp_imp.drop(GRUP_SKALA)
    col_imp, col_ha = "Rata-rata |SHAP| (Kg)", "Setara per hektar (Kg/Ha)"

    # Cek struktur data yang menentukan cara membaca SHAP
    X_shap_all = pipe_res["X_all"]
    scale_cols = [c for c, g in feat_groups.items() if g == GRUP_SKALA and c != "Hectares"]
    scale_corr = X_shap_all[scale_cols].corrwith(X_shap_all["Hectares"]).abs().min()
    env_cols = [
        c
        for c, g in feat_groups.items()
        if g in ("Hujan & irigasi", "Suhu", "Kecepatan angin", "Kelembapan", "Arah angin")
    ]
    n_env = len(X_shap_all[env_cols].drop_duplicates())
    scale_kg = grp_imp[GRUP_SKALA]
    mae_model = final_comparison.set_index("Model").loc[shap_choice, "MAE"]
    if grp_other.iloc[0] < mae_model:
        teks_error = (
            f"Pengaruh terbesar di luar skala lahan (±{grp_other.iloc[0]:,.0f} Kg) masih lebih "
            f"kecil daripada error rata-rata model (MAE {mae_model:,.0f} Kg), jadi peringkat "
            f"di dalamnya lemah dan bisa berubah antarmodel."
        )
    else:
        teks_error = (
            f"Pengaruh terbesar di luar skala lahan (±{grp_other.iloc[0]:,.0f} Kg) sudah setara "
            f"atau melebihi error rata-rata model (MAE {mae_model:,.0f} Kg). Bandingkan dengan "
            f"model lain sebelum menyimpulkan, karena peringkatnya bisa berbeda."
        )

    k1, k2, k3 = st.columns(3)
    k1.metric(f"🥇 Kelompok terpenting (±{scale_kg:,.0f} Kg)", "Skala lahan")
    k2.metric(f"🥈 Kelompok berikutnya (±{grp_other.iloc[0]:,.0f} Kg)", grp_other.index[0])
    k3.metric(f"🌱 Fitur teratas di luar skala lahan (±{feat_other.loc[0, col_imp]:,.0f} Kg)", feat_other.loc[0, "Fitur"])

    st.markdown("#### 1️⃣ Kepentingan per kelompok prediktor")
    st.plotly_chart(
        plot_importance(grp_imp.index, grp_imp.values, f"Kepentingan per Kelompok — {shap_choice}"),
        use_container_width=True,
    )

    st.markdown("#### 2️⃣ Kepentingan per prediktor asli")
    tab_all, tab_other = st.tabs(["Semua prediktor", "Di luar skala lahan"])
    for tab, data, judul in [
        (tab_all, feat_imp, "Top 12 Prediktor"),
        (tab_other, feat_other, "Top 12 Prediktor di Luar Skala Lahan"),
    ]:
        top = data[data[col_imp] > 1e-6].head(12)
        with tab:
            s1, s2 = st.columns(2)
            s1.plotly_chart(
                plot_importance(top["Fitur"], top[col_imp], judul),
                use_container_width=True,
                key=f"shap_bar_{judul}",
            )
            s2.plotly_chart(
                plot_beeswarm(shap_res, top, "Arah Pengaruh (1 titik = 1 data uji)"),
                use_container_width=True,
                key=f"shap_bee_{judul}",
            )

    st.markdown("#### 3️⃣ Interpretasi")
    top_scale = feat_imp[is_scale].iloc[0]
    teks_top = "\n".join(
        f"   {i + 1}. **{r['Fitur']}**: ±{r[col_imp]:,.0f} Kg per data "
        f"(setara ±{r[col_ha]:,.0f} Kg/Ha). {r['Arah pengaruh']}."
        for i, r in feat_other.head(5).iterrows()
    )
    ratio = scale_kg / grp_other.iloc[0] if grp_other.iloc[0] > 0 else np.inf
    st.success(
        f"**Skala lahan adalah penentu utama prediksi {shap_choice}.** Kelompok ini menggeser "
        f"prediksi rata-rata ±{scale_kg:,.0f} Kg, sekitar {ratio:,.0f} kali kelompok berikutnya "
        f"({grp_other.index[0]}, ±{grp_other.iloc[0]:,.0f} Kg). Wajar, karena targetnya total "
        f"panen (Kg): lahan lebih luas menghasilkan panen total lebih besar.\n\n"
        f"**Di luar skala lahan, lima prediktor terpenting:**\n\n{teks_top}"
    )
    st.warning(
        f"**Batas pembacaan**\n\n"
        f"- **Luas lahan dan input pertanian tidak bisa dipisahkan.** Benih, urea, kalium, "
        f"pestisida, dan input lain di dataset ini selalu sebanding dengan luas lahan "
        f"(korelasi terendah dengan Hectares: {scale_corr:.3f}). Urutan di dalam "
        f"kelompok ini (tertinggi: {top_scale['Fitur']}) hanya menunjukkan kolom mana yang "
        f"kebetulan dipakai model. "
        f"Jangan disimpulkan bahwa menambah pupuk per hektar akan (atau tidak akan) menaikkan "
        f"panen. Bacalah sebagai satu kelompok.\n"
        f"- **Cuaca hanya punya {n_env} kombinasi unik** dari {len(X_shap_all):,} baris, sehingga "
        f"hujan, suhu, angin, dan kelembapan saling terkait dan bisa membawa efek lokasi. "
        f"Peringkat antarfitur cuaca bersifat indikatif.\n"
        f"- **Ukuran efek.** {teks_error}\n"
        f"- SHAP menjelaskan **cara model memprediksi**, bukan hubungan sebab-akibat."
    )

    st.markdown("#### 4️⃣ Telusuri satu prediktor")
    dep_opts = feat_imp.loc[feat_imp[col_imp] > 1e-6, "Fitur"].tolist()
    dep_default = dep_opts.index(feat_other.loc[0, "Fitur"]) if feat_other.loc[0, "Fitur"] in dep_opts else 0
    dep_label = st.selectbox("Pilih prediktor:", dep_opts, index=dep_default, key=f"shap_dep_{shap_choice}")
    dep_row = feat_imp[feat_imp["Fitur"] == dep_label].iloc[0]
    dep_x = shap_res["X"][dep_row["kolom"]]
    dep_df = pd.DataFrame({"nilai": dep_x.astype(str), "SHAP": shap_res["shap"][dep_row["kolom"]]})
    if isinstance(dep_x.dtype, pd.CategoricalDtype):
        dep_order = sorted(dep_df["nilai"].unique())
    else:
        dep_order = [str(v) for v in sorted(dep_x.unique())]
    fig_dep = px.box(
        dep_df,
        x="nilai",
        y="SHAP",
        points="all",
        category_orders={"nilai": dep_order},
        labels={"nilai": dep_label, "SHAP": "Nilai SHAP (Kg)"},
        title=f"Pengaruh {dep_label} terhadap Prediksi — {shap_choice}",
        color_discrete_sequence=["#2E7D32"],
    )
    fig_dep.add_hline(y=0, line_color="#9E9E9E", line_width=1)
    fig_dep.update_xaxes(type="category")
    fig_dep.update_layout(paper_bgcolor="#F9FBF7", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig_dep, use_container_width=True)
    st.caption(
        f"{dep_row['Arah pengaruh']}. Di atas garis 0 berarti menaikkan prediksi, di bawahnya menurunkan."
    )

    with st.expander("📋 Tabel lengkap SHAP semua prediktor"):
        st.dataframe(
            feat_imp.drop(columns="kolom").round(1), use_container_width=True, hide_index=True
        )
    st.caption(
        f"Metode: Permutation SHAP pada {len(shap_res['X'])} data uji, {shap_res['n_bg']} data latar "
        f"dari data latih. Rata-rata prediksi (nilai dasar): {shap_res['base']:,.0f} Kg."
    )

# =============================================================================
# HALAMAN 4: SIMULASI PREDIKSI
# =============================================================================
elif menu == "🧮 4. Simulasi Prediksi":
    st.subheader("🌾 Simulasi Prediksi Hasil Panen Padi (Kg)")

    st.markdown("**Langkah 1: Pilih Model Prediksi (4 Model / 7 Skenario)**")
    mdl_choice = st.selectbox(
        "Model (Pipeline Grouped PCA):",
        ALL_MODEL_NAMES,
        index=1,
        key="pred_mdl",
    )

    st.markdown("**Langkah 2: Masukkan Nilai Variabel Prediktor**")
    st.caption(
        "Seluruh nilai input sudah diisi otomatis dengan nilai **default** "
        "(median untuk numerik, modus untuk kategorikal). Nilai numerik bebas "
        "diubah tanpa batasan min/maks."
    )

    orig_cols = [c for c in df_clean.columns if c != target_col]
    input_dict = {}
    cols_ui = st.columns(3)

    for idx, col_raw in enumerate(orig_cols):
        col_cl = clean_col_name(col_raw)
        with cols_ui[idx % 3]:
            if str(df_clean[col_raw].dtype) == "category":
                opts = df_clean[col_raw].cat.categories.tolist()
                mode_val = df_clean[col_raw].mode()[0]
                default_idx = opts.index(mode_val) if mode_val in opts else 0
                input_dict[col_cl] = st.selectbox(
                    col_raw, opts, index=default_idx, key=f"inp_{col_cl}"
                )
            else:
                med_v = float(df_clean[col_raw].median())
                input_dict[col_cl] = st.number_input(
                    col_raw,
                    value=med_v,
                    key=f"inp_{col_cl}",
                )

    st.markdown("**Langkah 3: Jalankan Prediksi**")
    if st.button("🌾 Prediksi Paddy Yield (Kg)", type="primary"):
        X_in_pca_df, X_in_num, X_in_ohe, X_in_cat_ord = prepare_single_input(
            input_dict, pipe_res
        )
        with st.spinner(f"Menghitung prediksi dengan {mdl_choice}..."):
            if mdl_choice in lgbm_models:
                mdl, _ = lgbm_models[mdl_choice]
                y_hat = float(mdl.predict(X_in_pca_df)[0])
            elif mdl_choice in ("DKL Baseline", "DKL Tuned"):
                variant = "baseline" if mdl_choice == "DKL Baseline" else "tuned"
                mdl, lik, y_scaler, _ = train_dkl_model(pipe_res, variant)
                x_t = torch.tensor(X_in_ohe, dtype=torch.float32).to(device)
                mdl.eval()
                lik.eval()
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    pred_s = lik(mdl(x_t)).mean.cpu().numpy()
                y_hat = float(y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()[0])
            elif mdl_choice in ("TabM Baseline", "TabM Tuned"):
                variant = "baseline" if mdl_choice == "TabM Baseline" else "tuned"
                mdl, y_scaler, _ = train_tabm_model(pipe_res, variant)
                t_num = torch.tensor(X_in_num, dtype=torch.float32, device=device)
                t_cat = (
                    torch.tensor(X_in_cat_ord, dtype=torch.long, device=device)
                    if X_in_cat_ord is not None
                    else None
                )
                mdl.eval()
                with torch.no_grad():
                    raw_p = mdl(t_num, t_cat).squeeze(-1) if t_cat is not None else mdl(t_num).squeeze(-1)
                    pred_s = raw_p.mean(dim=1).cpu().numpy()
                y_hat = float(y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()[0])
            else:
                mdl, _ = train_tabdpt_model(pipe_res)
                y_hat = float(np.asarray(mdl.predict(X_in_ohe)).ravel()[0])

        st.success(f"### 🌾 Estimasi Total Hasil Panen ({mdl_choice}): **{y_hat:,.2f} Kg**")
