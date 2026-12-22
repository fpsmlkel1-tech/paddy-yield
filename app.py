import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats
import streamlit as st
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# =============================================================================
# KONFIGURASI HALAMAN
# =============================================================================
st.set_page_config(
    page_title="Dashboard Prediksi Hasil Panen Padi",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Dashboard Analisis & Prediksi Hasil Panen Padi")
st.markdown(
    "Eksplorasi data (EDA), pipeline **Grouped PCA**, perbandingan "
    "**4 Model (7 Skenario Baseline & Tuned)**, serta simulasi prediksi "
    "**Paddy yield (in Kg)**."
)

# =============================================================================
# HELPER & LOAD DATA (DENGAN CACHE)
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


@st.cache_resource
def fit_pipeline_and_lgbm(df_clean, target_col):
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

    # LightGBM Baseline
    lgbm_base = LGBMRegressor(random_state=42, verbose=-1)
    lgbm_base.fit(X_train_pca_df, y_train, categorical_feature=pca_cat_cols)
    pred_base = lgbm_base.predict(X_test_pca_df)

    # LightGBM Tuned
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
    lgbm_tuned.fit(X_train_pca_df, y_train, categorical_feature=pca_cat_cols)
    pred_tuned = lgbm_tuned.predict(X_test_pca_df)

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
        "pca_num_names": pca_num_names,
        "pca_cat_cols": pca_cat_cols,
        "X_all": X,
        "y_test": y_test,
        "lgbm_base": lgbm_base,
        "lgbm_tuned": lgbm_tuned,
        "pred_base": pred_base,
        "pred_tuned": pred_tuned,
        "loadings_agro": loadings_agro,
        "agro_var_pct": agro_var_pct,
        "cat_cols": cat_cols,
    }


df_raw, df_clean, target_col = load_and_clean_data()
stat_df = compute_cat_stats(df_clean, target_col)
pipe_res = fit_pipeline_and_lgbm(df_clean, target_col)

# Hasil Exact 7 Skenario (4 Model) dari Notebook Python Terbaru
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
# NAVIGASI 3 TAB UTAMA
# =============================================================================
tab1, tab2, tab3 = st.tabs(
    [
        "1. Gambaran Dataset & EDA",
        "2. Model & Evaluasi",
        "3. Simulasi Prediksi",
    ]
)

# =============================================================================
# TAB 1: GAMBARAN DATASET & EDA
# =============================================================================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris Awal", f"{df_raw.shape[0]:,}")
    c2.metric("Baris Bersih", f"{df_clean.shape[0]:,}")
    c3.metric("Jumlah Fitur Asli", df_clean.shape[1] - 1)
    c4.metric("Rata-rata Panen", f"{df_clean[target_col].mean():,.1f} Kg")

    st.subheader("Pratinjau Data Bersih (`df_clean`)")
    st.dataframe(df_clean.head(15), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_hist = px.histogram(
            df_clean,
            x=target_col,
            nbins=30,
            marginal="box",
            title=f"Distribusi {target_col}",
            color_discrete_sequence=["teal"],
        )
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
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Uji Statistik Fitur Kategorikal (ANOVA, Kruskal-Wallis & Eta-squared)")
    st.dataframe(stat_df, use_container_width=True, hide_index=True)

    st.subheader("Korelasi Pearson Fitur Numerik terhadap Target")
    num_clean = df_clean.select_dtypes(include="float64").columns.tolist()
    target_corr = df_clean[num_clean].corr()[target_col].drop(target_col).sort_values()
    fig_corr = px.bar(
        x=target_corr.values,
        y=target_corr.index,
        orientation="h",
        color=target_corr.values,
        color_continuous_scale="RdBu",
        labels={"x": "Korelasi Pearson", "y": "Fitur"},
        title=f"Korelasi Fitur Numerik terhadap {target_col}",
    )
    fig_corr.update_layout(height=600)
    st.plotly_chart(fig_corr, use_container_width=True)

# =============================================================================
# TAB 2: MODEL & EVALUASI
# =============================================================================
with tab2:
    st.subheader("Perbandingan Final 4 Model (7 Skenario Baseline & Tuned)")
    st.dataframe(final_comparison, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        fig_rmse = px.bar(
            final_comparison.sort_values("RMSE", ascending=False),
            x="RMSE",
            y="Model",
            orientation="h",
            title="RMSE (Kg) — Lebih kecil lebih baik",
        )
        st.plotly_chart(fig_rmse, use_container_width=True)
    with c2:
        fig_mae = px.bar(
            final_comparison.sort_values("MAE", ascending=False),
            x="MAE",
            y="Model",
            orientation="h",
            title="MAE (Kg) — Lebih kecil lebih baik",
        )
        st.plotly_chart(fig_mae, use_container_width=True)
    with c3:
        fig_r2 = px.bar(
            final_comparison.sort_values("R2", ascending=True),
            x="R2",
            y="Model",
            orientation="h",
            title="R² — Lebih besar lebih baik",
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    st.subheader(
        f"Grouped PCA — Loadings PC_Agronomi (Explained Variance: {pipe_res['agro_var_pct']}%)"
    )
    st.dataframe(pipe_res["loadings_agro"], use_container_width=True, hide_index=True)

    st.subheader("Diagnostik Prediksi pada Data Uji (LightGBM — Grouped PCA)")
    diag_choice = st.selectbox(
        "Pilih Model Diagnostik:", ["LGBM Tuned", "LGBM Baseline"], key="diag_mdl"
    )
    y_test_v = pipe_res["y_test"].values
    y_pred_v = (
        pipe_res["pred_tuned"] if diag_choice == "LGBM Tuned" else pipe_res["pred_base"]
    )

    d1, d2 = st.columns(2)
    with d1:
        fig_scat = px.scatter(
            x=y_test_v,
            y=y_pred_v,
            opacity=0.6,
            labels={"x": "Aktual (Kg)", "y": "Prediksi (Kg)"},
            title=f"Aktual vs Prediksi — {diag_choice}",
        )
        min_v = float(min(y_test_v.min(), y_pred_v.min()))
        max_v = float(max(y_test_v.max(), y_pred_v.max()))
        fig_scat.add_shape(
            type="line",
            x0=min_v,
            y0=min_v,
            x1=max_v,
            y1=max_v,
            line=dict(color="red", dash="dash"),
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with d2:
        res_v = y_test_v - y_pred_v
        fig_res = px.histogram(
            x=res_v,
            nbins=30,
            labels={"x": "Residual (Kg)"},
            title=f"Distribusi Residual — {diag_choice}",
        )
        st.plotly_chart(fig_res, use_container_width=True)

# =============================================================================
# TAB 3: SIMULASI PREDIKSI
# =============================================================================
with tab3:
    st.subheader("Simulasi Prediksi Hasil Panen Padi (Kg)")

    st.markdown("**Langkah 1: Pilih Model Prediksi**")
    mdl_choice = st.selectbox(
        "Model (Pipeline Grouped PCA):",
        ["LGBM Tuned", "LGBM Baseline"],
        key="pred_mdl",
    )

    st.markdown("**Langkah 2: Masukkan Nilai Variabel Prediktor**")
    st.caption(
        "Seluruh nilai input sudah diisi otomatis dengan nilai **default** "
        "(median untuk numerik, modus untuk kategorikal)."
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
                min_v = float(df_clean[col_raw].min())
                max_v = float(df_clean[col_raw].max())
                input_dict[col_cl] = st.number_input(
                    col_raw,
                    min_value=min_v,
                    max_value=max_v,
                    value=med_v,
                    key=f"inp_{col_cl}",
                )

    st.markdown("**Langkah 3: Jalankan Prediksi**")
    if st.button("Prediksi Paddy Yield (Kg)", type="primary"):
        in_df = pd.DataFrame([input_dict])
        num_pca_arr = pipe_res["pca_transformer_num"].transform(in_df)
        pca_num_df = pd.DataFrame(num_pca_arr, columns=pipe_res["pca_num_names"])
        cat_df = in_df[pipe_res["pca_cat_cols"]].copy()
        for cc in pipe_res["pca_cat_cols"]:
            cat_df[cc] = pd.Categorical(
                cat_df[cc], categories=pipe_res["X_all"][cc].cat.categories
            )
        X_in_pca = pd.concat([pca_num_df, cat_df], axis=1)

        model_use = (
            pipe_res["lgbm_tuned"]
            if mdl_choice == "LGBM Tuned"
            else pipe_res["lgbm_base"]
        )
        y_hat = float(model_use.predict(X_in_pca)[0])
        st.success(f"### Estimasi Total Hasil Panen ({mdl_choice}): **{y_hat:,.2f} Kg**")
