"""Telco Customer Segmentation Dashboard.

Proyek mata kuliah Data Mining oleh Nazhira Alifa Prasetya (NRP 5003241052).

Dashboard ini hanya MEMBACA hasil ekspor notebook (folder data/).
Tidak ada proses clustering yang dijalankan ulang.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
APP_TITLE = "Telco Customer Segmentation Dashboard"
APP_SUBTITLE = "Clustering Analysis Using K-Means, K-Medoids, K-Modes, and K-Prototypes"
PROJECT_TITLE = (
    "Analisis Klaster untuk Data Metrik, Non-Metrik, dan Campuran "
    "(K-Means, K-Medoids, K-Modes, dan K-Prototypes)"
)
AUTHOR = "Nazhira Alifa Prasetya"
NRP = "5003241052"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"

NAVY = "#0f2a4a"
BLUE = "#2563b0"
SKY = "#4aa3df"
PALE = "#eaf4fc"
INK = "#1c2a3a"
MUTED = "#5b6b7f"
GRID = "#e6ebf2"

# Urutan warna tetap: Cluster 0, 1, 2, ... (lolos uji buta warna untuk 4 warna pertama)
CLUSTER_COLORS = [BLUE, SKY, "#c96f12", "#7a4fb5", "#1b8a6b", "#b03a63"]
CATEGORY_COLORS = [BLUE, "#c96f12", SKY, "#7a4fb5"]
NEUTRAL_CATEGORY = "#c3ccd8"
CHURN_COLORS = {"Yes": "#b4532a", "No": "#a9bdd6"}
SEQUENTIAL = [[0.0, "#f4f9fd"], [0.5, "#78b4e3"], [1.0, NAVY]]
DIVERGING = [[0.0, "#2563b0"], [0.5, "#eef0f3"], [1.0, "#c96f12"]]

ALGORITHMS = {
    "KMeans": {
        "label": "K-Means",
        "data_type": "Numerik",
        "eval_file": "kmeans_evaluation.csv",
        "cluster_col": "Cluster_KMeans",
        "cost_col": "Inertia",
        "distance": "Squared Euclidean pada fitur terstandardisasi",
        "silhouette_distance": "Euclidean (fitur numerik terstandardisasi)",
        "why": "Baseline partisi untuk data numerik. Pusat cluster berupa rata-rata.",
    },
    "KMedoids": {
        "label": "K-Medoids",
        "data_type": "Numerik",
        "eval_file": "kmedoids_evaluation.csv",
        "cluster_col": "Cluster_KMedoids",
        "cost_col": "Inertia",
        "distance": "Euclidean ke medoid",
        "silhouette_distance": "Euclidean (fitur numerik terstandardisasi)",
        "why": "Pusat cluster berupa observasi nyata (medoid), umumnya lebih tahan terhadap outlier.",
    },
    "KModes": {
        "label": "K-Modes",
        "data_type": "Kategorikal",
        "eval_file": "kmodes_evaluation.csv",
        "cluster_col": "Cluster_KModes",
        "cost_col": "Cost",
        "distance": "Jumlah ketidakcocokan kategori",
        "silhouette_distance": "Proporsi ketidakcocokan kategori",
        "why": "Dirancang untuk data kategorikal. Pusat cluster berupa modus.",
    },
    "KPrototypes": {
        "label": "K-Prototypes",
        "data_type": "Campuran",
        "eval_file": "kprototypes_evaluation.csv",
        "cluster_col": "Cluster_KPrototypes",
        "cost_col": "Cost",
        "distance": "Squared Euclidean + γ × ketidakcocokan kategori",
        "silhouette_distance": "Squared Euclidean + γ × ketidakcocokan kategori",
        "why": "Memakai fitur numerik dan kategorikal secara bersamaan.",
    },
}

SERVICE_FEATURES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
KEY_CATEGORICAL = [
    "Contract", "InternetService", "PaymentMethod",
    "OnlineSecurity", "TechSupport", "PaperlessBilling",
]
# Ambang (poin persentase) untuk menyebut suatu kategori "menonjol" dalam narasi
DISTINCT_THRESHOLD = 5.0


# ---------------------------------------------------------------------------
# Pemuatan data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_csv_file(path: str, modified: float) -> pd.DataFrame:
    """Baca CSV. `modified` membuat cache diperbarui jika file berubah."""
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_json_file(path: str, modified: float) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(filename: str, required: tuple[str, ...] = (), quiet: bool = False) -> pd.DataFrame | None:
    """Muat CSV dari data/. Mengembalikan None (dengan pesan) jika tidak dapat dipakai."""
    path = DATA_DIR / filename
    problem = None
    frame = None
    if not path.exists():
        problem = f"File `data/{filename}` tidak ditemukan."
    else:
        try:
            frame = read_csv_file(str(path), path.stat().st_mtime)
        except Exception as error:  # file rusak atau kosong
            problem = f"File `data/{filename}` tidak dapat dibaca: {error}"
    if frame is not None:
        missing = [column for column in required if column not in frame.columns]
        if missing:
            problem = f"File `data/{filename}` tidak memiliki kolom: {', '.join(missing)}."
        elif frame.empty:
            problem = f"File `data/{filename}` kosong."
    if problem:
        if not quiet:
            st.info(problem + " Bagian yang membutuhkannya tidak ditampilkan.")
        return None
    return frame


def load_metadata() -> dict:
    path = DATA_DIR / "notebook_metadata.json"
    if not path.exists():
        return {}
    try:
        return read_json_file(str(path), path.stat().st_mtime)
    except Exception:
        return {}


def load_results(quiet: bool = False) -> pd.DataFrame | None:
    frame = load_csv("telco_clustering_results.csv", ("Churn",), quiet=quiet)
    if frame is None:
        return None
    frame = frame.copy()
    if "SeniorCitizen" in frame.columns:
        frame["SeniorCitizen"] = frame["SeniorCitizen"].astype(str)
    return frame


def load_evaluation(key: str, quiet: bool = False) -> pd.DataFrame | None:
    info = ALGORITHMS[key]
    return load_csv(info["eval_file"], ("K", "Silhouette", info["cost_col"]), quiet=quiet)


def load_comparison(quiet: bool = False) -> pd.DataFrame | None:
    return load_csv("algorithm_comparison.csv", ("Algorithm", "Best K", "Silhouette Score"), quiet=quiet)


def load_summary(quiet: bool = False) -> pd.DataFrame | None:
    return load_csv("cluster_summary.csv", ("Algorithm", "Cluster", "Customers", "Customer Share (%)"), quiet=quiet)


def load_numeric_profiles(quiet: bool = False) -> pd.DataFrame | None:
    return load_csv("numeric_profiles.csv", ("Algorithm", "Cluster", "Feature", "Statistic", "Value"), quiet=quiet)


def load_categorical_profiles(quiet: bool = False) -> pd.DataFrame | None:
    frame = load_csv("categorical_profiles.csv", ("Algorithm", "Cluster", "Feature", "Category", "Percentage"), quiet=quiet)
    if frame is None:
        return None
    frame = frame.copy()
    frame["Category"] = frame["Category"].astype(str)
    return frame


def load_churn_profiles(quiet: bool = False) -> pd.DataFrame | None:
    """churn_profiles.csv menyimpan ID cluster di empat kolom Cluster_*; di sini digabung."""
    frame = load_csv(
        "churn_profiles.csv",
        ("Algorithm", "Cluster Churn Rate (%)", "Customers",
         "Overall Churn Rate (%)", "Difference (percentage points)"),
        quiet=quiet,
    )
    if frame is None:
        return None
    id_columns = [c for c in frame.columns if c.startswith("Cluster_")]
    if not id_columns:
        if not quiet:
            st.info("`data/churn_profiles.csv` tidak memiliki kolom ID cluster (`Cluster_*`).")
        return None
    frame = frame.copy()
    frame["Cluster"] = frame[id_columns].bfill(axis=1).iloc[:, 0]
    frame = frame.dropna(subset=["Cluster"])
    frame["Cluster"] = frame["Cluster"].astype(int)
    return frame.drop(columns=id_columns)


def overall_churn_rate() -> float | None:
    churn = load_churn_profiles(quiet=True)
    if churn is not None:
        return float(churn["Overall Churn Rate (%)"].iloc[0])
    results = load_results(quiet=True)
    if results is not None:
        return float((results["Churn"] == "Yes").mean() * 100)
    return None


def feature_lists(results: pd.DataFrame | None) -> tuple[list[str], list[str]]:
    """Daftar fitur diambil dari file profil, bukan ditulis manual."""
    numeric_profiles = load_numeric_profiles(quiet=True)
    categorical_profiles = load_categorical_profiles(quiet=True)
    numeric = list(numeric_profiles["Feature"].unique()) if numeric_profiles is not None else []
    categorical = list(categorical_profiles["Feature"].unique()) if categorical_profiles is not None else []
    if results is not None:
        numeric = [f for f in numeric if f in results.columns]
        categorical = [f for f in categorical if f in results.columns]
    return numeric, categorical


# ---------------------------------------------------------------------------
# Komponen tampilan
# ---------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        .block-container {{max-width: 1280px; padding-top: 3.2rem; padding-bottom: 3rem;}}
        h1, h2, h3 {{color: {NAVY}; letter-spacing: -0.01em;}}
        .page-kicker {{color: {MUTED}; margin: -0.4rem 0 1.4rem 0; font-size: 1.02rem;}}
        .stat-strip {{display: flex; flex-wrap: wrap; border-top: 2px solid {NAVY};
            border-bottom: 1px solid {GRID}; margin: 0.4rem 0 1.4rem 0;}}
        .stat {{flex: 1 1 150px; padding: 0.85rem 1rem 0.85rem 0;}}
        .stat-label {{font-size: 0.84rem; color: {MUTED};}}
        .stat-value {{font-size: 1.75rem; font-weight: 650; color: {NAVY}; line-height: 1.3;}}
        .stat-note {{font-size: 0.78rem; color: {MUTED};}}
        .note {{background: {PALE}; border-left: 4px solid {SKY}; padding: 0.8rem 1rem;
            margin: 0.4rem 0 1.1rem 0; color: {INK}; font-size: 0.94rem;}}
        [data-testid="stSidebar"] {{background: {NAVY};}}
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] h3 {{color: #f2f7fc;}}
        .side-sub {{font-size: 0.82rem; color: #b9d3ec !important; line-height: 1.45;}}
        .side-author {{font-size: 0.84rem; color: #f2f7fc !important; border-top: 1px solid rgba(255,255,255,0.18);
            padding-top: 0.8rem; margin-top: 1.2rem; line-height: 1.55;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, kicker: str) -> None:
    st.title(title)
    st.markdown(f"<div class='page-kicker'>{kicker}</div>", unsafe_allow_html=True)


def stat_strip(items: list[tuple]) -> None:
    """items: (label, nilai) atau (label, nilai, catatan)."""
    cells = []
    for item in items:
        note = f"<div class='stat-note'>{item[2]}</div>" if len(item) > 2 else ""
        cells.append(
            f"<div class='stat'><div class='stat-label'>{item[0]}</div>"
            f"<div class='stat-value'>{item[1]}</div>{note}</div>"
        )
    st.markdown(f"<div class='stat-strip'>{''.join(cells)}</div>", unsafe_allow_html=True)


def note(html: str) -> None:
    st.markdown(f"<div class='note'>{html}</div>", unsafe_allow_html=True)


def fmt(value, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:,.{digits}f}"


def fmt_int(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{int(value):,}"


def cluster_name(cluster) -> str:
    return f"Cluster {int(cluster)}"


def cluster_color_map(clusters) -> dict[str, str]:
    return {cluster_name(c): CLUSTER_COLORS[int(c) % len(CLUSTER_COLORS)] for c in clusters}


def style_figure(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        title=dict(text=title or "", font=dict(size=15, color=NAVY), x=0, xanchor="left"),
        margin=dict(l=20, r=10, t=70 if title else 30, b=20),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=INK, size=12.5),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""),
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True, title_standoff=10)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True, title_standoff=10)
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False})


def table(frame: pd.DataFrame, **kwargs) -> None:
    st.dataframe(frame, hide_index=True, width="stretch", **kwargs)


# ---------------------------------------------------------------------------
# Grafik yang dipakai bersama
# ---------------------------------------------------------------------------
def line_by_k(evaluation: pd.DataFrame, column: str, title: str, best_k: int | None, y_title: str) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=evaluation["K"], y=evaluation[column], mode="lines+markers",
            line=dict(color=BLUE, width=2), marker=dict(size=9, color=BLUE),
            hovertemplate="K = %{x}<br>" + y_title + " = %{y:,.4f}<extra></extra>",
            showlegend=False,
        )
    )
    if best_k is not None and best_k in set(evaluation["K"]):
        value = evaluation.loc[evaluation["K"] == best_k, column].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[best_k], y=[value], mode="markers",
                marker=dict(size=17, color="rgba(0,0,0,0)", line=dict(color="#c96f12", width=3)),
                name=f"K terpilih = {best_k}", hoverinfo="skip",
            )
        )
    fig.update_xaxes(dtick=1, title="Jumlah cluster (K)")
    fig.update_yaxes(title=y_title)
    return style_figure(fig, 340, title)


def cluster_size_chart(summary: pd.DataFrame) -> go.Figure:
    data = summary.sort_values("Cluster")
    names = [cluster_name(c) for c in data["Cluster"]]
    colors = cluster_color_map(data["Cluster"])
    fig = go.Figure(
        go.Bar(
            x=names, y=data["Customers"], marker_color=[colors[n] for n in names],
            text=[f"{int(n):,} ({s:.2f}%)" for n, s in zip(data["Customers"], data["Customer Share (%)"])],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>%{y:,} pelanggan<extra></extra>",
        )
    )
    fig.update_yaxes(title="Jumlah pelanggan", range=[0, data["Customers"].max() * 1.15])
    return style_figure(fig, 360, "Jumlah pelanggan per cluster")


def churn_rate_chart(churn: pd.DataFrame, title: str = "Churn rate per cluster") -> go.Figure:
    data = churn.sort_values("Cluster")
    names = [cluster_name(c) for c in data["Cluster"]]
    colors = cluster_color_map(data["Cluster"])
    overall = float(data["Overall Churn Rate (%)"].iloc[0])
    fig = go.Figure(
        go.Bar(
            x=names, y=data["Cluster Churn Rate (%)"], marker_color=[colors[n] for n in names],
            text=[f"{v:.2f}%" for v in data["Cluster Churn Rate (%)"]],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>Churn rate %{y:.2f}%<extra></extra>", showlegend=False,
        )
    )
    fig.add_hline(y=overall, line_dash="dash", line_color=NAVY)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=NAVY, dash="dash"),
                             name=f"Overall {overall:.2f}%"))
    fig.update_yaxes(title="Churn rate (%)", range=[0, max(data["Cluster Churn Rate (%)"].max(), overall) * 1.2])
    return style_figure(fig, 360, title)


def churn_stack_chart(results: pd.DataFrame, groups: pd.Series, title: str, order: list[str],
                      horizontal: bool = False) -> go.Figure:
    """Stacked bar 100% untuk Churn Yes/No."""
    counts = pd.crosstab(groups, results["Churn"]).reindex(order)
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for status in ["Yes", "No"]:
        if status not in counts.columns:
            continue
        values = shares[status]
        fig.add_bar(
            x=values if horizontal else order, y=order if horizontal else values,
            orientation="h" if horizontal else "v",
            name=f"Churn {status}", marker_color=CHURN_COLORS[status],
            marker_line=dict(color="white", width=1.5),
            text=[f"{v:.1f}%" for v in values], textposition="inside",
            textangle=0,
            customdata=np.column_stack([counts[status], values, order]),
            hovertemplate="%{customdata[2]}<br>Churn " + status
                          + ": %{customdata[0]:,} pelanggan (%{customdata[1]:.2f}%)<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    if horizontal:
        fig.update_xaxes(title="Persentase pelanggan (%)", range=[0, 100])
        fig.update_yaxes(autorange="reversed")
    else:
        fig.update_yaxes(title="Persentase pelanggan (%)", range=[0, 100])
    return style_figure(fig, 390, title)


def numeric_heatmap(profiles: pd.DataFrame, key: str, results: pd.DataFrame | None) -> go.Figure:
    """Warna: selisih rata-rata cluster terhadap rata-rata seluruh data (dalam simpangan baku).
    Tanpa dataset lengkap, warna dinormalisasi antar-cluster saja."""
    means = (
        profiles[(profiles["Algorithm"] == key) & (profiles["Statistic"] == "mean")]
        .pivot(index="Feature", columns="Cluster", values="Value")
    )
    features = list(profiles["Feature"].unique())
    means = means.reindex(features)
    if results is not None and all(f in results.columns for f in features):
        color = means.sub(results[features].mean(), axis=0).div(results[features].std(), axis=0)
        legend = "Selisih dari<br>rata-rata total<br>(simpangan baku)"
    else:
        spread = means.std(axis=1).replace(0, np.nan)
        color = means.sub(means.mean(axis=1), axis=0).div(spread, axis=0).fillna(0)
        legend = "Posisi relatif<br>antar-cluster"
    limit = max(float(np.nanmax(np.abs(color.values))), 0.5)
    fig = go.Figure(
        go.Heatmap(
            z=color.values, x=[cluster_name(c) for c in means.columns], y=features,
            text=[[f"{v:,.2f}" for v in row] for row in means.values], texttemplate="%{text}",
            colorscale=DIVERGING, zmin=-limit, zmax=limit, xgap=3, ygap=3,
            colorbar=dict(title=dict(text=legend, font=dict(size=11))),
            hovertemplate="%{x}<br>%{y}<br>Rata-rata: %{text}<br>Skor warna: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return style_figure(fig, 330, "Heatmap profil numerik (angka = rata-rata asli)")


def category_stack_chart(categorical: pd.DataFrame, key: str, feature: str) -> go.Figure:
    data = categorical[(categorical["Algorithm"] == key) & (categorical["Feature"] == feature)]
    categories = sorted(data["Category"].unique())
    colors, index = {}, 0
    for category in categories:
        if category.startswith("No ") and category.endswith("service"):
            colors[category] = NEUTRAL_CATEGORY
        else:
            colors[category] = CATEGORY_COLORS[index % len(CATEGORY_COLORS)]
            index += 1
    fig = go.Figure()
    for category in categories:
        part = data[data["Category"] == category].sort_values("Cluster")
        fig.add_bar(
            x=[cluster_name(c) for c in part["Cluster"]], y=part["Percentage"], name=category,
            marker_color=colors[category], marker_line=dict(color="white", width=1.5),
            text=[f"{v:.1f}%" if v >= 5 else "" for v in part["Percentage"]], textposition="inside",
            hovertemplate="%{x}<br>" + category + ": %{y:.2f}%<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Persentase dalam cluster (%)", range=[0, 100.5])
    return style_figure(fig, 420, f"Distribusi {feature} per cluster")


def category_heatmap(categorical: pd.DataFrame, key: str, features: list[str]) -> go.Figure:
    data = categorical[(categorical["Algorithm"] == key) & (categorical["Feature"].isin(features))].copy()
    data["Row"] = data["Feature"] + " = " + data["Category"]
    pivot = data.pivot(index="Row", columns="Cluster", values="Percentage")
    order = [row for f in features for row in data.loc[data["Feature"] == f, "Row"].drop_duplicates()]
    pivot = pivot.reindex(order)
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=[cluster_name(c) for c in pivot.columns], y=pivot.index,
            colorscale=SEQUENTIAL, zmin=0, zmax=100, texttemplate="%{z:.1f}", xgap=3, ygap=2,
            colorbar=dict(title="%", thickness=12, len=min(1.0, 320 / max(320, 26 * len(order)))),
            hovertemplate="%{x}<br>%{y}<br>%{z:.2f}%<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", automargin=True)
    return style_figure(fig, max(360, 26 * len(order) + 90), "Heatmap persentase kategori (% dalam cluster)")


def scatter_chart(results: pd.DataFrame, cluster_col: str, x: str, y: str) -> go.Figure:
    data = results[[x, y, cluster_col]].copy()
    data["Segmen"] = data[cluster_col].map(cluster_name)
    clusters = sorted(data[cluster_col].unique())
    fig = px.scatter(
        data, x=x, y=y, color="Segmen", opacity=0.45, render_mode="webgl",
        category_orders={"Segmen": [cluster_name(c) for c in clusters]},
        color_discrete_map=cluster_color_map(clusters),
    )
    fig.update_traces(marker=dict(size=5))
    style_figure(fig, 430, f"{x} vs {y}")
    fig.update_layout(legend=dict(itemsizing="constant"))
    return fig


def dominant_table(categorical: pd.DataFrame, key: str) -> pd.DataFrame:
    """Kategori terbanyak per cluster beserta selisih terhadap kategori kedua."""
    rows = []
    data = categorical[categorical["Algorithm"] == key]
    for (cluster, feature), group in data.groupby(["Cluster", "Feature"], sort=False):
        ranked = group.sort_values("Percentage", ascending=False)
        top = ranked.iloc[0]
        second = ranked.iloc[1] if len(ranked) > 1 else None
        rows.append({
            "Cluster": cluster_name(cluster),
            "Fitur": feature,
            "Kategori terbanyak": top["Category"],
            "Persentase (%)": top["Percentage"],
            "Kategori kedua": second["Category"] if second is not None else "—",
            "Persentase kedua (%)": second["Percentage"] if second is not None else np.nan,
            "Sifat": "Mayoritas (>50%)" if top["Percentage"] > 50 else "Hanya pluralitas",
        })
    return pd.DataFrame(rows).sort_values("Cluster", kind="stable")


def numeric_wide_table(profiles: pd.DataFrame, key: str) -> pd.DataFrame:
    data = profiles[profiles["Algorithm"] == key]
    wide = data.pivot_table(index=["Cluster", "Feature"], columns="Statistic", values="Value", sort=False).reset_index()
    wide["Cluster"] = wide["Cluster"].map(cluster_name)
    wide.columns.name = None
    names = {"mean": "Rata-rata", "median": "Median", "std": "Simpangan baku", "Feature": "Fitur"}
    return wide.sort_values("Cluster", kind="stable").rename(columns=names).round(2)


# ---------------------------------------------------------------------------
# Narasi otomatis
# ---------------------------------------------------------------------------
def overall_category_share(results: pd.DataFrame | None, feature: str) -> pd.Series | None:
    if results is None or feature not in results.columns:
        return None
    return results[feature].astype(str).value_counts(normalize=True) * 100


def distinctive_categories(categorical: pd.DataFrame, results: pd.DataFrame, key: str, cluster: int) -> pd.DataFrame:
    """Kategori yang porsinya di cluster lebih tinggi daripada di seluruh data."""
    data = categorical[(categorical["Algorithm"] == key) & (categorical["Cluster"] == cluster)]
    rows = []
    for _, row in data.iterrows():
        overall = overall_category_share(results, row["Feature"])
        if overall is None:
            continue
        base = float(overall.get(row["Category"], 0.0))
        rows.append({
            "Fitur": row["Feature"], "Kategori": row["Category"],
            "Cluster (%)": row["Percentage"], "Seluruh data (%)": round(base, 2),
            "Selisih (poin)": round(row["Percentage"] - base, 2),
        })
    frame = pd.DataFrame(rows)
    return frame.sort_values("Selisih (poin)", ascending=False) if not frame.empty else frame


def narrative_categories(distinct: pd.DataFrame, limit: int = 6) -> pd.DataFrame:
    """Satu kategori per fitur. 'No internet/phone service' dilewati karena
    mengulang informasi InternetService = No dan PhoneService = No."""
    if distinct.empty:
        return distinct
    keep = distinct[
        (distinct["Selisih (poin)"] >= DISTINCT_THRESHOLD)
        & ~distinct["Kategori"].isin(["No internet service", "No phone service"])
    ]
    return keep.drop_duplicates("Fitur").head(limit)


def category_phrase(row: pd.Series) -> str:
    category = row["Kategori"]
    if row["Fitur"] == "SeniorCitizen":
        category = {"1": "1 (lansia)", "0": "0 (bukan lansia)"}.get(category, category)
    return (f"**{row['Fitur']} = {category}** ({row['Cluster (%)']:.1f}% dibanding "
            f"{row['Seluruh data (%)']:.1f}% di seluruh data)")


def build_narrative(key: str, cluster: int) -> list[str]:
    """Narasi disusun dari file hasil; tidak ada angka yang ditulis manual."""
    summary = load_summary(quiet=True)
    numeric = load_numeric_profiles(quiet=True)
    categorical = load_categorical_profiles(quiet=True)
    churn = load_churn_profiles(quiet=True)
    results = load_results(quiet=True)
    paragraphs = []

    if summary is not None:
        row = summary[(summary["Algorithm"] == key) & (summary["Cluster"] == cluster)]
        if not row.empty:
            paragraphs.append(
                f"Cluster {cluster} pada {ALGORITHMS[key]['label']} berisi "
                f"**{int(row['Customers'].iloc[0]):,} pelanggan** "
                f"({row['Customer Share (%)'].iloc[0]:.2f}% dari data)."
            )

    if numeric is not None and results is not None:
        data = numeric[(numeric["Algorithm"] == key) & (numeric["Cluster"] == cluster)
                       & (numeric["Statistic"] == "mean")]
        parts = []
        for _, row in data.iterrows():
            feature = row["Feature"]
            if feature not in results.columns:
                continue
            base = results[feature].mean()
            gap = (row["Value"] - base) / results[feature].std()
            position = "mendekati" if abs(gap) < 0.1 else ("lebih tinggi dari" if gap > 0 else "lebih rendah dari")
            parts.append(f"rata-rata {feature} {row['Value']:,.2f} ({position} rata-rata total {base:,.2f})")
        if parts:
            paragraphs.append("Secara numerik: " + "; ".join(parts) + ".")

    if categorical is not None and results is not None:
        picked = narrative_categories(distinctive_categories(categorical, results, key, cluster))
        if picked.empty:
            paragraphs.append(
                f"Tidak ada kategori yang porsinya minimal {DISTINCT_THRESHOLD:.0f} poin di atas porsi seluruh data."
            )
        else:
            paragraphs.append("Kategori yang relatif lebih banyak dijumpai: "
                              + "; ".join(category_phrase(r) for _, r in picked.iterrows()) + ".")

    if churn is not None:
        row = churn[(churn["Algorithm"] == key) & (churn["Cluster"] == cluster)]
        if not row.empty:
            gap = row["Difference (percentage points)"].iloc[0]
            word = "lebih tinggi" if gap > 0 else ("lebih rendah" if gap < 0 else "sama")
            paragraphs.append(
                f"Churn rate cluster ini **{row['Cluster Churn Rate (%)'].iloc[0]:.2f}%**, {word} "
                f"{abs(gap):.2f} poin persentase dibanding churn rate keseluruhan "
                f"({row['Overall Churn Rate (%)'].iloc[0]:.2f}%). Ini asosiasi deskriptif, bukan hubungan sebab-akibat."
            )

    if "KModes" == key:
        paragraphs.append("Catatan: fitur numerik tidak dipakai untuk membentuk cluster K-Modes; "
                          "angka numerik di atas hanya untuk profiling.")
    if key in ("KMeans", "KMedoids"):
        paragraphs.append(f"Catatan: fitur kategorikal tidak dipakai untuk membentuk cluster "
                          f"{ALGORITHMS[key]['label']}; kategori di atas hanya untuk profiling.")
    return paragraphs


def retention_ideas(key: str, cluster: int, results: pd.DataFrame, categorical: pd.DataFrame) -> list[str]:
    """Ide retensi berbasis aturan: muncul hanya jika profil aktual cluster memenuhi syarat."""
    distinct = distinctive_categories(categorical, results, key, cluster)
    if distinct.empty:
        return []

    def over(feature: str, category: str):
        hit = distinct[(distinct["Fitur"] == feature) & (distinct["Kategori"] == category)
                       & (distinct["Selisih (poin)"] >= DISTINCT_THRESHOLD)]
        return None if hit.empty else hit.iloc[0]

    ideas = []
    rules = [
        ("Contract", "Month-to-month",
         "Uji penawaran insentif untuk beralih ke kontrak satu atau dua tahun."),
        ("PaymentMethod", "Electronic check",
         "Telusuri pengalaman pembayaran dan uji ajakan beralih ke pembayaran otomatis."),
        ("TechSupport", "No",
         "Uji penawaran percobaan atau bundling TechSupport."),
        ("OnlineSecurity", "No",
         "Uji penawaran percobaan atau bundling OnlineSecurity."),
        ("InternetService", "Fiber optic",
         "Survei kualitas layanan dan persepsi harga pelanggan Fiber optic."),
    ]
    for feature, category, action in rules:
        row = over(feature, category)
        if row is not None:
            ideas.append(f"{action} Dasar: {category_phrase(row)}.")
    if cluster_col_available(results, key):
        subset = results[results[ALGORITHMS[key]["cluster_col"]] == cluster]
        if "tenure" in results.columns and subset["tenure"].mean() < results["tenure"].mean():
            ideas.append(
                "Perkuat onboarding dan pemantauan pada masa awal berlangganan. "
                f"Dasar: rata-rata tenure {subset['tenure'].mean():.1f} bulan dibanding "
                f"{results['tenure'].mean():.1f} bulan di seluruh data."
            )
    return ideas


def cluster_col_available(results: pd.DataFrame | None, key: str) -> bool:
    return results is not None and ALGORITHMS[key]["cluster_col"] in results.columns


# ---------------------------------------------------------------------------
# PAGE 1 — Overview
# ---------------------------------------------------------------------------
def page_overview() -> None:
    page_header(APP_TITLE, APP_SUBTITLE)
    st.markdown(f"**{PROJECT_TITLE}**  \nProyek mata kuliah Data Mining · {AUTHOR} (NRP {NRP})")
    st.write(
        "Penelitian ini mengelompokkan pelanggan perusahaan telekomunikasi (dataset Telco Customer Churn) "
        "berdasarkan karakteristik numerik, kategorikal, dan gabungan keduanya. Dashboard menampilkan hasil "
        "yang sudah diekspor dari notebook tanpa melatih ulang model."
    )

    results = load_results()
    comparison = load_comparison()
    numeric, categorical = feature_lists(results)
    overall = overall_churn_rate()
    stat_strip([
        ("Total pelanggan", fmt_int(len(results)) if results is not None else "—"),
        ("Fitur numerik", str(len(numeric)) if numeric else "—"),
        ("Fitur kategorikal", str(len(categorical)) if categorical else "—"),
        ("Algoritma dibandingkan", str(len(comparison)) if comparison is not None else "—"),
        ("Overall churn rate", f"{overall:.2f}%" if overall is not None else "—"),
    ])

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Tujuan clustering")
        st.write(
            "Mencari segmen pelanggan dengan karakteristik serupa, lalu mendeskripsikan setiap segmen "
            "(tenure, tagihan, layanan, kontrak, dan pembayaran). **Churn tidak dipakai untuk membentuk "
            "cluster**; variabel ini hanya dipakai sesudahnya untuk profiling."
        )
        st.subheader("Mengapa empat algoritma?")
        st.write(
            "Dataset berisi tipe data campuran. Setiap algoritma memakai ukuran kemiripan yang sesuai dengan "
            "tipe datanya, sehingga segmentasi dapat dilihat dari sudut numerik (K-Means, K-Medoids), "
            "kategorikal (K-Modes), dan campuran (K-Prototypes)."
        )
    with right:
        st.subheader("Distribusi Churn")
        if results is not None:
            counts = results["Churn"].value_counts().reindex(["Yes", "No"]).dropna()
            fig = go.Figure(go.Bar(
                x=[f"Churn {i}" for i in counts.index], y=counts.values,
                marker_color=[CHURN_COLORS[i] for i in counts.index],
                text=[f"{int(v):,} ({v / len(results) * 100:.2f}%)" for v in counts.values],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{x}: %{y:,} pelanggan<extra></extra>",
            ))
            fig.update_yaxes(title="Jumlah pelanggan", range=[0, counts.max() * 1.18])
            show(style_figure(fig, 330), "overview_churn")

    st.subheader("Distribusi fitur numerik")
    if results is not None and numeric:
        for column, feature in zip(st.columns(len(numeric)), numeric):
            with column:
                fig = go.Figure(go.Histogram(
                    x=results[feature], nbinsx=30, marker_color=BLUE,
                    marker_line=dict(color="white", width=1),
                    hovertemplate="Rentang %{x}<br>%{y:,} pelanggan<extra></extra>",
                ))
                fig.update_xaxes(title=feature)
                fig.update_yaxes(title="Frekuensi")
                show(style_figure(fig, 290, feature), f"overview_hist_{feature}")
        stats = results[numeric].agg(["mean", "median", "std", "min", "max"]).T.round(2).reset_index()
        stats.columns = ["Fitur", "Rata-rata", "Median", "Simpangan baku", "Minimum", "Maksimum"]
        table(stats)
        st.caption("TotalCharges yang kosong pada data asli diisi 0 di notebook sebelum analisis.")
    elif results is not None:
        st.info("Daftar fitur numerik tidak tersedia karena file profil tidak dapat dibaca.")

    st.subheader("Empat algoritma dan jenis datanya")
    rows = []
    for key, info in ALGORITHMS.items():
        used = {"Numerik": numeric, "Kategorikal": categorical, "Campuran": numeric + categorical}[info["data_type"]]
        rows.append({
            "Algoritma": info["label"], "Jenis data": info["data_type"],
            "Jumlah fitur": str(len(used)) if used else "—",
            "Ukuran dissimilarity": info["distance"], "Peran dalam penelitian": info["why"],
        })
    st.table(pd.DataFrame(rows).set_index("Algoritma"))
    if numeric and categorical:
        with st.expander("Daftar fitur"):
            st.markdown(f"**Numerik:** {', '.join(numeric)}")
            st.markdown(f"**Kategorikal:** {', '.join(categorical)}")


# ---------------------------------------------------------------------------
# PAGE 2 — Algorithm Comparison
# ---------------------------------------------------------------------------
def comparison_table(comparison: pd.DataFrame) -> pd.DataFrame:
    metadata = load_metadata()
    sample_sizes = metadata.get("silhouette_sample_size", {})
    rows = []
    for key, info in ALGORITHMS.items():
        match = comparison[comparison["Algorithm"] == info["label"]]
        if match.empty:
            continue
        best_k = int(match["Best K"].iloc[0])
        row = {
            "Algoritma": info["label"], "Jenis data": info["data_type"], "K optimal": best_k,
            "Silhouette": fmt(match["Silhouette Score"].iloc[0]),
            "Davies-Bouldin": "—", "Calinski-Harabasz": "—", "Inertia / Cost": "—",
            "Sampel Silhouette": fmt_int(sample_sizes.get(key)),
        }
        evaluation = load_evaluation(key, quiet=True)
        if evaluation is not None:
            at_k = evaluation[evaluation["K"] == best_k]
            if not at_k.empty:
                if "Davies-Bouldin" in at_k:
                    row["Davies-Bouldin"] = fmt(at_k["Davies-Bouldin"].iloc[0])
                if "Calinski-Harabasz" in at_k:
                    row["Calinski-Harabasz"] = fmt(at_k["Calinski-Harabasz"].iloc[0], 2)
                row["Inertia / Cost"] = f"{at_k[info['cost_col']].iloc[0]:,.2f} ({info['cost_col']})"
        rows.append(row)
    return pd.DataFrame(rows)


def page_comparison() -> None:
    page_header("Algorithm Comparison", "Hasil evaluasi empat algoritma pada K terpilih")
    note(
        "<b>Catatan metodologis.</b> Skor antar-algoritma <b>tidak dapat dipakai sebagai peringkat mutlak</b>. "
        "Setiap algoritma memakai tipe fitur dan ukuran dissimilarity yang berbeda, dan Silhouette dihitung pada "
        "sampel dengan ukuran yang berbeda (lihat kolom Sampel Silhouette). Inertia/cost juga berbeda satuan. "
        "Inertia K-Medoids dihitung hanya pada sampel fitting."
    )
    comparison = load_comparison()
    if comparison is None:
        return
    summary_table = comparison_table(comparison)
    table(summary_table)
    st.caption("“—” berarti metrik tidak dihitung atau tidak diekspor untuk algoritma tersebut. "
               "Kolom Silhouette berasal dari algorithm_comparison.csv; metrik lain dari file evaluasi pada K terpilih.")

    colors = [BLUE] * len(comparison)
    left, right = st.columns(2, gap="large")
    with left:
        fig = go.Figure(go.Bar(
            x=comparison["Algorithm"], y=comparison["Silhouette Score"], marker_color=colors,
            text=[f"{v:.4f}" for v in comparison["Silhouette Score"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>Silhouette %{y:.4f}<extra></extra>",
        ))
        fig.update_yaxes(title="Silhouette Score", range=[0, comparison["Silhouette Score"].max() * 1.18])
        show(style_figure(fig, 360, "Silhouette Score pada K terpilih"), "cmp_silhouette")
    with right:
        fig = go.Figure(go.Bar(
            x=comparison["Algorithm"], y=comparison["Best K"], marker_color=[SKY] * len(comparison),
            text=comparison["Best K"], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>K = %{y}<extra></extra>",
        ))
        fig.update_yaxes(title="Jumlah cluster", dtick=1, range=[0, comparison["Best K"].max() + 1])
        show(style_figure(fig, 360, "Jumlah cluster terpilih"), "cmp_k")

    st.subheader("Cara membaca metrik")
    st.markdown(
        "- **Silhouette Score**: semakin tinggi semakin baik.\n"
        "- **Davies-Bouldin Index**: semakin rendah semakin baik.\n"
        "- **Calinski-Harabasz Index**: semakin tinggi semakin baik.\n"
        "- **Inertia / cost**: menunjukkan penurunan biaya clustering. Nilainya cenderung turun saat K bertambah, "
        "sehingga yang dilihat adalah titik ketika penurunan mulai melandai (elbow)."
    )
    st.write("K pada notebook dipilih berdasarkan **Silhouette tertinggi** pada rentang K yang diuji.")

    st.subheader("Grafik evaluasi per algoritma")
    for tab, (key, info) in zip(st.tabs([i["label"] for i in ALGORITHMS.values()]), ALGORITHMS.items()):
        with tab:
            evaluation = load_evaluation(key)
            if evaluation is not None:
                evaluation_charts(key, evaluation, selected_k(key), prefix="cmp")

    results = load_results(quiet=True)
    if cluster_col_available(results, "KMeans") and cluster_col_available(results, "KMedoids"):
        cross = pd.crosstab(results["Cluster_KMeans"], results["Cluster_KMedoids"])
        if cross.shape == (2, 2):
            direct = np.trace(cross.values)
            agreement = max(direct, cross.values.sum() - direct) / cross.values.sum() * 100
            st.subheader("Kemiripan partisi K-Means dan K-Medoids")
            st.write(
                f"Setelah penomoran cluster dicocokkan, **{agreement:.2f}%** pelanggan masuk ke kelompok yang "
                "berpadanan pada kedua algoritma. Nomor cluster bersifat arbitrer, jadi Cluster 0 pada satu "
                "algoritma belum tentu sama dengan Cluster 0 pada algoritma lain."
            )
            cross.index = [f"K-Means {cluster_name(c)}" for c in cross.index]
            cross.columns = [f"K-Medoids {cluster_name(c)}" for c in cross.columns]
            table(cross.reset_index().rename(columns={"index": ""}))
            st.caption("Tabulasi silang tambahan dari telco_clustering_results.csv (tidak ada di notebook).")


def selected_k(key: str) -> int | None:
    comparison = load_comparison(quiet=True)
    if comparison is None:
        return None
    match = comparison[comparison["Algorithm"] == ALGORITHMS[key]["label"]]
    return None if match.empty else int(match["Best K"].iloc[0])


def evaluation_charts(key: str, evaluation: pd.DataFrame, best_k: int | None, prefix: str) -> None:
    cost = ALGORITHMS[key]["cost_col"]
    cost_title = f"Elbow Method ({cost})"
    if key == "KMedoids":
        cost_title = "Elbow Method (Inertia pada sampel)"
    left, right = st.columns(2, gap="large")
    with left:
        show(line_by_k(evaluation, cost, cost_title, best_k, cost), f"{prefix}_{key}_cost")
    with right:
        show(line_by_k(evaluation, "Silhouette", "Silhouette Score", best_k, "Silhouette"), f"{prefix}_{key}_sil")
    extra = [c for c in ("Davies-Bouldin", "Calinski-Harabasz") if c in evaluation.columns]
    if extra:
        for column, metric in zip(st.columns(2, gap="large"), extra):
            direction = "lebih rendah lebih baik" if metric == "Davies-Bouldin" else "lebih tinggi lebih baik"
            with column:
                show(line_by_k(evaluation, metric, f"{metric} ({direction})", best_k, metric),
                     f"{prefix}_{key}_{metric}")


# ---------------------------------------------------------------------------
# PAGE 3–6 — analisis per algoritma
# ---------------------------------------------------------------------------
def algorithm_stats(key: str) -> None:
    info = ALGORITHMS[key]
    best_k = selected_k(key)
    evaluation = load_evaluation(key, quiet=True)
    at_k = None
    if evaluation is not None and best_k is not None:
        rows = evaluation[evaluation["K"] == best_k]
        at_k = None if rows.empty else rows.iloc[0]
    items = [("Cluster terpilih (K)", "—" if best_k is None else str(best_k))]
    items.append(("Silhouette", fmt(None if at_k is None else at_k["Silhouette"])))
    if key == "KMeans":
        items.append(("Davies-Bouldin", fmt(None if at_k is None else at_k.get("Davies-Bouldin"))))
        items.append(("Calinski-Harabasz", fmt(None if at_k is None else at_k.get("Calinski-Harabasz"), 2)))
    label = "Inertia (sampel)" if key == "KMedoids" else ("Inertia" if key == "KMeans" else "Clustering cost")
    items.append((label, fmt(None if at_k is None else at_k[info["cost_col"]], 2)))
    if key == "KPrototypes":
        gamma = load_metadata().get("gamma")
        items.append(("Gamma (γ)", "—" if gamma is None else f"{gamma:.4f}"))
    stat_strip(items)


def section_evaluation(key: str) -> None:
    evaluation = load_evaluation(key)
    if evaluation is None:
        return
    best_k = selected_k(key)
    evaluation_charts(key, evaluation, best_k, prefix="page")
    st.markdown("**Hasil evaluasi untuk setiap K yang diuji**")
    table(evaluation, column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in evaluation.columns if c != "K"
    })
    silhouette_k = int(evaluation.loc[evaluation["Silhouette"].idxmax(), "K"])
    st.write(f"Silhouette tertinggi pada rentang yang diuji dicapai di **K = {silhouette_k}**.")
    ranked = evaluation.sort_values("Silhouette", ascending=False)
    if len(ranked) > 1:
        second = ranked.iloc[1]
        st.write(
            f"Nilai tertinggi kedua ada di K = {int(second['K'])} ({second['Silhouette']:.4f}), "
            f"selisih {ranked['Silhouette'].iloc[0] - second['Silhouette']:.4f} dari yang tertinggi."
        )
    if {"Davies-Bouldin", "Calinski-Harabasz"} <= set(evaluation.columns):
        dbi_k = int(evaluation.loc[evaluation["Davies-Bouldin"].idxmin(), "K"])
        ch_k = int(evaluation.loc[evaluation["Calinski-Harabasz"].idxmax(), "K"])
        if len({silhouette_k, dbi_k, ch_k}) > 1:
            note(
                f"<b>Metrik tidak sepakat.</b> Silhouette memilih K = {silhouette_k}, Davies-Bouldin memilih "
                f"K = {dbi_k}, dan Calinski-Harabasz memilih K = {ch_k}. Notebook mengikuti aturan Silhouette "
                "tertinggi; perbedaan ini perlu dilaporkan sebagai trade-off."
            )


def section_sizes(key: str) -> None:
    summary = load_summary()
    if summary is None:
        return
    data = summary[summary["Algorithm"] == key]
    if data.empty:
        st.info(f"Ringkasan cluster untuk {ALGORITHMS[key]['label']} tidak tersedia.")
        return
    show(cluster_size_chart(data), f"{key}_size")


def section_numeric(key: str, scatters: list[tuple[str, str]]) -> None:
    results = load_results(quiet=not scatters)
    profiles = load_numeric_profiles()
    if scatters and cluster_col_available(results, key):
        for column, (x, y) in zip(st.columns(len(scatters), gap="large"), scatters):
            with column:
                if {x, y} <= set(results.columns):
                    show(scatter_chart(results, ALGORITHMS[key]["cluster_col"], x, y), f"{key}_{x}_{y}")
                else:
                    st.info(f"Kolom {x} atau {y} tidak tersedia.")
        st.caption("Sumbu memakai nilai asli (belum distandardisasi). Klik legenda untuk menyembunyikan cluster.")
    elif scatters and results is not None:
        st.info(f"Kolom label `{ALGORITHMS[key]['cluster_col']}` tidak tersedia.")
    if profiles is None:
        return
    if profiles[profiles["Algorithm"] == key].empty:
        st.info("Profil numerik untuk algoritma ini tidak tersedia.")
        return
    show(numeric_heatmap(profiles, key, results), f"{key}_numheat")
    st.caption("Warna menunjukkan posisi terhadap rata-rata seluruh pelanggan: oranye lebih tinggi, biru lebih rendah.")
    st.markdown("**Rata-rata, median, dan simpangan baku**")
    table(numeric_wide_table(profiles, key))


def section_categorical(key: str, show_dominant: bool = True) -> None:
    categorical = load_categorical_profiles()
    if categorical is None:
        return
    data = categorical[categorical["Algorithm"] == key]
    if data.empty:
        st.info("Profil kategorikal untuk algoritma ini tidak tersedia.")
        return
    features = list(data["Feature"].unique())
    default = features.index("Contract") if "Contract" in features else 0
    feature = st.selectbox("Pilih fitur untuk stacked bar", features, index=default, key=f"{key}_feature")
    show(category_stack_chart(categorical, key, feature), f"{key}_stack")

    show_all = st.toggle("Tampilkan semua fitur pada heatmap", value=False, key=f"{key}_all")
    if show_all:
        chosen = features
    else:
        chosen = st.multiselect("Fitur pada heatmap", features,
                                default=[f for f in KEY_CATEGORICAL if f in features], key=f"{key}_heat_features")
    if chosen:
        show(category_heatmap(categorical, key, chosen), f"{key}_catheat")

    if show_dominant:
        st.markdown("**Kategori terbanyak setiap cluster**")
        st.caption("Baca bersama persentasenya. “Hanya pluralitas” berarti kategori teratas tidak mencapai lebih "
                   "dari separuh anggota, sehingga tidak tepat disebut dominan.")
        table(dominant_table(categorical, key))


def section_churn(key: str, with_distribution: bool = True) -> None:
    churn = load_churn_profiles()
    if churn is None:
        return
    data = churn[churn["Algorithm"] == key]
    if data.empty:
        st.info("Profil churn untuk algoritma ini tidak tersedia.")
        return
    results = load_results(quiet=True)
    columns = st.columns(2, gap="large") if with_distribution else [st.container()]
    with columns[0]:
        show(churn_rate_chart(data), f"{key}_churnrate")
    if with_distribution:
        with columns[1]:
            if cluster_col_available(results, key):
                col = ALGORITHMS[key]["cluster_col"]
                order = [cluster_name(c) for c in sorted(results[col].unique())]
                show(churn_stack_chart(results, results[col].map(cluster_name), "Distribusi Churn per cluster", order),
                     f"{key}_churnstack")
            else:
                st.info("Distribusi Churn Yes/No membutuhkan telco_clustering_results.csv.")
    view = data[["Cluster", "Customers", "Cluster Churn Rate (%)", "Overall Churn Rate (%)",
                 "Difference (percentage points)"]].sort_values("Cluster").copy()
    view["Cluster"] = view["Cluster"].map(cluster_name)
    table(view)
    st.caption("Churn tidak dipakai untuk membentuk cluster; angka ini hanya profiling sesudah clustering.")


def page_kmeans() -> None:
    page_header("K-Means Analysis", "Segmentasi berdasarkan fitur numerik terstandardisasi")
    algorithm_stats("KMeans")
    tabs = st.tabs(["Evaluasi K", "Segmen & profil numerik", "Profil kategorikal", "Churn"])
    with tabs[0]:
        section_evaluation("KMeans")
    with tabs[1]:
        section_sizes("KMeans")
        section_numeric("KMeans", [("tenure", "MonthlyCharges"), ("MonthlyCharges", "TotalCharges")])
    with tabs[2]:
        section_categorical("KMeans")
    with tabs[3]:
        section_churn("KMeans")


def page_kmedoids() -> None:
    page_header("K-Medoids Analysis", "Segmentasi numerik dengan medoid sebagai pusat cluster")
    metadata = load_metadata()
    size = metadata.get("medoid_fit_sample_size")
    size_text = f"{size:,} observasi" if size else "sebuah sampel observasi"
    seed = metadata.get("random_state")
    seed_text = f" (random_state {seed})" if seed is not None else ""
    note(
        f"<b>Catatan metodologi.</b> PAM dijalankan pada satu sampel acak berisi {size_text}{seed_text} untuk "
        "mengurangi beban komputasi. Setelah itu seluruh pelanggan dialokasikan ke medoid terdekat (jarak "
        "Euclidean). Ini <b>bukan PAM penuh</b> pada seluruh dataset dan <b>bukan CLARA</b> (tidak ada "
        "pengambilan sampel berulang untuk memilih medoid terbaik). Silhouette dan Inertia dihitung pada sampel "
        "tersebut."
    )
    algorithm_stats("KMedoids")
    tabs = st.tabs(["Evaluasi K", "Segmen & profil numerik", "Profil kategorikal", "Churn"])
    with tabs[0]:
        section_evaluation("KMedoids")
        st.caption("Notebook hanya memplot Silhouette untuk K-Medoids. Kurva elbow di sini memakai kolom Inertia "
                   "yang sudah diekspor pada kmedoids_evaluation.csv.")
    with tabs[1]:
        section_sizes("KMedoids")
        section_numeric("KMedoids", [("tenure", "MonthlyCharges"), ("MonthlyCharges", "TotalCharges")])
    with tabs[2]:
        section_categorical("KMedoids")
    with tabs[3]:
        section_churn("KMedoids")


def page_kmodes() -> None:
    page_header("K-Modes Analysis", "Segmentasi berdasarkan fitur kategorikal")
    algorithm_stats("KModes")
    tabs = st.tabs(["Evaluasi", "Segmen & kategori", "Churn"])
    with tabs[0]:
        section_evaluation("KModes")
    with tabs[1]:
        section_sizes("KModes")
        section_categorical("KModes")
    with tabs[2]:
        section_churn("KModes")


def page_kprototypes() -> None:
    page_header("K-Prototypes Analysis", "Segmentasi data campuran numerik dan kategorikal")
    algorithm_stats("KPrototypes")
    metadata = load_metadata()
    gamma = metadata.get("gamma")

    st.subheader("Cara K-Prototypes mengukur ketidakmiripan")
    st.latex(r"d(x, q) = \sum_{j \in \text{numerik}} (x_j - q_j)^2 \; + \; \gamma "
             r"\sum_{k \in \text{kategorikal}} \delta(x_k, q_k), \quad "
             r"\delta = \begin{cases} 0 & x_k = q_k \\ 1 & x_k \neq q_k \end{cases}")
    st.markdown(
        "- **Komponen numerik**: squared Euclidean distance pada fitur terstandardisasi.\n"
        "- **Komponen kategorikal**: jumlah kategori yang tidak cocok dengan prototype.\n"
        "- **γ (gamma)**: bobot penyeimbang. Semakin besar γ, semakin besar pengaruh fitur kategorikal."
    )
    if gamma is not None:
        st.write(f"Notebook memakai **γ = {gamma:.4f}**, dengan aturan {metadata.get('gamma_rule', '—')}. "
                 f"Artinya setiap ketidakcocokan kategori menambah jarak sebesar {gamma:g}.")
    else:
        st.info("Nilai gamma tidak tersedia (data/notebook_metadata.json tidak ditemukan).")

    tabs = st.tabs(["Evaluasi", "Segmen & profil numerik", "Profil kategorikal", "Churn"])
    with tabs[0]:
        section_evaluation("KPrototypes")
    with tabs[1]:
        section_sizes("KPrototypes")
        section_numeric("KPrototypes", [("tenure", "MonthlyCharges")])
    with tabs[2]:
        section_categorical("KPrototypes")
    with tabs[3]:
        section_churn("KPrototypes")


# ---------------------------------------------------------------------------
# PAGE 7 — Customer Churn Insights
# ---------------------------------------------------------------------------
def page_churn() -> None:
    page_header("Customer Churn Insights", "Membaca hasil clustering terhadap Churn")
    note(
        "<b>Churn tidak digunakan untuk membentuk cluster.</b> Variabel ini hanya dipakai setelah clustering "
        "untuk profiling dan analisis deskriptif. Seluruh temuan di halaman ini adalah <b>asosiasi "
        "deskriptif</b>, bukan bukti sebab-akibat."
    )
    churn = load_churn_profiles()
    results = load_results()
    categorical = load_categorical_profiles()

    if churn is not None:
        ordered = churn.copy()
        ordered["Label"] = ordered["Algorithm"].map(lambda k: ALGORITHMS.get(k, {}).get("label", k))
        highest = ordered.loc[ordered["Cluster Churn Rate (%)"].idxmax()]
        lowest = ordered.loc[ordered["Cluster Churn Rate (%)"].idxmin()]
        stat_strip([
            ("Overall churn rate", f"{ordered['Overall Churn Rate (%)'].iloc[0]:.2f}%"),
            ("Churn rate cluster tertinggi", f"{highest['Cluster Churn Rate (%)']:.2f}%",
             f"{highest['Label']}, {cluster_name(highest['Cluster'])}"),
            ("Churn rate cluster terendah", f"{lowest['Cluster Churn Rate (%)']:.2f}%",
             f"{lowest['Label']}, {cluster_name(lowest['Cluster'])}"),
        ])

        labels = [i["label"] for i in ALGORITHMS.values() if i["label"] in set(ordered["Label"])]
        overall = float(ordered["Overall Churn Rate (%)"].iloc[0])
        fig = go.Figure()
        for cluster in sorted(ordered["Cluster"].unique()):
            part = ordered[ordered["Cluster"] == cluster].set_index("Label").reindex(labels)
            fig.add_bar(
                x=labels, y=part["Cluster Churn Rate (%)"], name=cluster_name(cluster),
                marker_color=CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)],
                text=["" if pd.isna(v) else f"{v:.2f}%" for v in part["Cluster Churn Rate (%)"]],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{x}<br>" + cluster_name(cluster) + ": %{y:.2f}%<extra></extra>",
            )
        fig.add_hline(y=overall, line_dash="dash", line_color=NAVY)
        fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(color=NAVY, dash="dash"),
                        name=f"Overall {overall:.2f}%")
        fig.update_layout(barmode="group", bargroupgap=0.06)
        fig.update_yaxes(title="Churn rate (%)", range=[0, ordered["Cluster Churn Rate (%)"].max() * 1.18])
        show(style_figure(fig, 420, "Churn rate cluster antar-algoritma"), "churn_grouped")
        st.caption("Nomor cluster hanya berlaku di dalam algoritma yang sama. Warna yang sama pada algoritma "
                   "berbeda tidak berarti segmen yang sama.")

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            if results is not None:
                groups = pd.concat([
                    pd.DataFrame({
                        "Group": [f"{info['label']} · C{int(c)}" for c in results[info["cluster_col"]]],
                        "Churn": results["Churn"].values,
                    })
                    for key, info in ALGORITHMS.items() if cluster_col_available(results, key)
                ], ignore_index=True) if any(cluster_col_available(results, k) for k in ALGORITHMS) else None
                if groups is not None:
                    order = [f"{info['label']} · C{int(c)}"
                             for key, info in ALGORITHMS.items() if cluster_col_available(results, key)
                             for c in sorted(results[info["cluster_col"]].unique())]
                    show(churn_stack_chart(groups, groups["Group"], "Komposisi Churn Yes dan No", order,
                                           horizontal=True),
                         "churn_stack_all")
        with right:
            pivot = ordered.pivot(index="Label", columns="Cluster", values="Cluster Churn Rate (%)").reindex(labels)
            heat = go.Figure(go.Heatmap(
                z=pivot.values, x=[cluster_name(c) for c in pivot.columns], y=pivot.index,
                text=[["—" if pd.isna(v) else f"{v:.2f}%" for v in row] for row in pivot.values],
                texttemplate="%{text}", colorscale=SEQUENTIAL, zmin=0, xgap=3, ygap=3,
                colorbar=dict(title="%", thickness=12), hoverongaps=False,
                hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
            ))
            heat.update_yaxes(autorange="reversed")
            show(style_figure(heat, 390, "Heatmap churn rate per cluster"), "churn_heat")

        st.subheader("Perbandingan dengan overall churn rate")
        ranking = ordered.sort_values("Difference (percentage points)", ascending=False).copy()
        ranking["Cluster"] = ranking["Cluster"].map(cluster_name)
        ranking["Posisi"] = np.where(ranking["Difference (percentage points)"] > 0,
                                     "Relatif tinggi (di atas overall)", "Relatif rendah (di bawah / sama)")
        table(ranking[["Label", "Cluster", "Customers", "Cluster Churn Rate (%)",
                       "Difference (percentage points)", "Posisi"]].rename(columns={"Label": "Algoritma"}))

        if results is not None and categorical is not None:
            churn_interpretation(ordered, results, categorical)

    if results is not None:
        churn_associations(results)

    insights = load_csv("business_insights.csv", ("Algorithm", "Cluster", "Insight", "Recommendation"))
    if insights is not None:
        with st.expander("Insight dan rekomendasi awal dari notebook (business_insights.csv, teks asli)"):
            st.caption("Rekomendasi pada notebook berupa dua templat berdasarkan posisi churn. Kata “didominasi” "
                       "pada teks Insight berarti kategori terbanyak, yang kadang jauh di bawah 50%.")
            view = insights.copy()
            view["Algorithm"] = view["Algorithm"].map(lambda k: ALGORITHMS.get(k, {}).get("label", k))
            for _, row in view.iterrows():
                st.markdown(f"**{row['Algorithm']} · {cluster_name(row['Cluster'])}**")
                st.text(row["Insight"])
                st.markdown(f"*Rekomendasi:* {row['Recommendation']}")


def churn_interpretation(churn: pd.DataFrame, results: pd.DataFrame, categorical: pd.DataFrame) -> None:
    st.subheader("Interpretasi bisnis per algoritma")
    available = [k for k in ALGORITHMS if k in set(churn["Algorithm"])]
    key = st.selectbox(
        "Algoritma", available,
        index=available.index("KPrototypes") if "KPrototypes" in available else 0,
        format_func=lambda k: ALGORITHMS[k]["label"], key="churn_algorithm",
    )
    st.caption("Pilihan awal bukan berarti algoritma tersebut paling baik.")
    data = churn[churn["Algorithm"] == key].sort_values("Cluster Churn Rate (%)", ascending=False)
    groups = [
        ("Churn rate relatif tinggi", data[data["Difference (percentage points)"] > 0]),
        ("Churn rate relatif rendah", data[data["Difference (percentage points)"] <= 0]),
    ]
    for column, (title, part) in zip(st.columns(2, gap="large"), groups):
        with column:
            st.markdown(f"#### {title}")
            if part.empty:
                st.write("Tidak ada cluster pada kelompok ini.")
            for _, row in part.iterrows():
                cluster = int(row["Cluster"])
                st.markdown(f"**{cluster_name(cluster)}** · churn {row['Cluster Churn Rate (%)']:.2f}% "
                            f"({row['Difference (percentage points)']:+.2f} poin)")
                if cluster_col_available(results, key):
                    subset = results[results[ALGORITHMS[key]["cluster_col"]] == cluster]
                    if {"tenure", "MonthlyCharges"} <= set(subset.columns):
                        st.markdown(f"Rata-rata tenure {subset['tenure'].mean():.1f} bulan, "
                                    f"MonthlyCharges {subset['MonthlyCharges'].mean():.2f}.")
                picked = narrative_categories(distinctive_categories(categorical, results, key, cluster), limit=5)
                if not picked.empty:
                    st.markdown("\n".join(f"- {category_phrase(r)}" for _, r in picked.iterrows()))

    st.markdown("#### Rekomendasi strategi retensi")
    st.write(
        "Ide berikut disusun otomatis dari profil cluster: sebuah ide hanya muncul jika porsi kategorinya minimal "
        f"{DISTINCT_THRESHOLD:.0f} poin di atas porsi seluruh data (atau rata-rata tenure di bawah rata-rata total). "
        "Anggap sebagai **hipotesis yang perlu diuji** (misalnya dengan A/B test), karena data ini tidak "
        "membuktikan bahwa tindakan tersebut akan menurunkan churn."
    )
    for _, row in data.iterrows():
        cluster = int(row["Cluster"])
        with st.expander(f"{cluster_name(cluster)} · churn {row['Cluster Churn Rate (%)']:.2f}%",
                         expanded=row["Difference (percentage points)"] > 0):
            if row["Difference (percentage points)"] > 0:
                ideas = retention_ideas(key, cluster, results, categorical)
                if ideas:
                    st.markdown("\n".join(f"- {idea}" for idea in ideas))
                else:
                    st.write("Profil cluster ini tidak memenuhi syarat aturan mana pun. Lakukan analisis lanjutan.")
            else:
                st.write("Churn rate cluster ini tidak di atas overall. Pertahankan pengalaman pelanggan, pantau "
                         "secara berkala, dan pelajari karakteristiknya sebagai pembanding.")


def churn_rate_by(results: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    flag = (results["Churn"] == "Yes")
    frame = flag.groupby(groups, observed=True).agg(["mean", "size"]).reset_index()
    frame.columns = ["Kelompok", "Churn rate (%)", "Pelanggan"]
    frame["Churn rate (%)"] = (frame["Churn rate (%)"] * 100).round(2)
    return frame


def simple_rate_chart(frame: pd.DataFrame, title: str, overall: float) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=frame["Kelompok"].astype(str), y=frame["Churn rate (%)"], marker_color=BLUE,
        text=[f"{v:.1f}%" for v in frame["Churn rate (%)"]], textposition="outside", cliponaxis=False,
        customdata=frame["Pelanggan"],
        hovertemplate="%{x}<br>Churn rate %{y:.2f}%<br>%{customdata:,} pelanggan<extra></extra>",
    ))
    fig.add_hline(y=overall, line_dash="dash", line_color=NAVY)
    fig.update_yaxes(title="Churn rate (%)", range=[0, max(frame["Churn rate (%)"].max(), overall) * 1.2])
    return style_figure(fig, 340, title)


def churn_associations(results: pd.DataFrame) -> None:
    st.subheader("Hubungan kontrak, tenure, dan layanan dengan distribusi churn")
    st.caption("Agregasi deskriptif tambahan yang dihitung dari telco_clustering_results.csv pada seluruh "
               "pelanggan (tidak ada di notebook dan tidak bergantung pada cluster). Garis putus-putus = overall.")
    overall = (results["Churn"] == "Yes").mean() * 100
    charts = []
    if "Contract" in results.columns:
        charts.append(("Contract", churn_rate_by(results, results["Contract"])))
    if "tenure" in results.columns:
        bins = pd.cut(results["tenure"], [-1, 12, 24, 48, np.inf],
                      labels=["0–12 bulan", "13–24 bulan", "25–48 bulan", ">48 bulan"])
        charts.append(("Kelompok tenure", churn_rate_by(results, bins)))
    if "InternetService" in results.columns:
        charts.append(("InternetService", churn_rate_by(results, results["InternetService"])))
    if charts:
        for column, (title, frame) in zip(st.columns(len(charts), gap="medium"), charts):
            with column:
                show(simple_rate_chart(frame, title, overall), f"assoc_{title}")
        st.markdown("\n".join(
            f"- **{title}**: churn rate tertinggi pada *{f.loc[f['Churn rate (%)'].idxmax(), 'Kelompok']}* "
            f"({f['Churn rate (%)'].max():.2f}%), terendah pada "
            f"*{f.loc[f['Churn rate (%)'].idxmin(), 'Kelompok']}* ({f['Churn rate (%)'].min():.2f}%)."
            for title, f in charts
        ))
        st.caption("Batas kelompok tenure (12, 24, 48 bulan) dibuat untuk tampilan dashboard ini.")

    services = [s for s in SERVICE_FEATURES if s in results.columns]
    if services:
        rows = []
        for service in services:
            frame = churn_rate_by(results, results[service]).set_index("Kelompok")["Churn rate (%)"]
            rows.append({"Layanan": service, **frame.to_dict()})
        st.markdown("**Churn rate (%) menurut status layanan tambahan**")
        table(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# PAGE 8 — Cluster Profiling
# ---------------------------------------------------------------------------
def page_profiling() -> None:
    page_header("Cluster Profiling", "Karakteristik satu cluster secara lebih mendalam")
    summary = load_summary()
    if summary is None:
        return
    available = [k for k in ALGORITHMS if k in set(summary["Algorithm"])]
    if not available:
        st.info("Tidak ada algoritma yang dikenali pada cluster_summary.csv.")
        return
    left, right = st.columns(2)
    key = left.selectbox("Algoritma", available, format_func=lambda k: ALGORITHMS[k]["label"], key="profile_algorithm")
    clusters = sorted(int(c) for c in summary.loc[summary["Algorithm"] == key, "Cluster"])
    cluster = right.selectbox("Cluster", clusters, format_func=cluster_name, key=f"profile_cluster_{key}")

    row = summary[(summary["Algorithm"] == key) & (summary["Cluster"] == cluster)].iloc[0]
    churn = load_churn_profiles()
    churn_row = None
    if churn is not None:
        match = churn[(churn["Algorithm"] == key) & (churn["Cluster"] == cluster)]
        churn_row = None if match.empty else match.iloc[0]
    stat_strip([
        ("Jumlah pelanggan", fmt_int(row["Customers"])),
        ("Persentase anggota", f"{row['Customer Share (%)']:.2f}%"),
        ("Churn rate", "—" if churn_row is None else f"{churn_row['Cluster Churn Rate (%)']:.2f}%"),
        ("Selisih dari overall", "—" if churn_row is None
         else f"{churn_row['Difference (percentage points)']:+.2f} poin"),
    ])

    st.subheader("Ringkasan karakteristik")
    for paragraph in build_narrative(key, cluster):
        st.markdown(paragraph)

    results = load_results(quiet=True)
    numeric = load_numeric_profiles()
    if numeric is not None:
        st.subheader("Fitur numerik")
        data = numeric[(numeric["Algorithm"] == key) & (numeric["Cluster"] == cluster)]
        wide = data.pivot_table(index="Feature", columns="Statistic", values="Value", sort=False)
        view = pd.DataFrame({"Fitur": wide.index})
        for source, label in [("mean", "Rata-rata cluster"), ("median", "Median cluster"), ("std", "Simpangan baku")]:
            if source in wide.columns:
                view[label] = wide[source].values.round(2)
        if results is not None and set(wide.index) <= set(results.columns):
            view["Rata-rata seluruh data"] = results[list(wide.index)].mean().values.round(2)
            view["Median seluruh data"] = results[list(wide.index)].median().values.round(2)
        table(view)

    categorical = load_categorical_profiles()
    if categorical is not None:
        st.subheader("Distribusi fitur kategorikal")
        data = categorical[(categorical["Algorithm"] == key) & (categorical["Cluster"] == cluster)]
        if data.empty:
            st.info("Profil kategorikal tidak tersedia.")
            return
        features = list(data["Feature"].unique())
        default = features.index("Contract") if "Contract" in features else 0
        feature = st.selectbox("Fitur", features, index=default, key="profile_feature")
        part = data[data["Feature"] == feature]
        fig = go.Figure()
        fig.add_bar(
            y=part["Category"], x=part["Percentage"], orientation="h", name=cluster_name(cluster),
            marker_color=BLUE, text=[f"{v:.2f}%" for v in part["Percentage"]], textposition="outside",
            cliponaxis=False,
        )
        base = overall_category_share(results, feature)
        if base is not None:
            values = [float(base.get(c, 0.0)) for c in part["Category"]]
            fig.add_bar(
                y=part["Category"], x=values, orientation="h", name="Seluruh data",
                marker_color=NEUTRAL_CATEGORY, text=[f"{v:.2f}%" for v in values], textposition="outside",
                cliponaxis=False,
            )
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Persentase (%)", range=[0, 115])
        fig.update_yaxes(autorange="reversed", automargin=True)
        show(style_figure(fig, max(300, 95 * len(part)), f"{feature}: cluster vs seluruh data"), "profile_cat")

        st.markdown("**Persentase seluruh kategori pada cluster ini**")
        if results is not None:
            full = distinctive_categories(categorical, results, key, cluster).sort_index()
        else:
            full = data[["Feature", "Category", "Percentage"]].rename(
                columns={"Feature": "Fitur", "Category": "Kategori", "Percentage": "Cluster (%)"})
        table(full, height=460)
        st.download_button(
            "Unduh profil kategorikal cluster (CSV)", full.to_csv(index=False).encode("utf-8"),
            file_name=f"profil_{key}_cluster{cluster}.csv", mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Navigasi
# ---------------------------------------------------------------------------
PAGES = {
    "Overview": page_overview,
    "Algorithm Comparison": page_comparison,
    "K-Means Analysis": page_kmeans,
    "K-Medoids Analysis": page_kmedoids,
    "K-Modes Analysis": page_kmodes,
    "K-Prototypes Analysis": page_kprototypes,
    "Customer Churn Insights": page_churn,
    "Cluster Profiling": page_profiling,
}


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📊",
        layout="wide",
    )
    inject_css()
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=56)
        st.markdown("### Telco Customer Segmentation")
        st.markdown("<div class='side-sub'>Clustering Analysis · Data Mining</div>", unsafe_allow_html=True)
        st.write("")
        choice = st.radio("Navigasi", list(PAGES), key="navigation", label_visibility="collapsed")
        st.markdown(f"<div class='side-author'>{AUTHOR}<br>NRP {NRP}</div>", unsafe_allow_html=True)
    PAGES[choice]()


if __name__ == "__main__":
    main()
