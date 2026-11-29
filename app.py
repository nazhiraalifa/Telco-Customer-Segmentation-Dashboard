# =====================================================================
# Telco Customer Segmentation using K-Prototypes
# Dashboard Streamlit - Project Analisis Klaster
# Nama : Nazhira Alifa Prasetya
# NRP  : 5003241052
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import StandardScaler
from kmodes.kprototypes import KPrototypes

# ---------------------------------------------------------------------
# Pengaturan halaman
# ---------------------------------------------------------------------
st.set_page_config(page_title="Telco Customer Segmentation", page_icon="📊", layout="wide")

RANDOM_STATE = 42
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
WARNA_UTAMA = "#3B6EA8"   # biru
WARNA_CHURN = "#C0504D"   # merah (khusus Churn = Yes)
WARNA_ABU = "#9AA5B1"     # abu-abu (Churn = No)


# ---------------------------------------------------------------------
# 1. Memuat dan membersihkan data (sama seperti preprocessing di notebook)
# ---------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/telco_cleaned.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)   # dijadikan kategorik
    df["Churn"] = df["Churn"].astype(str)
    return df


@st.cache_data
def load_evaluation():
    return pd.read_csv("data/kprototypes_evaluation.csv")


df = load_data()
evaluation_df = load_evaluation()

# Churn TIDAK ikut menjadi fitur clustering
CATEGORICAL_FEATURES = [c for c in df.columns if c not in NUMERIC_FEATURES + ["Churn"]]


# ---------------------------------------------------------------------
# 2. Fungsi K-Prototypes (di-cache per nilai K)
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_kprototypes(k):
    """Jalankan K-Prototypes dengan K tertentu, lalu kembalikan data + label cluster."""
    # Standardisasi fitur numerik
    X_numeric = StandardScaler().fit_transform(df[NUMERIC_FEATURES])
    X_categorical = df[CATEGORICAL_FEATURES].astype(str).to_numpy()
    X_mixed = np.concatenate([X_numeric, X_categorical], axis=1).astype(object)
    categorical_indices = list(range(len(NUMERIC_FEATURES), X_mixed.shape[1]))

    # Gamma = 0.5 x rata-rata standar deviasi numerik (sama seperti notebook)
    gamma_value = 0.5 * np.std(X_numeric, axis=0).mean()

    model = KPrototypes(
        n_clusters=k, init="Huang", n_init=5,
        gamma=gamma_value, random_state=RANDOM_STATE, verbose=0,
    )
    labels = model.fit_predict(X_mixed, categorical=categorical_indices)

    result = df.copy()
    result["Cluster"] = labels
    return result


# ---------------------------------------------------------------------
# 3. Sidebar: navigasi dan pilihan K
# ---------------------------------------------------------------------
st.sidebar.title("📊 Telco Segmentation")
st.sidebar.caption("K-Prototypes Clustering")

halaman = st.sidebar.radio(
    "Menu",
    ["Overview", "Cluster Evaluation", "Cluster Analysis", "Cluster Profiling", "Churn Analysis"],
)

st.sidebar.divider()
k = st.sidebar.selectbox(
    "Jumlah cluster (K)", [2, 3, 4, 5, 6], index=1,
    help="Berlaku untuk menu Cluster Analysis, Cluster Profiling, dan Churn Analysis.",
)
st.sidebar.caption("Model dihitung ulang setiap K diganti.")

st.sidebar.divider()
st.sidebar.markdown("**Nazhira Alifa Prasetya**  \nNRP 5003241052")

st.title("Telco Customer Segmentation using K-Prototypes")


# Halaman cluster membutuhkan hasil model
if halaman in ["Cluster Analysis", "Cluster Profiling", "Churn Analysis"]:
    with st.spinner(f"Menjalankan K-Prototypes dengan K = {k} ..."):
        result = run_kprototypes(k)


# ---------------------------------------------------------------------
# A. Overview
# ---------------------------------------------------------------------
if halaman == "Overview":
    st.subheader("Overview")
    st.write(
        "Project ini mengelompokkan pelanggan perusahaan telekomunikasi menggunakan dataset "
        "**Telco Customer Churn**. Karena data berisi variabel numerik dan kategorik, "
        "digunakan satu algoritma, yaitu **K-Prototypes**. Variabel **Churn tidak dipakai "
        "untuk membentuk cluster**; Churn hanya dipakai setelah clustering untuk membantu interpretasi."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Pelanggan", f"{len(df):,}")
    c2.metric("Jumlah Variabel", df.shape[1])
    c3.metric("Fitur Numerik", len(NUMERIC_FEATURES))
    c4.metric("Fitur Kategorik", len(CATEGORICAL_FEATURES))
    st.caption(
        f"Jumlah variabel sudah termasuk Churn. Fitur clustering = "
        f"{len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)} variabel (Churn tidak ikut)."
    )

    st.markdown("#### Distribusi Churn")
    churn_count = df["Churn"].value_counts().reindex(["No", "Yes"])
    churn_pct = churn_count / churn_count.sum() * 100

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(churn_count.index, churn_count.values, color=[WARNA_ABU, WARNA_CHURN])
    for bar, jumlah, persen in zip(bars, churn_count.values, churn_pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{jumlah:,}\n({persen:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Jumlah Pelanggan")
    ax.set_xlabel("Churn")
    ax.set_ylim(0, churn_count.max() * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    with st.expander("Lihat contoh data"):
        st.dataframe(df.head(10), width="stretch")
    with st.expander("Daftar fitur yang digunakan"):
        st.write("**Numerik:**", ", ".join(NUMERIC_FEATURES))
        st.write("**Kategorik:**", ", ".join(CATEGORICAL_FEATURES))


# ---------------------------------------------------------------------
# B. Cluster Evaluation
# ---------------------------------------------------------------------
elif halaman == "Cluster Evaluation":
    st.subheader("Cluster Evaluation")
    st.write("Evaluasi K-Prototypes untuk K = 2 sampai 6 menggunakan nilai **Cost** dan **Silhouette Score**.")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(evaluation_df["K"], evaluation_df["Cost"], marker="o", color=WARNA_UTAMA)
        ax.set_title("Cost K-Prototypes")
        ax.set_xlabel("Jumlah Cluster (K)")
        ax.set_ylabel("Cost")
        ax.set_xticks(evaluation_df["K"])
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(evaluation_df["K"], evaluation_df["Silhouette"], marker="o", color=WARNA_UTAMA)
        ax.set_title("Silhouette Score")
        ax.set_xlabel("Jumlah Cluster (K)")
        ax.set_ylabel("Silhouette")
        ax.set_xticks(evaluation_df["K"])
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    st.markdown("#### Tabel Hasil Evaluasi")
    st.dataframe(
        evaluation_df.style.format({"Cost": "{:,.2f}", "Silhouette": "{:.4f}"}),
        width="stretch", hide_index=True,
    )

    best = evaluation_df.loc[evaluation_df["Silhouette"].idxmax()]
    st.success(
        f"Silhouette Score tertinggi ada pada **K = {int(best['K'])}** "
        f"(nilai {best['Silhouette']:.4f})."
    )

    st.markdown("#### Cara Membaca Metrik")
    st.markdown(
        """
- **Cost**: total jarak data ke pusat clusternya. Nilainya hampir selalu turun saat K bertambah,
  jadi cost kecil tidak otomatis berarti K terbaik. Cari titik di mana penurunannya mulai melandai (metode *elbow*).
- **Silhouette Score**: ukuran seberapa baik data cocok dengan clusternya sendiri dibanding cluster lain.
  Nilainya berkisar -1 sampai 1; **semakin tinggi semakin baik** pemisahan cluster.
- Jangan memilih K hanya dari satu angka. Pertimbangkan juga ukuran cluster dan apakah karakteristiknya mudah dijelaskan.
        """
    )


# ---------------------------------------------------------------------
# C. Cluster Analysis
# ---------------------------------------------------------------------
elif halaman == "Cluster Analysis":
    st.subheader(f"Cluster Analysis (K = {k})")
    st.write(f"Data dikelompokkan menjadi **{k} cluster** menggunakan K-Prototypes.")

    jumlah = result["Cluster"].value_counts().sort_index()

    st.markdown("#### Jumlah Pelanggan per Cluster")
    kolom = st.columns(k)
    for i, c in enumerate(jumlah.index):
        persen = jumlah[c] / len(result) * 100
        kolom[i].metric(f"Cluster {c}", f"{jumlah[c]:,}", f"{persen:.1f}% dari total", delta_color="off")

    st.markdown("#### Distribusi Cluster")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar([f"Cluster {c}" for c in jumlah.index], jumlah.values, color=WARNA_UTAMA)
    for bar, v in zip(bars, jumlah.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Jumlah Pelanggan")
    ax.set_ylim(0, jumlah.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)


# ---------------------------------------------------------------------
# D. Cluster Profiling
# ---------------------------------------------------------------------
elif halaman == "Cluster Profiling":
    st.subheader(f"Cluster Profiling (K = {k})")
    st.write("Karakteristik setiap cluster berdasarkan rata-rata variabel numerik dan kategori yang paling sering muncul.")

    st.markdown("#### Rata-rata Variabel Numerik")
    profil_numerik = result.groupby("Cluster")[NUMERIC_FEATURES].mean().round(2)
    profil_numerik.insert(0, "Jumlah Pelanggan", result["Cluster"].value_counts().sort_index())
    st.dataframe(profil_numerik, width="stretch")

    # Grafik rata-rata numerik
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, kolom in zip(axes, NUMERIC_FEATURES):
        ax.bar(profil_numerik.index.astype(str), profil_numerik[kolom], color=WARNA_UTAMA)
        ax.set_title(f"Rata-rata {kolom}")
        ax.set_xlabel("Cluster")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("#### Karakteristik Kategorik yang Paling Dominan")
    st.caption("Setiap sel berisi kategori yang paling sering muncul di cluster tersebut beserta persentasenya.")

    dominan = {}
    for c, grup in result.groupby("Cluster"):
        baris = {}
        for fitur in CATEGORICAL_FEATURES:
            top = grup[fitur].value_counts(normalize=True)
            baris[fitur] = f"{top.index[0]} ({top.iloc[0] * 100:.0f}%)"
        dominan[f"Cluster {c}"] = baris
    st.dataframe(pd.DataFrame(dominan), width="stretch")


# ---------------------------------------------------------------------
# E. Churn Analysis
# ---------------------------------------------------------------------
elif halaman == "Churn Analysis":
    st.subheader(f"Churn Analysis (K = {k})")
    st.write("Churn tidak dipakai untuk membentuk cluster. Di sini Churn hanya digunakan untuk membandingkan cluster.")

    churn_pct = (pd.crosstab(result["Cluster"], result["Churn"], normalize="index") * 100).round(2)
    churn_pct = churn_pct.reindex(columns=["No", "Yes"], fill_value=0)
    churn_rate_total = (result["Churn"] == "Yes").mean() * 100

    # Grafik batang
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(churn_pct))
    lebar = 0.38
    bar_no = ax.bar(x - lebar / 2, churn_pct["No"], lebar, label="Churn No", color=WARNA_ABU)
    bar_yes = ax.bar(x + lebar / 2, churn_pct["Yes"], lebar, label="Churn Yes", color=WARNA_CHURN)
    for bars in (bar_no, bar_yes):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cluster {c}" for c in churn_pct.index])
    ax.set_ylabel("Persentase (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    # Tabel
    tabel = churn_pct.rename(columns={"No": "Churn No (%)", "Yes": "Churn Yes (%)"})
    tabel.insert(0, "Jumlah Pelanggan", result["Cluster"].value_counts().sort_index())
    st.dataframe(tabel, width="stretch")
    st.caption(f"Churn rate keseluruhan: {churn_rate_total:.2f}%")

    # Cluster dengan churn rate tertinggi
    cluster_tertinggi = churn_pct["Yes"].idxmax()
    rate_tertinggi = churn_pct.loc[cluster_tertinggi, "Yes"]
    st.metric("Cluster dengan Churn Rate Tertinggi", f"Cluster {cluster_tertinggi}", f"{rate_tertinggi:.2f}% churn", delta_color="off")

    # Interpretasi (semua angka diambil dari hasil perhitungan)
    data_tertinggi = result[result["Cluster"] == cluster_tertinggi]
    kontrak = data_tertinggi["Contract"].value_counts(normalize=True)
    cluster_terendah = churn_pct["Yes"].idxmin()

    st.markdown("#### Interpretasi")
    st.info(
        f"- **Cluster {cluster_tertinggi}** memiliki churn rate tertinggi, yaitu **{rate_tertinggi:.2f}%**, "
        f"dibanding churn rate keseluruhan **{churn_rate_total:.2f}%**.\n"
        f"- Cluster ini memiliki rata-rata tenure **{data_tertinggi['tenure'].mean():.1f} bulan** "
        f"dan rata-rata MonthlyCharges **{data_tertinggi['MonthlyCharges'].mean():.2f}**. "
        f"Kontrak yang paling dominan adalah **{kontrak.index[0]}** ({kontrak.iloc[0] * 100:.0f}%).\n"
        f"- Sebaliknya, churn rate terendah ada pada **Cluster {cluster_terendah}** "
        f"({churn_pct.loc[cluster_terendah, 'Yes']:.2f}%).\n"
        f"- Hasil ini menunjukkan **pola/asosiasi**, bukan bukti bahwa suatu karakteristik menyebabkan pelanggan churn."
    )
