# Telco Customer Segmentation Dashboard

**Clustering Analysis Using K-Means, K-Medoids, K-Modes, and K-Prototypes**

Proyek mata kuliah Data Mining:
*"Analisis Klaster untuk Data Metrik, Non-Metrik, dan Campuran (K-Means, K-Medoids, K-Modes, dan K-Prototypes)"*

**Nazhira Alifa Prasetya** · NRP 5003241052

---

## Project Overview

Dashboard Streamlit interaktif yang menyajikan hasil segmentasi pelanggan telekomunikasi dari
notebook `notebooks/tugas_dmv_revised.ipynb`. Dashboard **hanya membaca CSV hasil ekspor notebook**.
Tidak ada training ulang dan label cluster tidak diubah.

## Research Objectives

1. Menerapkan analisis klaster pada data metrik, non-metrik, dan campuran.
2. Menentukan jumlah cluster untuk setiap algoritma pada rentang K = 2 sampai 6.
3. Mendeskripsikan karakteristik setiap segmen pelanggan.
4. Mengkaji asosiasi deskriptif antara segmen dan Churn. Churn tidak dipakai untuk membentuk cluster.

## Dataset Description

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle: `blastchar/telco-customer-churn`).

- 7.043 pelanggan, 21 kolom pada data asli.
- Fitur numerik (3): `tenure`, `MonthlyCharges`, `TotalCharges`.
- Fitur kategorikal (16): `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`,
  `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`,
  `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.
- `Churn` hanya untuk profiling. `customerID` dihapus sebelum analisis.
- 11 nilai `TotalCharges` kosong (pelanggan dengan `tenure` 0) diisi 0.

## Algorithms Used

| Algoritma | Jenis data | Dissimilarity | K terpilih | Silhouette | Sampel Silhouette |
|---|---|---|---|---|---|
| K-Means | Numerik | Squared Euclidean | 2 | 0.4814 | 2.000 |
| K-Medoids | Numerik | Euclidean | 2 | 0.4812 | 3.000 |
| K-Modes | Kategorikal | Ketidakcocokan kategori | 2 | 0.3459 | 1.200 |
| K-Prototypes | Campuran | Squared Euclidean + γ × ketidakcocokan | 3 | 0.4920 | 1.200 |

> Skor antar-algoritma **bukan peringkat mutlak**. Ruang fitur, ukuran dissimilarity, dan sampel evaluasinya berbeda.

## Methodology

1. **Preprocessing:** konversi `TotalCharges`, standardisasi fitur numerik (`StandardScaler`),
   fitur kategorikal sebagai string.
2. **Pemilihan K:** Silhouette tertinggi pada K = 2 sampai 6, `random_state=42`.
3. **K-Means:** `n_init=10`. Davies-Bouldin, Calinski-Harabasz, dan Inertia dilaporkan.
4. **K-Medoids:** PAM di-*fit* pada **satu sampel 3.000 observasi**, lalu seluruh data dialokasikan ke
   medoid terdekat. Ini **bukan PAM penuh** dan **bukan CLARA**.
5. **K-Modes:** inisialisasi Huang, `n_init=5`.
6. **K-Prototypes:** inisialisasi Huang, `n_init=5`, γ = 0,5 (0,5 × rata-rata simpangan baku fitur numerik terstandardisasi).
7. **Profiling:** ukuran cluster, mean/median/std, persentase kategori, dan churn rate.

### Keterbatasan yang perlu diperhatikan

- Silhouette dihitung pada sampel dengan ukuran berbeda untuk tiap algoritma.
- Inertia K-Medoids hanya mencakup sampel fitting dan tidak sebanding dengan Inertia K-Means.
- DBI dan Calinski-Harabasz hanya dihitung untuk K-Means.
- Pada K-Means, Silhouette memilih K=2, DBI memilih K=4, dan Calinski-Harabasz memilih K=6.
- Kata "didominasi" pada `business_insights.csv` berarti kategori terbanyak, yang kadang jauh di bawah 50%.
- `churn_profiles.csv` menyimpan ID cluster dalam empat kolom `Cluster_*`. Dashboard menggabungkannya saat membaca.
- Seluruh temuan churn bersifat asosiasi deskriptif, bukan sebab-akibat.

## Dashboard Features

| Halaman | Isi |
|---|---|
| Overview | Ringkasan penelitian, distribusi Churn dan fitur numerik, empat algoritma |
| Algorithm Comparison | Tabel metrik, grafik Silhouette dan K, kurva evaluasi, catatan metodologis |
| K-Means Analysis | Evaluasi K, elbow, scatter plot, heatmap, profil, churn |
| K-Medoids Analysis | Struktur sama dengan K-Means, ditambah catatan pendekatan sampling |
| K-Modes Analysis | Cost, persentase kategori (stacked bar, heatmap), kategori terbanyak, churn |
| K-Prototypes Analysis | Cost, gamma, profil campuran, churn |
| Customer Churn Insights | Perbandingan churn, karakteristik segmen, ide retensi |
| Cluster Profiling | Pilih algoritma dan cluster, narasi otomatis, unduh profil |

**Yang ditambahkan dashboard di luar output notebook** (semuanya agregasi deskriptif dari data berlabel,
tanpa clustering ulang):

- statistik dan histogram seluruh data,
- tabulasi silang K-Means dan K-Medoids,
- churn rate menurut kontrak, kelompok tenure (batas 12/24/48 bulan dipilih untuk dashboard), dan layanan,
- narasi otomatis. Sebuah kategori disebut menonjol jika porsinya minimal 5 poin di atas seluruh data,
- ide retensi berbasis aturan, yang merupakan hipotesis untuk diuji.

## Project Structure

```text
telco-customer-segmentation/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml              # tema warna
├── assets/
│   └── logo.png
├── data/
│   ├── algorithm_comparison.csv
│   ├── business_insights.csv
│   ├── categorical_profiles.csv
│   ├── churn_profiles.csv
│   ├── cluster_summary.csv
│   ├── kmeans_evaluation.csv
│   ├── kmedoids_evaluation.csv
│   ├── kmodes_evaluation.csv
│   ├── kprototypes_evaluation.csv
│   ├── numeric_profiles.csv
│   ├── telco_clustering_results.csv
│   └── notebook_metadata.json   # gamma dan ukuran sampel, diambil dari notebook
└── notebooks/
    └── tugas_dmv_revised.ipynb
```

`notebook_metadata.json` dibuat karena notebook tidak mengekspor gamma dan ukuran sampel ke CSV.
**Jika notebook dijalankan ulang**, salin CSV baru dari folder `output/` ke `data/`, lalu perbarui file JSON
tersebut dan tabel hasil di README ini.

## Installation

Versi pada `requirements.txt` diuji dengan **Python 3.12**.

```bash
git clone https://github.com/USERNAME/telco-customer-segmentation.git
cd telco-customer-segmentation

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` hanya berisi kebutuhan dashboard. Untuk menjalankan ulang notebook, diperlukan
library tambahan seperti `scikit-learn`, `kmodes`, `scikit-learn-extra`, `matplotlib`, `seaborn`, dan `kagglehub`.

## Menjalankan Secara Lokal

```bash
streamlit run app.py
```

Buka `http://localhost:8501`. Hentikan dengan `Ctrl + C`.

## Upload ke GitHub

### Cara A: Git (disarankan)

1. Instal [Git](https://git-scm.com/downloads).
2. Di [github.com/new](https://github.com/new), buat repository `telco-customer-segmentation`.
   **Jangan** centang pembuatan README atau `.gitignore`.
3. Di terminal, dari dalam folder proyek:

```bash
git init
git add .
git commit -m "Telco Customer Segmentation Dashboard"
git branch -M main
git remote add origin https://github.com/USERNAME/telco-customer-segmentation.git
git push -u origin main
```

Ganti `USERNAME` dengan username GitHub-mu. Jika diminta login, ikuti jendela autentikasi di browser
atau gunakan Personal Access Token (bukan password akun).

### Cara B: Lewat website GitHub

1. Buat repository baru, lalu pilih **uploading an existing file** (atau **Add file → Upload files**).
2. Seret **isi** folder proyek (bukan folder luarnya), sehingga `app.py` berada di root repository.
3. Klik **Commit changes**.
4. `.gitignore` dan `.streamlit/` adalah item tersembunyi. Tampilkan dulu (macOS: `Cmd+Shift+.`;
   Windows: *View → Hidden items*). Jika `.streamlit/config.toml` tidak ikut, buat lewat
   **Add file → Create new file** dengan nama `.streamlit/config.toml`, lalu tempel isinya.
5. Pastikan folder `data/` berisi 12 file.

## Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan masuk dengan akun GitHub.
2. Klik **Create app**, lalu **Yup, I have an app**.
3. Isi **Repository** (`USERNAME/telco-customer-segmentation`), **Branch** (`main`), dan
   **Main file path** (`app.py`).
4. Opsional: atur **App URL**.
5. Buka **Advanced settings**, pilih **Python 3.12**, lalu **Save**. Secrets tidak diperlukan.
6. Klik **Deploy**, tunggu proses instalasi, lalu bagikan URL aplikasinya.

Panduan resmi: [Deploy your app on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

Setiap `git push` ke branch tersebut akan memperbarui aplikasi.

### Jika terjadi masalah

| Gejala | Solusi |
|---|---|
| `ModuleNotFoundError` | Pastikan `requirements.txt` ada di root repository |
| Pesan "File `data/...` tidak ditemukan" | Periksa folder `data/` dan huruf besar/kecil nama file |
| Instalasi gagal | Periksa log; pastikan versi Python 3.12 |
| Warna tema tidak muncul | Pastikan `.streamlit/config.toml` ikut ter-upload |
