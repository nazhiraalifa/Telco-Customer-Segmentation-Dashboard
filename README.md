# Telco Customer Segmentation using K-Prototypes

Dashboard Streamlit untuk project mata kuliah **Analisis Klaster**.

**Nama:** Nazhira Alifa Prasetya
**NRP:** 5003241052

## Deskripsi Project

Project ini mengelompokkan pelanggan perusahaan telekomunikasi berdasarkan dataset
**Telco Customer Churn** (Kaggle, `blastchar/telco-customer-churn`).
Karena data berisi variabel **numerik** dan **kategorik**, algoritma yang digunakan adalah
**K-Prototypes** (satu-satunya algoritma dalam project ini).

Variabel **Churn tidak digunakan untuk membentuk cluster**. Churn hanya dipakai setelah
clustering untuk membandingkan tingkat churn antar cluster.

## Data

| File | Isi |
|------|-----|
| `data/telco_cleaned.csv` | Data bersih (7.043 pelanggan, 20 kolom). Digunakan untuk menjalankan K-Prototypes |
| `data/kprototypes_evaluation.csv` | Hasil evaluasi Cost dan Silhouette untuk K = 2 sampai 6 (dari notebook) |

- Fitur numerik (3): `tenure`, `MonthlyCharges`, `TotalCharges`
- Fitur kategorik (16): `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`,
  `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
  `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`
- Churn: hanya untuk analisis setelah clustering

## Metode

Preprocessing dan pengaturan model mengikuti notebook:

1. `TotalCharges` diubah ke numerik, nilai kosong diisi 0.
2. `SeniorCitizen` diubah menjadi kategorik.
3. Fitur numerik distandardisasi dengan `StandardScaler`.
4. `gamma = 0.5 x rata-rata standar deviasi numerik`.
5. K-Prototypes: `init="Huang"`, `n_init=5`, `random_state=42`.

Setiap kali nilai K diubah di sidebar, model K-Prototypes dijalankan ulang pada `telco_cleaned.csv`.
Hasil disimpan dengan `st.cache_data`, jadi K yang sama tidak dihitung ulang.

## Fitur Dashboard

1. **Overview**: jumlah pelanggan, variabel, fitur numerik/kategorik, dan distribusi Churn.
2. **Cluster Evaluation**: grafik Cost dan Silhouette (K = 2-6), tabel evaluasi, dan cara membaca metrik.
3. **Cluster Analysis**: jumlah pelanggan dan distribusi cluster untuk K pilihan.
4. **Cluster Profiling**: rata-rata tenure, MonthlyCharges, TotalCharges, dan kategori dominan tiap cluster.
5. **Churn Analysis**: persentase Churn Yes/No per cluster, cluster dengan churn rate tertinggi, dan interpretasi.

## Cara Menjalankan

```bash
# 1. (opsional) buat virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 2. install library
pip install -r requirements.txt

# 3. jalankan dashboard
streamlit run app.py
```

Dashboard akan terbuka di browser (biasanya `http://localhost:8501`).
Pertama kali memilih suatu nilai K, proses perhitungan memerlukan waktu sekitar 10-20 detik.

## Struktur Folder

```
telco-kprototypes-dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    ├── telco_cleaned.csv
    └── kprototypes_evaluation.csv
```

## Catatan

Hasil clustering menunjukkan **pola/asosiasi**, bukan bukti bahwa suatu karakteristik menyebabkan pelanggan churn.
