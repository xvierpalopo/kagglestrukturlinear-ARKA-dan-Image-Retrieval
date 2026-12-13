# Proyek Kaggle Struktur Linear Gasal 2026/2027

Mata kuliah Struktur Linear Gasal 2026/2027, Fakultas Ilmu Komputer, Universitas Indonesia.

Repositori ini berisi notebook final dan starter untuk dua tugas kompetisi Kaggle: Project A.R.K.A.: Hidden Dimensions (regresi) dan Image Retrieval (pemeringkatan top-10 gambar).

## Anggota kelompok

1. Evans Anthony Xavier Wilbert Kano
2. Madina Azkiya Shafira
3. Russel Kenneth Jose S.

## Ringkasan tugas dan pendekatan

### Task 1: Project A.R.K.A.: Hidden Dimensions

Tugas ini memprediksi konsumsi energi (`energy_consumption`) rover dari 48 fitur sensor lintas tiga profil firmware. Data latih (`train.csv`, 1.500 baris) direkam dengan firmware `ATLAS`, sedangkan data uji (`test.csv`, 900 baris) direkam dengan `BOREALIS` (450 baris) dan `CYGNUS` (450 baris). File `calibration.csv` menyediakan 288 baris (96 kondisi fisik yang sama di ketiga firmware) tanpa label target. Bagian A notebook juga memuat tiga latihan Sistem Persamaan Linear (`spl_01_harga_rumah.csv`, `spl_02_pendapatan_supermarket.csv`, dan `spl_03_risiko_fraud.csv`). Evaluasi memakai metrik RMSE.

Ringkasan pipeline dari starter ke final:

- Baseline starter: `LinearRegression` pada 48 sensor mentah menghasilkan RMSE validasi (split 80/20) sebesar 499.9048 dengan R² sebesar 0.5012.
- Eksplorasi matriks sensor menunjukkan bahwa setelah centering, seluruh 48 sensor hanya memiliki rank 6 di setiap profil firmware. Analisis gabungan `calibration.csv` juga menunjukkan `rank([ATLAS | BOREALIS]) = rank([ATLAS | CYGNUS]) = 6`, sehingga antarprofil dihubungkan oleh perubahan basis affine pada ruang laten 6 dimensi.
- Kalibrasi lintas firmware: metode `LatentAffine` (proyeksi PCA 6 komponen lalu regresi affine 6 ke 48 sensor `ATLAS`) mencatat RMSE sensor validasi GroupKFold sebesar 2.252e-14.
- Model regresi final: proyeksi 6 komponen laten PCA, feature map polinomial derajat 3 (83 fitur monomial), lalu Ordinary Least Squares (OLS). Pada data validasi 80/20, model ini mencapai RMSE 1.173e-12 (R² = 1.00000000), 5-fold CV RMSE 1.566e-12, simulasi ekstrapolasi pada 25% data terluar sebesar 2.499e-12, serta konsistensi lintas profil pada `calibration.csv` sebesar 1.343e-12 (`BOREALIS`) dan 1.301e-12 (`CYGNUS`).
- Konsep Struktur Linear yang dipakai: rank matriks dan augmented matrix, null space, solusi least squares dan persamaan normal, SVD dan QR column pivoting untuk basis sensor, perubahan basis antarprofil, serta feature mapping polinomial.
- Skor Kaggle Task 1: `[ISI_SKOR_KAGGLE_TASK_1]`

### Task 2: Image Retrieval

Tugas ini memeringkatkan 10 gambar paling relevan dari korpus 5.838 gambar JPEG (`IMG_XXXXX.jpg`) untuk 656 query uji (`test.csv`). Data latih (`train.csv`) berisi 657 query berlabel, dengan 132 query (20%) dipakai sebagai split validasi. Evaluasi memakai metrik NDCG@10 dengan gain biner.

Ringkasan pipeline dari starter ke final:

- Starter menyediakan pemuat data, fungsi evaluasi NDCG@10, dan penulis `submission.csv` dengan prediksi acak.
- Pipeline final mengekstrak vektor embedding gambar dan teks memakai `open_clip` tanpa menggunakan label `train.csv`. Pada mode Kaggle GPU, notebook menjalankan ensemble 3 model dengan horizontal flip TTA: `ViT-SO400M-14-SigLIP2-378` (`webli`, bobot 0.45), `ViT-H-14-378-quickgelu` (`dfn5b`, bobot 0.35), dan `EVA02-L-14-336` (`merged2b_s6b_b61k`, bobot 0.20). Pada mode laptop lokal, notebook otomatis memakai `ViT-B-32` (`laion2b_s34b_b79k`) dengan cache fitur gambar.
- Setiap vektor dinormalisasi ke panjang satuan sehingga perkalian matriks $S = \hat{Q}\hat{F}^T$ menghasilkan cosine similarity seluruh pasangan query dan gambar sekaligus. Matriks skor tiap model distandarisasi (Z-score) lalu digabung secara linear.
- Untuk mengurangi hubness, matriks skor gabungan diskalakan bergantian pada kolom dan baris dengan Sinkhorn-Knopp ($P = D_r \exp(S/\tau) D_c$, `tau = 0.25`, 3 iterasi). Setelah itu, skor disebarkan melalui matriks transisi Markov top-5 tetangga visual dari graf kemiripan antar-gambar $A = \hat{F}\hat{F}^T$ (`power = 3.0`, `alpha = 0.30`).
- Hasil validasi: NDCG@10 pada 132 query mencapai 0.8469 untuk eksekusi Kaggle GPU 3 model (arsip baseline lokal `ViT-B-32` mencapai 0.7628).
- Konsep Struktur Linear yang dipakai: ruang vektor $\mathbb{R}^d$, normalisasi vektor satuan dan dot product (cosine similarity), perkalian matriks $S = \hat{Q}\hat{F}^T$, direct sum ruang vektor $\mathbb{R}^{d_1} \oplus \mathbb{R}^{d_2} \oplus \mathbb{R}^{d_3}$, penskalaan matriks diagonal Sinkhorn-Knopp, dan matriks transisi Markov.
- Skor Kaggle Task 2: `[ISI_SKOR_KAGGLE_TASK_2]`

## Struktur repositori

```text
.
├── README.md
├── .gitignore
├── task-1-project-arka/
│   ├── starter/
│   │   └── task-1-arka-starter.ipynb
│   └── task-1-arka-final.ipynb
├── task-2-image-retrieval/
│   └── task-2-image-retrieval-final.ipynb
├── assets/
│   └── .gitkeep
├── docs/
│   └── .gitkeep
└── local-data/           # Di-ignore Git: buku referensi, dataset, gambar, weights, arsip lokal
```

## Cara menjalankan notebook

### Di Kaggle

1. Unggah `task-1-project-arka/task-1-arka-final.ipynb` atau `task-2-image-retrieval/task-2-image-retrieval-final.ipynb` ke Kaggle Notebook.
2. Tambahkan dataset kompetisi masing-masing ke panel Input (`/kaggle/input/...`).
3. Untuk Task 2, aktifkan akselerator GPU agar ensemble 3 model berjalan otomatis.
4. Jalankan seluruh sel (Save & Run All) untuk menghasilkan `submission.csv` di `/kaggle/working/`.

### Di komputer lokal

1. Unduh dataset kompetisi dari Kaggle dan letakkan di dalam folder `local-data/` (folder ini diabaikan oleh Git).
2. Untuk Task 1, arahkan direktori kerja ke folder yang berisi ketujuh file CSV (`train.csv`, `test.csv`, `calibration.csv`, `sample_submission.csv`, dan tiga file `spl_*.csv`) lalu jalankan notebook.
3. Untuk Task 2, atur variabel lingkungan `KAGGLE_DATA_DIR` ke folder dataset lokal yang berisi `train.csv`, `test.csv`, `sample_submission.csv`, dan subfolder `images/`, lalu jalankan notebook. Pada mesin tanpa CUDA, notebook otomatis memakai mode lokal `ViT-B-32`.

## Video penjelasan YouTube

`[LINK_YOUTUBE_MENYUSUL — maks. 15 menit]`

## AI usage statement

| Model AI | Bagian Proyek | Tujuan Penggunaan | Link Chat |
| --- | --- | --- | --- |
| `[ISI_MODEL]` | Task 1 (Project A.R.K.A.) | `[ISI_TUJUAN_PENGGUNAAN]` | `[ISI_LINK_CHAT]` |
| `[ISI_MODEL]` | Task 2 (Image Retrieval) | `[ISI_TUJUAN_PENGGUNAAN]` | `[ISI_LINK_CHAT]` |
| `[ISI_MODEL]` | Dokumentasi dan penataan repositori | `[ISI_TUJUAN_PENGGUNAAN]` | `[ISI_LINK_CHAT]` |
