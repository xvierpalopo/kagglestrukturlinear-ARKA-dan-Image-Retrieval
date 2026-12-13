# Proyek Pemrograman Struktur Linear (Gasal 2026/2027)

![Kelompok 15](https://img.shields.io/badge/Kelompok-15-0F172A?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![Task 1 RMSE](https://img.shields.io/badge/Task_1_RMSE-0.00000-0F766E?style=flat-square)
![Task 2 NDCG@10 Private](https://img.shields.io/badge/Task_2_NDCG@10-0.84440_Private-1D4ED8?style=flat-square)

Repositori Kelompok 15 untuk mata kuliah Struktur Linear Semester Gasal 2026/2027, Fakultas Ilmu Komputer, Universitas Indonesia (Fasilkom UI). Repositori ini berisi notebook final, notebook starter Task 1, laporan akademis, dan ilustrasi orisinal untuk dua kompetisi Kaggle: Project A.R.K.A.: Hidden Dimensions (regresi) dan Image Retrieval (pemeringkatan Top-10 gambar).

![Roadmap dua task dan fondasi Vector Spaces First](assets/ILL-00-roadmap-vsf.png)

## Anggota Kelompok 15

| No. | Nama Anggota | NPM |
| --- | --- | --- |
| 1 | Evans Anthony Xavier Wilbert Kano | `2606807032` |
| 2 | Madina Azkiya Shafira | `2606859515` |
| 3 | Russel Kenneth Jose S. | `2606807133` |

## Ringkasan hasil evaluasi dan tautan

| Task | Metrik | Public Score | Public Rank | Private Score | Private Rank | Keterangan |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Task 1: Project A.R.K.A. | RMSE | `0.00000` | 13 | `0.00000` | 13 | Split resmi: Public 30% (270 misi), Private 70% (630 misi) |
| Task 2: Image Retrieval | NDCG@10 | `0.84854` | 14 | `0.84440` | 14 | 656 kueri uji, korpus 5.838 gambar JPEG |

- **Repository GitHub (Public):** `https://github.com/xvierpalopo/kagglestrukturlinear-ARKA-dan-Image-Retrieval`
- **Video Penjelasan (YouTube):** `[LINK_YOUTUBE_MENYUSUL (maks. 15 menit, public/unlisted)]`
- **Kompetisi Kaggle Task 1:** https://www.kaggle.com/competitions/project-a-r-k-a-hidden-dimensions
- **Kompetisi Kaggle Task 2:** https://www.kaggle.com/competitions/image-retrieval-struktur-linear-gasal-26-27/overview

## Ringkasan Task 1: Project A.R.K.A. (Hidden Dimensions)

Task 1 memprediksi `energy_consumption` rover dari 48 sensor (`sensor_01` sampai `sensor_48`) lintas tiga profil firmware. Data latih (`train.csv`, 1.500 baris) direkam dengan firmware `ATLAS`, sedangkan data uji (`test.csv`, 900 baris) direkam dengan `BOREALIS` (450 baris) dan `CYGNUS` (450 baris). File `calibration.csv` menyediakan 288 baris (96 `calibration_id` x 3 firmware) tanpa label target untuk menyelaraskan sistem koordinat antar-firmware.

Bagian A notebook (`task-1-project-arka/task-1-arka-final.ipynb`, Cell #13 sampai #20) menyelesaikan tiga pemanasan SPL `X beta = y` memakai `LinearRegression(fit_intercept=False)`: A1 unik (rank 20/20, residual `2.99e-12`), A2 tak hingga solusi (rank 45 dari 50 variabel, `dim(Null(X)) = 5`), dan A3 inkonsisten (rank 20/21, least-squares residual `3.625`).

Pada Bagian B, analisis matriks mengungkap 12 pasang sensor bergantung linear (`|r| > 0.999`), affine rank tepat 6 di setiap profil firmware (data uji gabungan ber-rank `13 = 6 + 6 + 1`), dan 6 sensor basis via QR (`sensor_05`, `sensor_06`, `sensor_17`, `sensor_24`, `sensor_35`, `sensor_38`, residual `1.09e-12`). Proyeksi PCA 6 komponen bersifat lossless (error rekonstruksi `9.24e-14`). Dari 9 metode kalibrasi pada `GroupKFold(8)`, kami memilih `LatentAffine` (PCA 6 komponen + regresi affine) dengan mean RMSE sensor `2.252e-14`.

| Model dan Representasi | Fitur | Val 80/20 RMSE | R^2 | 5-Fold CV RMSE | Ekstrapolasi (375 misi) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression (48 sensor mentah) | 48 | `499.9048` | `0.5012` | `513.3` | `678.9` |
| Random Forest (6 laten PCA) | 6 | `270.2` | `0.8543` | `265.4` | `456.9` |
| Poly deg 2 + RidgeCV (6 laten) | 27 | `247.1` | `0.8781` | `244.1` | `334.6` |
| Kernel Ridge RBF tuned (6 laten std) | 6 | `20.11` | `0.9992` | `20.13` | `56.8` |
| **Poly deg 3 + OLS (6 laten) [Final]** | **83** | **`1.173e-12`** | **`1.0000`** | **`1.566e-12`** | **`2.499e-12`** |

Model final mencatat train RMSE `1.304e-12` dan konsistensi lintas profil `1.343e-12` (`BOREALIS`) serta `1.301e-12` (`CYGNUS`).

![Kalibrasi LatentAffine antar-firmware](assets/ILL-T1-05-calibration-latent-affine.png)

![Progresi RMSE pipeline Task 1](assets/ILL-T1-06-rmse-progression-pipeline.png)

<details>
<summary>Visual tambahan Task 1 (SPL tiga rezim, redundansi 48 sensor, dan intuisi PCA 4 panel)</summary>

![Tiga rezim Sistem Persamaan Linear](assets/ILL-T1-01-spl-three-regimes.png)

![Redundansi 48 sensor ke rank 6](assets/ILL-T1-02-sensor-redundancy-rank.png)

![Intuisi 4 panel PCA dan jembatan VSF](assets/ILL-T1-03-pca-4panel-intuition.png)

</details>

## Ringkasan Task 2: Image Retrieval

Task 2 memeringkatkan 10 gambar paling relevan dari korpus 5.838 foto JPEG (`IMG_XXXXX.jpg`) untuk 656 kueri uji (`test.csv`). Data latih (`train.csv`) memuat 657 kueri berlabel dengan 132 kueri (20%, `SEED = 0`) dipakai sebagai split validasi lokal.

Evaluasi memakai metrik NDCG@10 dengan gain biner (gambar relevan bernilai 1, lainnya 0, prediksi duplikat dihitung sekali):

`DCG@10 = sum_{i=1..10} rel_i / log2(i + 1)`, `NDCG@10 = DCG@10 / IDCG@10`.

Contoh resmi brief: jika 3 gambar relevan muncul pada peringkat 1, 3, dan 5, maka `DCG@10 = 1 + 0,50 + 0,39 = 1,89`, `IDCG@10 = 1 + 0,63 + 0,50 = 2,13`, dan `NDCG@10 = 1,89 / 2,13 = 0,89` (verifikasi kode `ndcg_at_k`: `0,8855`).

Pada Cell #8 notebook final (`task-2-image-retrieval/task-2-image-retrieval-final.ipynb`), seluruh vektor embedding dinormalisasi L2 sehingga perkalian matriks `S = Q @ F.T` menghitung cosine similarity seluruh pasangan sekaligus. Benchmark 50 kueri x 5.838 gambar menunjukkan perkalian matriks selesai dalam `0,0007` detik dibanding `0,2080` detik memakai nested loop (~293x lebih cepat). Pada mode Kaggle GPU, sistem menggabungkan 3 model `open_clip` dengan Flip TTA dan standarisasi Z-score `(Q F^T - mu) / sigma`:

- `ViT-SO400M-14-SigLIP2-378` (`webli`, `d = 1152`, bobot `0,45`)
- `ViT-H-14-378-quickgelu` (`dfn5b`, `d = 1024`, bobot `0,35`)
- `EVA02-L-14-336` (`merged2b_s6b_b61k`, `d = 768`, bobot `0,20`)

Secara geometri, penggabungan ini setara dengan dot product pada direct sum 2944 dimensi hingga faktor skala dengan bobot efektif `w / sigma`. Skor gabungan lalu diseimbangkan dengan Sinkhorn-Knopp (`tau = 0,25`, 3 iterasi) untuk meredam hubness (maksimum kemunculan satu gambar di Top-10 turun dari 14x ke 8x) dan diperhalus lewat difusi matriks transisi Markov top-5 tetangga visual (`alpha = 0,30`, `k = 5`, `power = 3,0`).

### Ablation validasi (132 kueri)

| Tahap Metode | Model / Lingkungan | Val NDCG@10 |
| --- | --- | ---: |
| 0. Random baseline (starter) | Acak | `0.0007` |
| 1. Raw cosine (`Q @ F.T`) | ViT-B-32 (lokal) | `0.6166` |
| 2. Sinkhorn-Knopp (`tau = 0,25`, 3 it) | ViT-B-32 (lokal) | `0.7550` |
| 3. Sinkhorn + Difusi Markov (`a = 0,30`, `k = 5`) | ViT-B-32 (Mac MPS) | `0.7628` |
| **4. Ensemble 3 model + Flip TTA + Sinkhorn + Markov** | **Kaggle GPU (final)** | **`0.8469`** |

### Eksperimen yang diuji tetapi tidak dipakai

| Metode | Hasil Validasi | Alasan Tidak Dipakai |
| --- | --- | --- |
| Ridge least-squares (`lambda = 20`) | Val `0.5304` (Train `0.5731`) | Overfit karena `n = 525` mendekati dimensi `d = 512`. |
| ZCA whitening (`eps = 0,05`) | Val `0.6270` | Naik tipis dari baseline cosine `0.6166`, tetapi jauh di bawah Sinkhorn `0.7550`. |
| Low-rank contrastive adapter (`r = 8`) | Val `0.7590` | Turun tipis di bawah Sinkhorn + Markov (`0.7628`) karena kueri latih unik. |

![Pipeline ruang semantik bersama Task 2](assets/ILL-T2-01-semantic-pipeline-gomez2018.png)

*Kredit diagram: diadaptasi dari Gomez, R., Gomez, L., Gibert, J., & Karatzas, D. (2018), Learning to Learn from Web Data through Deep Semantic Embeddings, arXiv:1808.06368.*

![Progresi NDCG@10 Task 2](assets/ILL-T2-06-task2-ndcg-progression.png)

<details>
<summary>Visual tambahan Task 2 (Normalisasi L2 dan cosine, perkalian matriks Q F^T, dan ensemble direct sum)</summary>

![Normalisasi L2 dan cosine similarity](assets/ILL-T2-03-l2-norm-cosine-similarity.png)

![Perkalian matriks S = Q F^T](assets/ILL-T2-04-matrix-mult-QFT.png)

![Ensemble 3 model dan kesetaraan direct sum 2944D](assets/ILL-T2-08-direct-sum-ensemble.png)

</details>

## Peta materi Vector Spaces First (4th ed., 2021)

| No. | Topik Silabus | Bab & Item Kunci VSF | Hal. | Penerapan di Proyek |
| ---: | --- | --- | --- | --- |
| 1 | Geometri vektor | Ch. 2.1-2.3, 2.5-2.8 (Def. 2.3.1, 2.5.1, 2.7.2; Thm. 2.7.1) | 29-35 | Normalisasi L2, cosine similarity, Flip TTA (T2 Cell #8) |
| 2 | Ruang vektor | Ch. 4 (R^n dan M_{m x n}) | 51-56 | Sensor R^48 (T1 Cell #23); embedding R^d (T2 Cell #8) |
| 3 | Subruang | Ch. 5 (Thm. 5.1.4 Subspace Test) | 63-66 | Centering sensor ke subruang 6D lewat titik asal (T1 Cell #28, #37) |
| 4 | Spanning sets | Ch. 6 & 8 (Thm. 8.2.2) | 71-78, 93-96 | Reduksi 48 kolom sensor menjadi 6 sensor basis (T1 Cell #29) |
| 5 | Bebas linear | Ch. 7-8 (Def. 7.5.1, 7.6.1) | 83-90, 93-96 | Kolom agregat A2 dan 12 pasang sensor LD (T1 Cell #16, #27) |
| 6 | Basis dan dimensi | Ch. 9 & 10.6 (Def. 9.2.1, 9.3.1, 10.6.1; Thm. 10.6.3) | 99-103, 111-112 | Ordered basis 3 firmware dan koordinat unik (T1 Cell #29, #37-40) |
| 7 | Sistem persamaan linear | Ch. 11-13 (Def. 12.4.1, Ch. 13.1) | 115-136 | Pemanasan A1-A3 dan konsistensi Poly-3 (T1 Cell #13-20, #42) |
| 8 | Aljabar matriks | Ch. 4.3, 5.2, 14 (Def. 14.1.2, 14.5.1; Ex. 14.2.3) | 55, 66, 141-150 | `Q @ F.T`, Sinkhorn `D_r K D_c`, Markov `P M^T` (T2 Cell #8) |
| 9 | Ruang vektor matriks | Ch. 15-16 (Def. 15.1.3, Cor. 15.2.3, Thm. 16.2.2) | 155-172 | `dim(Null(X)) = 5` di A2 dan `y in Col(Phi_3)` (T1 Cell #16, #49) |
| 10 | Invers matriks | Ch. 18 (Thm. 18.6.1 IMT) | 183-190 | Matriks 20x20 A1 dan persamaan normal rank penuh (T1 Cell #13, #42) |
| 11 | Ortogonalitas & Gram-Schmidt | Ch. 19-20 (Def. 19.2.1, 19.3.1; Thm. 19.3.3, 19.4.1; Ch. 20.4) | 195-214 | Least-squares A3, QR basis, proyeksi PCA, OLS (T1 Cell #19, #29, #37) |
| 12 | Nilai dan vektor eigen | Ch. 22 (Def. 22.1.1) | 231 | Komponen utama PCA matriks kovariansi sensor (T1 Cell #37, #39) |
| 13 | Diagonalisasi | Ch. 23 | 239 | Diagonalisasi ortogonal kovariansi untuk PCA & ZCA (T1 #37; T2 #14) |
| 14 | Transformasi linear | Ch. 24 (Def. 24.0.1) | 251-257 | `LatentAffine` (affine: linear + translasi); encoder T2 (non-linear ke R^d) |

**Topik yang tidak digunakan langsung:** Bilangan kompleks (seluruh komputasi berada di medan real R) dan Garis dan bidang di R^2/R^3 (implementasi bekerja langsung pada subruang dimensi tinggi).

**Ringkasan `[Ekstensi Lanjutan]`:** PCA, QR column pivoting, SVD/pseudoinverse, feature map polinomial (`Phi_3`), Kernel Ridge Regression, Ridge regularization, encoder CLIP/SigLIP2/EVA02, direct-sum ensemble 2944D, Sinkhorn-Knopp, difusi Markov, ZCA whitening, dan Vector Database. Seluruh teknik ini dijembatani ke bab fondasi VSF pada laporan akademis di `docs/Proyek_Pemrograman_Kelompok_15.docx`.

> **Atribusi buku ajar VSF:** Rujukan materi mengacu pada *Vector Spaces First: An Introduction to Linear Algebra* (Fourth edition, August 2021) karya Thierry Giordano, Barry Jessup, dan Monica Nevins (University of Ottawa), berlisensi **CC BY-NC-SA 4.0**. File PDF buku ajar maupun potongan halamannya tidak disertakan dalam repositori publik ini.

## Struktur repositori publik

```text
.
├── README.md
├── .gitignore
├── assets/
│   ├── ILL-00-roadmap-vsf.png
│   ├── ILL-T1-01-spl-three-regimes.png
│   ├── ILL-T1-02-sensor-redundancy-rank.png
│   ├── ILL-T1-03-pca-4panel-intuition.png
│   ├── ILL-T1-05-calibration-latent-affine.png
│   ├── ILL-T1-06-rmse-progression-pipeline.png
│   ├── ILL-T2-01-semantic-pipeline-gomez2018.png
│   ├── ILL-T2-03-l2-norm-cosine-similarity.png
│   ├── ILL-T2-04-matrix-mult-QFT.png
│   ├── ILL-T2-06-task2-ndcg-progression.png
│   └── ILL-T2-08-direct-sum-ensemble.png
├── docs/
│   └── Proyek_Pemrograman_Kelompok_15.docx
├── task-1-project-arka/
│   ├── starter/
│   │   └── task-1-arka-starter.ipynb
│   └── task-1-arka-final.ipynb
└── task-2-image-retrieval/
    └── task-2-image-retrieval-final.ipynb
```

## Cara menjalankan notebook

1. Clone repositori:
   ```bash
   git clone https://github.com/xvierpalopo/kagglestrukturlinear-ARKA-dan-Image-Retrieval.git
   ```
2. **Di Kaggle:** unggah `task-1-project-arka/task-1-arka-final.ipynb` atau `task-2-image-retrieval/task-2-image-retrieval-final.ipynb`, tambahkan dataset kompetisi pada panel Input (`/kaggle/input/...`), aktifkan akselerator GPU untuk Task 2, lalu jalankan Save & Run All untuk menghasilkan `submission.csv`.
3. **Di komputer lokal:** letakkan dataset kompetisi di folder `local-data/` (diabaikan Git). Untuk Task 1 arahkan direktori kerja ke folder berisi 7 file CSV; untuk Task 2 atur variabel lingkungan `KAGGLE_DATA_DIR` ke folder dataset (mode lokal otomatis memakai `ViT-B-32`).

## AI Usage Statement

| Model AI | Tujuan Penggunaan | Link Chat |
| --- | --- | --- |
| Gemini | Task 1 (Project A.R.K.A.): penjelasan konsep Struktur Linear, eksplorasi ide pendekatan, dan bantuan penulisan serta debugging kode notebook. | Tidak tersedia (riwayat chat sudah tidak tersimpan) |
| Claude | Task 2 (Image Retrieval): penjelasan konsep Struktur Linear, eksplorasi ide pendekatan, dan bantuan penulisan serta debugging kode notebook. | Tidak tersedia (riwayat chat sudah tidak tersimpan) |

## Referensi

- Giordano, T., Jessup, B., & Nevins, M. (2021). *Vector Spaces First: An Introduction to Linear Algebra* (Fourth edition, August 2021). University of Ottawa. Lisensi CC BY-NC-SA 4.0.
- Gomez, R., Gomez, L., Gibert, J., & Karatzas, D. (2018). *Learning to Learn from Web Data through Deep Semantic Embeddings*. arXiv:1808.06368.
- Kaggle Competition Task 1: https://www.kaggle.com/competitions/project-a-r-k-a-hidden-dimensions
- Kaggle Competition Task 2: https://www.kaggle.com/competitions/image-retrieval-struktur-linear-gasal-26-27/overview
