# Proyek Pemrograman Struktur Linear (Gasal 2026/2027)

Repositori Kelompok 15 untuk mata kuliah Struktur Linear Semester Gasal 2026/2027, Fakultas Ilmu Komputer, Universitas Indonesia (Fasilkom UI). Repositori ini memuat notebook final, notebook starter Task 1, dan aset dokumentasi untuk dua kompetisi Kaggle: Project A.R.K.A.: Hidden Dimensions (regresi) dan Image Retrieval (pemeringkatan Top-10 gambar).

- Video penjelasan (YouTube): `[LINK_YOUTUBE_MENYUSUL]`
- Kompetisi Kaggle Task 1: https://www.kaggle.com/competitions/project-a-r-k-a-hidden-dimensions
- Kompetisi Kaggle Task 2: https://www.kaggle.com/competitions/image-retrieval-struktur-linear-gasal-26-27/overview

## Anggota Kelompok 15

| No. | Nama Anggota | NPM |
| --- | --- | --- |
| 1 | Evans Anthony Xavier Wilbert Kano | `2606807032` |
| 2 | Madina Azkiya Shafira | `2606859515` |
| 3 | Russel Kenneth Jose S. | `2606807133` |

## Ringkasan hasil evaluasi

| Task | Metrik | Public Score | Private Score | Rank | Keterangan |
| --- | --- | ---: | ---: | ---: | --- |
| Task 1: Project A.R.K.A. | RMSE | 0.00000 | 0.00000 | 13 | Public 30% (270 misi), Private 70% (630 misi) |
| Task 2: Image Retrieval | NDCG@10 | 0.84854 | 0.84440 | 14 | 656 kueri uji, korpus 5.838 gambar JPEG |

## Task 1: Project A.R.K.A. (Hidden Dimensions)

Task 1 memprediksi `energy_consumption` rover dari 48 sensor (`sensor_01` sampai `sensor_48`) lintas tiga profil firmware. Data latih (`train.csv`, 1.500 baris) direkam dengan firmware `ATLAS`, sedangkan data uji (`test.csv`, 900 baris) direkam dengan `BOREALIS` (450 baris) dan `CYGNUS` (450 baris). File `calibration.csv` menyediakan 288 baris (96 kondisi fisik pada ketiga firmware) tanpa label target untuk menyelaraskan sistem koordinat antar-firmware.

Pada bagian pemanasan notebook `task-1-project-arka/task-1-arka-final.ipynb`, tiga sistem persamaan linear $X\beta = y$ diselesaikan memakai `LinearRegression(fit_intercept=False)`: kasus A1 memiliki solusi unik (rank 20/20, residual $2.99 \times 10^{-12}$), kasus A2 memiliki tak hingga solusi (rank 45 dari 50 variabel, $\dim(\operatorname{Null}(X)) = 5$), dan kasus A3 inkonsisten (rank 20/21, residual least-squares $3.625$ dengan $X^\top r = 0$).

Analisis matriks sensor mengungkap 12 pasang sensor bergantung linear ($\lvert r \rvert > 0.999$), affine rank tepat 6 di setiap profil firmware, dan rank gabungan data uji $13 = 6 + 6 + 1$ sebelum kalibrasi. Pemilihan kolom via QR column pivoting menghasilkan 6 sensor basis (`sensor_05`, `sensor_06`, `sensor_17`, `sensor_24`, `sensor_35`, `sensor_38`) dengan residual rekonstruksi maksimum $1.09 \times 10^{-12}$, sedangkan proyeksi PCA 6 komponen bersifat lossless (error rekonstruksi maksimum $9.24 \times 10^{-14}$).

Dari 9 metode kalibrasi pada `GroupKFold(8)`, kami memilih `LatentAffine` (proyeksi PCA $k = 6$ dilanjutkan peta affine $T(z) = Wz + b$ berjumlah $(6 + 1) \times 48 = 336$ parameter) dengan rata-rata RMSE sensor $2.252 \times 10^{-14}$. Setelah kalibrasi, 20,8% baris data uji memiliki minimal satu koordinat di luar rentang data latih, sehingga evaluasi dilengkapi uji ekstrapolasi pada 375 misi terluar.

| Model dan Representasi | Fitur | Val 80/20 RMSE | $R^2$ | 5-Fold CV RMSE | Ekstrapolasi (375 misi) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression (48 sensor mentah) | 48 | 499.9 | 0.5012 | 513.3 | 678.9 |
| Linear Regression (6 laten PCA) | 6 | 499.9 | 0.5012 | 513.3 | 678.9 |
| Random Forest (6 laten PCA) | 6 | 270.2 | 0.8543 | 265.4 | 456.9 |
| Poly deg 2 + RidgeCV (6 laten) | 27 | 247.1 | 0.8781 | 244.1 | 334.6 |
| Kernel Ridge RBF tuned (6 laten std) | 6 | 20.11 | 0.9992 | 20.13 | 56.8 |
| Poly deg 3 + RidgeCV (6 laten) | 83 | 1.39e-06 | 1.0000 | 1.25e-06 | 2.457e-06 |
| Poly deg 4 + OLS (6 laten) | 209 | 1.506e-12 | 1.0000 | 1.986e-12 | 2.823e-12 |
| Poly deg 3 + OLS (6 laten) [Final] | 83 | 1.173e-12 | 1.0000 | 1.566e-12 | 2.499e-12 |

Error turun ke skala $10^{-12}$ karena vektor target berada tepat di ruang kolom matriks desain polinomial derajat 3 ($y \in \operatorname{Col}(\Phi_3)$). Model final mencatat train RMSE $1.304 \times 10^{-12}$ dan konsistensi lintas profil $1.343 \times 10^{-12}$ (`BOREALIS`) serta $1.301 \times 10^{-12}$ (`CYGNUS`). Percobaan blending dengan Kernel Ridge RBF dan HistGradientBoosting ditolak karena menaikkan 5-fold CV RMSE menjadi 2.013 sampai 90.48.

## Task 2: Image Retrieval

Task 2 memeringkatkan 10 gambar paling relevan dari korpus 5.838 foto JPEG (`IMG_XXXXX.jpg`) untuk 656 kueri uji (`test.csv`). Data latih (`train.csv`) memuat 657 kueri berlabel, dengan 132 kueri (20%, `SEED = 0`) dipakai sebagai split validasi lokal. Evaluasi menggunakan metrik NDCG@10 dengan gain biner ($\mathrm{rel}_i \in \{0, 1\}$, ID duplikat dihitung satu kali):

$$\mathrm{DCG@10} = \sum_{i=1}^{10} \frac{\mathrm{rel}_i}{\log_2(i + 1)}, \qquad \mathrm{IDCG@10} = \sum_{i=1}^{\min(\lvert R \rvert, 10)} \frac{1}{\log_2(i + 1)}, \qquad \mathrm{NDCG@10} = \frac{\mathrm{DCG@10}}{\mathrm{IDCG@10}}.$$

Seluruh vektor kueri dan gambar dinormalisasi $L_2$ sehingga satu perkalian matriks $S = Q F^\top$ menghitung cosine similarity seluruh pasangan sekaligus. Pada benchmark 50 kueri terhadap 5.838 gambar, $S = Q F^\top$ selesai dalam 0,0007 detik dibanding 0,2080 detik memakai nested loop (sekitar 293 kali lebih cepat). Pada mode Kaggle GPU, pipeline menggabungkan tiga model `open_clip` dengan Flip TTA dan standarisasi Z-score $(S_{\text{raw}}^{(m)} - \mu_m) / \sigma_m$:

- `ViT-SO400M-14-SigLIP2-378` (`webli`, $d = 1152$, bobot $0.45$)
- `ViT-H-14-378-quickgelu` (`dfn5b`, $d = 1024$, bobot $0.35$)
- `EVA02-L-14-336` (`merged2b_s6b_b61k`, $d = 768$, bobot $0.20$)

Secara geometris, penggabungan berbobot ini setara dengan dot product pada direct sum $\mathbb{R}^{2944}$ hingga konstanta aditif dan faktor skala efektif $w_m / \sigma_m$. Skor gabungan lalu diseimbangkan lewat Sinkhorn-Knopp pada domain log ($\tau = 0.25$, 3 iterasi, $P = D_r \exp(S_{\text{ens}} / \tau) D_c$) untuk menekan hubness (frekuensi maksimum satu gambar di Top-10 turun dari 14 kali menjadi 8 kali), kemudian diperhalus dengan satu langkah difusi matriks transisi Markov top-5 tetangga visual ($\alpha = 0.30$, $k = 5$, $\text{power} = 3.0$):

$$P_{\text{final}} = (1 - \alpha) P + \alpha P M_{\text{img}}^\top.$$

### Hasil ablation validasi (132 kueri)

| Tahap Metode | Model / Lingkungan | Val NDCG@10 | Catatan |
| --- | --- | ---: | --- |
| 0. Random baseline (starter) | Acak | 0.0007 | Baseline awal |
| 1. Raw cosine ($Q F^\top$) | ViT-B-32 (lokal) | 0.6166 | Baseline lokal (All-657: 0.6252) |
| 2. Mean centering (tidak dipakai) | ViT-B-32 (lokal) | 0.6204 | Naik tipis (+0.0038), di bawah Sinkhorn |
| 3. Ridge least-squares ($\lambda = 20$, tidak dipakai) | ViT-B-32 (lokal) | 0.5304 | Overfit (Train 0.5731), $n = 525 \approx d = 512$ |
| 4. ZCA whitening ($\varepsilon = 0.05$, tidak dipakai) | ViT-B-32 (lokal) | 0.6270 | Naik tipis dari 0.6166, di bawah Sinkhorn 0.7550 |
| 5. Sinkhorn-Knopp ($\tau = 0.25$, 3 it) | ViT-B-32 (lokal) | 0.7550 | Hub maks 14x ke 8x (All-657: 0.7826) |
| 6. Low-rank adapter ($r = 8$, tidak dipakai) | ViT-B-32 (lokal) | 0.7590 | Di bawah Sinkhorn + Markov (0.7628), kueri latih unik |
| 7. Sinkhorn + difusi Markov ($\alpha = 0.30, k = 5$) | ViT-B-32 (Mac MPS) | 0.7628 | Pipeline lokal terbaik (All-657: 0.7873) |
| 8. Ensemble 3 model + Flip TTA + Sinkhorn + Markov [Final] | Kaggle GPU | 0.8469 | Dipilih untuk submisi |

## Peta materi Vector Spaces First (4th ed., 2021)

| No. | Topik Silabus | Bab dan Item Kunci VSF | Hal. | Penerapan di Proyek |
| ---: | --- | --- | --- | --- |
| 1 | Geometri vektor | Ch. 2.1-2.3, 2.5-2.8; Def. 2.3.1, 2.5.1, 2.6.1, 2.7.2; Thm. 2.7.1 | 29-35 | Normalisasi $L_2$, cosine similarity, Flip TTA (T2) |
| 2 | Ruang vektor | Ch. 4 ($\mathbb{R}^n$ dan $M_{m \times n}$) | 51-56 | Sensor $\mathbb{R}^{48}$ (T1); embedding $\mathbb{R}^d$ (T2) |
| 3 | Subruang | Ch. 5; Thm. 5.1.4 | 63-66 | Centering sensor ke subruang 6D lewat titik asal (T1) |
| 4 | Spanning sets | Ch. 6 dan 8; Thm. 8.2.2 | 71-78, 93-96 | Reduksi 48 kolom sensor menjadi 6 basis (T1) |
| 5 | Bebas linear | Ch. 7-8; Def. 7.5.1, 7.6.1 | 83-90, 93-96 | Kolom agregat A2 dan 12 pasang sensor LD (T1) |
| 6 | Basis dan dimensi | Ch. 9 dan 10.6; Def. 9.2.1, 9.3.1, 10.6.1; Thm. 10.6.3 | 99-103, 111-112 | Ordered basis 3 firmware dan koordinat unik (T1) |
| 7 | Sistem persamaan linear | Ch. 11-13; Def. 12.4.1, Ch. 13.1 | 115-136 | Pemanasan A1-A3 dan konsistensi $\Phi_3$ (T1) |
| 8 | Aljabar matriks | Ch. 4.3, 5.2, 14; Def. 14.1.2, 14.5.1; Ex. 14.2.3 | 55, 66, 141-150 | $Q F^\top$, Sinkhorn $D_r K D_c$, Markov $P M^\top$ (T2) |
| 9 | Ruang vektor matriks | Ch. 15-16; Def. 15.1.3, Cor. 15.2.3, Thm. 16.2.2 | 155-161, 165-172 | $\dim(\operatorname{Null}(X)) = 5$ di A2; $y \in \operatorname{Col}(\Phi_3)$ (T1) |
| 10 | Invers matriks | Ch. 18; Thm. 18.6.1 | 183-190 | Matriks $20 \times 20$ A1 dan persamaan normal (T1, T2) |
| 11 | Ortogonalitas dan Gram-Schmidt | Ch. 19-20; Def. 19.2.1, 19.3.1; Thm. 19.3.3, 19.4.1; Ch. 20.4 | 195-204, 209, 213-214 | Least-squares A3, QR pivoting, PCA, OLS (T1) |
| 12 | Nilai dan vektor eigen | Ch. 22; Def. 22.1.1 | 231 | Komponen utama PCA kovariansi sensor (T1) |
| 13 | Diagonalisasi | Ch. 23 | 239 | Diagonalisasi ortogonal $\Sigma = V \Lambda V^\top$ (T1, T2) |
| 14 | Transformasi linear | Ch. 24; Def. 24.0.1 | 251-257 | `LatentAffine` (affine); encoder T2 (non-linear) |

Dua topik silabus tidak digunakan langsung: bilangan kompleks (seluruh komputasi berada di medan real $\mathbb{R}$) dan garis serta bidang di $\mathbb{R}^2/\mathbb{R}^3$ (implementasi bekerja langsung pada subruang dimensi tinggi). Teknik lanjutan seperti PCA, QR column pivoting, SVD/pseudoinverse, feature map polinomial $\Phi_3$, Kernel Ridge Regression, regularisasi Ridge, encoder `open_clip`, direct-sum ensemble, Sinkhorn-Knopp, difusi Markov, dan ZCA whitening dibangun di atas fondasi topik-topik tersebut.

## Struktur repositori

```text
.
├── README.md
├── .gitignore
├── assets/
├── docs/                                # Laporan proyek (PDF menyusul)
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
2. Di Kaggle: unggah `task-1-project-arka/task-1-arka-final.ipynb` atau `task-2-image-retrieval/task-2-image-retrieval-final.ipynb`, tambahkan dataset kompetisi pada panel Input (`/kaggle/input/...`), aktifkan GPU untuk Task 2, lalu jalankan Save & Run All untuk menghasilkan `submission.csv`.
3. Di komputer lokal: letakkan dataset kompetisi di folder `local-data/` (diabaikan Git). Untuk Task 1 arahkan direktori kerja ke folder berisi 7 file CSV; untuk Task 2 atur variabel lingkungan `KAGGLE_DATA_DIR` ke folder dataset (mode lokal otomatis memakai `ViT-B-32`).

## AI Usage Statement

| Model AI | Tujuan Penggunaan | Link Chat |
| --- | --- | --- |
| Gemini | Task 1 (Project A.R.K.A.): Menjelaskan konsep Struktur Linear, menulis dan menjelaskan kode, dan membantu membuat repo yang rapi dan README. | Tidak tersedia (riwayat chat sudah tidak tersimpan) |
| Claude | Task 2 (Image Retrieval): Menjelaskan konsep Struktur Linear, menulis dan menjelaskan kode, dan meng-generate gambar yang dibutuhkan. | Tidak tersedia (riwayat chat sudah tidak tersimpan) |

## Referensi

- Giordano, T., Jessup, B., & Nevins, M. (2021). *Vector Spaces First: An Introduction to Linear Algebra* (Fourth edition, August 2021). University of Ottawa.
- Gomez, R., Gomez, L., Gibert, J., & Karatzas, D. (2018). *Learning to Learn from Web Data through Deep Semantic Embeddings*. arXiv:1808.06368. (Acuan untuk `assets/ILL-T2-01-semantic-pipeline-gomez2018.png`.)
- Kaggle Competition Task 1: https://www.kaggle.com/competitions/project-a-r-k-a-hidden-dimensions
- Kaggle Competition Task 2: https://www.kaggle.com/competitions/image-retrieval-struktur-linear-gasal-26-27/overview
