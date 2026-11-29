# Metodologi Foot Predict AI

Dokumen ini menjelaskan apa yang diubah dan metodologi ilmiah yang dipakai,
supaya bisa dibaca, diuji ulang, dan dikritisi.

## 1. Rumusan masalah

Klasifikasi 3 kelas hasil pertandingan English Premier League:

- `H` = Home Win
- `D` = Draw
- `A` = Away Win

Input: fitur historis kedua tim **sebelum** laga. Output: kelas + probabilitas
tiap kelas. Ini adalah supervised learning (klasifikasi), bukan aturan manual.

## 2. Data

- Sumber: 5 file CSV musim 2021/22 sampai 2025/26 di `dataset/raw/`.
- Total setelah preprocessing: **1.900 pertandingan**.
- Kolom dipakai: tanggal, tim, skor, hasil, tembakan, tembakan tepat sasaran,
  corner, pelanggaran, kartu.
- Praproses (`src/preprocess_dataset.py`): parsing tanggal, deduplikasi
  `(Date, HomeTeam, AwayTeam)`, validasi label `FTR` terhadap skor, sorting
  kronologis.

## 3. Feature engineering (`src/features.py`)

Modul `FeatureBuilder` dipakai **bersama** oleh training dan aplikasi, sehingga
fitur saat pelatihan identik dengan fitur saat prediksi (mencegah
training-serving skew).

### 3.1 Prinsip anti-leakage

Data diproses berurutan secara kronologis. Untuk setiap laga, fitur dihitung
dari state **sebelum** laga, baru setelah itu state diperbarui dengan hasil laga.
Tidak ada informasi masa depan yang bocor ke fitur.

### 3.2 Fitur per tim

- **Elo dinamis**: rating awal 1500, `K=20`, home advantage `60`. Update memakai
  selisih skor (multiplier 1.5 jika selisih 2 gol, `(11+gd)/8` jika >=3).
- **Rolling form** 3/5/10 laga: rata-rata poin, selisih gol.
- **Gol**: rata-rata gol masuk/bobol 5 laga.
- **Win rate 5 laga**.
- **Statistik tembakan**: shots, shots on target, conversion rate
  (`total gol / total shots`), dan **xG proxy**
  `0.3 * sot + 0.05 * (shots - sot)` per laga.
- **Corner, kartu (kuning+merah), pelanggaran** 5 laga.
- **Strength of schedule**: rata-rata Elo lawan pada 5 laga terakhir.
- **Form kandang/tandang terpisah**: poin rata-rata 5 laga kandang dan tandang.
- **Rest days**: jeda hari sejak laga terakhir.
- **Pengalaman & PPG**: jumlah laga dan poin per game kumulatif.

### 3.3 Fitur konteks

- `elo_diff` = Elo tuan rumah - Elo tamu.
- **Head-to-head** 5 pertemuan terakhir: jumlah laga, win rate tuan rumah,
  draw rate, rata-rata selisih gol dari sudut pandang tuan rumah.

Total: **49 fitur numerik + 2 kategorikal** (`HomeTeam`, `AwayTeam`).

## 4. Protokol validasi

- **Holdout kronologis**: 80% awal untuk training (1.520 laga), 20% terakhir
  untuk testing (380 laga). Tidak ada random shuffle, karena data time-series.
- **Cross-validation time-series** (`TimeSeriesSplit`, 5 fold) hanya pada data
  training untuk memilih model. Ini mencegah evaluasi masa depan untuk memilih
  model.
- Pemilihan model terbaik berdasarkan **F1-macro CV** (bukan akurasi test),
  supaya test tetap menjadi holdout yang jujur.

## 5. Model yang dibandingkan

1. **Logistic Regression** (`C=0.5`, `class_weight=balanced`).
2. **Random Forest** (500 tree, `min_samples_leaf=5`, `max_features=sqrt`,
   `class_weight=balanced_subsample`).
3. **Hist Gradient Boosting** (500 iterasi, learning rate 0.05,
   `l2_regularization=1.0`, early stopping).

Semua memakai pipeline: `OneHotEncoder` untuk tim + `StandardScaler` untuk
numerik.

## 6. Metrik evaluasi

- **Accuracy**
- **Precision / Recall / F1 macro** (adil untuk 3 kelas)
- **Log loss** (kualitas probabilitas)
- **Brier score multiclass** (kualitas probabilitas)
- **Baseline naif**: selalu prediksi kelas mayoritas (`H`).

Akurasi saja tidak cukup karena model bisa "menebak Home Win" dan terlihat
lumayan; log loss dan Brier mengukur apakah probabilitasnya masuk akal.

## 7. Kalibrasi probabilitas

`CalibratedClassifierCV` (sigmoid) dengan `TimeSeriesSplit(3)` dicoba pada model
terbaik. Kalibrasi hanya dipakai jika **log loss holdout membaik**. Pada run
terakhir kalibrasi **tidak** diterapkan karena tidak memperbaiki log loss.

## 8. Interpretasi model

**Permutation importance** pada data uji (sampel maksimal 300 baris, 5
pengulangan) mengukur seberapa turun F1-macro ketika satu fitur diacak. Ini
model-agnostik dan lebih jujur daripada hanya melihat `feature_importances_`
internal tree. Hasilnya dipakai sebagai **importance global**.

### 8.1 Local ablation (penjelasan per prediksi)

Untuk satu laga, `src/explain.py` mengganti **satu per satu** fitur numerik
dengan nilai baseline (median data training), lalu memprediksi ulang dalam satu
batch. Selisih probabilitas kelas terpilih adalah kontribusi fitur:

- `delta > 0` → fitur **mendorong** prediksi ke kelas terpilih (`support`)
- `delta < 0` → fitur **menahan** prediksi dari kelas terpilih (`oppose`)

Pendekatan ini model-agnostik (tidak bergantung pada tipe model) dan murah
karena semua baris perturbasi diprediksi sekaligus. Keterbatasannya: ablation
mengukur kontribusi **relatif terhadap baseline median**, bukan kausalitas, dan
fitur yang berkorelasi dapat saling menutupi.

## 9. Simulator musim (Monte Carlo)

`src/simulator.py` memproyeksikan sisa musim dari tanggal cutoff sembarang
(dipilih bebas di `/simulator` atau lewat `src/simulate_season.py`).

Alur:

1. Ambil state tim pada cutoff (`FeatureBuilder.fit` pada data `Date <= cutoff`).
2. Bangun fitur untuk setiap laga tersisa, prediksi probabilitas `H/D/A` sekali
   per fixture (batch).
3. Sampling hasil dengan **fixed-strength**: kekuatan tim dibekukan pada cutoff,
   sehingga tiap fixture punya probabilitas tetap sepanjang simulasi.
4. Skor diambil dari **distribusi empiris** per hasil (H/D/A) pada data historis,
   bukan dari model gol terpisah.
5. Ulangi `n_sims = 10.000` kali secara vektorisasi (NumPy), akumulasikan poin,
   selisih gol, dan ranking.
6. Hitung peluang juara/top-4/degradasi, ekspektasi poin & posisi.

**Validasi**: proyeksi dibandingkan dengan tabel aktual musim tersebut —
ketepatan juara, korelasi peringkat Spearman, MAE poin, dan overlap top-4. Ini
menguji apakah simulator menghasilkan proyeksi yang masuk akal, bukan sekadar
angka acak.

Asumsi fixed-strength dipilih agar biaya komputasi rendah (satu kali prediksi
per fixture, bukan per simulasi) dan ditulis eksplisit sebagai keterbatasan:
simulator tidak memodelkan perubahan form, cedera, atau dinamika antar laga
dalam satu musim.

## 10. Hasil run terakhir

Dataset: 1.900 laga. Training 1.520 (2021-08-13 s/d 2025-05-25), testing 380
(2025-08-15 s/d 2026-05-24).

Cross-validation (F1-macro):

| Model | F1-macro | Accuracy |
|---|---|---|
| Random Forest | 0.4571 ± 0.0060 | 0.5462 |
| Logistic Regression | 0.4223 ± 0.0401 | 0.4711 |
| Hist Gradient Boosting | 0.4075 ± 0.0139 | 0.5138 |

Holdout (380 laga):

| Model | Accuracy | F1-macro | Log loss | Brier |
|---|---|---|---|---|
| Random Forest | 0.4632 | 0.3887 | 1.0426 | 0.6292 |
| Hist Gradient Boosting | 0.4474 | 0.3497 | 1.0748 | 0.6461 |
| Logistic Regression | 0.3921 | 0.3864 | 1.2076 | 0.7127 |

Baseline selalu Home Win: **0.4263**.

Model terbaik: **Random Forest** (dipilih dari CV F1-macro). Peningkatan akurasi
holdout dibanding baseline: **+3,7 poin persentase**.

Fitur paling berpengaruh (permutation importance): `elo_diff`,
`away_sos_5`, `home_conversion_5`, `home_shots_5`, `h2h_avg_gd`,
`home_form_pts_10`, `home_home_pts_5`.

## 11. Keterbatasan dan ancaman validitas

Ini bagian yang paling layak dikritisi:

1. **Tanpa odds bandar.** Odds pasar adalah prediktor terkuat; ketiadaannya
   membuat performa model jauh di bawah praktik industri.
2. **Dataset kecil dan bergeser.** 1.900 laga, komposisi tim berubah
   (promosi/degradasi), sehingga distribusi berubah antar musim.
3. **Fitur kumulatif lintas musim.** `ppg` dan `matches_played` mencakup 5
   musim; kekuatan tim bisa berubah. Elo memitigasi sebagian, tapi tidak penuh.
4. **Kelas Draw sulit.** Random Forest hanya menangkap 8 dari 104 draw
   (recall ~0.08). Macro F1 jadi rendah.
5. **xG proxy heuristik**, bukan expected goals sungguhan (butuh data lokasi
   tembakan).
6. **Hyperparameter belum dioptimasi menyeluruh.** Belum ada grid search;
   parameter dipilih manual. Ini bias ke arah konfigurasi yang "cukup".
7. **Holdout tunggal.** Evaluasi hanya pada satu musim terakhir; varians tinggi.
   Tidak ada uji signifikansi (mis. McNemar) antar model.
8. **Parameter Elo tetap** (`K=20`, HFA=60) tanpa tuning.
9. **Permutation importance** bisa berbagi bobot antar fitur yang berkorelasi.
10. **Tidak ada data lineup, cedera, wasit, atau kondisi pemain.**
11. **Kalibrasi tidak diterapkan** karena tidak memperbaiki log loss pada run
    ini; probabilitas tetap probabilitas mentah Random Forest.
12. **Simulator memakai fixed-strength.** Kekuatan tim dibekukan pada cutoff;
    form tidak berevolusi antar laga dan cedera/skor besar tidak memengaruhi
    laga berikutnya. Proyeksi juga mewarisi bias model klasifikasi.
13. **Skor dari distribusi empiris** historis per hasil, bukan model gol
    terpisah; distribusi skor bisa bergeser antar musim.
14. **Local ablation bukan kausalitas.** Kontribusi fitur diukur relatif
    terhadap baseline median dan dapat terdistorsi oleh korelasi antar fitur.

## 12. Reproduksi

```bash
python src/preprocess_dataset.py
python src/feature_engineering.py
python src/train_model.py
python src/simulate_season.py --season 2025/26 --cutoff 2026-01-03
python app.py
```

Simulator juga tersedia di `http://127.0.0.1:5000/simulator` dan penjelasan
per prediksi + what-if di dashboard. Output: `dataset/processed/epl_features.csv`,
`models/best_model.pkl`, `models/model_comparison.csv`, `models/metrics.json`.

## 13. Ringkasan perubahan dari versi awal

- Fitur naik dari ~10 menjadi 51 kolom model (Elo, rolling multi-window,
  tembakan/xG proxy, rest days, SoS, H2H, form kandang/tandang).
- Evaluasi dari 1 split sederhana menjadi holdout kronologis + TimeSeriesSplit CV
  + baseline naif + log loss/Brier.
- Pemilihan model berbasis CV, bukan test.
- Ditambah kalibrasi probabilitas (dengan keputusan berbasis metrik).
- Ditambah permutation importance dan `metrics.json`.
- Aplikasi kini memakai `FeatureBuilder` yang sama dengan training, menampilkan
  metrik model, tingkat keyakinan, faktor berpengaruh, dan disclaimer.
- Ditambah **penjelasan lokal (local ablation)** dan **what-if** interaktif per
  prediksi, sehingga pengguna melihat fitur mana yang mendorong/menahan hasil.
- Ditambah **simulator musim Monte Carlo** dengan cutoff bebas, proyeksi
  juara/top-4/degradasi, dan validasi terhadap tabel aktual.
