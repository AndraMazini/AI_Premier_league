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
- Odds 1X2: file `dataset/raw/odds/E0_*.csv` (football-data.co.uk; mirror
  GitHub untuk reproduksi). Cakupan **1.900/1.900 laga**; sumber utama
  rata-rata closing (`AvgC`).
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
- **Fitur musim & streak (Phase 2)**: PPG musim berjalan, selisih gol per
  laga, gol masuk/bobol per laga, win rate musim, PPG kandang/tandang,
  unbeaten streak, win streak, dan jumlah laga dalam 14 hari terakhir.
- **Fitur selisih (Phase 2)**: selisih tuan rumah - tamu untuk PPG, form 5,
  GD 5, shots, shots on target, xG, SoS, conversion, pengalaman, rest days,
  PPG musim, GD musim, win rate musim, dan `venue_ppg_diff`.

### 3.3 Fitur konteks

- `elo_diff` = Elo tuan rumah - Elo tamu.
- **Head-to-head** 5 pertemuan terakhir: jumlah laga, win rate tuan rumah,
  draw rate, rata-rata selisih gol dari sudut pandang tuan rumah.

Total fitur dasar: **49 numerik + 2 kategorikal** (`HomeTeam`, `AwayTeam`).
Dengan fitur tim tambahan Phase 2, menjadi **83 numerik + 2 kategorikal**
(85 kolom).

### 3.4 Fitur pasar (odds)

Fitur level:

- `market_prob_home/draw/away`: probabilitas implied dari odds 1X2,
  dinormalisasi sehingga jumlahnya 1 (overround dihapus).
- `market_margin`: overround pasar (jumlah probabilitas mentah - 1).
- Sumber: rata-rata closing (`AvgCH/CD/CA`), fallback Pinnacle/Bet365/Max
  closing, lalu odds pre-match. Satu baris memakai satu sumber lengkap.

Fitur lanjutan Phase 2 (semua informasi pra-laga):

- Probabilitas dan margin opening.
- Pergerakan probabilitas opening → closing (`prob_move_*`, `margin_move`).
- Bentuk pasar: entropy, probabilitas favorit, spread, perubahan favorit,
  dan volatilitas pergerakan.
- Dispersi antar bookmaker (`bm_disp_*`, `bookmaker_count`).
- Gap bookmaker terhadap konsensus (`pinnacle_gap_*`, `b365_gap_*`,
  `max_gap_*`).

Daftar fitur dipisah agar tiap model hanya memakai informasi yang tersedia:

- `ODDS_FEATURES` (4): level pasar.
- `DEPLOYABLE_FEATURES` (92): fitur tim tambahan + level + bentuk pasar;
  cukup tiga odds closing. Ini model aplikasi untuk input tiga odds.
- `PHASE2_INPUT_FEATURES` (103): fitur tim tambahan + seluruh fitur pasar
  yang bisa dihitung dari **enam odds** opening & closing. Ini model aplikasi
  saat pengguna mengisi opening + closing.
- `ENHANCED_ALL_FEATURES` (117): seluruh fitur odds termasuk dispersi dan gap
  bookmaker. Ini model riset, tetapi membutuhkan data banyak bookmaker
  sehingga belum bisa dipakai dari UI.

Fitur numerik yang hilang diisi median lewat `SimpleImputer` di dalam
pipeline, sehingga model tetap bisa memprediksi saat odds tidak tersedia.

## 4. Protokol validasi

- **Holdout kronologis**: 80% awal untuk training (1.520 laga), 20% terakhir
  untuk testing (380 laga). Tidak ada random shuffle, karena data time-series.
- **Cross-validation time-series** (`TimeSeriesSplit`, 5 fold) hanya pada data
  training untuk memilih model. Ini mencegah evaluasi masa depan untuk memilih
  model.
- Pemilihan model terbaik berdasarkan **F1-macro CV** (bukan akurasi test),
  supaya test tetap menjadi holdout yang jujur.
- **Baseline pasar**: favorit odds (argmax probabilitas implied) dievaluasi
  pada holdout yang sama, sebagai pembanding yang lebih kuat daripada baseline
  naif.
- **Rolling-origin backtest Phase 2**: expanding window dengan tiga musim uji,
  yaitu 2023/24 (latih 2021/22–2022/23), 2024/25 (latih 2021/22–2023/24), dan
  2025/26 (latih 2021/22–2024/25). Ini menguji kestabilan antar musim, bukan
  hanya satu holdout.
- **Uji signifikansi**: paired bootstrap (500 resample, metrik accuracy,
  F1-macro, log loss, Brier) dan McNemar exact test untuk akurasi. Klaim
  peningkatan hanya dibuat jika arahnya konsisten di ketiga fold dan didukung
  uji ini.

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
- **Expected Calibration Error (ECE)** untuk melihat kesesuaian confidence
  dengan akurasi aktual.
- **Draw F1 dan draw recall** karena kelas seri paling sulit.
- **Baseline naif**: selalu prediksi kelas mayoritas (`H`).
- **Baseline pasar**: favorit odds 1X2 (probabilitas implied).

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

### 10.1 Eksperimen odds (Fase 1)

Holdout 380 laga, model dipilih dengan protokol yang sama (CV F1-macro):

| Model | Accuracy | F1-macro | Log loss | Brier |
|---|---|---|---|---|
| Baseline naif (`H`) | 0.4263 | 0.1993 | - | - |
| Pasar (Avg closing) | 0.4947 | 0.3714 | 1.0118 | 0.6077 |
| Random Forest (tanpa odds) | 0.4632 | 0.3887 | 1.0426 | 0.6292 |
| Random Forest + odds | 0.4579 | 0.3763 | 1.0381 | 0.6271 |
| Hist Gradient Boosting + odds | 0.4711 | 0.3639 | 1.0667 | 0.6407 |
| Logistic Regression + odds | 0.3395 | 0.3156 | 1.4272 | 0.8106 |

Temuan:

- **Pasar unggul** pada akurasi, log loss, dan Brier. Ini wajar: odds closing
  adalah prediktor terkuat dan sudah merangkum informasi tim, cedera, dan
  ekspektasi pasar.
- **Random Forest tanpa odds unggul F1-macro** karena lebih berani
  memprediksi draw; pasar cenderung memilih favorit sehingga recall draw
  rendah.
- **Random Forest + odds** sedikit lebih baik pada log loss/Brier
  (1.0381 vs 1.0426; 0.6271 vs 0.6292) tetapi F1-macro holdout sedikit turun
  (0.3763 vs 0.3887). CV F1-macro justru sedikit naik (0.4628 vs 0.4571),
  sehingga perbedaannya kecil dan belum bisa disimpulkan signifikan pada satu
  holdout.
- **Permutation importance model+odds** tidak menempatkan fitur pasar di
  puncak (`market_prob_draw` sekitar peringkat 14). Sebagian informasi pasar
  sudah tercermin di Elo/form, dan importance pada fitur berkorelasi cenderung
  berbagi bobot.
- Pada Fase 1, model produksi tetap **Random Forest tanpa odds**
  (`models/best_model.pkl`). Model+odds Fase 1 disimpan terpisah
  (`models/best_model_with_odds.pkl`) untuk eksperimen lanjutan, bukan
  menggantikan model aplikasi. Integrasi odds yang dipakai sekarang berasal
  dari Phase 2 dan bersifat kondisional (lihat 10.3).

Langkah lanjut yang disarankan: stacking/blending probabilitas model dengan
pasar, tuning class weight/draw threshold, dan uji signifikansi (bootstrap
atau McNemar) sebelum menyimpulkan peningkatan.

### 10.2 Backtest rolling Phase 2

Protokol: expanding window, tiga musim uji. Model pembanding utama adalah
Random Forest produksi tanpa odds (`RF base`). Hasil out-of-fold gabungan
(1.140 laga):

| Model | Accuracy | F1-macro | Log loss | Brier | ECE |
|---|---|---|---|---|---|
| Pasar closing | **0.5500** | 0.4111 | **0.9597** | **0.5699** | **0.0170** |
| RF input odds (103 fitur) | 0.5386 | **0.4482** | 0.9769 | 0.5823 | 0.0392 |
| RF closing odds (92 fitur) | 0.5281 | 0.4411 | 0.9764 | 0.5818 | 0.0333 |
| RF base (produksi) | 0.5184 | 0.4264 | 0.9983 | 0.5968 | 0.0302 |

Konsistensi per musim (RF input odds vs RF base):

| Musim | Accuracy | F1-macro | Log loss | Brier |
|---|---|---|---|---|
| 2023/24 | 0.5921 vs 0.5737 | 0.4999 vs 0.4680 | 0.9255 vs 0.9511 | 0.5449 vs 0.5627 |
| 2024/25 | 0.5526 vs 0.5184 | 0.4639 vs 0.4214 | 0.9760 vs 1.0011 | 0.5807 vs 0.5985 |
| 2025/26 | 0.4711 vs 0.4632 | 0.3835 vs 0.3887 | 1.0293 vs 1.0426 | 0.6213 vs 0.6292 |

RF input odds **konsisten lebih baik pada accuracy, log loss, dan Brier di
ketiga musim**. F1-macro unggul di dua musim dan sedikit lebih rendah di
2025/26 (0.3835 vs 0.3887), sehingga klaim F1 lebih lemah.

Model ringkas 92 fitur (hanya tiga odds closing) justru **konsisten lebih baik
pada keempat metrik di ketiga musim**. OOF vs RF base: accuracy 0.5281 vs
0.5184, F1 0.4411 vs 0.4264, log loss 0.9764 vs 0.9983, Brier 0.5818 vs
0.5968. Effect size lebih kecil daripada model 103 fitur, tetapi lebih stabil
dan lebih mudah dipakai.

Uji signifikansi RF input odds terhadap RF base:

- Accuracy: +2,05 poin persentase, 95% CI [-0,05; +4,21], p=0,060;
  McNemar p=0,062.
- F1-macro: +2,17 poin, p=0,080.
- Log loss: -0,0219, p<0,001.
- Brier: -0,0148, p<0,001.

Jadi peningkatan akurasi/F1 berarah positif dan konsisten pada accuracy, tetapi
belum signifikan pada α=5%; peningkatan kualitas probabilitas (log loss/Brier)
signifikan. Pasar closing masih unggul pada accuracy, log loss, dan Brier,
tetapi model unggul pada F1-macro karena lebih berani memprediksi seri.

Model riset penuh (`ENHANCED_ALL_FEATURES`, 117 fitur) tidak lebih baik dari
model 103 fitur setelah fitur musim diperbaiki (accuracy 0.5281, F1 0.4261,
log loss 0.9769, Brier 0.5825), dan memerlukan dispersi/gap antar bookmaker
yang tidak tersedia dari input UI. Karena itu bukan pilihan aplikasi.

Eksperimen lain:

- **Blending/stacking dengan pasar** tidak mengalahkan pasar; metode terbaik
  (tuned blend) mencapai log loss 0.9623 vs pasar 0.9597.
- **Kalibrasi isotonic** tidak memperbaiki log loss (1.0139 vs 0.9769).
- **Model dua tahap draw** menaikkan draw F1 dari 0.083 ke 0.252 dan draw
  recall dari 0.050 ke 0.219, tetapi menurunkan accuracy (0.5175) dan log
  loss (0.9882), sehingga tidak dipakai sebagai model utama.

### 10.3 Keputusan produksi

- `models/best_model.pkl` (RF tanpa odds) tetap menjadi **fallback produksi**
  saat pengguna tidak mengisi odds. Model ini yang dipakai simulator.
- `models/best_model_phase2_input.pkl` (RF 103 fitur) dipakai aplikasi
  **secara kondisional** ketika pengguna mengisi enam odds opening & closing.
  Ini bukan penggantian paksa: prediksi tanpa odds tetap memakai model lama.
- `models/best_model_phase2_deployable.pkl` (RF 92 fitur) dipakai ketika
  pengguna hanya mengisi tiga odds **closing**. Model ini lebih kecil, lebih
  stabil antar musim, dan konsisten mengalahkan RF base pada keempat metrik.
- `models/best_model_phase2.pkl` (117 fitur) disimpan sebagai model riset.
  Performanya tidak lebih baik dari model 103 fitur setelah fitur musim
  diperbaiki, dan butuh input yang tidak tersedia di UI.

Metrik backtest di atas berasal dari model fold yang hanya dilatih pada musim
sebelum musim uji. Model yang disimpan untuk aplikasi dilatih ulang pada
seluruh 1.900 laga setelah konfigurasi dan fitur dibekukan, sehingga tidak ada
kebocoran evaluasi ke laporan backtest.

Cara pakai di dashboard: isi tiga odds closing untuk model Phase 2 ringkas,
atau lengkapi enam odds opening+closing untuk model Phase 2 penuh. Kombinasi
setengah lengkap (misalnya hanya opening, atau closing tidak lengkap) ditolak
agar fitur pasar tidak dihitung dari input parsial. Jika semua kosong,
aplikasi memakai model produksi tanpa odds. What-if dan penjelasan lokal
otomatis mengikuti model yang sedang dipakai.

## 11. Keterbatasan dan ancaman validitas

Ini bagian yang paling layak dikritisi:

1. **Odds dipakai secara kondisional.** Model Phase 2 hanya aktif jika
   pengguna mengisi odds; tanpa odds, aplikasi memakai fallback model lama.
   Pasar closing masih lebih akurat (55,00% vs 53,86%) dan lebih baik pada
   log loss/Brier. Peningkatan akurasi model belum signifikan pada α=5%
   (p≈0,060), meski konsisten di tiga musim.
2. **Dataset kecil dan bergeser.** 1.900 laga, komposisi tim berubah
   (promosi/degradasi), sehingga distribusi berubah antar musim.
3. **Fitur kumulatif lintas musim.** `ppg` dan `matches_played` mencakup 5
   musim; kekuatan tim bisa berubah. Elo memitigasi sebagian, tapi tidak penuh.
4. **Kelas Draw sulit.** RF base menangkap 7,5% draw dan model input odds
   8,6% (recall). Model dua tahap menaikkan recall draw ke 21,9%, tetapi
   accuracy (0.5175) dan log loss (0.9882) memburuk, sehingga tidak dipakai
   sebagai model utama.
5. **xG proxy heuristik**, bukan expected goals sungguhan (butuh data lokasi
   tembakan).
6. **Hyperparameter belum dioptimasi menyeluruh.** Belum ada grid search;
   parameter dipilih manual. Ini bias ke arah konfigurasi yang "cukup".
7. **Backtest masih terbatas.** Rolling backtest hanya tiga fold dan satu liga;
   varians antar musim masih besar. Uji signifikansi sudah dilakukan, tetapi
   peningkatan accuracy/F1 belum signifikan pada α=5%.
8. **Parameter Elo tetap** (`K=20`, HFA=60) tanpa tuning.
9. **Permutation importance** bisa berbagi bobot antar fitur yang berkorelasi.
10. **Tidak ada data lineup, cedera, wasit, atau kondisi pemain.**
11. **Kalibrasi tidak diterapkan** karena isotonic calibration justru
    memperburuk log loss (1.0139 vs 0.9769); probabilitas tetap probabilitas
    mentah Random Forest.
12. **Simulator memakai fixed-strength.** Kekuatan tim dibekukan pada cutoff;
    form tidak berevolusi antar laga dan cedera/skor besar tidak memengaruhi
    laga berikutnya. Proyeksi juga mewarisi bias model klasifikasi.
13. **Skor dari distribusi empiris** historis per hasil, bukan model gol
    terpisah; distribusi skor bisa bergeser antar musim.
14. **Local ablation bukan kausalitas.** Kontribusi fitur diukur relatif
    terhadap baseline median dan dapat terdistorsi oleh korelasi antar fitur.
15. **Odds aplikasi adalah konsensus, bukan per bookmaker.** UI menerima satu
    set opening dan satu set closing; fitur dispersi/gap antar bookmaker hanya
    tersedia di model riset 117 fitur. Pinnacle 2025/26 tidak lengkap, sehingga
    preprocessing fallback ke AvgC.

## 12. Reproduksi

```bash
python src/fetch_odds.py
python src/preprocess_dataset.py
python src/feature_engineering.py
python src/train_model.py
python src/train_odds_model.py

# Phase 2: backtest, ablation, eksperimen, model aplikasi
python src/backtest.py
python src/phase2_ablation.py
python src/phase2_experiments.py
python src/phase2_draw.py
python src/phase2_input_experiment.py
python src/train_phase2_model.py

python src/simulate_season.py --season 2025/26 --cutoff 2026-01-03
python app.py
```

Simulator juga tersedia di `http://127.0.0.1:5000/simulator` dan penjelasan
per prediksi + what-if di dashboard. Output utama:

- `dataset/raw/odds/E0_*.csv`
- `dataset/processed/epl_combined_clean.csv`
- `dataset/processed/epl_features.csv`
- `models/best_model.pkl` (fallback produksi tanpa odds)
- `models/best_model_phase2_input.pkl` (Phase 2 untuk UI dengan 6 odds)
- `models/best_model_phase2.pkl` (model riset 117 fitur)
- `models/best_model_phase2_deployable.pkl` (Phase 2 untuk UI dengan 3 odds closing)
- `models/metrics.json`
- `models/phase2_metrics.json`
- `models/phase2_backtest.json`, `models/phase2_ablation.json`
- `models/phase2_experiments.json`, `models/phase2_draw_experiments.json`
- `models/phase2_input_experiment.json`

## 13. Ringkasan perubahan dari versi awal

- Fitur naik dari ~10 menjadi 51 kolom model dasar (Elo, rolling multi-window,
  tembakan/xG proxy, rest days, SoS, H2H, form kandang/tandang), lalu 85 kolom
  setelah fitur tim Phase 2.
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
- Ditambah pengambilan odds 1X2 (`src/fetch_odds.py`), fitur pasar
  (`market_prob_*`, `market_margin`), dan baseline pasar.
- Ditambah eksperimen model+odds (`src/train_odds_model.py`) dengan
  perbandingan model vs pasar vs model+odds.
- Diperbaiki parsing tanggal di preprocessing: file mentah ISO diparse tanpa
  `dayfirst`, sedangkan file odds DD/MM/YYYY diparse dengan `dayfirst=True`,
  agar merge dan urutan kronologis benar.
- `FeatureBuilder.predict_features` menerima odds opsional dan
  `feature_columns`, sehingga model produksi dan model Phase 2 bisa memakai
  builder yang sama tanpa training-serving skew.
- Dashboard menampilkan baseline pasar di samping baseline naif.
- **Phase 2**: fitur tim tambahan (season, streak, selisih home-away) dan fitur
  pasar lanjutan (opening/closing, pergerakan, entropy, dispersi, gap).
- **Phase 2**: rolling-origin backtest 3 musim + paired bootstrap + McNemar,
  bukan lagi hanya satu holdout.
- **Phase 2**: ablation fitur, blending/stacking dengan pasar, kalibrasi
  isotonic, dan model dua tahap draw.
- **Phase 2**: model input-odds 103 fitur dipakai aplikasi secara kondisional
  saat pengguna mengisi enam odds opening & closing; model ringkas 92 fitur
  dipakai saat hanya tiga odds closing diisi. Model lama tetap menjadi fallback
  tanpa odds.
- **Phase 2**: UI menampilkan hasil backtest Phase 2 dan pasar closing OOF;
  disclaimer hasil menyesuaikan model yang sedang dipakai.
