# Product Requirements Document (PRD)
## Sistem Noise Suppression Real-Time dengan Optimasi ABC (Artificial Bee Colony)

**Versi**: 1.2  
**Tanggal**: 2026-06-30  
**Status**: Disinkronkan dengan implementasi kode — S_ref oversubtraction, gain noise-floor frame senyap, WOLA, a priori SNR (AR). Konsisten dengan `docs/RUMUS_ABC.md`. Catatan: DL post-filter = ekstensi di luar scope inti (lihat §4.2).  

---

## 1. Ringkasan Eksekutif

Dokumen ini mendefinisikan kebutuhan implementasi sistem **Hybrid DSP + ABC** untuk noise suppression real-time pada sinyal komunikasi. Sistem mengusulkan tiga novelty di atas pipeline DSP klasik: estimasi noise eksplisit, VAD adaptif dengan trigger aktif, dan optimasi gain menggunakan algoritma Artificial Bee Colony (ABC). Tujuan akhir adalah menghasilkan sinyal ucapan bersih dengan distorsi minimum melalui fungsi objektif komposit (MSE + Log-Spectral Distortion).

---

## 2. Latar Belakang & Permasalahan

### 2.1 Masalah pada DSP Klasik

Pipeline DSP klasik untuk noise suppression memiliki keterbatasan:

| Komponen | Kelemahan |
|---|---|
| Estimasi noise (Noise PSD) | Implisit, bergantung pada estimasi VAD yang belum tentu akurat |
| VAD | Tidak adaptif, threshold tetap mengakibatkan keputusan yang kurang presisi |
| Gain Estimation | Menggunakan gain tetap atau heuristik, tidak dioptimasi secara global |

### 2.2 Solusi yang Diusulkan

Sistem hybrid yang mempertahankan pipeline DSP (STFT, Overlap-Add, IFFT) namun menambahkan tiga novelty:

- **Novelty 1** – Estimasi noise dilakukan secara **eksplisit** sebelum VAD, sehingga SNR, VAD, dan SFM lebih akurat.  
- **Novelty 2** – VAD yang lebih **adaptif** sebagai trigger keputusan pemrosesan.  
- **Novelty 3** – Gain estimation dioptimasi dengan **ABC** untuk meminimalkan fungsi objektif komposit (MSE + LSD).

---

## 3. Tujuan & Sasaran

| ID | Tujuan | Metrik Keberhasilan |
|---|---|---|
| G-01 | Mengurangi noise pada sinyal komunikasi | SNR output ≥ 15 dB pada kondisi SNR input 0 dB |
| G-02 | Mempertahankan kualitas ucapan | Log-Spectral Distortion (LSD) ≤ 1.0 dB |
| G-03 | Proses real-time | Latensi per frame ≤ 20 ms (frame 512 sampel, fs = 16 kHz) |
| G-04 | Konvergensi ABC | Iterasi ≤ 100, perubahan J < ε = 1e-4 |

---

## 4. Ruang Lingkup

### 4.1 Dalam Scope
- Implementasi penuh pipeline DSP (windowing, STFT, Spectrum Estimation, IFFT, Overlap-Add)
- Novelty 1: Estimasi Noise Eksplisit (minimum statistics)
- Novelty 2: VAD adaptif dengan Speech Probability module
- Novelty 3: Optimasi Gain dengan ABC (Employed, Onlooker, Scout Bee)
- Estimasi S_ref via spectral subtraction (oversubtraction + spectral floor)
- Fungsi objektif: komposit MSE + LSD
- Rekonstruksi: Weighted Overlap-Add (WOLA)
- Evaluasi performa vs DSP klasik (Wiener, spectral subtraction, log-MMSE)

### 4.2 Luar Scope
- Deep learning / neural network enhancement
- Multi-channel / beamforming
- Kompresi audio atau codec
- Deployment ke embedded system

---

## 5. Model Sinyal & Notasi

> **Perhatian notasi penting**: Simbol `l` dan `N` memiliki makna berbeda antara konteks DSP (Blok B) dan konteks ABC (Blok C), mengikuti konvensi masing-masing diagram. Lihat tabel di bawah.

### 5.1 Notasi Konteks DSP (Blok B — pipeline STFT)

| Simbol | Deskripsi |
|---|---|
| `y[n]` | Sinyal observasi (noisy) |
| `s[n]` | Sinyal ucapan bersih (clean speech) |
| `v[n]` | Noise aditif |
| `k` | Indeks bin frekuensi |
| `l` | **Indeks frame waktu** |
| `N` | **Ukuran FFT** (jumlah sampel per frame) |
| `R` | Hop size (overlap) |
| `Y(k, l)` | Spektrum STFT pada bin k, frame l |
| `S(k, l)`, `V(k, l)` | Spektrum STFT ucapan dan noise |
| `P_y(k, l)` | Power Spectral Density sinyal observasi |
| `λ_v(k, l)` | Estimasi PSD noise |
| `γ(k, l)` | a posteriori SNR |
| `ξ(k, l)` | a priori SNR |
| `P_s(k, l)` | Probabilitas ucapan (speech probability) |
| `G(k, l)` | Faktor gain spektral |
| `Ŝ(k, l)` | Spektrum ucapan ter-enhance |
| `ŝ[n]` | Sinyal ucapan ter-rekonstruksi |
| `α` | Faktor pelupaan (decay factor), 0 < α < 1 |

### 5.2 Notasi Konteks ABC (Blok C — optimasi gain)

| Simbol | Deskripsi |
|---|---|
| `k` | Indeks bin frekuensi (sama dengan Blok B) |
| `l` | **Indeks subband** (bukan frame waktu) |
| `K` | Jumlah bin frekuensi |
| `N` | **Jumlah subband** (bukan ukuran FFT) |
| `g = [g_1,...,g_N]` | Vektor gain per subband (satu solusi ABC) |
| `N_F` | Jumlah food source (ukuran koloni lebah) |
| `S_ref(k,l)` | Referensi sinyal bersih di bin k, subband l |
| `α` | Bobot term MSE pada fungsi objektif composite |
| `β` | Bobot term LSD pada fungsi objektif composite |

**Model dasar**: `y[n] = s[n] + v[n]`  → `Y(k,l) = S(k,l) + V(k,l)`

---

## 6. Kebutuhan Fungsional

### 6.1 Modul Preprocessing: Windowing & STFT

**FR-PRE-01**: Sistem HARUS membagi sinyal input menjadi frame overlap menggunakan window Hann atau Hamming.

**FR-PRE-02**: Sistem HARUS menghitung STFT setiap frame `l` pada bin frekuensi `k`:

```
Y(k,l) = Σ_{n=0}^{N-1}  y[n + lR] · w[n] · e^{-j·2π·k·n/N}
```

Parameter:
- `N` = ukuran FFT (default: 512)
- `R` = hop size / overlap (default: N/2 = 256)
- `w[n]` = window function (Hann)

**FR-PRE-03**: Sistem HARUS menghitung PSD:

```
P_y(k,l) = |Y(k,l)|²
```

---

### 6.2 Novelty 1: Estimasi Noise Eksplisit (Noise PSD Module)

**FR-N1-01**: Estimasi noise HARUS dilakukan **sebelum** VAD menggunakan minimum statistics:

```
λ_v(k,l) = min_{0 ≤ i ≤ l} { α·λ_v(k,i) + (1-α)·P_y(k,i) }
```

- `α` = faktor pelupaan, 0 < α < 1 (default: 0.98)
- Estimasi berjalan pada jendela geser sebesar `L` frame (default: 15–30 frame)

**FR-N1-02**: Output modul ini (`λ_v(k,l)`) langsung digunakan oleh modul a posteriori SNR, VAD, dan SFM.

**FR-N1-03**: Sistem HARUS menghitung **a posteriori SNR**:

```
γ(k,l) = P_y(k,l) / λ_v(k,l)
```

---

### 6.3 Novelty 2: VAD dan Trigger Aktif

**FR-N2-01**: Sistem HARUS menghitung **a priori SNR** dengan decision-directed recursive estimator. **Bentuk yang diimplementasikan** menyimpan `ξ` frame sebelumnya secara langsung (autoregressive):

```
ξ(k,l) = α · ξ(k,l-1)  +  (1-α) · max(γ(k,l-1) - 1, 0)
```

- Fully causal (hanya frame l-1) — sesuai kebutuhan real-time (Ephraim & Malah, 1984)
- Setara dengan bentuk berbasis gain `α·G(k,l-1)/(1-G(k,l-1)) + ...` **bila** G adalah Wiener gain; karena di sistem ini G berasal dari ABC (bukan Wiener), implementasi memakai `ξ(k,l-1)` tersimpan agar konsisten dan stabil
- `α` = faktor pelupaan, sama dengan yang dipakai di estimasi noise

**FR-N2-02**: VAD HARUS menghitung **Speech Probability** per bin frekuensi:

```
P_s(k,l) = 1 / (1 + exp{ -a · [ln(1 + ξ(k,l)) - b] })
```

- Parameter `a` (kecuraman sigmoid) dan `b` (bias) dikonfigurasi via parameter (default: a=0.5, b=1.0)

**FR-N2-03**: VAD HARUS berfungsi sebagai **trigger aktif** — output probabilitas speech digunakan untuk:
- Menentukan apakah frame diproses penuh (P_s > threshold) atau diaplikasikan noise floor.
- Mengontrol apakah ABC dijalankan pada frame aktif saja untuk efisiensi real-time.

Pada frame **non-aktif** (P_s ≤ threshold), gain dihitung langsung dari rasio noise floor (bukan ABC), agar penekanan lebih dalam & responsif di segmen senyap:

```
G(k,l) = √( max( 1 − λ_v(k,l)/P_y(k,l),  G_min² ) )
```

**FR-N2-04**: Threshold VAD (default: 0.5) HARUS dapat dikonfigurasi.

---

### 6.4 Novelty 3: Optimasi Gain dengan ABC

**FR-N3-01**: Sistem HARUS merepresentasikan solusi gain sebagai **vektor parameter**:

```
g(k,l) = [g_1, g_2, ..., g_N]^T,   g_i ∈ [g_min, g_max]
```

- Setiap `g_i` adalah gain adaptif untuk bin frekuensi ke-i
- Setiap solusi = satu food source (posisi lebah)

**FR-N3-01b**: Referensi sinyal bersih `S_ref` HARUS diestimasi via **spectral subtraction dengan oversubtraction dan spectral floor**:

```
S_ref(k,l) = √( max( P_y(k,l) − β_sub·λ_v(k,l),  floor·P_y(k,l) ) )
```

- `β_sub` = faktor oversubtraction (default: 3.0) — mengoreksi underestimasi minimum statistics & menekan residual noise (Berouti et al., 1979)
- `floor` = spectral floor ratio (default: 0.004) — mencegah target nol / musical noise

**FR-N3-02**: Sistem HARUS menggunakan fungsi objektif **Composite MSE + Log-Spectral Distortion** sesuai diagram `perbandingan.jpeg`:

```
J(g) = α · MSE(g) + β · LSD(g)
```

**Definisi masing-masing term** (domain spektral, karena ABC bekerja pada STFT):

```
MSE(g) = (1/KN) · Σ_{k=1}^{K} Σ_{l=1}^{N} | G(k,l)·Y(k,l) - S_ref(k,l) |²

LSD(g) = (1/KN) · Σ_{k=1}^{K} Σ_{l=1}^{N} [ ln|G(k,l)·Y(k,l)| - ln|S_ref(k,l)| ]²
```

sehingga fungsi lengkapnya:

```
J(g) = α · (1/KN) Σ_{k=1}^{K} Σ_{l=1}^{N} |G(k,l)·Y(k,l) - S_ref(k,l)|²
     + β · (1/KN) Σ_{k=1}^{K} Σ_{l=1}^{N} [ln|G(k,l)| + ln|Y(k,l)| - ln|S_ref(k,l)|]²
```

dengan:
- `α` = bobot akurasi amplitudo (MSE term), default: 0.5
- `β` = bobot kualitas persepsi (LSD term), default: 0.5
- `K` = jumlah bin frekuensi
- `N` = jumlah subband

> **Catatan notasi**: Di sini `l` = indeks subband dan `N` = jumlah subband (konteks ABC/Blok C). Lihat Bab 5 untuk tabel perbedaan notasi lengkap.

**Hubungan dengan penurunan.jpeg**:

`penurunan.jpeg` menderivasikan kasus khusus ketika `α = 0`, `β = 1`, yang menghasilkan pure log-spectral MSE:

```
J_khusus(g) = (1/KN) Σ_k Σ_l [ ln|G(k,l)| + ln|Y(k,l)| - ln|S_ref(k,l)| ]²
```

Karena `ln|Y(k,l)|` konstan terhadap G, hal ini setara meminimalkan:

```
J'(g) = (1/KN) · Σ_k Σ_l [ ln|G(k,l)| - c(k,l) ]²
  dengan  c(k,l) = ln|S_ref(k,l)| - ln|Y(k,l)|
```

**Analisis gradien dan justifikasi ABC**:

Untuk term LSD, turunan parsial terhadap `G(k,l)`:

```
∂LSD/∂G(k,l) = (2/KN) · [ ln|G(k,l)| - c(k,l) ] · (1/G(k,l))
```

Kondisi optimum teoritis (LSD saja):

```
G(k,l)* = e^{c(k,l)} = |S_ref(k,l)| / |Y(k,l)|
```

> **Mengapa ABC diperlukan**: Solusi tertutup di atas tidak stabil karena `S_ref` tidak diketahui, dan term MSE amplitudo tidak memiliki solusi tertutup sederhana dalam bentuk gain. **ABC** mencari `g*` yang meminimalkan fungsi composite `J = α·MSE + β·LSD` secara adaptif.

**FR-N3-03**: Fungsi fitness HARUS berbanding terbalik dengan `J` (semakin kecil distorsi, semakin besar fitness):

```
fit(g) = 1 / (1 + J(g))
```

**FR-N3-04 – Fase Inisialisasi Populasi**:

```
g_ij = g_min,j + rand(0,1) · (g_max,j - g_min,j)
  untuk i = 1..N_F,  j = 1..N
```

- `N_F` = jumlah food source / ukuran koloni (default: 20–50)

**FR-N3-05 – Employed Bee Phase** (penjelajah awal):

```
v_ij = g_ij + φ_ij · (g_ij - g_kj),   k ≠ i,   φ_ij ~ U(-1, 1)
```

- Hitung `fit(v_i)` dan bandingkan dengan `fit(g_i)` (greedy selection)

**FR-N3-06 – Onlooker Bee Phase** (pemilihan solusi):

Seleksi roulette wheel berdasarkan probabilitas:

```
p_i = fit_i / Σ_{n=1}^{N_F} fit_n
```

- Onlooker memilih food source berdasarkan `p_i`, lalu eksplorasi tetangga.

**FR-N3-07 – Scout Bee Phase** (pencari baru):

Jika food source `i` tidak membaik dalam `limit` percobaan:

```
g_ij = g_min,j + rand(0,1) · (g_max,j - g_min,j)
```

**FR-N3-08 – Kriteria Berhenti**:

Iterasi berhenti jika salah satu kondisi terpenuhi:
- Iterasi maksimum tercapai (`max_iter`, default: 100)
- Perubahan J < ε (default: 1e-4)
- Tidak ada perbaikan selama `T_stall` iterasi (default: 20)

**FR-N3-09**: Setelah konvergen, solusi terbaik HARUS dipetakan ke gain per-bin dan diterapkan ke spektrum:

```
g* = [g_1*, g_2*, ..., g_N*]^T        (vektor gain optimal)
G*(k,l) = g_k*                         (gain per bin frekuensi k)
Ŝ(k,l)  = G*(k,l) · Y(k,l)            (spectrum enhanced)
```

---

### 6.5 Modul Rekonstruksi Sinyal

**FR-REC-01**: Sistem HARUS menghitung spektrum yang diperkirakan dengan gain optimal, lalu menerapkan IFFT:

```
ŝ[n] = IFFT{ Ŝ(k,l) }
```

**FR-REC-02**: Sistem HARUS merekonstruksi sinyal kontinu menggunakan **Weighted Overlap-Add (WOLA)** — frame IFFT dikali synthesis window, di-overlap-add, lalu dinormalisasi per-sampel agar unity-gain (Griffin & Lim, 1984):

```
ŝ_l[n]      = IFFT{Ŝ(k,l)} · w[n]                     (synthesis window Hann)
ŝ_output[n] = ( Σ_l ŝ_l[n - lR] ) / ( w²[n] + w²[n+R] )
```

- Normalisasi `w²[n]+w²[n+R]` (bervariasi 0.5–1.0) diperlukan karena squared-Hann tidak memenuhi COLA konstan — mencegah amplifikasi/atenuasi & artefak tepi frame.

**FR-REC-03**: Output akhir adalah sinyal ucapan ter-enhance dengan noise yang ditekan secara optimal.

---

### 6.6 Modul Evaluasi & Perbandingan

**FR-EVAL-01**: Sistem HARUS mampu menjalankan pipeline **DSP Klasik** sebagai baseline.

**FR-EVAL-02**: Sistem HARUS menghitung metrik evaluasi:
- **SNR** (Signal-to-Noise Ratio)
- **MSE** (Mean Squared Error)
- **LSD** (Log-Spectral Distortion)
- **Waktu komputasi per frame**

**FR-EVAL-03**: Sistem HARUS menghasilkan laporan perbandingan DSP Klasik vs Hybrid ABC.

---

## 7. Kebutuhan Non-Fungsional

| ID | Kategori | Kebutuhan |
|---|---|---|
| NFR-01 | Performa | Latensi per frame ≤ 20 ms pada CPU standar (Intel i5+) |
| NFR-02 | Akurasi | SNR output ≥ SNR DSP klasik pada kondisi yang sama |
| NFR-03 | Stabilitas | Tidak ada divergensi gain (gain dibatasi oleh [g_min, g_max]) |
| NFR-04 | Konfigurabilitas | Semua hyperparameter ABC dapat dikonfigurasi via file config |
| NFR-05 | Modularitas | Setiap novelty dapat diaktifkan/nonaktifkan secara independen |
| NFR-06 | Reproducibilitas | Random seed ABC dapat ditetapkan untuk hasil deterministik |

---

## 8. Spesifikasi Parameter Default

### 8.1 Parameter STFT

| Parameter | Default | Keterangan |
|---|---|---|
| `fs` | 16000 Hz | Sampling rate |
| `N_fft` | 512 | Ukuran FFT |
| `hop_size` | 256 | Hop size (50% overlap) |
| `window` | Hann | Window function |

### 8.2 Parameter ABC

| Parameter | Default | Keterangan |
|---|---|---|
| `N_F` | 30 | Jumlah food source (koloni) |
| `max_iter` | 100 | Iterasi maksimum |
| `limit` | 20 | Batas percobaan sebelum scout |
| `T_stall` | 20 | Batas iterasi tanpa perbaikan |
| `ε` | 1e-4 | Threshold konvergensi J |
| `g_min` | 0.01 | Batas bawah gain (noise floor, cegah musical noise) |
| `g_max` | 1.0 | Batas atas gain |
| `α` | 0.5 | Bobot term MSE pada fungsi objektif composite |
| `β` | 0.5 | Bobot term LSD pada fungsi objektif composite |

### 8.3 Parameter DSP

| Parameter | Default | Keterangan |
|---|---|---|
| `α` | 0.98 | Faktor pelupaan (noise PSD & SNR) |
| `L_min_stat` | 25 | Jendela minimum statistics (frame) |
| `vad_threshold` | 0.5 | Threshold VAD |
| `a_sigmoid` | 0.5 | Kecuraman sigmoid speech probability |
| `b_sigmoid` | 1.0 | Bias sigmoid speech probability |
| `over_subtract_beta` | 3.0 | Faktor oversubtraction estimasi S_ref |
| `spectral_floor_ratio` | 0.004 | Spectral floor ratio estimasi S_ref |

---

## 9. Arsitektur Implementasi

### 9.1 Struktur Modul (Python)

```
abc_noise_suppression/
├── config.py                  # Semua parameter & hyperparameter
├── pipeline.py                # Orchestrator pipeline utama
├── modules/
│   ├── stft.py                # Windowing, STFT, ISTFT, Overlap-Add
│   ├── noise_psd.py           # Novelty 1: Estimasi Noise Eksplisit
│   ├── snr.py                 # a posteriori & a priori SNR
│   ├── vad.py                 # Novelty 2: VAD & Speech Probability
│   ├── abc_optimizer.py       # Novelty 3: Algoritma ABC (3 fase)
│   ├── gain_estimator.py      # Wrapper gain estimation (klasik vs ABC)
│   └── reconstructor.py       # IFFT & Overlap-Add
├── baselines/
│   └── classic_dsp.py         # Pipeline DSP klasik untuk baseline
├── evaluation/
│   ├── metrics.py             # SNR, MSE, LSD, waktu komputasi
│   └── reporter.py            # Laporan perbandingan
├── utils/
│   └── audio_io.py            # Baca/tulis file audio (WAV)
└── main.py                    # Entry point CLI
```

### 9.2 Alur Data

```
Input y[n]
    │
    ▼
[Windowing & STFT] → Y(k,l), P_y(k,l)
    │
    ▼
[Novelty 1: Estimasi Noise Eksplisit] → λ_v(k,l)
    │
    ├──→ [a posteriori SNR] → γ(k,l)
    │
    ▼
[Novelty 2: VAD & Speech Probability] → P_s(k,l), ξ(k,l)
    │
    ▼
[Novelty 3: ABC Gain Optimization] → G*(k,l)
    │
    ▼
[Spectrum Enhancement] → Ŝ(k,l) = G*(k,l)·Y(k,l)
    │
    ▼
[IFFT & Overlap-Add] → ŝ[n]
    │
    ▼
Output ŝ[n] (enhanced speech)
```

---

## 10. Rencana Implementasi (Milestone)

### Milestone 1 – Fondasi DSP (Minggu 1–2)
- [ ] Setup project structure & `config.py`
- [ ] Implementasi `stft.py` (Windowing, STFT, IFFT, Overlap-Add)
- [ ] Implementasi `classic_dsp.py` sebagai baseline referensi
- [ ] Unit test STFT: verifikasi round-trip (STFT → ISTFT = sinyal asli)

### Milestone 2 – Novelty 1: Estimasi Noise Eksplisit (Minggu 2–3)
- [ ] Implementasi `noise_psd.py` dengan minimum statistics
- [ ] Implementasi `snr.py` (a posteriori dan a priori SNR)
- [ ] Validasi: estimasi noise akurat pada segmen senyap

### Milestone 3 – Novelty 2: VAD Adaptif (Minggu 3)
- [ ] Implementasi `vad.py` dengan speech probability sigmoid
- [ ] Integrasi VAD sebagai trigger pada pipeline
- [ ] Validasi: VAD benar mendeteksi segmen ucapan vs noise

### Milestone 4 – Novelty 3: ABC Optimizer (Minggu 4–5)
- [ ] Implementasi `abc_optimizer.py`:
  - [ ] Inisialisasi populasi
  - [ ] Employed Bee Phase
  - [ ] Onlooker Bee Phase
  - [ ] Scout Bee Phase
  - [ ] Kriteria berhenti
- [ ] Implementasi fungsi objektif MSE log-spectral dan fitness
- [ ] Implementasi `gain_estimator.py`
- [ ] Unit test konvergensi ABC pada sinyal sintetis

### Milestone 5 – Integrasi & Evaluasi (Minggu 5–6)
- [ ] Integrasi semua modul dalam `pipeline.py`
- [ ] Implementasi `metrics.py` (SNR, MSE, LSD, latensi)
- [ ] Implementasi `reporter.py` (laporan perbandingan)
- [ ] Uji end-to-end dengan dataset noise (NOIZEUS / DEMAND)
- [ ] Tuning hyperparameter ABC

### Milestone 6 – Optimasi Real-Time (Minggu 6–7)
- [ ] Profiling bottleneck (khususnya ABC per frame)
- [ ] Optimasi: ABC hanya berjalan pada frame aktif (P_s > threshold)
- [ ] Optimasi: vectorized NumPy untuk operasi spektral
- [ ] Validasi latensi ≤ 20 ms per frame

---

## 11. Metrik Keberhasilan

| Metrik | Target | Metode Pengukuran |
|---|---|---|
| SNR output | ≥ DSP klasik + 2 dB | Pada clean speech vs output |
| LSD | ≤ 1.0 dB | Rata-rata per frame ucapan aktif |
| MSE log-spectral (J) | Konvergen ke nilai minimum | Kurva konvergensi per iterasi ABC |
| Waktu per frame | ≤ 20 ms | Timer Python per iterasi ABC |
| Konvergensi ABC | ≤ 100 iterasi | Log jumlah iterasi sampai berhenti |

---

## 12. Teknologi & Dependensi

| Library | Versi | Kegunaan |
|---|---|---|
| `numpy` | ≥ 1.24 | Komputasi array, FFT, operasi vektor |
| `scipy` | ≥ 1.10 | `scipy.signal` untuk STFT, windowing |
| `soundfile` | ≥ 0.12 | Baca/tulis file WAV |
| `matplotlib` | ≥ 3.7 | Visualisasi spektrum, kurva konvergensi |
| `pytest` | ≥ 7.0 | Unit testing |
| `tqdm` | ≥ 4.0 | Progress bar iterasi ABC |

---

## 13. Risiko & Mitigasi

| Risiko | Dampak | Probabilitas | Mitigasi |
|---|---|---|---|
| ABC terlalu lambat untuk real-time | Tinggi | Sedang | Batasi max_iter, jalankan ABC hanya pada frame aktif |
| Gain tidak stabil (divergensi) | Tinggi | Rendah | Clipping gain ke [g_min, g_max], validasi fitness |
| Estimasi noise kurang akurat saat ada ucapan | Sedang | Sedang | Freeze noise estimation saat P_s > threshold |
| Overfitting ke dataset tertentu | Sedang | Sedang | Uji pada multiple dataset (NOIZEUS, DEMAND, custom) |
| Kompleksitas O(N_F × N × iter) | Sedang | Tinggi | Vectorize NumPy, batch processing per frame |

---

## 14. Referensi & Glosarium

| Istilah | Kepanjangan |
|---|---|
| STFT | Short-Time Fourier Transform |
| IFFT | Inverse Fast Fourier Transform |
| PSD | Power Spectral Density |
| SNR | Signal-to-Noise Ratio |
| VAD | Voice Activity Detection |
| SFM | Speech (Spectral) Flatness Measure |
| ABC | Artificial Bee Colony |
| MSE | Mean Squared Error |
| LSD | Log-Spectral Distortion |
| DSP | Digital Signal Processing |
