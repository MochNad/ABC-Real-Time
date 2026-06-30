# Rumus Lengkap — ABC Noise Suppressor (DSP → ABC → DL)

Dokumentasi matematis pipeline **per frame** ke-`l`, sesuai implementasi terkini.
Notasi: `k` = indeks bin frekuensi (0…K−1, **K = 257**), `n` = indeks sampel,
`R` = hop = 256, `N` = panjang frame/FFT = 512.

Urutan eksekusi mengikuti `src/core/abc_processor.py::process_block`.

![Pipeline DSP → ABC → DL](pipeline_diagram.png)

---

## 0 · Konstanta (src/config.py)

| Simbol | Nilai | Keterangan |
|--------|-------|------------|
| `N` / `R` | 512 / 256 | frame & hop (overlap 50%) |
| `K` | 257 | bin satu sisi = N/2+1 |
| `f_s` | 16000 Hz | sample rate |
| `α` (noise/SNR) | 0.98 | faktor pelupaan |
| `L` | 25 | jendela minimum statistics |
| `a, b` | 0.5, 1.0 | kecuraman & bias sigmoid VAD |
| `VAD_THR` | 0.5 | threshold frame aktif |
| `β` (oversub) | **3.0** | faktor oversubtraction |
| `floor` | **0.004** | spectral floor ratio |
| `G_min, G_max` | 0.01, 1.0 | batas gain |
| `α_J, β_J` | 0.5, 0.5 | bobot MSE & LSD pada objektif |
| `N_F` | 30 | jumlah food source ABC |

---

## 1 · STFT (Analisis) — `stft.py`

Windowing Hann lalu transformasi:

$$
Y(k,l) = \sum_{n=0}^{N-1} y[n+lR]\, w[n]\, e^{-j 2\pi k n / N}
$$

$$
w[n] = \text{Hann}(N), \qquad
|Y(k,l)| = \big|Y(k,l)\big|, \qquad
\varphi_Y(k,l) = \angle Y(k,l)
$$

Power spectrum:

$$
P_y(k,l) = |Y(k,l)|^2
$$

---

## 2 · Noise PSD — Minimum Statistics (Novelty 1) — `noise_psd.py`

Penghalusan rekursif:

$$
P_{\text{sm}}(k,l) = \alpha\, P_{\text{sm}}(k,l-1) + (1-\alpha)\, P_y(k,l)
$$

Estimasi noise = minimum atas jendela `L` frame terakhir:

$$
\lambda_v(k,l) = \min_{\,l-L < i \le l} P_{\text{sm}}(k,i)
$$

**Freeze:** update dibekukan saat `is_speech = True`, kecuali pada warmup
(`L` frame pertama selalu update). Inisialisasi `λ_v = 10^{-3}`.

---

## 3 · A Posteriori SNR — `snr.py`

$$
\gamma(k,l) = \frac{P_y(k,l)}{\max(\lambda_v(k,l),\,10^{-10})}
$$

---

## 4 · A Priori SNR (Decision-Directed, kausal) — `snr.py`

$$
\xi(k,l) = \alpha\, \xi(k,l-1) + (1-\alpha)\,\max\!\big(\gamma(k,l-1) - 1,\; 0\big)
$$

Memakai `γ` dan `ξ` frame **sebelumnya** (state disimpan tiap frame).

---

## 5 · VAD / Speech Probability (Novelty 2) — `vad.py`

Probabilitas ucapan per bin (sigmoid):

$$
P_s(k,l) = \frac{1}{1 + \exp\!\big\{-a\,[\,\ln(1+\xi(k,l)) - b\,]\big\}}
$$

Keputusan frame aktif:

$$
\text{is\_speech} =
\begin{cases}
\text{True}, & \dfrac{1}{K}\sum_k P_s(k,l) > \text{VAD\_THR}\\[2mm]
\text{False}, & \text{lainnya}
\end{cases}
$$

> Setelah ini: `λ_v` di-update (langkah 2, dengan freeze), dan state SNR disimpan.

---

## 6 · Estimasi S_ref (Spectral Subtraction + Oversubtraction) — `abc_processor.py`

$$
P_{\text{sub}}(k) = \max\!\big(P_y(k) - \beta\,\lambda_v(k),\; \text{floor}\cdot P_y(k)\big)
$$

$$
|S_{\text{ref}}(k)| = \sqrt{P_{\text{sub}}(k) + 10^{-10}}
$$

`β > 1` mengoreksi underestimasi minimum-statistics; `floor·P_y` mencegah target nol.

---

## 7 · Estimasi Gain — dua cabang

### 7a · Frame UCAPAN → Optimasi ABC (Novelty 3) — `abc_optimizer.py`

Setiap *food source* adalah vektor gain `g = [g_1,…,g_K]`.

**Fungsi objektif komposit:**

$$
J(g) = \alpha_J\,\text{MSE}(g) + \beta_J\,\text{LSD}(g)
$$

$$
\text{MSE}(g) = \frac{1}{K}\sum_{k}\big(g_k\,|Y(k)| - |S_{\text{ref}}(k)|\big)^2
$$

$$
\text{LSD}(g) = \frac{1}{K}\sum_{k}\big(\ln g_k + \ln|Y(k)| - \ln|S_{\text{ref}}(k)|\big)^2
$$

**Fitness:**

$$
\text{fit}(g) = \frac{1}{1 + J(g)}
$$

**Fase Employed Bee** (kandidat baru, `k ≠ i`, `φ ∼ U[-1,1]`):

$$
v_{ij} = g_{ij} + \phi_{ij}\,(g_{ij} - g_{kj}), \qquad
v_{ij} \leftarrow \text{clip}(v_{ij}, G_{\min}, G_{\max})
$$

Seleksi greedy: terima `v` jika `fit(v) > fit(g)`, jika tidak `trials_i \mathrel{+}= 1`.

**Fase Onlooker Bee** (seleksi roulette wheel):

$$
P_i = \frac{\text{fit}_i}{\sum_{m} \text{fit}_m}
$$

Food source dipilih ∝ `P_i`, lalu update tetangga seperti employed + greedy.

**Fase Scout Bee** (reinisialisasi stagnan):

$$
\text{jika } \text{trials}_i \ge \text{limit}: \quad
g_i \leftarrow G_{\min} + \mathcal{U}(0,1)\,(G_{\max}-G_{\min})
$$

**Kriteria berhenti** (mana pun lebih dulu):

$$
|J_{\text{prev}} - J_{\text{best}}| < \varepsilon
\;\;\lor\;\;
\text{stall} \ge t_{\text{stall}}
\;\;\lor\;\;
\text{iter} \ge \text{max\_iter}
$$

Output: `G*(k)`. **Warm start:** populasi diinit di sekitar solusi frame sebelumnya
(`g_prev + 0.05·𝒩(0,1)`).

### 7b · Frame SENYAP → Spectral-Floor Gain — `gain_estimator.py`

Lebih responsif dari Wiener (tak bergantung `ξ` yang meluruh lambat):

$$
G(k) = \sqrt{\max\!\Big(1 - \frac{\lambda_v(k)}{\max(P_y(k),10^{-10})},\; G_{\min}^2\Big)}
$$

### Clipping (kedua cabang)

$$
G(k) \leftarrow \text{clip}(G(k),\; G_{\min},\; G_{\max})
$$

**Magnitudo hasil ABC:**

$$
|\hat S_{\text{abc}}(k)| = G(k)\,|Y(k)|
$$

---

## 8 · DL Post-Filter (Stage 3, Opsi B) — `dl_postfilter.py`

> ⚠️ **EKSTENSI DI LUAR SCOPE INTI.** Bagian ini **bukan** bagian dari metode usulan disertasi
> (lihat PRD §4.2 — deep learning dinyatakan luar scope). Disediakan sebagai eksperimen
> tambahan/opsional dan **dimatikan** untuk evaluasi metode usulan (`python main.py --no-dl`).
> Metode inti = **DSP → ABC** (§1–§9 lainnya).

**Fitur konteks penuh** (dimensi `4K`):

$$
\boldsymbol{\phi}(l) = \big[\;
\ln(1+|\hat S_{\text{abc}}|),\;
\ln(1+|Y|),\;
\ln(1+\sqrt{\lambda_v}),\;
\ln(1+\xi)
\;\big]
$$

**Jaringan `MagRefineNet`** (GRU kausal, stateful):

$$
z = \text{ReLU}(W_{\text{enc}}\,\boldsymbol{\phi} + b_{\text{enc}})
$$
$$
(z,\, h_l) = \text{GRU}(z,\, h_{l-1})
$$
$$
M(k) = \sigma\big(W_{\text{dec}}\,z + b_{\text{dec}}\big) \in [0,1]
$$

**Penyempurnaan magnitudo:**

$$
|\hat S_{\text{final}}(k)| = M(k)\,|\hat S_{\text{abc}}(k)|
$$

> **Pass-through** (bobot belum dilatih): $|\hat S_{\text{final}}| = |\hat S_{\text{abc}}|$.
> Catatan ceiling: karena $M \in [0,1]$ maka $|\hat S_{\text{final}}| \le |\hat S_{\text{abc}}|$.

---

## 9 · Rekonstruksi (IFFT + WOLA) — `stft.py`, `audio_processor.py`

Pakai fasa noisy:

$$
\hat S(k,l) = |\hat S_{\text{final}}(k)|\, e^{\,j\,\varphi_Y(k,l)}
$$

IFFT + synthesis Hann:

$$
\hat s_l[n] = \Big(\text{IFFT}\{\hat S(k,l)\}\Big)\, w[n]
$$

Overlap-Add lalu **normalisasi WOLA per-sampel** (Hann² COLA tidak konstan):

$$
s_{\text{out}}[n] = \frac{\sum_l \hat s_l[n - lR]}{w[n]^2 + w[n+R]^2}, \qquad n \in [0,R)
$$

---

## 10 · (Opsional) Injeksi Noise untuk Uji SNR — `audio_processor.py`

$$
\text{SNR}_{\text{dB}} = 20\log_{10}\frac{\text{RMS}_{\text{sinyal}}}{\text{RMS}_{\text{noise}}}
\;\Rightarrow\;
\text{RMS}_{\text{noise}} = \frac{\text{RMS}_{\text{sinyal}}}{10^{\text{SNR}/20}}
$$

$$
y_{\text{mixed}} = \text{clip}(y + v,\, -1, 1), \quad v \sim \mathcal{N}(0,1)\ \text{(diskala)}
$$

---

## Ringkasan alur

```
y[n]
 → STFT ............... Y, |Y|, φ_Y, P_y         (§1)
 → Noise PSD .......... λ_v   (min-stat, freeze)  (§2)
 → SNR ................ γ, ξ                       (§3,§4)
 → VAD ................ P_s, is_speech             (§5)
 → S_ref .............. spectral subtraction       (§6)
 → Gain ............... ABC (speech) / floor (senyap) → |Ŝ_abc| (§7)
 → DL post-filter ..... M → |Ŝ_final|              (§8)
 → IFFT + WOLA ........ ŝ[n]                        (§9)
```
