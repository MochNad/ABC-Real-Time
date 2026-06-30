# Ringkasan Perbedaan Penurunan Rumus v1 → v2

- **v1** = `diagrams/penurunan.jpeg` — desain awal (rumus resmi sebelumnya).
- **v2** = `diagrams/penurunan_v2.png` — disinkronkan dengan kode final & `PRD.md` v1.2.

Keduanya **tetap metode usulan DSP + ABC** (deep learning di luar scope pada kedua versi).
Perbedaan = penajaman implementasi yang sudah ada di kode.

---

## Tabel perbedaan

| # | Komponen | v1 (diagram lama) | v2 (kode final) | Sifat |
|---|----------|-------------------|-----------------|-------|
| 1 | **Fungsi objektif `J`** | log-spectral murni: `J = (1/KN)ΣΣ[ln\|Ŝ\|−ln\|S_ref\|]²` | **komposit**: `J = α_J·MSE + β_J·LSD` (α_J=β_J=0.5) | 🔴 inti (Novelty 3) |
| 2 | **a priori SNR `ξ`** | dari gain: `α·G/(1−G) + (1−α)max(γ−1,0)` | **AR tersimpan**: `α·ξ_{l-1} + (1−α)max(γ_{l-1}−1,0)` | 🔴 inti (Novelty 2) |
| 3 | **Estimasi `S_ref`** | tak diturunkan (hanya "spektrum bersih"); optimum teoritis `G*=\|S_ref\|/\|Y\|` | spectral subtraction + oversubtraction: `√max(P_y−β_sub·λ_v, floor·P_y)`, β_sub=3.0, floor=0.004 | 🟡 detail |
| 4 | **Gain frame senyap** | tersirat ABC untuk semua frame | speech→ABC; senyap→ `√max(1−λ_v/P_y, G_min²)` | 🟡 detail |
| 5 | **Rekonstruksi** | `ŝ=IFFT{Ŝ}` + overlap-add polos | **WOLA**: IFFT × synthesis window, OLA, normalisasi `/(w²[n]+w²[n+R])` | 🟡 detail |
| 6 | **Noise PSD (min-stat)** | `min` atas semua `0≤i≤l` | sliding window `L=25` + **freeze** saat speech + warmup | 🟡 detail |
| 7 | **`G_min`** | 0.0 | **0.01** (cegah musical noise) | 🟡 detail |

---

## Hubungan v1 ⊂ v2

**v1 adalah kasus khusus v2.** Pada objektif:

```
J_v2 = α_J·MSE + β_J·LSD
J_v1 = J_v2  bila  α_J = 0, β_J = 1   (LSD / log-spectral murni)
```

Jadi v2 tidak membatalkan v1 — v2 **memperumum** v1 dengan menambah term MSE (akurasi amplitudo).

---

## Justifikasi tiap perubahan (untuk tesis)

| # | Alasan | Referensi |
|---|--------|-----------|
| 1 | MSE menjaga fidelitas amplitudo, LSD menjaga bentuk log-spektral perseptual → seimbang | (perlu ablation utk bukti) |
| 2 | DD klasik; `ξ_{l-1}` tersimpan dipakai karena G berasal dari ABC (bukan Wiener) | Ephraim & Malah, 1984 |
| 3 | Oversubtraction + spectral floor menekan residual & cegah musical noise | Berouti et al., 1979 |
| 4 | Gain floor non-speech → penekanan lebih dalam di segmen senyap | umum di SE |
| 5 | Synthesis window + normalisasi = rekonstruksi COLA unity-gain bebas artefak | Griffin & Lim, 1984 |
| 6 | Minimum statistics praktis (sliding + freeze) | Martin, 2001 |
| 7 | Batas bawah gain cegah zero-gain / musical noise | umum di SE |

---

## Catatan untuk pembimbing

- **#3–#7 (🟡)**: detail rekayasa standar di literatur — aman didokumentasikan di v2 + sitasi.
- **#1 & #2 (🔴)**: keputusan metodologis inti. Sebaiknya **dijustifikasi via ablation**
  (J log-spectral vs komposit; ξ bentuk gain vs tersimpan) agar pilihan berbasis data, bukan asumsi.
- Konsistensi saat ini: **kode ⇄ PRD v1.2 ⇄ RUMUS_ABC.md ⇄ pipeline_diagram ⇄ penurunan_v2**.
  Hanya `penurunan.jpeg` (gambar v1) yang belum digambar ulang.
