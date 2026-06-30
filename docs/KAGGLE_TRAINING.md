# Training DL Post-Filter di Kaggle — Panduan Lengkap

Alur proyek: **DSP → ABC → DL**. Dokumen ini panduan melatih Stage 3 (DL post-filter)
dari hasil ekstraksi fitur ABC, sampai bobot siap dipakai aplikasi.

```
[LOKAL]  download VBD  →  gen_abc_features.py  →  abc_features/  (shard .npz)
                                                       │ upload
[KAGGLE] dataset fitur  →  train notebook (GPU)  →  dl_postfilter.pt
                                                       │ download
[LOKAL]  models/dl_postfilter.pt  →  aplikasi jalan DSP+ABC+DL
```

---

## 1 · Generate fitur (LOKAL) — sudah/akan jalan

```bash
python scripts/gen_abc_features.py --vbd_root "F:/LENOVO/Downloads/ABDM/Compressed/archive" \
    --split test  --out_dir "F:/LENOVO/Downloads/ABDM/abc_features"
python scripts/gen_abc_features.py --vbd_root "F:/LENOVO/Downloads/ABDM/Compressed/archive" \
    --split train --out_dir "F:/LENOVO/Downloads/ABDM/abc_features" --shard_size 500
```

Hasil:
```
abc_features/
  train/feats_0000.npz ... feats_0023.npz   (24 shard, 11.572 utterance)
  test/feats_0000.npz  ... feats_0001.npz   (2 shard, 824 utterance — dipakai sbg validasi)
```

---

## 2 · Upload fitur ke Kaggle

### Opsi A — Web UI (paling mudah)
1. Buka <https://www.kaggle.com/datasets> → **New Dataset**.
2. Drag folder `abc_features/` (berisi `train/` dan `test/`).
3. Beri judul, mis. `abc-features`. Set **Private**. Create.
4. Catat slug-nya: `username/abc-features`.

### Opsi B — Kaggle CLI (lebih cepat untuk file besar)
```bash
pip install kaggle                       # taruh kaggle.json di ~/.kaggle/
cd "F:/LENOVO/Downloads/ABDM/abc_features"
kaggle datasets init -p .
# edit dataset-metadata.json: set "title" dan "id" = "username/abc-features"
kaggle datasets create -p . --dir-mode zip
```

---

## 3 · Training di Kaggle

1. **New Notebook** → upload `notebooks/train_dl_postfilter.ipynb`.
2. **Add data** → dataset fitur tadi (`abc-features`).
3. Sel #1: set `FEAT_ROOT = "/kaggle/input/abc-features"` (sesuaikan slug).
4. **Settings → Accelerator: GPU** (T4/P100).
5. **Save Version → Save & Run All (Commit)** → jalan di background.
6. Output `dl_postfilter.pt` + `checkpoint.pt` muncul di tab Output versi.

---

## 4 · Continue-learning antar sesi (batas waktu Kaggle)

Kaggle membatasi 1 sesi GPU (~9–12 jam). Notebook menyimpan `checkpoint.pt`
tiap epoch dan **berhenti otomatis** di `TIME_BUDGET_HOURS` (default 8.5 jam).

**Cara OTOMATIS (rekomendasi — `AUTO_PUBLISH=True`):**
1. Setup sekali: Account → *Create New API Token*; di notebook **Add-ons → Secrets**
   tambah `KAGGLE_USERNAME` & `KAGGLE_KEY`; set `CKPT_DATASET_ID = "username/abc-checkpoint"`.
2. **RUN 1**: dari nol → sel #6 otomatis membuat dataset checkpoint.
3. **Sekali**: Add data → dataset checkpoint itu sebagai input.
4. **RUN 2+**: cukup **Run All** — resume (sel #4) + publish versi baru (sel #6)
   berjalan sendiri. Kaggle selalu pakai versi terbaru input. Ulangi sampai konvergen.

`checkpoint.pt` kini juga menyimpan **best_model**, jadi hanya **satu file** yang
bergulir antar-sesi, dan tiap output selalu memuat `dl_postfilter.pt` terbaik.

**Cara MANUAL (kalau `AUTO_PUBLISH=False`):**
1. Sesi-1 selesai → output punya `checkpoint.pt`.
2. Buka notebook lagi → **Add data** → pilih **Notebook Output** versi sebelumnya.
3. **Run All** → sel #4 auto-detect `checkpoint.pt` → resume.
4. Ulangi sampai `val loss` tidak turun lagi.

---

## 5 · Deploy ke aplikasi

1. Download `dl_postfilter.pt` dari output Kaggle.
2. Taruh di `ABC_Real-Time/models/dl_postfilter.pt`.
3. Jalankan aplikasi → `DLPostFilter` auto-load bobot, keluar dari pass-through.
   Alur penuh **DSP → ABC → DL** aktif. Tidak ada perubahan kode.

---

## ⚠️ Aturan konsistensi (WAJIB)

DL belajar mengenali distribusi keluaran ABC. Maka parameter berikut **harus sama**
antara saat generate fitur (Fase 1) dan saat aplikasi jalan (Fase 2):

| Parameter | File | Nilai saat ini |
|-----------|------|----------------|
| `OVER_SUBTRACT_BETA`   | `src/config.py` | 3.0 |
| `SPECTRAL_FLOOR_RATIO` | `src/config.py` | 0.004 |
| `K_BINS / DL_HIDDEN / DL_N_LAYERS` | `src/config.py` ↔ notebook sel #1 | 257 / 256 / 1 |

Ubah salah satu → **generate ulang fitur + latih ulang model**.
