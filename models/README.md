# models/

Folder bobot DL post-filter. File `*.pt` **tidak di-commit** (binary besar, lihat `.gitignore`).

- `dl_postfilter.pt` — bobot DL terlatih (opsional; DL = ekstensi di luar scope inti).
  Hasilkan via `notebooks/train_dl_postfilter.ipynb`, lalu taruh di sini.
- Aplikasi **default berjalan tanpa DL** (`python main.py` = DSP + ABC). DL diaktifkan dengan
  `python main.py --stage 1` atau `--stage 2` (butuh file `.pt` yang cocok arsitekturnya).
