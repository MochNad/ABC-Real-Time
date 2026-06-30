"""
ABC Noise Suppressor - Real-Time
Entry Point

Sistem Hybrid DSP + ABC + DL untuk noise suppression real-time.
Novelty: Estimasi Noise Eksplisit, VAD Adaptif, Optimasi Gain ABC, DL post-filter.

Contoh pemakaian:
    python main.py                # DEFAULT = metode usulan DSP + ABC (TANPA DL)
    python main.py --stage 1      # aktifkan DL Tahap 1 (hidden 256, 1 layer)
    python main.py --stage 2      # aktifkan DL Tahap 2 (hidden 384, 2 layer)
    python main.py --model models/lain.pt   # aktifkan DL dgn bobot lain
    python main.py --no-dl        # paksa DL mati (sama dgn default)
"""

import sys
import argparse

import src.config as cfg
from PyQt6.QtWidgets import QApplication

# Preset arsitektur + bobot tiap tahap (HARUS cocok dgn bentuk .pt-nya)
STAGE_PRESET = {
    1: dict(DL_HIDDEN=256, DL_N_LAYERS=1, DL_MODEL_PATH="models/dl_postfilter_tahap1.pt"),
    2: dict(DL_HIDDEN=384, DL_N_LAYERS=2, DL_MODEL_PATH="models/dl_postfilter.pt"),
}


def parse_args():
    p = argparse.ArgumentParser(description="ABC Noise Suppressor - Real-Time")
    p.add_argument("--stage", type=int, choices=[1, 2], default=None,
                   help="Preset DL: 1=256/1layer, 2=384/2layer. Default: pakai src/config.py")
    p.add_argument("--no-dl", action="store_true",
                   help="Matikan DL post-filter (DSP + ABC saja / pass-through)")
    p.add_argument("--model", type=str, default=None,
                   help="Override path bobot DL (.pt)")
    return p.parse_args()


def apply_overrides(args):
    """Override konfigurasi DL SEBELUM src.ui di-import (abc_processor mengikat
    nilai config saat import)."""
    if args.stage is not None:
        for k, v in STAGE_PRESET[args.stage].items():
            setattr(cfg, k, v)
        cfg.DL_ENABLED = True           # memilih stage = mengaktifkan DL
    if args.model is not None:
        cfg.DL_MODEL_PATH = args.model
        cfg.DL_ENABLED = True
    if args.no_dl:
        cfg.DL_ENABLED = False

    if not cfg.DL_ENABLED:
        print("[main] DL: OFF (DSP + ABC saja)")
    else:
        stage_txt = f"Tahap {args.stage}" if args.stage else "config.py"
        print(f"[main] DL: ON [{stage_txt}] hidden={cfg.DL_HIDDEN} "
              f"layers={cfg.DL_N_LAYERS} model={cfg.DL_MODEL_PATH}")


def main():
    args = parse_args()
    apply_overrides(args)               # WAJIB sebelum import di bawah
    from src.ui import MainWindow       # deferred: agar abc_processor baca config yg sudah di-override

    app = QApplication(sys.argv[:1])    # jangan teruskan arg kita ke Qt
    app.setStyle('Fusion')

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == '__main__':
    main()
