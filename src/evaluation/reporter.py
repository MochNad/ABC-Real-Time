"""
Comparison Reporter — FR-EVAL-03

Membandingkan DSP Klasik vs Hybrid ABC dan menghasilkan laporan.
"""

import csv
import os
from datetime import datetime

import numpy as np

from .metrics import compute_snr, compute_mse, compute_lsd


class ComparisonReporter:
    """Buat laporan perbandingan Classic DSP vs Hybrid ABC."""

    def __init__(self, results_dir: str = 'results'):
        self.results_dir = results_dir

    def compare(
        self,
        clean: np.ndarray,
        noisy: np.ndarray,
        classic_out: np.ndarray,
        hybrid_out: np.ndarray,
        n_fft: int = 512,
    ) -> dict:
        """
        Hitung semua metrik dan kembalikan dict hasil perbandingan.

        Parameters
        ----------
        clean       : sinyal bersih referensi
        noisy       : sinyal input noisy
        classic_out : output DSP klasik
        hybrid_out  : output Hybrid ABC

        Returns
        -------
        report : dict dengan key 'classic' dan 'hybrid'
        """
        # Spektrum untuk LSD
        def spectrum(x):
            return np.abs(np.fft.rfft(x, n=n_fft)).astype(np.float32)

        report = {
            'noisy': {
                'snr': compute_snr(clean, noisy),
                'mse': compute_mse(clean, noisy),
                'lsd': compute_lsd(spectrum(clean), spectrum(noisy)),
            },
            'classic': {
                'snr': compute_snr(clean, classic_out),
                'mse': compute_mse(clean, classic_out),
                'lsd': compute_lsd(spectrum(clean), spectrum(classic_out)),
            },
            'hybrid': {
                'snr': compute_snr(clean, hybrid_out),
                'mse': compute_mse(clean, hybrid_out),
                'lsd': compute_lsd(spectrum(clean), spectrum(hybrid_out)),
            },
        }
        return report

    def print_report(self, report: dict):
        """Cetak laporan ke stdout."""
        print("\n" + "=" * 55)
        print(f"{'COMPARISON REPORT':^55}")
        print("=" * 55)
        header = f"{'Metrik':<10} {'Noisy':>12} {'Classic DSP':>14} {'Hybrid ABC':>12}"
        print(header)
        print("-" * 55)
        for metric in ('snr', 'mse', 'lsd'):
            r_n = report['noisy'][metric]
            r_c = report['classic'][metric]
            r_h = report['hybrid'][metric]
            unit = 'dB' if metric in ('snr', 'lsd') else ''
            print(f"{metric.upper():<10} {r_n:>10.4f}{unit:>2} {r_c:>12.4f}{unit:>2} {r_h:>10.4f}{unit:>2}")
        print("=" * 55 + "\n")

    def save_csv(self, report: dict, label: str = ''):
        """Simpan laporan ke CSV di results/."""
        os.makedirs(self.results_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.results_dir, f"comparison_{label}_{ts}.csv")
        with open(filename, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['Condition', 'SNR_dB', 'MSE', 'LSD_dB'])
            for cond in ('noisy', 'classic', 'hybrid'):
                r = report[cond]
                w.writerow([cond, f"{r['snr']:.4f}", f"{r['mse']:.6f}", f"{r['lsd']:.4f}"])
        print(f"[Reporter] Saved: {filename}")
        return filename
