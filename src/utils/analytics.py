"""
Analytics Manager — CSV logging per sesi dengan metrik ABC tambahan.

CSV Header:
    Timestamp, Latency_ms, Jitter_ms, SNR_dB, Is_Speech, J_Final, Ps_Mean, N_Iter
"""

import os
import csv
from datetime import datetime

from ..config import RESULTS_BASE_DIR


class AnalyticsManager:
    """Kelola logging dan ekspor CSV per sesi."""

    def __init__(self):
        self.csv_file    = None
        self.writer      = None
        self.mode_name   = "Unknown"
        self.prev_latency = 0.0
        self.current_snr  = 0.0

    def set_snr(self, snr_db: float):
        self.current_snr = snr_db

    def start_session(self, mode_name: str):
        """Mulai sesi baru, buat file CSV di results/<mode>/."""
        self.mode_name = mode_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        safe_name = mode_name.replace(' ', '_').replace('/', '_')
        mode_dir  = os.path.join(RESULTS_BASE_DIR, safe_name)
        os.makedirs(mode_dir, exist_ok=True)

        filename = os.path.join(mode_dir, f"session_{timestamp}.csv")
        self.csv_file = open(filename, mode='w', newline='')
        self.writer   = csv.writer(self.csv_file)
        self.writer.writerow([
            "Timestamp", "Latency_ms", "Jitter_ms", "SNR_dB",
            "Is_Speech", "J_Final", "Ps_Mean", "N_Iter",
        ])
        print(f"[Analytics] Recording → {filename}")

    def log_metric(
        self,
        latency: float,
        is_speech: bool,
        J_final: float  = 0.0,
        Ps_mean: float  = 0.0,
        n_iter: int     = 0,
    ) -> float:
        """
        Log satu entri metrik.

        Returns
        -------
        jitter : float — |latency - latency_prev|
        """
        if not self.csv_file:
            return 0.0

        jitter = abs(latency - self.prev_latency) if self.prev_latency > 0 else 0.0
        self.prev_latency = latency

        t_now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.writer.writerow([
            t_now,
            f"{latency:.4f}",
            f"{jitter:.4f}",
            f"{self.current_snr:.2f}",
            int(is_speech),
            f"{J_final:.6f}",
            f"{Ps_mean:.4f}",
            n_iter,
        ])
        return jitter

    def stop_session(self):
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            print("[Analytics] Session saved.")
