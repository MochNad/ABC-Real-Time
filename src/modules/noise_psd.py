"""
Noise PSD Estimator — Novelty 1 (FR-N1-01 s/d FR-N1-03)

Minimum Statistics:
    λ_v(k,l) = min_{0 ≤ i ≤ l} { α·λ_v(k,i) + (1-α)·P_y(k,i) }

Estimasi dilakukan SEBELUM VAD. Saat VAD mendeteksi ucapan,
update dibekukan (freeze) agar noise estimate tidak terkontaminasi.
"""

import numpy as np


class NoisePSDEstimator:
    """Estimasi PSD noise menggunakan minimum statistics dengan sliding window."""

    def __init__(self, alpha: float = 0.98, L: int = 25, K: int = 257):
        """
        Parameters
        ----------
        alpha : faktor pelupaan (0 < α < 1)
        L     : panjang jendela minimum statistics (frame)
        K     : jumlah bin frekuensi
        """
        self.alpha   = alpha
        self.L       = L
        self.K       = K

        # Running smoothed PSD buffer (circular)
        # Diinit dengan 1e-3 (representasi noise floor realistis ~-30 dBFS²)
        self._P_smooth  = np.ones(K, dtype=np.float64) * 1e-3
        self._P_buffer  = np.ones((L, K), dtype=np.float64) * 1e-3
        self._buf_idx   = 0
        self._filled    = 0

        # Current noise estimate
        self._lambda_v  = np.ones(K, dtype=np.float64) * 1e-3

        # Warmup counter — selalu update L frame pertama tanpa freeze VAD
        self._warmup    = 0

    # ── FR-N1-01 ────────────────────────────────────────────────────────────
    def update(self, P_y: np.ndarray, is_speech: bool = False) -> np.ndarray:
        """
        Update estimasi noise dan kembalikan λ_v(k,l).

        Parameters
        ----------
        P_y       : (K,) — PSD sinyal observasi pada frame ini
        is_speech : bool — jika True, bekukan update (FR-13 mitigasi)

        Returns
        -------
        lambda_v : (K,) float64
        """
        in_warmup = self._warmup < self.L
        if not is_speech or in_warmup:
            # α·P_smooth(k,l-1) + (1-α)·P_y(k,l)
            self._P_smooth = self.alpha * self._P_smooth + (1.0 - self.alpha) * P_y

            # Simpan ke circular buffer
            self._P_buffer[self._buf_idx] = self._P_smooth
            self._buf_idx = (self._buf_idx + 1) % self.L
            self._filled  = min(self._filled + 1, self.L)

            # λ_v = minimum atas seluruh buffer yang sudah terisi
            self._lambda_v = np.min(self._P_buffer[:self._filled], axis=0)

        self._warmup += 1
        return self._lambda_v.copy()

    def get_estimate(self) -> np.ndarray:
        """Kembalikan estimasi noise saat ini tanpa update."""
        return self._lambda_v.copy()

    def reset(self):
        self._P_smooth = np.ones(self.K, dtype=np.float64) * 1e-3
        self._P_buffer = np.ones((self.L, self.K), dtype=np.float64) * 1e-3
        self._buf_idx  = 0
        self._filled   = 0
        self._lambda_v = np.ones(self.K, dtype=np.float64) * 1e-3
        self._warmup   = 0
