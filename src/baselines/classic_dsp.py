"""
Classic DSP Baseline — FR-EVAL-01

Pipeline DSP klasik (tanpa Novelty) sebagai baseline perbandingan:
    1. STFT
    2. Wiener filter gain: G_W(k) = ξ(k) / (1 + ξ(k))
    3. IFFT + Overlap-Add

Noise PSD menggunakan power averaging sederhana (bukan minimum statistics).
"""

import numpy as np
from scipy.signal import get_window


class ClassicDSP:
    """
    DSP klasik — Wiener filter berbasis estimasi noise sederhana.
    Digunakan sebagai baseline pada FR-EVAL-01 / FR-EVAL-03.
    """

    def __init__(
        self,
        n_fft: int    = 512,
        alpha: float  = 0.98,
        g_min: float  = 0.0,
        g_max: float  = 1.0,
    ):
        self.n_fft  = n_fft
        self.k_bins = n_fft // 2 + 1
        self.alpha  = alpha
        self.g_min  = g_min
        self.g_max  = g_max
        self.window = get_window('hann', n_fft).astype(np.float32)

        # State
        self._lambda_v  = np.ones(self.k_bins, dtype=np.float64) * 1e-6
        self._xi_prev   = np.zeros(self.k_bins, dtype=np.float64)
        self._gamma_prev = np.ones(self.k_bins, dtype=np.float64)

    def process_block(self, in_buffer: np.ndarray) -> np.ndarray:
        """Proses satu frame melalui classic DSP pipeline."""
        # STFT
        windowed = in_buffer * self.window
        Y        = np.fft.rfft(windowed, n=self.n_fft).astype(np.complex64)
        Y_mag    = np.abs(Y)
        Y_phase  = np.angle(Y)
        P_y      = Y_mag ** 2

        # Estimasi noise: simple recursive averaging (bukan minimum statistics)
        self._lambda_v = self.alpha * self._lambda_v + (1.0 - self.alpha) * P_y

        # A posteriori SNR
        gamma = P_y / np.maximum(self._lambda_v, 1e-10)

        # A priori SNR (recursive, DD estimator)
        xi = (self.alpha * self._xi_prev
              + (1.0 - self.alpha) * np.maximum(self._gamma_prev - 1.0, 0.0))

        # Wiener gain
        G = xi / (1.0 + xi + 1e-10)
        G = np.clip(G, self.g_min, self.g_max).astype(np.float32)

        # Update state
        self._xi_prev    = xi
        self._gamma_prev = gamma

        # Apply gain + IFFT
        S_hat = (G * Y_mag * np.exp(1j * Y_phase)).astype(np.complex64)
        return np.fft.irfft(S_hat, n=self.n_fft).astype(np.float32)

    def reset(self):
        self._lambda_v   = np.ones(self.k_bins, dtype=np.float64) * 1e-6
        self._xi_prev    = np.zeros(self.k_bins, dtype=np.float64)
        self._gamma_prev = np.ones(self.k_bins, dtype=np.float64)
