"""
SNR Estimator — FR-N1-03 (a posteriori) dan FR-N2-01 (a priori)

A posteriori SNR:
    γ(k,l) = P_y(k,l) / λ_v(k,l)

A priori SNR (recursive estimator — fully causal):
    ξ(k,l) = α·ξ(k,l-1) + (1-α)·max(γ(k,l-1) - 1, 0)
"""

import numpy as np


class SNREstimator:
    """Hitung a posteriori dan a priori SNR per bin frekuensi."""

    def __init__(self, alpha: float = 0.98, K: int = 257):
        self.alpha = alpha
        self.K     = K

        # State dari frame sebelumnya
        self._xi_prev    = np.zeros(K, dtype=np.float64)   # ξ(k,l-1)
        self._gamma_prev = np.ones(K, dtype=np.float64)    # γ(k,l-1)

    # ── FR-N1-03 ────────────────────────────────────────────────────────────
    def compute_posteriori(self, P_y: np.ndarray, lambda_v: np.ndarray) -> np.ndarray:
        """
        γ(k,l) = P_y(k,l) / λ_v(k,l)

        Returns
        -------
        gamma : (K,) float64 — a posteriori SNR
        """
        eps = 1e-10
        return P_y / np.maximum(lambda_v, eps)

    # ── FR-N2-01 ────────────────────────────────────────────────────────────
    def compute_priori(self, gamma: np.ndarray) -> np.ndarray:
        """
        ξ(k,l) = α·ξ(k,l-1) + (1-α)·max(γ(k,l-1) - 1, 0)

        Menggunakan γ(k,l-1) yang disimpan dari frame sebelumnya.

        Returns
        -------
        xi : (K,) float64 — a priori SNR
        """
        xi = (self.alpha * self._xi_prev
              + (1.0 - self.alpha) * np.maximum(self._gamma_prev - 1.0, 0.0))
        return xi

    def update_state(self, gamma: np.ndarray, xi: np.ndarray):
        """Simpan γ dan ξ frame ini untuk digunakan frame berikutnya."""
        self._gamma_prev = gamma.copy()
        self._xi_prev    = xi.copy()

    def reset(self):
        self._xi_prev    = np.zeros(self.K, dtype=np.float64)
        self._gamma_prev = np.ones(self.K, dtype=np.float64)
