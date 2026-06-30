"""
Gain Estimator — FR-N3-09

Wrapper yang mengaplikasikan solusi ABC ke spektrum:
    g* = [g_1*, ..., g_K*]
    G*(k) = g_k*
    Ŝ(k)  = G*(k) · Y(k)
"""

import numpy as np
from .abc_optimizer import ABCOptimizer


class GainEstimator:
    """
    Estimasi gain per-bin menggunakan ABC optimizer.
    Menyimpan solusi sebelumnya sebagai warm_start.
    """

    def __init__(self, abc_optimizer: ABCOptimizer, K: int = 257,
                 g_min: float = 0.0, g_max: float = 1.0):
        self.abc   = abc_optimizer
        self.K     = K
        self.g_min = g_min
        self.g_max = g_max

        # FR-N3-09: inisialisasi gain dengan Wiener-like default (0.5)
        self._g_prev = np.full(K, 0.5, dtype=np.float32)

    def estimate(self, Y_mag: np.ndarray, S_ref_mag: np.ndarray, use_warm_start: bool = True):
        """
        Jalankan ABC untuk mendapatkan gain optimal satu frame.

        Parameters
        ----------
        Y_mag         : (K,) magnitudo noisy spectrum
        S_ref_mag     : (K,) estimasi clean speech magnitude
        use_warm_start: gunakan solusi frame sebelumnya untuk init populasi

        Returns
        -------
        G     : (K,) float32 — gain optimal per bin
        J     : float        — nilai fungsi objektif final
        n_iter: int          — iterasi yang dijalankan
        """
        warm = self._g_prev if use_warm_start else None
        g_opt, J, n_iter = self.abc.optimize(Y_mag, S_ref_mag, warm_start=warm)

        # FR-N3-09: simpan untuk warm_start frame berikutnya
        self._g_prev = g_opt.copy()
        return g_opt, J, n_iter

    def wiener_gain(self, xi: np.ndarray) -> np.ndarray:
        """G_W(k) = ξ(k) / (1 + ξ(k))"""
        G = xi / (1.0 + xi + 1e-10)
        return np.clip(G, self.g_min, self.g_max).astype(np.float32)

    def noise_floor_gain(self, lambda_v: np.ndarray, P_y: np.ndarray) -> np.ndarray:
        """
        Gain langsung dari rasio noise floor untuk frame non-speech.
        G(k) = sqrt(max(1 - λ_v(k)/P_y(k), G_MIN²))

        Lebih responsif dari Wiener karena tidak bergantung pada ξ
        yang meluruh lambat (α=0.98 → hangover 2+ detik setelah speech).
        Ketika λ_v ≈ P_y (pure noise) → G → G_MIN (suppression kuat).
        Ketika λ_v << P_y (ada sinyal) → G → 1 (preserve).
        """
        ratio = np.maximum(1.0 - lambda_v / np.maximum(P_y, 1e-10), self.g_min ** 2)
        return np.clip(np.sqrt(ratio), self.g_min, self.g_max).astype(np.float32)

    def reset(self):
        self._g_prev = np.full(self.K, 0.5, dtype=np.float32)
