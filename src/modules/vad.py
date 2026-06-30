"""
VAD Module — Novelty 2 (FR-N2-02 s/d FR-N2-04)

Speech Probability (sigmoid per bin):
    P_s(k,l) = 1 / (1 + exp{ -a · [ln(1 + ξ(k,l)) - b] })

Frame dianggap AKTIF jika mean(P_s) > threshold.
"""

import numpy as np


class VADModule:
    """VAD adaptif berbasis speech probability sigmoid."""

    def __init__(self, a: float = 0.5, b: float = 1.0, threshold: float = 0.5):
        """
        Parameters
        ----------
        a         : kecuraman sigmoid  (FR-N2-02, default 0.5)
        b         : bias sigmoid       (FR-N2-02, default 1.0)
        threshold : threshold P_s mean untuk frame aktif (FR-N2-04)
        """
        self.a         = a
        self.b         = b
        self.threshold = threshold

    # ── FR-N2-02 ────────────────────────────────────────────────────────────
    def speech_probability(self, xi: np.ndarray) -> np.ndarray:
        """
        P_s(k,l) = 1 / (1 + exp{ -a · [ln(1 + ξ(k,l)) - b] })

        Parameters
        ----------
        xi : (K,) float64 — a priori SNR

        Returns
        -------
        P_s : (K,) float64 ∈ [0, 1]
        """
        logit = self.a * (np.log1p(np.maximum(xi, 0.0)) - self.b)
        # clip untuk stabilitas numerik (overflow pada exp)
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0)))

    # ── FR-N2-03 / FR-N2-04 ─────────────────────────────────────────────────
    def is_active(self, P_s: np.ndarray) -> bool:
        """Return True jika frame ini dianggap ucapan aktif."""
        return float(np.mean(P_s)) > self.threshold

    def mean_probability(self, P_s: np.ndarray) -> float:
        """Rata-rata speech probability untuk monitoring."""
        return float(np.mean(P_s))
