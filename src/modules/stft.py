"""
STFT Module — FR-PRE-01 s/d FR-PRE-03

Y(k,l) = Σ_{n=0}^{N-1} y[n+lR] · w[n] · e^{-j2πkn/N}
P_y(k,l) = |Y(k,l)|²
"""

import numpy as np
from scipy.signal import get_window


class STFTModule:
    """Windowing, STFT, IFFT untuk satu frame."""

    def __init__(self, n_fft: int = 512, window_type: str = 'hann', hop_size: int = 256):
        self.n_fft      = n_fft
        self.hop_size   = hop_size
        self.k_bins     = n_fft // 2 + 1        # 257 untuk N=512
        self.window     = get_window(window_type, n_fft).astype(np.float32)

    # ── FR-PRE-02 ────────────────────────────────────────────────────────────
    def stft_frame(self, frame: np.ndarray):
        """
        Hitung STFT satu frame: Y(k,l).

        Parameters
        ----------
        frame : (N,) float32 — sampel audio satu frame

        Returns
        -------
        Y      : (K,) complex64 — spektrum STFT
        Y_mag  : (K,) float32  — magnitudo |Y(k)|
        Y_phase: (K,) float32  — fasa angle(Y(k))
        """
        windowed = frame * self.window
        Y = np.fft.rfft(windowed, n=self.n_fft).astype(np.complex64)
        Y_mag   = np.abs(Y)
        Y_phase = np.angle(Y)
        return Y, Y_mag, Y_phase

    # ── FR-PRE-03 ────────────────────────────────────────────────────────────
    def psd(self, Y_mag: np.ndarray) -> np.ndarray:
        """P_y(k,l) = |Y(k,l)|²"""
        return Y_mag ** 2

    # ── FR-REC-01 ────────────────────────────────────────────────────────────
    def istft_frame(self, S_hat: np.ndarray) -> np.ndarray:
        """
        Rekonstruksi frame: ŝ[n] = IFFT{Ŝ(k,l)} · w_s[n]

        Synthesis Hann diterapkan untuk meredam tepi frame ke nol.
        Tanpa synthesis window, circular convolution dari gain G yang
        bervariasi per-bin menghasilkan nilai non-nol di tepi →
        OLA discontinuity setiap hop → suara kasar 62.5 Hz.

        Normalisasi dilakukan di AudioProcessor dengan membagi output
        OLA per-sample dengan (w[n]² + w[n+R]²) yang bervariasi 0.5–1.0.

        Parameters
        ----------
        S_hat : (K,) complex64 — spektrum ter-enhance

        Returns
        -------
        out : (N,) float32 — frame ter-taper, siap di-OLA
        """
        frame = np.fft.irfft(S_hat, n=self.n_fft).astype(np.float32)
        return frame * self.window

    def apply_gain(self, G: np.ndarray, Y_mag: np.ndarray, Y_phase: np.ndarray) -> np.ndarray:
        """
        Ŝ(k,l) = G(k,l) · Y(k,l)

        Parameters
        ----------
        G       : (K,) float32 — gain per bin
        Y_mag   : (K,) float32
        Y_phase : (K,) float32

        Returns
        -------
        S_hat : (K,) complex64
        """
        return (G * Y_mag * np.exp(1j * Y_phase)).astype(np.complex64)
