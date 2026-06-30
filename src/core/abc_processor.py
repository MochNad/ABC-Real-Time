"""
ABC Processor — Integrasi penuh pipeline DSP + ABC (semua Novelty)

Pipeline per frame:
    y[n]
     │
     ▼
    [STFT] → Y(k), P_y(k)
     │
     ▼
    [Novelty 1: Noise PSD] → λ_v(k)
     │  ├──→ [a posteriori SNR] → γ(k)
     │  └──→ [a priori SNR]     → ξ(k)
     ▼
    [Novelty 2: VAD / Speech Prob] → P_s(k), is_speech
     │
     ├──→ [Novelty 3: ABC Gain Opt]  → G*(k)   (frame aktif / speech)
     └──→ [Spectral Floor Gain]     → G_F(k)  (frame senyap / noise)
     │
     ▼
    [Ŝ(k) = G*(k)·Y(k)]
     │
     ▼
    [IFFT] → ŝ[n]
"""

import time
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from ..config import (
    N_FFT, K_BINS, WINDOW_TYPE, HOP_SIZE,
    ALPHA_NOISE, L_MIN_STAT,
    VAD_THRESHOLD, A_SIGMOID, B_SIGMOID,
    N_FOOD_SOURCES, ABC_MAX_ITER, ABC_LIMIT, ABC_T_STALL, ABC_EPSILON,
    G_MIN, G_MAX, ALPHA_OBJ, BETA_OBJ,
    OVER_SUBTRACT_BETA, SPECTRAL_FLOOR_RATIO,
    DL_ENABLED, DL_HIDDEN, DL_N_LAYERS, DL_MODEL_PATH,
)
from ..modules import (
    STFTModule, NoisePSDEstimator, SNREstimator,
    VADModule, ABCOptimizer, GainEstimator, DLPostFilter,
)


class ABCProcessor(QObject):
    """
    Menggantikan InferenceWorker dari DTLN.
    Antarmuka identik: process_block(in_buffer) → enhanced array.

    metrics_signal memancarkan:
        (latency_ms, is_speech, J_final, Ps_mean, n_iter)
    """

    # (latency_ms, is_speech, J_final, Ps_mean, n_iter)
    metrics_signal = pyqtSignal(float, bool, float, float, int)

    def __init__(self):
        super().__init__()

        # ── Modul DSP ────────────────────────────────────────────────────────
        self.stft      = STFTModule(N_FFT, WINDOW_TYPE, HOP_SIZE)
        self.noise_psd = NoisePSDEstimator(ALPHA_NOISE, L_MIN_STAT, K_BINS)
        self.snr_est   = SNREstimator(ALPHA_NOISE, K_BINS)
        self.vad       = VADModule(A_SIGMOID, B_SIGMOID, VAD_THRESHOLD)

        # ── ABC Optimizer ─────────────────────────────────────────────────────
        abc = ABCOptimizer(
            n_food_sources = N_FOOD_SOURCES,
            max_iter       = ABC_MAX_ITER,
            limit          = ABC_LIMIT,
            t_stall        = ABC_T_STALL,
            epsilon        = ABC_EPSILON,
            g_min          = G_MIN,
            g_max          = G_MAX,
            alpha_obj      = ALPHA_OBJ,
            beta_obj       = BETA_OBJ,
        )
        self.gain_est = GainEstimator(abc, K_BINS, G_MIN, G_MAX)

        # ── Stage 3: DL Post-Filter (Opsi B) ─────────────────────────────────
        self.dl_post = DLPostFilter(
            k_bins=K_BINS, hidden=DL_HIDDEN, n_layers=DL_N_LAYERS,
            model_path=DL_MODEL_PATH, enabled=DL_ENABLED,
        )

        self._frame_count = 0
        print("[ABCProcessor] Ready. Mode: DSP -> ABC -> DL")

    # ── Entry point identik dengan InferenceWorker.process_block ─────────────

    def process_block(self, in_buffer: np.ndarray) -> np.ndarray:
        """
        Proses satu blok audio 512-sampel melalui pipeline DSP + ABC.

        Parameters
        ----------
        in_buffer : (N,) float32 — frame audio noisy

        Returns
        -------
        out : (N,) float32 — sinyal ter-enhance ŝ[n]
        """
        t_start = time.perf_counter()

        # ── 1. STFT (FR-PRE-02) ──────────────────────────────────────────────
        Y, Y_mag, Y_phase = self.stft.stft_frame(in_buffer)
        P_y = self.stft.psd(Y_mag)                      # (K,) power spectrum

        # ── 2. Estimasi noise awal dari frame sebelumnya (Novelty 1) ─────────
        lambda_v = self.noise_psd.get_estimate()         # (K,)

        # ── 3. A posteriori SNR (FR-N1-03) ───────────────────────────────────
        gamma = self.snr_est.compute_posteriori(P_y, lambda_v)   # (K,)

        # ── 4. A priori SNR (FR-N2-01) ───────────────────────────────────────
        xi = self.snr_est.compute_priori(gamma)          # (K,)

        # ── 5. Speech Probability / VAD (Novelty 2, FR-N2-02) ────────────────
        P_s      = self.vad.speech_probability(xi)       # (K,)
        Ps_mean  = self.vad.mean_probability(P_s)
        is_speech = self.vad.is_active(P_s)

        # ── 6. Update noise PSD (FR-N1-01) — bekukan saat speech ─────────────
        lambda_v = self.noise_psd.update(P_y, is_speech)

        # ── 7. Update state SNR untuk frame berikutnya ───────────────────────
        self.snr_est.update_state(gamma, xi)

        # ── 8. Estimasi S_ref (spectral subtraction dengan oversubtraction) ────
        # S_ref(k) = sqrt(max(P_y - β·λ_v, floor·P_y) + ε)
        # β > 1 mengoreksi underestimasi minimum statistics
        # floor·P_y mencegah target nol (musical noise)
        noise_sub = np.maximum(
            P_y - OVER_SUBTRACT_BETA * lambda_v,
            SPECTRAL_FLOOR_RATIO * P_y,
        )
        S_ref_mag = np.sqrt(noise_sub + 1e-10).astype(np.float32)

        # ── 9. Gain Estimation ────────────────────────────────────────────────
        if is_speech:
            # Novelty 3: ABC Optimization (FR-N3-01 s/d FR-N3-09)
            G, J_final, n_iter = self.gain_est.estimate(
                Y_mag.astype(np.float32), S_ref_mag, use_warm_start=True
            )
        else:
            # Frame senyap: spectral-floor gain langsung dari λ_v/P_y.
            # Lebih agresif dari Wiener (yang hangover ~2s setelah speech
            # karena ξ meluruh lambat dengan α=0.98).
            # G(k) = sqrt(max(1 - λ_v(k)/P_y(k), G_MIN²))
            G       = self.gain_est.noise_floor_gain(lambda_v, P_y)
            J_final = 0.0
            n_iter  = 0

        G = np.clip(G, G_MIN, G_MAX).astype(np.float32)

        # ── 10. Magnitudo hasil ABC: |Ŝ_abc| = G*·|Y| ───────────────────────
        S_abc_mag = (G * Y_mag).astype(np.float32)

        # ── 11. Stage 3: DL Post-Filter (Opsi B — konteks DSP penuh) ─────────
        # Sempurnakan magnitudo dengan konteks penuh (|Ŝ_abc|, |Y|, λ_v, ξ).
        # Pass-through bila bobot model belum ada.
        S_final_mag = self.dl_post.process(S_abc_mag, Y_mag, lambda_v, xi)

        # ── 12. Rekonstruksi: Ŝ(k) = |Ŝ_final|·e^{jφ_Y} (fasa noisy) ─────────
        S_hat = (S_final_mag * np.exp(1j * Y_phase)).astype(np.complex64)

        # ── 13. IFFT → ŝ[n] (FR-REC-01) ──────────────────────────────────────
        out = self.stft.istft_frame(S_hat)

        # ── Metrics ───────────────────────────────────────────────────────────
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self.metrics_signal.emit(latency_ms, is_speech, J_final, Ps_mean, n_iter)
        self._frame_count += 1

        return out

    def reset(self):
        """Reset seluruh state DSP (berguna saat switching mode)."""
        self.noise_psd.reset()
        self.snr_est.reset()
        if self.gain_est:
            self.gain_est.reset()
        if self.dl_post:
            self.dl_post.reset()
        self._frame_count = 0
