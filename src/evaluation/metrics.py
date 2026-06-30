"""
Metrics — FR-EVAL-02

Fungsi evaluasi:
    SNR  — Signal-to-Noise Ratio (dB)
    MSE  — Mean Squared Error (domain waktu)
    LSD  — Log-Spectral Distortion (dB)
"""

import numpy as np


def compute_snr(clean: np.ndarray, enhanced: np.ndarray) -> float:
    """
    SNR (dB) = 10·log10( Σ s² / Σ (s-ŝ)² )

    Parameters
    ----------
    clean    : sinyal bersih referensi
    enhanced : sinyal ter-enhance

    Returns
    -------
    snr_db : float
    """
    signal_power = np.sum(clean ** 2)
    noise_power  = np.sum((clean - enhanced) ** 2) + 1e-10
    return 10.0 * np.log10(signal_power / noise_power + 1e-10)


def compute_mse(clean: np.ndarray, enhanced: np.ndarray) -> float:
    """MSE = (1/N) Σ (s[n] - ŝ[n])²"""
    return float(np.mean((clean - enhanced) ** 2))


def compute_lsd(
    clean_spec: np.ndarray,
    enhanced_spec: np.ndarray,
) -> float:
    """
    Log-Spectral Distortion (dB):

        LSD = (1/KN) Σ_k Σ_l [ ln|Ŝ(k,l)| - ln|S(k,l)| ]²

    Parameters
    ----------
    clean_spec    : (K, L) atau (K,) magnitudo spektrum clean
    enhanced_spec : (K, L) atau (K,) magnitudo spektrum enhanced

    Returns
    -------
    lsd : float — rata-rata LSD dalam dB
    """
    eps  = 1e-10
    diff = np.log(np.maximum(enhanced_spec, eps)) - np.log(np.maximum(clean_spec, eps))
    lsd  = float(np.sqrt(np.mean(diff ** 2)))
    # konversi ke dB (20·log10 karena operasi pada magnitude)
    return 20.0 * np.log10(lsd + eps)


def compute_objective_J(
    G: np.ndarray,
    Y_mag: np.ndarray,
    S_ref_mag: np.ndarray,
    alpha: float = 0.5,
    beta: float  = 0.5,
) -> float:
    """
    Fungsi objektif ABC J(g) = α·MSE(g) + β·LSD(g) (FR-N3-02).

    Parameters
    ----------
    G         : (K,) gain vector
    Y_mag     : (K,) |Y(k)|
    S_ref_mag : (K,) |S_ref(k)|
    """
    eps  = 1e-10
    G_Y  = G * Y_mag
    mse  = np.mean((G_Y - S_ref_mag) ** 2)
    lsd  = np.mean((np.log(np.clip(G, eps, None))
                    + np.log(np.clip(Y_mag, eps, None))
                    - np.log(np.clip(S_ref_mag, eps, None))) ** 2)
    return float(alpha * mse + beta * lsd)
