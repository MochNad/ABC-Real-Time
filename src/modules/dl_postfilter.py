"""
DL Post-Filter — Stage 3 dari alur DSP → ABC → DL (Opsi B: konteks DSP penuh)

Menyempurnakan hasil ABC. Model menerima KONTEKS LENGKAP dari front-end DSP
dan optimizer ABC, lalu memprediksi mask penyempurna pada magnitudo.

Input per-frame (semua (K,)):
    S_abc_mag : |Ŝ_abc| = G_abc · |Y|   — magnitudo hasil optimasi ABC
    Y_mag     : |Y|                       — magnitudo noisy asli (referensi)
    lambda_v  : λ_v (power)               — estimasi noise dari minimum statistics
    xi        : ξ                          — a priori SNR

Output:
    S_final_mag : (K,) — magnitudo ter-sempurnakan = M_dl · |Ŝ_abc|

Fasa memakai fasa noisy (Y_phase) di pemanggil — untuk Opsi B audibilitas
sisa-noise didominasi magnitudo, bukan fasa.

Model bersifat CAUSAL & STATEFUL: hidden state GRU dibawa antar-frame agar
inferensi real-time satu frame per `process_block`. Jika bobot model belum
tersedia, modul jatuh ke mode PASS-THROUGH (mengembalikan |Ŝ_abc| apa adanya)
sehingga pipeline tetap berjalan sebelum model dilatih.
"""

import os
import numpy as np

try:
    import torch
    import torch.nn as nn
    _TORCH_OK = True
except Exception:                       # pragma: no cover
    _TORCH_OK = False


if _TORCH_OK:

    class MagRefineNet(nn.Module):
        """
        GRU ringan untuk refinement magnitudo (Opsi B).

        Fitur input  : 4·K  (log-kompresi dari S_abc, Y, noise, ξ)
        Output       : K     mask ∈ [0,1] (sigmoid)
        """

        def __init__(self, k_bins: int = 257, hidden: int = 256, n_layers: int = 1):
            super().__init__()
            self.k_bins = k_bins
            in_dim = 4 * k_bins
            self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
            self.gru = nn.GRU(hidden, hidden, num_layers=n_layers, batch_first=True)
            self.dec = nn.Sequential(nn.Linear(hidden, k_bins), nn.Sigmoid())

        def forward(self, x, h=None):
            """
            x : (B, T, 4K) fitur
            h : (n_layers, B, hidden) hidden state GRU
            return: mask (B, T, K), h_baru
            """
            z = self.enc(x)
            z, h = self.gru(z, h)
            mask = self.dec(z)
            return mask, h


class DLPostFilter:
    """Wrapper inferensi real-time untuk Stage 3."""

    def __init__(self, k_bins: int = 257, hidden: int = 256, n_layers: int = 1,
                 model_path: str = None, enabled: bool = True):
        self.k_bins  = k_bins
        self.enabled = bool(enabled and _TORCH_OK)
        self._h      = None          # hidden state GRU (dibawa antar-frame)
        self.model   = None

        if not self.enabled:
            print("[DLPostFilter] Nonaktif (torch tidak ada / disabled) -> pass-through")
            return

        # Batasi thread torch agar tidak rebutan dengan audio callback
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        self.model = MagRefineNet(k_bins, hidden, n_layers)
        self.model.eval()

        if model_path and os.path.exists(model_path):
            try:
                state = torch.load(model_path, map_location="cpu")
                self.model.load_state_dict(state)
                self.has_weights = True
                print(f"[DLPostFilter] Bobot dimuat dari {model_path}")
            except Exception as e:
                self.has_weights = False
                print(f"[DLPostFilter] Gagal muat bobot ({e}) -> PASS-THROUGH")
        else:
            self.has_weights = False
            print("[DLPostFilter] Bobot belum ada -> PASS-THROUGH (model placeholder)")

    # ── Ekstraksi fitur (Opsi B: konteks DSP penuh) ─────────────────────────
    @staticmethod
    def _features(S_abc_mag, Y_mag, lambda_v, xi):
        """Susun fitur log-kompresi (4K,). Noise pakai magnitudo = sqrt(power)."""
        f1 = np.log1p(np.maximum(S_abc_mag, 0.0))
        f2 = np.log1p(np.maximum(Y_mag, 0.0))
        f3 = np.log1p(np.sqrt(np.maximum(lambda_v, 0.0)))
        f4 = np.log1p(np.maximum(xi, 0.0))
        return np.concatenate([f1, f2, f3, f4]).astype(np.float32)

    def process(self, S_abc_mag, Y_mag, lambda_v, xi):
        """
        Sempurnakan satu frame. Kembalikan magnitudo final (K,).

        PASS-THROUGH bila model nonaktif / belum ada bobot:
        mengembalikan S_abc_mag tanpa perubahan.
        """
        if not self.enabled or not getattr(self, "has_weights", False):
            return S_abc_mag

        feat = self._features(S_abc_mag, Y_mag, lambda_v, xi)
        with torch.no_grad():
            x = torch.from_numpy(feat).view(1, 1, -1)      # (B=1, T=1, 4K)
            mask, self._h = self.model(x, self._h)
            m = mask.view(-1).numpy()                       # (K,)
        return (m * S_abc_mag).astype(np.float32)

    def reset(self):
        """Reset hidden state (mis. saat ganti stream)."""
        self._h = None
