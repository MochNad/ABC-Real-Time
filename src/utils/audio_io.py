"""
Audio I/O — baca/tulis file WAV untuk evaluasi offline.
"""

import numpy as np
import soundfile as sf


class AudioIO:
    """Utilitas baca/tulis WAV dengan resampling opsional."""

    @staticmethod
    def load(path: str, target_sr: int = 16000) -> tuple:
        """
        Load file WAV.

        Returns
        -------
        audio : (N,) float32 — mono, normalized [-1, 1]
        sr    : int          — sample rate aktual
        """
        audio, sr = sf.read(path, dtype='float32', always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)   # stereo → mono

        if sr != target_sr:
            try:
                import scipy.signal as sps
                num_samples = int(len(audio) * target_sr / sr)
                audio = sps.resample(audio, num_samples).astype(np.float32)
                sr    = target_sr
            except Exception as e:
                print(f"[AudioIO] Resample failed: {e}. Using original sr={sr}.")

        return audio, sr

    @staticmethod
    def save(path: str, audio: np.ndarray, sr: int = 16000):
        """Tulis array audio ke file WAV."""
        audio_clipped = np.clip(audio, -1.0, 1.0)
        sf.write(path, audio_clipped, sr)
        print(f"[AudioIO] Saved: {path}")

    @staticmethod
    def frame_generator(audio: np.ndarray, frame_len: int = 512, hop: int = 256):
        """
        Generator frame overlap dari sinyal panjang.

        Yields
        ------
        frame : (frame_len,) float32
        start : int — indeks awal sampel dalam sinyal
        """
        n = len(audio)
        for start in range(0, n - frame_len + 1, hop):
            yield audio[start:start + frame_len].astype(np.float32), start
