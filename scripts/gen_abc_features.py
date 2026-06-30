"""
Generate fitur DSP+ABC (Stage 1+2) untuk training DL post-filter (Stage 3).

Dijalankan LOKAL pada dataset VoiceBank-DEMAND. Output = shard .npz berisi
pasangan (fitur Opsi B, clean magnitude) yang nanti di-UPLOAD ke Kaggle
sebagai dataset training.

Fitur per-frame (Opsi B) = [log1p|Ŝ_abc|, log1p|Y|, log1p√λ_v, log1p ξ]  → 4K
Target per-frame          = |clean STFT|                                  → K

Karena DL menerima OUTPUT ABC (bukan noisy mentah), pasangan training adalah
(clean, ABC_output) — itulah kenapa ABC dijalankan di sini.

SHARDED + RESUMABLE: tiap `--shard_size` utterance ditulis ke satu file
feats_XXXX.npz. Shard yang sudah ada dilewati → aman dihentikan & dilanjut.

Contoh:
    python scripts/gen_abc_features.py \
        --vbd_root  D:/data/voicebank-demand \
        --split     train \
        --out_dir   D:/data/abc_features \
        --shard_size 500

Lalu split=test untuk set validasi. Upload folder out_dir ke Kaggle.
"""

import os
import sys
import glob
import math
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# src package importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src import config as C
from src.modules import (STFTModule, NoisePSDEstimator, SNREstimator,
                         VADModule, ABCOptimizer, GainEstimator, DLPostFilter)

N, R, K = C.N_FFT, C.HOP_SIZE, C.K_BINS

# Nama folder per split pada VoiceBank-DEMAND
SPLITS = {
    "train": ("noisy_trainset_28spk_wav", "clean_trainset_28spk_wav"),
    "test":  ("noisy_testset_wav",        "clean_testset_wav"),
}


def make_pipeline():
    stft = STFTModule(C.N_FFT, C.WINDOW_TYPE, C.HOP_SIZE)
    npsd = NoisePSDEstimator(C.ALPHA_NOISE, C.L_MIN_STAT, C.K_BINS)
    snr  = SNREstimator(C.ALPHA_NOISE, C.K_BINS)
    vad  = VADModule(C.A_SIGMOID, C.B_SIGMOID, C.VAD_THRESHOLD)
    abc  = ABCOptimizer(n_food_sources=C.N_FOOD_SOURCES, max_iter=C.ABC_MAX_ITER,
                        limit=C.ABC_LIMIT, t_stall=C.ABC_T_STALL, epsilon=C.ABC_EPSILON,
                        g_min=C.G_MIN, g_max=C.G_MAX,
                        alpha_obj=C.ALPHA_OBJ, beta_obj=C.BETA_OBJ)
    gain = GainEstimator(abc, C.K_BINS, C.G_MIN, C.G_MAX)
    return stft, npsd, snr, vad, gain


def frames_of(sig):
    if len(sig) < N:
        sig = np.pad(sig, (0, N - len(sig)))
    n = 1 + (len(sig) - N) // R
    return np.stack([sig[i*R:i*R+N] for i in range(n)]).astype(np.float32)


def process_utterance(noisy, clean):
    """Mirror abc_processor.process_block. Return feats(T,4K), clean_mag(T,K)."""
    stft, npsd, snr, vad, gain = make_pipeline()
    nf, cf = frames_of(noisy), frames_of(clean)
    T = min(len(nf), len(cf))
    feats = np.empty((T, 4*K), np.float32)
    cmag  = np.empty((T, K),   np.float32)
    for t in range(T):
        Y, Y_mag, Y_phase = stft.stft_frame(nf[t])
        P_y = stft.psd(Y_mag)
        lambda_v = npsd.get_estimate()
        gamma = snr.compute_posteriori(P_y, lambda_v)
        xi    = snr.compute_priori(gamma)
        P_s   = vad.speech_probability(xi)
        is_speech = vad.is_active(P_s)
        lambda_v = npsd.update(P_y, is_speech)
        snr.update_state(gamma, xi)
        noise_sub = np.maximum(P_y - C.OVER_SUBTRACT_BETA*lambda_v,
                               C.SPECTRAL_FLOOR_RATIO*P_y)
        S_ref_mag = np.sqrt(noise_sub + 1e-10).astype(np.float32)
        if is_speech:
            G, _, _ = gain.estimate(Y_mag.astype(np.float32), S_ref_mag, use_warm_start=True)
        else:
            G = gain.noise_floor_gain(lambda_v, P_y)
        G = np.clip(G, C.G_MIN, C.G_MAX).astype(np.float32)
        S_abc_mag = (G * Y_mag).astype(np.float32)
        feats[t] = DLPostFilter._features(S_abc_mag, Y_mag, lambda_v, xi)
        cmag[t]  = np.abs(np.fft.rfft(cf[t]*stft.window, n=N)).astype(np.float32)
    return feats, cmag


def load_wav_16k(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != C.SAMPLE_RATE:
        g = math.gcd(sr, C.SAMPLE_RATE)
        x = resample_poly(x, C.SAMPLE_RATE // g, sr // g).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vbd_root", required=True, help="Root VoiceBank-DEMAND")
    ap.add_argument("--split", choices=list(SPLITS), default="train")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard_size", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="0 = semua")
    args = ap.parse_args()

    noisy_sub, clean_sub = SPLITS[args.split]
    noisy_dir = os.path.join(args.vbd_root, noisy_sub)
    clean_dir = os.path.join(args.vbd_root, clean_sub)
    out_dir   = os.path.join(args.out_dir, args.split)
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"Tidak ada wav di {noisy_dir}")

    n_shards = math.ceil(len(files) / args.shard_size)
    print(f"[{args.split}] {len(files)} utterance -> {n_shards} shard "
          f"(size {args.shard_size}) ke {out_dir}")

    for si in range(n_shards):
        out_path = os.path.join(out_dir, f"feats_{si:04d}.npz")
        if os.path.exists(out_path):
            print(f"  shard {si:04d}: SUDAH ADA, skip")
            continue
        chunk = files[si*args.shard_size:(si+1)*args.shard_size]
        feats_list, clean_list, lens = [], [], []
        for j, f in enumerate(chunk):
            cpath = os.path.join(clean_dir, os.path.basename(f))
            if not os.path.exists(cpath):
                continue
            noisy, clean = load_wav_16k(f), load_wav_16k(cpath)
            L = min(len(noisy), len(clean))
            ft, cm = process_utterance(noisy[:L], clean[:L])
            feats_list.append(ft.astype(np.float16))
            clean_list.append(cm.astype(np.float16))
            lens.append(len(ft))
            if (j + 1) % 50 == 0:
                print(f"  shard {si:04d}: {j+1}/{len(chunk)}")
        np.savez(out_path,
                 feats=np.concatenate(feats_list),
                 clean=np.concatenate(clean_list),
                 lens=np.array(lens, dtype=np.int32))
        mb = os.path.getsize(out_path) / 1e6
        print(f"  shard {si:04d}: SAVED utt={len(lens)} frames={sum(lens)} ({mb:.1f} MB)")

    print("SELESAI:", out_dir)


if __name__ == "__main__":
    main()
