"""
Configuration — semua parameter dan hyperparameter ABC Noise Suppressor.
"""

# ── Audio I/O ────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 16000
BLOCK_LEN     = 512   # N_FFT / ukuran frame
BLOCK_SHIFT   = 256   # hop_size — 50% overlap (PRD 8.1)

# ── STFT (PRD §8.1) ──────────────────────────────────────────────────────────
N_FFT         = 512
HOP_SIZE      = 256
WINDOW_TYPE   = 'hann'
K_BINS        = N_FFT // 2 + 1   # 257 bin frekuensi (one-sided)

# ── Noise PSD / Minimum Statistics (PRD §8.3) ────────────────────────────────
ALPHA_NOISE   = 0.98   # Faktor pelupaan α
L_MIN_STAT    = 25     # Jendela minimum statistics (frame)

# ── VAD & Speech Probability (PRD §8.3) ──────────────────────────────────────
VAD_THRESHOLD = 0.5    # Threshold P_s untuk keputusan aktif
A_SIGMOID     = 0.5    # Kecuraman sigmoid
B_SIGMOID     = 1.0    # Bias sigmoid

# ── ABC Optimizer (PRD §8.2) ─────────────────────────────────────────────────
N_FOOD_SOURCES = 30    # N_F — ukuran koloni lebah
ABC_MAX_ITER   = 100   # Iterasi maksimum
ABC_LIMIT      = 20    # Batas trial sebelum scout bee
ABC_T_STALL    = 20    # Batas iterasi tanpa perbaikan
ABC_EPSILON    = 1e-4  # Threshold konvergensi ε
G_MIN          = 0.01  # Batas bawah gain (noise floor, cegah musical noise)
G_MAX          = 1.0   # Batas atas gain
ALPHA_OBJ      = 0.5   # Bobot MSE pada fungsi objektif J
BETA_OBJ       = 0.5   # Bobot LSD pada fungsi objektif J

# ── Spectral Subtraction (S_ref estimation) ──────────────────────────────────
OVER_SUBTRACT_BETA   = 3.0   # Faktor oversubtraction (ujung agresif; >3.0 = distorsi speech)
SPECTRAL_FLOOR_RATIO = 0.004 # Spectral floor = 0.4% dari P_y → suppression hingga -24 dB

# ── DL Post-Filter (Stage 3 — Opsi B: konteks DSP penuh) ─────────────────────
DL_ENABLED    = False                      # DEFAULT OFF — metode usulan = DSP+ABC. Aktifkan via --stage 1/2
# TAHAP 2 (model lebih besar). Untuk kembali ke TAHAP 1: DL_HIDDEN=256, DL_N_LAYERS=1
# (HARUS sama dgn notebook sel #1 HIDDEN/N_LAYERS, dan dgn bentuk dl_postfilter.pt)
DL_HIDDEN     = 384                         # ukuran hidden GRU   [TAHAP 1 = 256]
DL_N_LAYERS   = 2                           # jumlah layer GRU    [TAHAP 1 = 1]
DL_MODEL_PATH = "models/dl_postfilter.pt"  # path bobot terlatih (kosong → pass-through)

# ── Logging ──────────────────────────────────────────────────────────────────
CSV_BUFFER_SIZE  = 100
RESULTS_BASE_DIR = "results"

# ── UI ───────────────────────────────────────────────────────────────────────
WINDOW_TITLE    = "ABC Noise Suppressor — Real-Time"
WINDOW_GEOMETRY = (100, 100, 1400, 900)
UPDATE_INTERVAL_MS = 50

# Chart buffers
LATENCY_BUFFER_SIZE    = 200
JITTER_BUFFER_SIZE     = 200
SPECTROGRAM_BINS       = K_BINS       # 257
SPECTROGRAM_LENGTH     = 200
CONVERGENCE_BUFFER_SIZE = 200         # buffer kurva konvergensi J

# Queue
QUEUE_MAX_SIZE = 100

# Theme
DEFAULT_THEME = 'system'  # 'light' | 'dark' | 'system'

# ── Debug Recording ───────────────────────────────────────────────────────────
RECORD_SECS = 5   # durasi rekaman debug (detik)
