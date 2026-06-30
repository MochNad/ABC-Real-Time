"""
ABC Optimizer — Novelty 3 (FR-N3-01 s/d FR-N3-09)

Fungsi Objektif Composite (FR-N3-02):
    J(g) = α·MSE(g) + β·LSD(g)

    MSE(g) = (1/K) Σ_k |g_k·Y(k) - S_ref(k)|²
    LSD(g) = (1/K) Σ_k [ln|g_k| + ln|Y(k)| - ln|S_ref(k)|]²

Fitness (FR-N3-03):
    fit(g) = 1 / (1 + J(g))

Fase ABC:
    - Employed Bee (FR-N3-05): v_ij = g_ij + φ·(g_ij - g_kj)
    - Onlooker Bee (FR-N3-06): seleksi roulette wheel
    - Scout Bee    (FR-N3-07): reinisialisasi food source stagnan
"""

import numpy as np


class ABCOptimizer:
    """
    Artificial Bee Colony optimizer untuk gain spektral real-time.

    Setiap food source adalah vektor gain g = [g_1, ..., g_K],
    satu gain per bin frekuensi k.
    """

    def __init__(
        self,
        n_food_sources: int  = 30,
        max_iter: int        = 100,
        limit: int           = 20,
        t_stall: int         = 20,
        epsilon: float       = 1e-4,
        g_min: float         = 0.0,
        g_max: float         = 1.0,
        alpha_obj: float     = 0.5,
        beta_obj: float      = 0.5,
    ):
        self.N_F       = n_food_sources
        self.max_iter  = max_iter
        self.limit     = limit
        self.t_stall   = t_stall
        self.epsilon   = epsilon
        self.g_min     = g_min
        self.g_max     = g_max
        self.alpha_obj = alpha_obj
        self.beta_obj  = beta_obj

    # ── Fungsi Objektif ──────────────────────────────────────────────────────

    def _objective_batch(
        self,
        G: np.ndarray,          # (N_F, K) — batch gain vectors
        Y_mag: np.ndarray,      # (K,)
        S_ref_mag: np.ndarray,  # (K,)
    ) -> np.ndarray:            # (N_F,)
        """
        J(g) = α·MSE(g) + β·LSD(g)  — dihitung untuk N_F food source sekaligus.
        """
        eps = 1e-10
        G_Y  = G * Y_mag                              # (N_F, K)

        # MSE term: (1/K) Σ_k |G(k)·Y(k) - S_ref(k)|²
        mse = np.mean((G_Y - S_ref_mag) ** 2, axis=1)  # (N_F,)

        # LSD term: (1/K) Σ_k [ln|g_k| + ln|Y(k)| - ln|S_ref(k)|]²
        ln_G   = np.log(np.clip(G,        eps, None))   # (N_F, K)
        ln_Y   = np.log(np.clip(Y_mag,    eps, None))   # (K,) — broadcast
        ln_S   = np.log(np.clip(S_ref_mag, eps, None))  # (K,) — broadcast
        lsd    = np.mean((ln_G + ln_Y - ln_S) ** 2, axis=1)  # (N_F,)

        return self.alpha_obj * mse + self.beta_obj * lsd

    def _fitness_batch(self, J: np.ndarray) -> np.ndarray:
        """fit(g) = 1 / (1 + J(g))"""
        return 1.0 / (1.0 + J)

    # ── Random partner k ≠ i ─────────────────────────────────────────────────
    def _random_partners(self, N_F: int) -> np.ndarray:
        """Pilih index partner acak untuk setiap food source (k ≠ i)."""
        idx   = np.arange(N_F)
        k_idx = np.random.randint(0, N_F - 1, N_F)
        k_idx[k_idx >= idx] += 1     # skip self
        return k_idx

    # ── Main Optimize ────────────────────────────────────────────────────────

    def optimize(
        self,
        Y_mag: np.ndarray,           # (K,) magnitudo spektrum noisy
        S_ref_mag: np.ndarray,       # (K,) estimasi magnitudo clean speech
        warm_start: np.ndarray = None,  # (K,) solusi dari frame sebelumnya
    ):
        """
        Cari gain optimal g* yang meminimalkan J(g).

        Parameters
        ----------
        Y_mag      : magnitudo |Y(k)|
        S_ref_mag  : estimasi |S_ref(k)| (spectral subtraction atau sejenisnya)
        warm_start : inisialisasi populasi di sekitar solusi sebelumnya

        Returns
        -------
        g_opt   : (K,) gain optimal
        J_final : nilai J pada solusi terbaik
        n_iter  : jumlah iterasi yang dijalankan
        """
        K   = len(Y_mag)
        N_F = self.N_F

        # ── FR-N3-04: Inisialisasi Populasi ─────────────────────────────────
        if warm_start is not None:
            # Inisialisasi di sekitar warm_start dengan perturbasi kecil
            pop = np.clip(
                warm_start[np.newaxis, :] + np.random.randn(N_F, K) * 0.05,
                self.g_min, self.g_max
            )
            pop[0] = np.clip(warm_start, self.g_min, self.g_max)  # pertahankan satu copy
        else:
            pop = self.g_min + np.random.rand(N_F, K) * (self.g_max - self.g_min)

        J_vals     = self._objective_batch(pop, Y_mag, S_ref_mag)
        fitness    = self._fitness_batch(J_vals)
        trials     = np.zeros(N_F, dtype=np.int32)

        best_idx   = int(np.argmin(J_vals))
        J_best     = J_vals[best_idx]
        J_prev     = J_best
        stall      = 0
        n_iter     = 0

        for iteration in range(self.max_iter):
            n_iter = iteration + 1

            # ── FR-N3-05: Employed Bee Phase (vectorized) ────────────────────
            k_idx = self._random_partners(N_F)
            phi   = np.random.uniform(-1.0, 1.0, (N_F, K))
            V     = np.clip(pop + phi * (pop - pop[k_idx]), self.g_min, self.g_max)

            J_V   = self._objective_batch(V, Y_mag, S_ref_mag)
            fit_V = self._fitness_batch(J_V)

            improved       = fit_V > fitness
            pop[improved]  = V[improved]
            J_vals[improved]  = J_V[improved]
            fitness[improved] = fit_V[improved]
            trials[improved]  = 0
            trials[~improved] += 1

            # ── FR-N3-06: Onlooker Bee Phase ─────────────────────────────────
            prob     = fitness / (fitness.sum() + 1e-300)
            selected = np.random.choice(N_F, N_F, replace=True, p=prob)

            # Partner k_onl harus berbeda dari selected (jika sama, paksa geser)
            k_onl  = self._random_partners(N_F)
            same   = (k_onl == selected)
            k_onl[same] = (k_onl[same] + 1) % N_F
            phi_on = np.random.uniform(-1.0, 1.0, (N_F, K))
            V_on   = np.clip(
                pop[selected] + phi_on * (pop[selected] - pop[k_onl]),
                self.g_min, self.g_max
            )
            J_on   = self._objective_batch(V_on, Y_mag, S_ref_mag)
            fit_on = self._fitness_batch(J_on)

            # greedy selection per onlooker (multiple onlookers mungkin target food source sama)
            for j, i in enumerate(selected):
                if fit_on[j] > fitness[i]:
                    pop[i]     = V_on[j]
                    J_vals[i]  = J_on[j]
                    fitness[i] = fit_on[j]
                    trials[i]  = 0
                else:
                    trials[i] += 1

            # ── FR-N3-07: Scout Bee Phase (vectorized) ────────────────────────
            scout_mask          = trials >= self.limit
            n_scouts            = int(scout_mask.sum())
            if n_scouts > 0:
                pop[scout_mask] = (self.g_min
                    + np.random.rand(n_scouts, K) * (self.g_max - self.g_min))
                J_vals[scout_mask]  = self._objective_batch(
                    pop[scout_mask], Y_mag, S_ref_mag)
                fitness[scout_mask] = self._fitness_batch(J_vals[scout_mask])
                trials[scout_mask]  = 0

            # ── FR-N3-08: Kriteria Berhenti ───────────────────────────────────
            best_idx = int(np.argmin(J_vals))
            J_best   = J_vals[best_idx]

            delta = abs(J_prev - J_best)
            if delta < self.epsilon:
                break

            if J_best >= J_prev:
                stall += 1
                if stall >= self.t_stall:
                    break
            else:
                stall  = 0
                J_prev = J_best

        return pop[best_idx].astype(np.float32), float(J_best), n_iter
