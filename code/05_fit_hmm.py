"""
05_fit_hmm.py
-------------
Stage 2: Fit 2- and 3-state Binomial HMMs to per-window hit counts (N=12 targets
per 60-trial window) across all 21 participants.

Models compared:
  1. 2-state homogeneous Binomial HMM (baseline)
  2. 2-state time-varying + intervention Binomial HMM (primary model):
       - Regime 0 (early): t = 1..15 (first 30 min)
       - Regime 1 (late):  t = 16..29 and 31..39 (after 30 min, no intervention)
       - Regime 2 (intervene): t = 30 -> 31 (monetary incentive onset), yielding rho = P(L -> E | intervene)
  3. 3-state time-varying + intervention Binomial HMM (E, M, L)

Outputs (output/models/):
  hmm_comparison.csv          LL, AIC, BIC, and 21-fold LOPO held-out LL
  hmm_2state_params.json      fitted pi, T_early, T_late, T_intervene, p_hit, expected hits
  hmm_3state_params.json      fitted 3-state parameters
  hmm_state_posteriors.csv    840 rows with 2-state and 3-state posteriors & Viterbi paths
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "output" / "eeg_features" / "all_window_itpc.csv"
MODEL_DIR = ROOT / "output" / "models"


def build_regimes(T_steps: int = 40, time_varying: bool = True) -> np.ndarray:
    """Return regime index for each transition t -> t+1 (0-based, length T_steps - 1).

    Windows are 1..40, so transition index idx=t-1 goes from window t to window t+1:
      - early:     windows 1..15 -> 2..16  (idx 0..14)
      - late:      windows 16..29 -> 17..30 (idx 15..28) and 31..39 -> 32..40 (idx 30..38)
      - intervene: window 30 -> 31          (idx 29)
    """
    regimes = np.zeros(T_steps - 1, dtype=int)
    if not time_varying:
        return regimes
    regimes[:15] = 0          # early decline
    regimes[15:29] = 1        # late decline
    regimes[29] = 2           # intervention (window 30 -> 31)
    regimes[30:] = 1          # post-incentive decay follows late dynamics
    return regimes


def binom_logpmf(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Log Binomial PMF for k (T,), n (T,), p (K,) -> (T, K)."""
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    k_col = k[:, None]
    n_col = n[:, None]
    log_c = gammaln(n_col + 1) - gammaln(k_col + 1) - gammaln(n_col - k_col + 1)
    return log_c + k_col * np.log(p[None, :]) + (n_col - k_col) * np.log(1.0 - p[None, :])


class TimeVaryingBinomialHMM:
    """Exact Baum-Welch EM for a regime-switching Binomial HMM."""

    def __init__(self, n_states: int = 2, n_regimes: int = 3, dirichlet_eps: float = 1e-3):
        self.K = n_states
        self.R = n_regimes
        self.eps = dirichlet_eps
        self.pi = None
        self.A = None   # (R, K, K)
        self.p = None   # (K,)

    def _forward_backward(self, y: np.ndarray, n: np.ndarray, regimes: np.ndarray):
        T = len(y)
        K = self.K
        logB = binom_logpmf(y, n, self.p)            # (T, K)
        # Shift per time step for numerical stability
        logB_max = logB.max(axis=1, keepdims=True)
        B = np.exp(logB - logB_max)

        alpha = np.zeros((T, K))
        scale = np.zeros(T)
        alpha[0] = self.pi * B[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= scale[0]

        for t in range(1, T):
            At = self.A[regimes[t - 1]]
            alpha[t] = (alpha[t - 1] @ At) * B[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= scale[t]

        ll = float(np.sum(np.log(scale) + logB_max[:, 0]))

        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            At = self.A[regimes[t]]
            beta[t] = At @ (B[t + 1] * beta[t + 1])
            beta[t] /= scale[t + 1]

        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)

        xi = np.zeros((T - 1, K, K))
        for t in range(T - 1):
            At = self.A[regimes[t]]
            mat = (alpha[t][:, None] * At) * (B[t + 1] * beta[t + 1])[None, :]
            xi[t] = mat / mat.sum()

        return ll, gamma, xi

    def score_sequences(self, Y: np.ndarray, N: np.ndarray, regimes: np.ndarray) -> float:
        return sum(self._forward_backward(Y[i], N[i], regimes)[0] for i in range(len(Y)))

    def posteriors(self, Y: np.ndarray, N: np.ndarray, regimes: np.ndarray):
        gammas = []
        lls = []
        for i in range(len(Y)):
            ll, g, _ = self._forward_backward(Y[i], N[i], regimes)
            lls.append(ll)
            gammas.append(g)
        return np.array(gammas), np.array(lls)

    def viterbi(self, y: np.ndarray, n: np.ndarray, regimes: np.ndarray) -> np.ndarray:
        T = len(y)
        K = self.K
        logB = binom_logpmf(y, n, self.p)
        logA = np.log(np.clip(self.A, 1e-12, 1.0))
        dp = np.zeros((T, K))
        ptr = np.zeros((T, K), dtype=int)
        dp[0] = np.log(np.clip(self.pi, 1e-12, 1.0)) + logB[0]
        for t in range(1, T):
            scores = dp[t - 1][:, None] + logA[regimes[t - 1]]
            ptr[t] = np.argmax(scores, axis=0)
            dp[t] = np.max(scores, axis=0) + logB[t]
        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]
        return path

    def _fit_single(self, Y: np.ndarray, N: np.ndarray, regimes: np.ndarray,
                    rng: np.random.Generator, max_iter: int = 300, tol: float = 1e-7):
        M, T = Y.shape
        K, R = self.K, self.R

        # Random initialization with ordered emission probs and sticky transitions
        self.pi = rng.dirichlet(np.ones(K) * 2.0)
        self.A = np.zeros((R, K, K))
        for r in range(R):
            base = np.eye(K) * 4.0 + 0.5
            for s in range(K):
                self.A[r, s] = rng.dirichlet(base[s])
        self.p = np.sort(rng.uniform(0.25, 0.92, size=K))[::-1]

        prev_ll = -np.inf
        for _ in range(max_iter):
            tot_ll = 0.0
            pi_acc = np.full(K, self.eps)
            A_acc = np.full((R, K, K), self.eps)
            num_p = np.zeros(K)
            den_p = np.zeros(K)

            for i in range(M):
                ll, g, xi = self._forward_backward(Y[i], N[i], regimes)
                tot_ll += ll
                pi_acc += g[0]
                for r in range(R):
                    mask = (regimes == r)
                    if np.any(mask):
                        A_acc[r] += xi[mask].sum(axis=0)
                num_p += (g * Y[i][:, None]).sum(axis=0)
                den_p += (g * N[i][:, None]).sum(axis=0)

            self.pi = pi_acc / pi_acc.sum()
            self.A = A_acc / A_acc.sum(axis=2, keepdims=True)
            self.p = np.clip(num_p / np.maximum(den_p, 1e-9), 1e-4, 1.0 - 1e-4)

            if abs(tot_ll - prev_ll) < tol:
                break
            prev_ll = tot_ll

        # Canonical ordering: state 0 = highest hit rate (Engaged), ..., state K-1 = lowest (Lapsed)
        order = np.argsort(self.p)[::-1]
        self.p = self.p[order]
        self.pi = self.pi[order]
        self.A = self.A[:, order, :][:, :, order]
        return tot_ll

    def fit(self, Y: np.ndarray, N: np.ndarray, regimes: np.ndarray,
            n_restarts: int = 25, seed: int = 42):
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(n_restarts):
            ll = self._fit_single(Y, N, regimes, rng)
            if best is None or ll > best[0]:
                best = (ll, self.pi.copy(), self.A.copy(), self.p.copy())
        self.ll_, self.pi, self.A, self.p = best
        return self

    def n_params(self) -> int:
        # pi: K-1, each regime A: K*(K-1), emissions p: K
        return (self.K - 1) + self.R * self.K * (self.K - 1) + self.K

    def to_dict(self, regime_names=None) -> dict:
        if regime_names is None:
            regime_names = [f"regime_{r}" for r in range(self.R)]
        state_names = ["E", "L"] if self.K == 2 else ["E", "M", "L"]
        return {
            "n_states": self.K,
            "state_names": state_names,
            "pi": self.pi.tolist(),
            "p_hit": self.p.tolist(),
            "expected_hits_per_window": (12.0 * self.p).tolist(),
            "transitions": {
                name: self.A[r].tolist() for r, name in enumerate(regime_names)
            },
            "log_likelihood": float(self.ll_),
            "n_params": self.n_params(),
        }


def load_sequences():
    df = pd.read_csv(DATA_PATH).sort_values(["sub", "window"]).reset_index(drop=True)
    subs = sorted(df["sub"].unique())
    Y = np.array([df.loc[df["sub"] == s, "hits"].values for s in subs], dtype=float)
    N = np.array([df.loc[df["sub"] == s, "n_target"].values for s in subs], dtype=float)
    return df, subs, Y, N


def lopo_cv_loglik(Y: np.ndarray, N: np.ndarray, n_states: int, time_varying: bool,
                   n_restarts: int = 12, seed: int = 42) -> float:
    regimes = build_regimes(Y.shape[1], time_varying=time_varying)
    n_regimes = 3 if time_varying else 1
    tot = 0.0
    for i in range(len(Y)):
        mask = np.arange(len(Y)) != i
        m = TimeVaryingBinomialHMM(n_states=n_states, n_regimes=n_regimes)
        m.fit(Y[mask], N[mask], regimes, n_restarts=n_restarts, seed=seed + i)
        tot += m.score_sequences(Y[i:i + 1], N[i:i + 1], regimes)
    return float(tot)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df, subs, Y, N = load_sequences()
    n_obs = Y.size  # 840

    specs = [
        ("2state_homogeneous", 2, False),
        ("2state_time_varying", 2, True),
        ("3state_homogeneous", 3, False),
        ("3state_time_varying", 3, True),
    ]

    comp_rows = []
    fitted = {}
    for name, K, tv in specs:
        regimes = build_regimes(Y.shape[1], time_varying=tv)
        R = 3 if tv else 1
        model = TimeVaryingBinomialHMM(n_states=K, n_regimes=R)
        model.fit(Y, N, regimes, n_restarts=30, seed=42)
        k_par = model.n_params()
        aic = 2 * k_par - 2 * model.ll_
        bic = k_par * np.log(n_obs) - 2 * model.ll_
        lopo_ll = lopo_cv_loglik(Y, N, K, tv, n_restarts=10, seed=100)
        comp_rows.append({
            "model": name,
            "n_states": K,
            "time_varying": tv,
            "n_params": k_par,
            "train_ll": round(model.ll_, 2),
            "AIC": round(aic, 2),
            "BIC": round(bic, 2),
            "LOPO_heldout_ll": round(lopo_ll, 2),
        })
        fitted[name] = (model, regimes)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(MODEL_DIR / "hmm_comparison.csv", index=False)
    print("=== STAGE 2: HMM MODEL COMPARISON (N=21 subjects x 40 windows = 840) ===")
    print(comp_df.to_string(index=False))

    # Save 2-state and 3-state time-varying parameters
    m2, reg2 = fitted["2state_time_varying"]
    m3, reg3 = fitted["3state_time_varying"]
    reg_names = ["early_t1_15", "late_t16_40", "intervene_t30_31"]

    d2 = m2.to_dict(reg_names)
    d2["rho_L_to_E"] = float(m2.A[2, 1, 0])
    d2["stay_E_on_intervene"] = float(m2.A[2, 0, 0])
    (MODEL_DIR / "hmm_2state_params.json").write_text(json.dumps(d2, indent=2))

    d3 = m3.to_dict(reg_names)
    (MODEL_DIR / "hmm_3state_params.json").write_text(json.dumps(d3, indent=2))

    print("\n=== Primary 2-State Time-Varying Binomial HMM Parameters ===")
    print(f"  Initial pi (E, L):         {np.round(m2.pi, 4)}")
    print(f"  Hit rate p (E, L):         {np.round(m2.p, 4)}  -> E[#hits|z] = {np.round(12 * m2.p, 2)}")
    print(f"  T_early (t=1..15)  E->L:   {m2.A[0, 0, 1]:.4f},  L->E: {m2.A[0, 1, 0]:.4f}")
    print(f"  T_late  (t=16..40) E->L:   {m2.A[1, 0, 1]:.4f},  L->E: {m2.A[1, 1, 0]:.4f}")
    print(f"  T_intervene (30->31) L->E (rho): {m2.A[2, 1, 0]:.4f},  E->E: {m2.A[2, 0, 0]:.4f}")

    print("\n=== 3-State Time-Varying Binomial HMM Parameters ===")
    print(f"  Initial pi (E, M, L):      {np.round(m3.pi, 4)}")
    print(f"  Hit rate p (E, M, L):      {np.round(m3.p, 4)}  -> E[#hits|z] = {np.round(12 * m3.p, 2)}")
    print(f"  T_intervene (30->31):\n{np.round(m3.A[2], 3)}")

    # Compute posteriors & Viterbi paths for all 840 windows
    g2, _ = m2.posteriors(Y, N, reg2)
    g3, _ = m3.posteriors(Y, N, reg3)

    rows = []
    for i, s in enumerate(subs):
        v2 = m2.viterbi(Y[i], N[i], reg2)
        v3 = m3.viterbi(Y[i], N[i], reg3)
        for t in range(Y.shape[1]):
            rows.append({
                "sub": s,
                "window": t + 1,
                "p_E_2state": float(g2[i, t, 0]),
                "p_L_2state": float(g2[i, t, 1]),
                "viterbi_2state": int(v2[t]),     # 0=E, 1=L
                "p_E_3state": float(g3[i, t, 0]),
                "p_M_3state": float(g3[i, t, 1]),
                "p_L_3state": float(g3[i, t, 2]),
                "viterbi_3state": int(v3[t]),     # 0=E, 1=M, 2=L
            })
    post_df = pd.DataFrame(rows)
    merged = df.merge(post_df, on=["sub", "window"])
    merged.to_csv(MODEL_DIR / "hmm_state_posteriors.csv", index=False)

    # Check occupancy across participants and over time
    occ = post_df.groupby("sub")["p_E_2state"].mean()
    n_mixed = ((occ > 0.1) & (occ < 0.9)).sum()
    print(f"\n=== 2-State Occupancy Check ===")
    print(f"  Overall P(E): {post_df['p_E_2state'].mean():.3f}")
    print(f"  Mean P(E) at w=1..5:   {post_df[post_df.window <= 5]['p_E_2state'].mean():.3f}")
    print(f"  Mean P(E) at w=26..30: {post_df[(post_df.window >= 26) & (post_df.window <= 30)]['p_E_2state'].mean():.3f}")
    print(f"  Mean P(E) at w=31:     {post_df[post_df.window == 31]['p_E_2state'].mean():.3f}")
    print(f"  Mean P(E) at w=36..40: {post_df[post_df.window >= 36]['p_E_2state'].mean():.3f}")
    print(f"  Participants visiting both states (0.1 < mean P(E) < 0.9): {n_mixed}/21")
    print(f"  Per-participant mean P(E) min={occ.min():.3f}, median={occ.median():.3f}, max={occ.max():.3f}")


if __name__ == "__main__":
    main()
