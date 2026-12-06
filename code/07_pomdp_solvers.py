"""
07_pomdp_solvers.py
-------------------
Stage 4: Finite-horizon POMDP formulation and solvers (QMDP, PBVI) + baselines
for belief-based intervention timing from EEG (AA228/CS238).

Formulation (matches Status Update §1):
  - Horizon H = 40 windows (t = 0..39; 39 decision steps between windows, where
    decision t=29 corresponds to window 30 -> 31, the 60-min mark).
  - Discount gamma = 1.0 (a hit late in the session is worth as much as early).
  - State s = (z, t, k):
      z in {0=Engaged (E), 1=Lapsed (L)}  (latent)
      t in {0..H-1}                        (observed time step)
      k in {0..K_max}                      (observed past intervention count)
  - Actions: a in {0=continue, 1=intervene}.
  - Transitions T(z' | z, t, a, k):
      a = 0: T_early if t < 15 else T_late
      a = 1: L -> E with prob max(T_cont(L->E, t), rho * delta**k);
             E -> E with prob T_cont(E->E, t) (early intervention is wasted)
  - Observations: O(o | z') of shape (2, n_obs).
  - Reward: E[#hits | z'] - c * 1[a == intervene].

Solvers:
  - QMDPSolver:  exact finite-horizon MDP backward induction + belief-weighted Q
  - PBVISolver:  finite-horizon Point-Based Value Iteration with alpha-vectors
                 over a dense 1D belief grid on [0, 1] (effectively exact for 2 states)

Baselines:
  - NeverIntervenePolicy
  - FixedTimePolicy (default t=29, i.e., 60 min)
  - MyopicEEGPolicy (reacts only to the current EEG observation o_t)
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "output" / "models"


@dataclass
class AttentionPOMDP:
    pi: np.ndarray            # (2,) initial distribution [P(E), P(L)]
    T_early: np.ndarray       # (2, 2) continue transitions for t < 15
    T_late: np.ndarray        # (2, 2) continue transitions for t >= 15
    O: np.ndarray             # (2, n_obs) observation model O(o | z)
    r_state: np.ndarray       # (2,) expected hits per window [E[hits|E], E[hits|L]]
    rho: float                # base L -> E recovery prob on intervention
    delta: float = 0.8        # diminishing-returns decay factor per past intervention
    cost: float = 2.0         # intervention cost c (in hit equivalents)
    H: int = 40               # total windows (H-1 = 39 decision steps)
    early_cutoff: int = 15    # windows 1..15 use T_early
    K_max: int = 15           # cap on tracked past interventions k

    @property
    def n_states(self) -> int:
        return 2

    @property
    def n_obs(self) -> int:
        return self.O.shape[1]

    @property
    def n_decisions(self) -> int:
        return self.H - 1

    def transition_matrix(self, t: int, a: int, k: int) -> np.ndarray:
        """Return T(z' | z, t, a, k) of shape (2, 2)."""
        T_base = self.T_early if t < self.early_cutoff else self.T_late
        if a == 0:
            return T_base
        T_int = T_base.copy()
        p_rec = float(np.clip(self.rho * (self.delta ** k), T_base[1, 0], 1.0))
        T_int[1, 0] = p_rec
        T_int[1, 1] = 1.0 - p_rec
        return T_int

    def expected_step_reward(self, t: int, a: int, k: int) -> np.ndarray:
        """Return R_bar(z, t, k, a) = E[r(z') | z, t, a, k] - c*1[a=1], shape (2,)."""
        T = self.transition_matrix(t, a, k)
        return T @ self.r_state - (self.cost if a == 1 else 0.0)

    def belief_update(self, b: np.ndarray, t: int, a: int, k: int, o: int) -> np.ndarray:
        """Exact Bayes filter: b'(z') proportional to O(o | z') sum_z T(z'|z,t,a,k) b(z)."""
        T = self.transition_matrix(t, a, k)
        pred = b @ T
        unnorm = pred * self.O[:, o]
        s = unnorm.sum()
        return unnorm / s if s > 0 else pred

    def initial_belief_update(self, o0: int) -> np.ndarray:
        """Update initial prior pi with the first window's EEG observation o0."""
        unnorm = self.pi * self.O[:, o0]
        s = unnorm.sum()
        return unnorm / s if s > 0 else self.pi.copy()


class QMDPSolver:
    """Finite-horizon QMDP solver."""

    def __init__(self, pomdp: AttentionPOMDP):
        self.pomdp = pomdp
        self.Q = None  # (H-1, K_max+1, 2_actions, 2_states)
        self.V = None  # (H, K_max+1, 2_states)

    def solve(self):
        p = self.pomdp
        D = p.n_decisions
        V = np.zeros((p.H, p.K_max + 1, 2), dtype=float)
        Q = np.zeros((D, p.K_max + 1, 2, 2), dtype=float)

        for t in range(D - 1, -1, -1):
            for k in range(p.K_max + 1):
                for a in (0, 1):
                    T = p.transition_matrix(t, a, k)
                    k_next = min(k + a, p.K_max)
                    r_bar = p.expected_step_reward(t, a, k)
                    Q[t, k, a] = r_bar + T @ V[t + 1, k_next]
                V[t, k] = np.maximum(Q[t, k, 0], Q[t, k, 1])

        self.Q = Q
        self.V = V
        return self

    def act(self, b: np.ndarray, t: int, k: int) -> int:
        k_idx = min(k, self.pomdp.K_max)
        q0 = float(b @ self.Q[t, k_idx, 0])
        q1 = float(b @ self.Q[t, k_idx, 1])
        return 1 if q1 > q0 + 1e-12 else 0

    def threshold_pE(self, t: int, k: int) -> float:
        """Belief threshold b*(E) below which QMDP intervenes (returns -1 if never, >1 if always)."""
        k_idx = min(k, self.pomdp.K_max)
        diff = self.Q[t, k_idx, 1] - self.Q[t, k_idx, 0]  # [dE, dL]
        # Intervene iff pE*dE + (1-pE)*dL > 0  <=>  pE*(dE - dL) + dL > 0
        if diff[0] > 0 and diff[1] > 0:
            return 1.01
        if diff[0] <= 0 and diff[1] <= 0:
            return -0.01
        denom = diff[1] - diff[0]
        return float(np.clip(diff[1] / denom, 0.0, 1.0))


class PBVISolver:
    """Finite-horizon Point-Based Value Iteration with vectorized alpha-vector backups."""

    def __init__(self, pomdp: AttentionPOMDP, n_belief_points: int = 101):
        self.pomdp = pomdp
        grid = np.linspace(0.0, 1.0, n_belief_points)
        self.B = np.column_stack([grid, 1.0 - grid])  # (N_B, 2)
        self.alphas = None   # list[list[np.ndarray]] indexed [t][k] -> (M, 2)
        self.actions = None  # list[list[np.ndarray]] indexed [t][k] -> (M,)

    @staticmethod
    def _prune_unique(alphas: np.ndarray, acts: np.ndarray, tol: float = 1e-9):
        """Deduplicate identical (alpha, action) pairs while preserving exact dominance."""
        rounded = np.round(alphas / tol) * tol
        _, idx = np.unique(np.column_stack([rounded, acts]), axis=0, return_index=True)
        idx = np.sort(idx)
        return alphas[idx], acts[idx]

    def solve(self):
        p = self.pomdp
        D = p.n_decisions
        B = self.B  # (N_B, 2)
        N_B = len(B)

        alphas_grid = [[None] * (p.K_max + 1) for _ in range(p.H)]
        actions_grid = [[None] * (p.K_max + 1) for _ in range(p.H)]
        for k in range(p.K_max + 1):
            alphas_grid[D][k] = np.zeros((1, 2), dtype=float)
            actions_grid[D][k] = np.zeros(1, dtype=int)

        O = p.O  # (2, n_obs)

        for t in range(D - 1, -1, -1):
            for k in range(p.K_max + 1):
                cand_alphas = np.empty((2, N_B, 2), dtype=float)
                for a in (0, 1):
                    T = p.transition_matrix(t, a, k)           # (2, 2)
                    k_next = min(k + a, p.K_max)
                    r_bar = p.expected_step_reward(t, a, k)    # (2,)
                    next_A = alphas_grid[t + 1][k_next]        # (M, 2)

                    # g[o, m, z] = sum_{z'} T[z, z'] * O[z', o] * next_A[m, z']
                    # Vectorized: weighted_A[o, m, z'] = O[z', o] * next_A[m, z']
                    # Shape: (n_obs, M, 2)
                    weighted_A = O.T[:, None, :] * next_A[None, :, :]
                    # Back-project through T: g[o, m, z] = sum_{z'} weighted_A[o, m, z'] * T[z, z']
                    g = np.einsum("omj,zj->omz", weighted_A, T)  # (n_obs, M, 2)

                    # Evaluate at all belief points: val[o, m, b] = sum_z g[o, m, z] * B[b, z]
                    vals = np.einsum("omz,bz->omb", g, B)        # (n_obs, M, N_B)
                    best_m = np.argmax(vals, axis=1)             # (n_obs, N_B)

                    # Gather best g vector per (o, b) and sum over o
                    o_idx = np.arange(p.n_obs)[:, None]
                    best_g = g[o_idx, best_m]                    # (n_obs, N_B, 2)
                    cand_alphas[a] = r_bar[None, :] + best_g.sum(axis=0)  # (N_B, 2)

                # For each belief point, pick the maximizing action
                v0 = np.einsum("bz,bz->b", B, cand_alphas[0])
                v1 = np.einsum("bz,bz->b", B, cand_alphas[1])
                best_a = (v1 > v0 + 1e-12).astype(int)
                chosen_alphas = np.where(best_a[:, None] == 1, cand_alphas[1], cand_alphas[0])

                pruned_a, pruned_act = self._prune_unique(chosen_alphas, best_a)
                alphas_grid[t][k] = pruned_a
                actions_grid[t][k] = pruned_act

        self.alphas = alphas_grid
        self.actions = actions_grid
        return self

    def value(self, b: np.ndarray, t: int, k: int) -> float:
        k_idx = min(k, self.pomdp.K_max)
        return float(np.max(self.alphas[t][k_idx] @ b))

    def act(self, b: np.ndarray, t: int, k: int) -> int:
        k_idx = min(k, self.pomdp.K_max)
        vals = self.alphas[t][k_idx] @ b
        return int(self.actions[t][k_idx][int(np.argmax(vals))])

    def threshold_pE(self, t: int, k: int) -> float:
        """Largest belief b(E) on grid where PBVI chooses intervene (-0.01 if never, 1.01 if always)."""
        k_idx = min(k, self.pomdp.K_max)
        vals = self.B @ self.alphas[t][k_idx].T
        acts = self.actions[t][k_idx][np.argmax(vals, axis=1)]
        if np.all(acts == 0):
            return -0.01
        if np.all(acts == 1):
            return 1.01
        int_grid = self.B[acts == 1, 0]
        return float(int_grid.max())


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class NeverIntervenePolicy:
    def act(self, b, t, k, o=None) -> int:
        return 0


class FixedTimePolicy:
    def __init__(self, intervene_step: int = 29):
        """intervene_step=29 intervenes between window 30 and window 31 (60 min)."""
        self.intervene_step = intervene_step

    def act(self, b, t, k, o=None) -> int:
        return 1 if t == self.intervene_step else 0


class MyopicEEGPolicy:
    """Reacts ONLY to the current EEG observation o_t (no belief tracking, no t or k).

    Intervenes iff log(O(o_t | E) / O(o_t | L)) <= threshold.
    The threshold is either analytic (1-step myopic expected gain > c under stationary prior)
    or tuned directly on training-set rollouts.
    """

    def __init__(self, O: np.ndarray, threshold: float = 0.0):
        self.log_lr = np.log(np.clip(O[0], 1e-12, 1.0) / np.clip(O[1], 1e-12, 1.0))
        self.threshold = float(threshold)

    def act(self, b, t, k, o: int) -> int:
        return 1 if self.log_lr[o] <= self.threshold else 0


class BlindPBVIPolicy:
    """Open-loop optimal sequential policy: PBVI solved with uninformative EEG (O = 1).

    Isolates the value of optimal multi-intervention scheduling from the Value of
    EEG Information (VOI = PBVI_EEG - BlindPBVI).
    """

    def __init__(self, pomdp: AttentionPOMDP, n_belief_points: int = 101):
        blind_pomdp = AttentionPOMDP(
            pi=pomdp.pi.copy(),
            T_early=pomdp.T_early.copy(),
            T_late=pomdp.T_late.copy(),
            O=np.ones((2, 1), dtype=float),
            r_state=pomdp.r_state.copy(),
            rho=pomdp.rho,
            delta=pomdp.delta,
            cost=pomdp.cost,
            H=pomdp.H,
            early_cutoff=pomdp.early_cutoff,
            K_max=pomdp.K_max,
        )
        self.pomdp = blind_pomdp
        self.solver = PBVISolver(blind_pomdp, n_belief_points=n_belief_points).solve()

    def act(self, b_blind: np.ndarray, t: int, k: int, o=None) -> int:
        return self.solver.act(b_blind, t, k)


class OracleMDPPolicy:
    """Upper bound: exact finite-horizon MDP policy observing the true latent state z."""

    def __init__(self, pomdp: AttentionPOMDP):
        self.qmdp = QMDPSolver(pomdp).solve()
        self.Q = self.qmdp.Q
        self.K_max = pomdp.K_max

    def act_true_state(self, z: int, t: int, k: int) -> int:
        k_idx = min(k, self.K_max)
        return 1 if self.Q[t, k_idx, 1, z] > self.Q[t, k_idx, 0, z] + 1e-12 else 0


def tune_myopic_threshold(pomdp: AttentionPOMDP, n_episodes: int = 1000, seed: int = 0) -> MyopicEEGPolicy:
    """Choose the best log-LR threshold for the myopic EEG rule on the training POMDP."""
    log_lr = np.log(np.clip(pomdp.O[0], 1e-12, 1.0) / np.clip(pomdp.O[1], 1e-12, 1.0))
    # Candidate thresholds: never (-inf), each unique log_lr value, and always (+inf)
    uniq = np.sort(np.unique(log_lr))
    cands = [-np.inf] + list(uniq)
    best_th, best_val = -np.inf, -np.inf
    for th in cands:
        pol = MyopicEEGPolicy(pomdp.O, threshold=th)
        res = simulate_episodes(pomdp, pol, n_episodes=n_episodes, seed=seed, use_obs_only=True)
        if res["mean_net_hits"] > best_val:
            best_val = res["mean_net_hits"]
            best_th = th
    return MyopicEEGPolicy(pomdp.O, threshold=best_th)


# ---------------------------------------------------------------------------
# Vectorized / Fast Simulator
# ---------------------------------------------------------------------------
def simulate_episodes(env_pomdp: AttentionPOMDP, policy, n_episodes: int = 2000,
                      seed: int = 42, agent_pomdp: AttentionPOMDP | None = None,
                      use_obs_only: bool = False) -> dict:
    """Roll out a policy in `env_pomdp` (optionally updating belief with `agent_pomdp`)."""
    rng = np.random.default_rng(seed)
    ag = agent_pomdp if agent_pomdp is not None else env_pomdp
    H = env_pomdp.H
    D = env_pomdp.n_decisions

    # Precompute observation CDFs for fast vectorized sampling
    O_cdf = np.cumsum(env_pomdp.O, axis=1)
    O_cdf[:, -1] = 1.0

    # Initial state z_0 ~ env.pi
    z = (rng.random(n_episodes) >= env_pomdp.pi[0]).astype(int)  # 0=E, 1=L
    total_hits = env_pomdp.r_state[z].copy()
    total_int = np.zeros(n_episodes, dtype=int)
    int_times = np.zeros(D, dtype=float)

    # Initial observation o_0 ~ env.O[z_0]
    u = rng.random(n_episodes)
    o = (u[:, None] > O_cdf[z]).sum(axis=1)

    # Agent belief b_0 updated with o_0 (unless blind open-loop, which uses prior pi)
    if isinstance(policy, BlindPBVIPolicy):
        b = np.tile(ag.pi, (n_episodes, 1))
    else:
        b = ag.pi[None, :] * ag.O[:, o].T
        b /= b.sum(axis=1, keepdims=True)
    k = np.zeros(n_episodes, dtype=int)

    for t in range(D):
        # Choose actions for all episodes
        if isinstance(policy, NeverIntervenePolicy):
            a = np.zeros(n_episodes, dtype=int)
        elif isinstance(policy, FixedTimePolicy):
            a = np.full(n_episodes, 1 if t == policy.intervene_step else 0, dtype=int)
        elif isinstance(policy, MyopicEEGPolicy):
            a = (policy.log_lr[o] <= policy.threshold).astype(int)
        elif isinstance(policy, OracleMDPPolicy):
            k_idx = np.minimum(k, policy.K_max)
            q0 = policy.Q[t, k_idx, 0, z]
            q1 = policy.Q[t, k_idx, 1, z]
            a = (q1 > q0 + 1e-12).astype(int)
        elif isinstance(policy, QMDPSolver):
            k_idx = np.minimum(k, ag.K_max)
            q0 = np.einsum("ez,ez->e", b, policy.Q[t, k_idx, 0])
            q1 = np.einsum("ez,ez->e", b, policy.Q[t, k_idx, 1])
            a = (q1 > q0 + 1e-12).astype(int)
        elif isinstance(policy, BlindPBVIPolicy):
            a = np.empty(n_episodes, dtype=int)
            k_idx = np.minimum(k, ag.K_max)
            for kv in np.unique(k_idx):
                mask = (k_idx == kv)
                vals = b[mask] @ policy.solver.alphas[t][kv].T
                a[mask] = policy.solver.actions[t][kv][np.argmax(vals, axis=1)]
        elif isinstance(policy, PBVISolver):
            a = np.empty(n_episodes, dtype=int)
            k_idx = np.minimum(k, ag.K_max)
            for kv in np.unique(k_idx):
                mask = (k_idx == kv)
                vals = b[mask] @ policy.alphas[t][kv].T
                a[mask] = policy.actions[t][kv][np.argmax(vals, axis=1)]
        else:
            a = np.array([policy.act(b[i], t, int(k[i]), int(o[i])) for i in range(n_episodes)], dtype=int)

        total_int += a
        int_times[t] = a.mean()

        # Environment transition z -> z'
        T_cont = env_pomdp.T_early if t < env_pomdp.early_cutoff else env_pomdp.T_late
        p_to_E = np.where(z == 0, T_cont[0, 0], T_cont[1, 0])
        # Override L -> E when a == 1
        int_L = (a == 1) & (z == 1)
        if np.any(int_L):
            p_rec = np.clip(env_pomdp.rho * (env_pomdp.delta ** k[int_L]), T_cont[1, 0], 1.0)
            p_to_E[int_L] = p_rec

        z_next = (rng.random(n_episodes) >= p_to_E).astype(int)
        total_hits += env_pomdp.r_state[z_next]

        # Observation o_{t+1} ~ env.O[z_next]
        u = rng.random(n_episodes)
        o_next = (u[:, None] > O_cdf[z_next]).sum(axis=1)

        # Agent belief update using agent's model (if needed)
        if not use_obs_only and not isinstance(policy, OracleMDPPolicy):
            T_ag = ag.T_early if t < ag.early_cutoff else ag.T_late
            pE_from_E = T_ag[0, 0]
            pE_from_L = np.full(n_episodes, T_ag[1, 0], dtype=float)
            act1 = (a == 1)
            if np.any(act1):
                pE_from_L[act1] = np.clip(ag.rho * (ag.delta ** k[act1]), T_ag[1, 0], 1.0)
            bE_pred = b[:, 0] * pE_from_E + b[:, 1] * pE_from_L
            b_pred = np.column_stack([bE_pred, 1.0 - bE_pred])
            if isinstance(policy, BlindPBVIPolicy):
                b = b_pred
            else:
                unnorm = b_pred * ag.O[:, o_next].T
                b = unnorm / np.maximum(unnorm.sum(axis=1, keepdims=True), 1e-15)

        z = z_next
        o = o_next
        k = k + a

    net_hits = total_hits - env_pomdp.cost * total_int
    return {
        "mean_net_hits": float(net_hits.mean()),
        "se_net_hits": float(net_hits.std(ddof=1) / np.sqrt(n_episodes)),
        "mean_gross_hits": float(total_hits.mean()),
        "mean_interventions": float(total_int.mean()),
        "int_rate_by_t": int_times,
    }


def load_fitted_pomdp(obs_key: str = "raw_3pool_NB_3bin", cost: float = 2.0,
                      delta: float = 0.8, rho_override: float | None = None) -> AttentionPOMDP:
    hmm = json.loads((MODEL_DIR / "hmm_2state_params.json").read_text())
    obs_all = json.loads((MODEL_DIR / "obs_model_params.json").read_text())
    obs = obs_all[obs_key]
    O = np.array([obs["O_E"], obs["O_L"]], dtype=float)
    return AttentionPOMDP(
        pi=np.array(hmm["pi"], dtype=float),
        T_early=np.array(hmm["transitions"]["early_t1_15"], dtype=float),
        T_late=np.array(hmm["transitions"]["late_t16_40"], dtype=float),
        O=O,
        r_state=np.array(hmm["expected_hits_per_window"], dtype=float),
        rho=float(hmm["rho_L_to_E"] if rho_override is None else rho_override),
        delta=delta,
        cost=cost,
    )


def main():
    print("=== STAGE 4: POMDP SOLVER SANITY CHECK & POLICY STRUCTURE ===")
    for obs_key in ["raw_3pool_NB_3bin", "cal5_3pool_NB_3bin", "raw_mean_4bin"]:
        pomdp = load_fitted_pomdp(obs_key=obs_key, cost=5.0, delta=0.8)
        t0 = time.time()
        qmdp = QMDPSolver(pomdp).solve()
        t_q = time.time() - t0
        t0 = time.time()
        pbvi = PBVISolver(pomdp, n_belief_points=101).solve()
        t_p = time.time() - t0
        myopic = tune_myopic_threshold(pomdp, n_episodes=2000, seed=0)

        print(f"\n--- Observation model: {obs_key} (n_obs={pomdp.n_obs}, c={pomdp.cost}, rho={pomdp.rho:.3f}, delta={pomdp.delta}) ---")
        print(f"  Solve times: QMDP={t_q*1000:.1f} ms, PBVI={t_p*1000:.1f} ms")
        for name, pol, obs_only in [
            ("Never", NeverIntervenePolicy(), True),
            ("Fixed@60m", FixedTimePolicy(29), True),
            ("MyopicEEG", myopic, True),
            ("BlindPBVI", BlindPBVIPolicy(pomdp, n_belief_points=101), False),
            ("QMDP", qmdp, False),
            ("PBVI", pbvi, False),
            ("OracleMDP", OracleMDPPolicy(pomdp), True),
        ]:
            res = simulate_episodes(pomdp, pol, n_episodes=5000, seed=123, use_obs_only=obs_only)
            print(f"  {name:10s}: net_hits = {res['mean_net_hits']:6.2f} +- {res['se_net_hits']:.2f} "
                  f"| gross = {res['mean_gross_hits']:6.2f} | #int = {res['mean_interventions']:.2f}")

        # Show belief thresholds b*(E) for PBVI vs QMDP at k=0 and k=1 across time
        steps = [5, 10, 15, 20, 25, 30, 35, 37]
        print("  PBVI b*(E) thresholds (intervene if b(E) <= thr):")
        for kv in [0, 1, 2]:
            th_p = [round(pbvi.threshold_pE(s, kv), 2) for s in steps]
            th_q = [round(qmdp.threshold_pE(s, kv), 2) for s in steps]
            print(f"    k={kv} t={steps} -> PBVI: {th_p} | QMDP: {th_q}")


if __name__ == "__main__":
    main()
