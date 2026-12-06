"""
09_sensitivity.py
-----------------
Stage 6A: Parallel sensitivity analysis over intervention cost (c), base
intervention efficacy (rho), and repetition decay (delta) using 8 CPU cores.

Evaluates all 5 policies (Never, Fixed@60m, MyopicEEG, QMDP, PBVI) under
`cal5_mean_4bin` (primary causal observation model) across:
  1. (c, delta) grid: c in [1, 2, 2.5, 3, 4, 5, 6, 8, 10] x delta in [0.5, 0.7, 0.8, 0.9, 1.0]
     at empirical rho = 0.613.
  2. (c, rho) grid:   c in [1, 2, 2.5, 3, 4, 5, 6, 8]     x rho   in [0.30, 0.45, 0.613, 0.75, 0.90]
     at delta = 0.8.

Evaluated in 3-fold Disjoint Group Held-Out CV (14 train / 7 independent test),
so every grid point reflects genuine out-of-sample generalization!

Outputs (output/results/):
  sensitivity_c_delta.csv
  sensitivity_c_rho.csv
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "output" / "eeg_features" / "all_window_itpc.csv"
OUT_DIR = ROOT / "output" / "results"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_mod("eval_mod", "08_evaluate_cv.py")
obs_mod = eval_mod.obs_mod
pomdp_mod = eval_mod.pomdp_mod


def prefit_3fold_models(df: pd.DataFrame, obs_cols: list[str], n_bins: int = 4, mode: str = "1d"):
    """Fit the 3 disjoint train/test HMM + observation models once and reuse across the grid."""
    subs = sorted(df["sub"].unique())
    folds = [subs[f::3] for f in range(3)]
    fold_pairs = []
    for f_idx, test_subs in enumerate(folds):
        df_tr = df[~df["sub"].isin(test_subs)]
        df_te = df[df["sub"].isin(test_subs)]
        hmm_tr, g_tr, df_tr_ord = eval_mod.fit_hmm_on_subset(df_tr, n_restarts=15, seed=300 + f_idx)
        hmm_te, g_te, df_te_ord = eval_mod.fit_hmm_on_subset(df_te, n_restarts=15, seed=400 + f_idx)
        ag_base, edges_tr = eval_mod.build_pomdp_from_hmm(
            hmm_tr, g_tr, df_tr_ord, obs_cols, n_bins=n_bins, mode=mode, cost=2.5, delta=0.8
        )
        env_base, _ = eval_mod.build_pomdp_from_hmm(
            hmm_te, g_te, df_te_ord, obs_cols, n_bins=n_bins, mode=mode, cost=2.5, delta=0.8,
            edges_override=edges_tr,
        )
        fold_pairs.append((ag_base, env_base))
    return fold_pairs


def _eval_grid_point(fold_pairs, cost: float, delta: float,
                     rho_override: float | None = None, n_episodes: int = 3000) -> dict:
    pol_names = ["Never", "Fixed@60m", "MyopicEEG", "BlindPBVI", "QMDP", "PBVI", "OracleMDP"]
    net_acc = {p: [] for p in pol_names}
    int_acc = {p: [] for p in pol_names}

    for f_idx, (ag_base, env_base) in enumerate(fold_pairs):
        ag = pomdp_mod.AttentionPOMDP(
            pi=ag_base.pi, T_early=ag_base.T_early, T_late=ag_base.T_late,
            O=ag_base.O, r_state=ag_base.r_state,
            rho=ag_base.rho if rho_override is None else rho_override,
            delta=delta, cost=cost,
        )
        env = pomdp_mod.AttentionPOMDP(
            pi=env_base.pi, T_early=env_base.T_early, T_late=env_base.T_late,
            O=env_base.O, r_state=env_base.r_state,
            rho=env_base.rho if rho_override is None else rho_override,
            delta=delta, cost=cost,
        )
        qmdp = pomdp_mod.QMDPSolver(ag).solve()
        pbvi = pomdp_mod.PBVISolver(ag, n_belief_points=101).solve()
        blind = pomdp_mod.BlindPBVIPolicy(ag, n_belief_points=101)
        oracle = pomdp_mod.OracleMDPPolicy(ag)
        myopic = pomdp_mod.tune_myopic_threshold(ag, n_episodes=1000, seed=500 + f_idx)

        policies = {
            "Never": (pomdp_mod.NeverIntervenePolicy(), True),
            "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
            "MyopicEEG": (myopic, True),
            "BlindPBVI": (blind, False),
            "QMDP": (qmdp, False),
            "PBVI": (pbvi, False),
            "OracleMDP": (oracle, True),
        }
        res = eval_mod.evaluate_policies_in_env(env, ag, policies, n_episodes=n_episodes, seed=3000 + f_idx)
        for p in pol_names:
            net_acc[p].append(res[p]["mean_net_hits"])
            int_acc[p].append(res[p]["mean_interventions"])

    row = {
        "cost": cost,
        "delta": delta,
        "rho": round(float(np.mean([e.rho for _, e in fold_pairs])) if rho_override is None else rho_override, 3),
    }
    for p in pol_names:
        row[f"net_{p}"] = round(float(np.mean(net_acc[p])), 2)
        row[f"int_{p}"] = round(float(np.mean(int_acc[p])), 2)
    best_base = max(row["net_Never"], row["net_Fixed@60m"], row["net_MyopicEEG"])
    row["PBVI_vs_best_baseline"] = round(row["net_PBVI"] - best_base, 2)
    row["PBVI_vs_QMDP"] = round(row["net_PBVI"] - row["net_QMDP"], 2)
    row["VOI_PBVI_vs_Blind"] = round(row["net_PBVI"] - row["net_BlindPBVI"], 2)
    row["QMDP_vs_best_baseline"] = round(row["net_QMDP"] - best_base, 2)
    return row


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = obs_mod.add_eeg_transforms(pd.read_csv(DATA_PATH))
    print("Prefitting 3-fold disjoint train/test models (cal5_mean_4bin)...", flush=True)
    fold_pairs = prefit_3fold_models(df, ["cal5_itpc_mean"], n_bins=4, mode="1d")

    # Grid 1: (cost, delta) at empirical rho
    costs_1 = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    deltas_1 = [0.5, 0.7, 0.8, 0.9, 1.0]
    grid_1 = [(c, d) for c in costs_1 for d in deltas_1]
    print(f"Sweeping (c, delta): {len(grid_1)} points in parallel (n_jobs=8)...", flush=True)
    rows_1 = Parallel(n_jobs=8)(
        delayed(_eval_grid_point)(fold_pairs, c, d, None, 3000) for c, d in grid_1
    )
    df_cd = pd.DataFrame(rows_1)
    df_cd.to_csv(OUT_DIR / "sensitivity_c_delta.csv", index=False)

    # Grid 2: (cost, rho) at delta = 0.8
    costs_2 = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    rhos_2 = [0.30, 0.45, 0.613, 0.75, 0.90]
    grid_2 = [(c, r) for c in costs_2 for r in rhos_2]
    print(f"Sweeping (c, rho): {len(grid_2)} points in parallel (n_jobs=8)...", flush=True)
    rows_2 = Parallel(n_jobs=8)(
        delayed(_eval_grid_point)(fold_pairs, c, 0.8, r, 3000) for c, r in grid_2
    )
    df_cr = pd.DataFrame(rows_2)
    df_cr.to_csv(OUT_DIR / "sensitivity_c_rho.csv", index=False)

    print("\n=== PBVI Gain Over Best Baseline: (cost x delta) ===")
    print(df_cd.pivot(index="cost", columns="delta", values="PBVI_vs_best_baseline").to_string())
    print("\n=== PBVI Gain Over QMDP: (cost x delta) ===")
    print(df_cd.pivot(index="cost", columns="delta", values="PBVI_vs_QMDP").to_string())
    print("\n=== PBVI Gain Over Best Baseline: (cost x rho) at delta=0.8 ===")
    print(df_cr.pivot(index="cost", columns="rho", values="PBVI_vs_best_baseline").to_string())
    print(f"\nCompleted Stage 6A in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
