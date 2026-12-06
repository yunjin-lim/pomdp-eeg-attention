"""
13_repeated_splits.py
---------------------
Primary analysis from ANALYSIS_PLAN.md §2: repeated random group splits.

For r = 0..R-1 (R = 100):
  * draw 7 test participants with numpy.random.default_rng(20261202 + r); 14 train
  * train: fit time-varying 2-state HMM (15 restarts), quantile edges, O(o|z) for
    `cal5_mean_4bin`; build agent POMDP (c = 2.5, delta = 0.8); solve PBVI / QMDP,
    tune MyopicEEG, build BlindPBVI and OracleMDP
  * test: fit an independent HMM on the 7 test participants only, build the
    environment POMDP with the training bin edges (same as 08 `_eval_one_group_fold`)
  * simulate every policy for 3000 episodes with one shared seed (common random numbers)

Contrasts are tested with the Nadeau & Bengio (2003) corrected resampled t-test
(variance x (1/R + n_test/n_train)); the two primary contrasts are Holm-adjusted.

Outputs (output/results/):
  repeated_splits_per_split.csv   one row per split x policy
  repeated_splits_contrasts.csv   contrast statistics (all splits, and excluding test rho < 0.05)

Run (limits BLAS threads / workers to avoid joblib segfaults on macOS):
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=4 python code/13_repeated_splits.py
"""
import argparse
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "output" / "eeg_features" / "all_window_itpc.csv"
OUT_DIR = ROOT / "output" / "results"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_mod("eval_mod", "08_evaluate_cv.py")
# Reuse 08's own module instances: simulate_episodes dispatches on isinstance(),
# so policy classes must come from the same loaded copy of 07.
obs_mod = eval_mod.obs_mod
pomdp_mod = eval_mod.pomdp_mod

# ---- Fixed settings (ANALYSIS_PLAN.md §1) ----
OBS_COLS = ["cal5_itpc_mean"]
N_BINS = 4
OBS_MODE = "1d"
COST = 2.5
DELTA = 0.8
N_TEST = 7
N_EPISODES = 3000
SEED_BASE = 20261202
LOW_RHO = 0.05

POLICIES = ["Never", "Fixed@60m", "MyopicEEG", "BlindPBVI", "QMDP", "PBVI", "OracleMDP"]
PRIMARY = [("C1", "PBVI", "Never"), ("C2", "PBVI", "BlindPBVI")]
SECONDARY = [("S1", "PBVI", "Fixed@60m"), ("S2", "PBVI", "MyopicEEG"),
             ("S3", "PBVI", "QMDP"), ("S4", "BlindPBVI", "Never")]


def draw_split(subs: list[str], r: int) -> list[str]:
    rng = np.random.default_rng(SEED_BASE + r)
    return sorted(rng.choice(subs, size=N_TEST, replace=False).tolist())


def run_split(r: int, df: pd.DataFrame, subs: list[str]) -> list[dict]:
    test_subs = draw_split(subs, r)
    df_tr = df[~df["sub"].isin(test_subs)]
    df_te = df[df["sub"].isin(test_subs)]

    hmm_tr, g_tr, df_tr_ord = eval_mod.fit_hmm_on_subset(df_tr, n_restarts=15, seed=100_000 + r)
    hmm_te, g_te, df_te_ord = eval_mod.fit_hmm_on_subset(df_te, n_restarts=15, seed=200_000 + r)

    agent, edges_tr = eval_mod.build_pomdp_from_hmm(
        hmm_tr, g_tr, df_tr_ord, OBS_COLS, n_bins=N_BINS, mode=OBS_MODE, cost=COST, delta=DELTA)
    env, _ = eval_mod.build_pomdp_from_hmm(
        hmm_te, g_te, df_te_ord, OBS_COLS, n_bins=N_BINS, mode=OBS_MODE, cost=COST, delta=DELTA,
        edges_override=edges_tr)

    policies = {
        "Never": (pomdp_mod.NeverIntervenePolicy(), True),
        "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
        "MyopicEEG": (pomdp_mod.tune_myopic_threshold(agent, n_episodes=1500, seed=300_000 + r), True),
        "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(agent, n_belief_points=101), False),
        "QMDP": (pomdp_mod.QMDPSolver(agent).solve(), False),
        "PBVI": (pomdp_mod.PBVISolver(agent, n_belief_points=101).solve(), False),
        "OracleMDP": (pomdp_mod.OracleMDPPolicy(agent), True),
    }
    res = eval_mod.evaluate_policies_in_env(env, agent, policies, n_episodes=N_EPISODES, seed=400_000 + r)

    return [{
        "split": r,
        "test_subs": " ".join(test_subs),
        "agent_rho": round(float(agent.rho), 4),
        "test_rho": round(float(env.rho), 4),
        "policy": p,
        "net_hits": res[p]["mean_net_hits"],
        "gross_hits": res[p]["mean_gross_hits"],
        "n_interventions": res[p]["mean_interventions"],
    } for p in POLICIES]


def corrected_ttest(d: np.ndarray, n_train: int, n_test: int) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test on per-split differences."""
    R = len(d)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    se = np.sqrt((1.0 / R + n_test / n_train) * var)
    t = mean / se if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(t), df=R - 1)) if se > 0 else np.nan
    q = stats.t.ppf(0.975, df=R - 1)
    return {"mean": mean, "sd_across_splits": float(np.sqrt(var)), "corrected_se": se,
            "ci95_low": mean - q * se, "ci95_high": mean + q * se, "t": t, "p_corrected": p,
            "pct2.5": float(np.percentile(d, 2.5)), "pct97.5": float(np.percentile(d, 97.5)),
            "frac_positive": float((d > 0).mean())}


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def summarize(per_split: pd.DataFrame, subset_name: str, n_total: int) -> list[dict]:
    piv = per_split.pivot(index="split", columns="policy", values="net_hits")
    n_train = n_total - N_TEST
    rows = []
    for kind, contrasts in (("primary", PRIMARY), ("secondary", SECONDARY)):
        block = []
        for cid, a, b in contrasts:
            st = corrected_ttest((piv[a] - piv[b]).values, n_train, N_TEST)
            block.append({"subset": subset_name, "n_splits": len(piv), "type": kind, "id": cid,
                          "contrast": f"{a} - {b}", **st})
        if kind == "primary":
            for row, ph in zip(block, holm([r["p_corrected"] for r in block])):
                row["p_holm"] = ph
        else:
            for row in block:
                row["p_holm"] = np.nan  # secondary: not corrected (ANALYSIS_PLAN.md §2)
        rows += block
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("LOKY_MAX_CPU_COUNT", 4)))
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = obs_mod.add_eeg_transforms(pd.read_csv(DATA_PATH))
    subs = sorted(df["sub"].unique())

    print(f"Running {args.splits} repeated splits ({len(subs) - N_TEST} train / {N_TEST} test), "
          f"n_jobs={args.n_jobs} ...", flush=True)
    chunks = Parallel(n_jobs=args.n_jobs)(delayed(run_split)(r, df, subs) for r in range(args.splits))
    per_split = pd.DataFrame([row for c in chunks for row in c])
    per_split.to_csv(OUT_DIR / "repeated_splits_per_split.csv", index=False)

    rows = summarize(per_split, "all_splits", len(subs))
    ok = per_split.loc[per_split["test_rho"] >= LOW_RHO, "split"].unique()
    n_low = args.splits - len(ok)
    if 0 < n_low < args.splits:
        rows += summarize(per_split[per_split["split"].isin(ok)], f"test_rho>={LOW_RHO}", len(subs))
    con = pd.DataFrame(rows)
    con.to_csv(OUT_DIR / "repeated_splits_contrasts.csv", index=False)

    means = per_split.groupby("policy")[["net_hits", "n_interventions"]].mean().reindex(POLICIES)
    print("\n=== Mean over splits ===")
    print(means.round(2).to_string())
    print(f"\nSplits with test rho < {LOW_RHO}: {n_low} of {args.splits}")
    cols = ["subset", "id", "contrast", "mean", "ci95_low", "ci95_high", "p_corrected", "p_holm",
            "frac_positive"]
    print("\n=== Contrasts (net hits; Nadeau-Bengio corrected) ===")
    print(con[cols].round(4).to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
