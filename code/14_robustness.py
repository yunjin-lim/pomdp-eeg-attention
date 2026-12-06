"""
14_robustness.py
----------------
Pre-specified robustness checks from ANALYSIS_PLAN.md §3, on the same R = 100
repeated splits (same seeds) as 13_repeated_splits.py.

  3.1 Wrong delta: agent plans with delta = 0.8; test environment uses
      delta in {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}.
  3.2 Wrong rho:   agent keeps its fitted rho; only the environment's rho is set
      to {0.30, 0.45, 0.60, 0.75, 0.90}.
  3.3 Cost sweep:  c in {1, 2, 2.5, 3, 4, 5, 6, 8} for agent and environment
      (delta = 0.8, fitted rho).

For every condition: C1 = PBVI - Never, C2 = PBVI - BlindPBVI, and PBVI minus the
best baseline, where the baseline set is {Never, Fixed@60m, MyopicEEG, BlindPBVI}
and "best" = highest mean net hits across splits in that condition.
Statistics: Nadeau & Bengio corrected resampled t-test (no multiplicity correction;
these are robustness checks, not primary tests).

Outputs (output/results/):
  robustness_per_split.csv
  robustness_contrasts.csv

Run:
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=4 python code/14_robustness.py
"""
import argparse
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "results"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Use 13's module instances so policy classes match simulate_episodes' isinstance checks.
rs = _load_mod("rs_mod", "13_repeated_splits.py")
eval_mod, obs_mod, pomdp_mod = rs.eval_mod, rs.obs_mod, rs.pomdp_mod

ENV_DELTAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ENV_RHOS = [0.30, 0.45, 0.60, 0.75, 0.90]
COSTS = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
BASELINES = ["Never", "Fixed@60m", "MyopicEEG", "BlindPBVI"]


def with_params(m, **kw):
    p = dict(pi=m.pi, T_early=m.T_early, T_late=m.T_late, O=m.O, r_state=m.r_state,
             rho=m.rho, delta=m.delta, cost=m.cost)
    p.update(kw)
    return pomdp_mod.AttentionPOMDP(**p)


def solve_policies(agent, r: int, c_idx: int, primary: bool) -> dict:
    # Primary cost uses exactly 13's Myopic seed so c = 2.5 reproduces 13 row for row.
    myo_seed = 300_000 + r if primary else 300_000 + r + 1000 * (c_idx + 1)
    return {
        "Never": (pomdp_mod.NeverIntervenePolicy(), True),
        "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
        "MyopicEEG": (pomdp_mod.tune_myopic_threshold(agent, n_episodes=1500, seed=myo_seed), True),
        "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(agent, n_belief_points=101), False),
        "QMDP": (pomdp_mod.QMDPSolver(agent).solve(), False),
        "PBVI": (pomdp_mod.PBVISolver(agent, n_belief_points=101).solve(), False),
    }


def run_split(r: int, df: pd.DataFrame, subs: list[str]) -> list[dict]:
    test_subs = rs.draw_split(subs, r)
    df_tr = df[~df["sub"].isin(test_subs)]
    df_te = df[df["sub"].isin(test_subs)]
    hmm_tr, g_tr, df_tr_ord = eval_mod.fit_hmm_on_subset(df_tr, n_restarts=15, seed=100_000 + r)
    hmm_te, g_te, df_te_ord = eval_mod.fit_hmm_on_subset(df_te, n_restarts=15, seed=200_000 + r)

    rows = []

    def record(check, value, env, agent, policies):
        res = eval_mod.evaluate_policies_in_env(env, agent, policies, n_episodes=rs.N_EPISODES,
                                                seed=400_000 + r)
        for p, out in res.items():
            rows.append({"split": r, "check": check, "value": value, "policy": p,
                         "env_rho": round(float(env.rho), 4),
                         "net_hits": out["mean_net_hits"],
                         "n_interventions": out["mean_interventions"]})

    for c_idx, cost in enumerate(COSTS):
        agent, edges = eval_mod.build_pomdp_from_hmm(
            hmm_tr, g_tr, df_tr_ord, rs.OBS_COLS, n_bins=rs.N_BINS, mode=rs.OBS_MODE,
            cost=cost, delta=rs.DELTA)
        env, _ = eval_mod.build_pomdp_from_hmm(
            hmm_te, g_te, df_te_ord, rs.OBS_COLS, n_bins=rs.N_BINS, mode=rs.OBS_MODE,
            cost=cost, delta=rs.DELTA, edges_override=edges)
        policies = solve_policies(agent, r, c_idx, primary=(cost == rs.COST))
        record("cost", cost, env, agent, policies)

        if cost == rs.COST:  # delta / rho checks at the primary cost; agent unchanged
            for d in ENV_DELTAS:
                record("env_delta", d, with_params(env, delta=d), agent, policies)
            for rho in ENV_RHOS:
                record("env_rho", rho, with_params(env, rho=rho), agent, policies)
    return rows


def summarize(per: pd.DataFrame, n_total: int) -> pd.DataFrame:
    out = []
    n_train = n_total - rs.N_TEST
    for (check, value), g in per.groupby(["check", "value"], sort=False):
        piv = g.pivot(index="split", columns="policy", values="net_hits")
        best = max(BASELINES, key=lambda b: piv[b].mean())
        for cid, a, b in [("C1", "PBVI", "Never"), ("C2", "PBVI", "BlindPBVI"),
                          ("vs_best", "PBVI", best)]:
            st = rs.corrected_ttest((piv[a] - piv[b]).values, n_train, rs.N_TEST)
            out.append({"check": check, "value": value, "id": cid, "contrast": f"{a} - {b}",
                        "n_splits": len(piv), **st})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("LOKY_MAX_CPU_COUNT", 4)))
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = obs_mod.add_eeg_transforms(pd.read_csv(rs.DATA_PATH))
    subs = sorted(df["sub"].unique())
    print(f"Robustness checks on {args.splits} splits, n_jobs={args.n_jobs} ...", flush=True)
    # Each split is deterministic given its seeds, so finished splits are cached and a
    # crashed run (intermittent joblib worker SIGSEGV on macOS) resumes with the rest.
    cache = OUT_DIR / "_cache_14_robustness"
    cache.mkdir(exist_ok=True)

    def run_cached(r):
        pd.DataFrame(run_split(r, df, subs)).to_csv(cache / f"split_{r:03d}.csv", index=False)

    for attempt in range(1, 11):
        todo = [r for r in range(args.splits) if not (cache / f"split_{r:03d}.csv").exists()]
        if not todo:
            break
        print(f"  attempt {attempt}: {len(todo)} splits to run", flush=True)
        try:
            Parallel(n_jobs=args.n_jobs)(delayed(run_cached)(r) for r in todo)
        except Exception as e:  # TerminatedWorkerError etc.; retry remaining splits
            print(f"  worker failure ({type(e).__name__}); retrying remaining splits", flush=True)
    files = [cache / f"split_{r:03d}.csv" for r in range(args.splits)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} splits still missing after retries: {missing[:5]}")
    per = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for f in cache.glob("split_*.csv"):  # clear cache so a later code change never reuses stale rows
        f.unlink()
    cache.rmdir()
    per.to_csv(OUT_DIR / "robustness_per_split.csv", index=False)
    con = summarize(per, len(subs))
    con.to_csv(OUT_DIR / "robustness_contrasts.csv", index=False)

    cols = ["value", "contrast", "mean", "ci95_low", "ci95_high", "p_corrected", "frac_positive"]
    for check in ["env_delta", "env_rho", "cost"]:
        print(f"\n=== {check} ===")
        print(con.loc[con["check"] == check, ["id"] + cols].round(3).to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
