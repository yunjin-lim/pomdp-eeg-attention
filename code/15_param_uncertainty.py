"""
15_param_uncertainty.py
-----------------------
Parameter-uncertainty evaluation from ANALYSIS_PLAN.md §4 (robustness, NOT a held-out test).

  * Agent: fit the 2-state time-varying HMM, bin edges and O(o|z) on all 21 participants
    (cal5_mean_4bin, c = 2.5, delta = 0.8); solve PBVI / QMDP, tune MyopicEEG, BlindPBVI,
    OracleMDP once.
  * Environments: B = 200 bootstrap resamples of participants (with replacement, rng seed
    20261202 + 50_000 + b). Duplicated participants get distinct ids so the HMM treats them as
    separate sequences. Fit an HMM on each resample and build the environment POMDP with the
    agent's bin edges.
  * Simulate every policy in every environment (3000 episodes, common random numbers).

Reports, across the B environments, the distribution (mean, median, 2.5-97.5 percentiles,
fraction > 0) of C1 = PBVI - Never, C2 = PBVI - BlindPBVI and the secondary contrasts.
These intervals describe sensitivity to parameter uncertainty in rho and the transition
rates; they are not confidence intervals for out-of-sample performance.

Outputs (output/results/):
  param_uncertainty_per_boot.csv
  param_uncertainty_summary.csv

Run:
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=4 python code/15_param_uncertainty.py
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
OUT_DIR = ROOT / "output" / "results"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rs = _load_mod("rs_mod", "13_repeated_splits.py")
eval_mod, obs_mod, pomdp_mod = rs.eval_mod, rs.obs_mod, rs.pomdp_mod

BOOT_SEED_BASE = rs.SEED_BASE + 50_000
CONTRASTS = [("C1", "PBVI", "Never"), ("C2", "PBVI", "BlindPBVI"),
             ("S1", "PBVI", "Fixed@60m"), ("S2", "PBVI", "MyopicEEG"),
             ("S3", "PBVI", "QMDP"), ("S4", "BlindPBVI", "Never")]

# Agent + policies are fit once per worker process (deterministic seeds), never pickled:
# simulate_episodes dispatches on isinstance(), which breaks for classes copied across processes.
_AGENT = None


def get_agent(df: pd.DataFrame):
    global _AGENT
    if _AGENT is None:
        hmm, g, df_ord = eval_mod.fit_hmm_on_subset(df, n_restarts=15, seed=500_000)
        agent, edges = eval_mod.build_pomdp_from_hmm(
            hmm, g, df_ord, rs.OBS_COLS, n_bins=rs.N_BINS, mode=rs.OBS_MODE,
            cost=rs.COST, delta=rs.DELTA)
        policies = {
            "Never": (pomdp_mod.NeverIntervenePolicy(), True),
            "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
            "MyopicEEG": (pomdp_mod.tune_myopic_threshold(agent, n_episodes=1500, seed=500_001), True),
            "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(agent, n_belief_points=101), False),
            "QMDP": (pomdp_mod.QMDPSolver(agent).solve(), False),
            "PBVI": (pomdp_mod.PBVISolver(agent, n_belief_points=101).solve(), False),
            "OracleMDP": (pomdp_mod.OracleMDPPolicy(agent), True),
        }
        _AGENT = (agent, edges, policies)
    return _AGENT


def bootstrap_df(df: pd.DataFrame, subs: list[str], b: int) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED_BASE + b)
    draw = rng.choice(subs, size=len(subs), replace=True)
    parts = []
    for j, s in enumerate(draw):
        part = df[df["sub"] == s].copy()
        part["sub"] = f"{s}_b{j:02d}"  # distinct id per draw so duplicates stay separate sequences
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def run_boot(b: int, df: pd.DataFrame, subs: list[str]) -> list[dict]:
    agent, edges, policies = get_agent(df)
    df_b = bootstrap_df(df, subs, b)
    hmm_b, g_b, df_b_ord = eval_mod.fit_hmm_on_subset(df_b, n_restarts=15, seed=600_000 + b)
    env, _ = eval_mod.build_pomdp_from_hmm(
        hmm_b, g_b, df_b_ord, rs.OBS_COLS, n_bins=rs.N_BINS, mode=rs.OBS_MODE,
        cost=rs.COST, delta=rs.DELTA, edges_override=edges)
    res = eval_mod.evaluate_policies_in_env(env, agent, policies, n_episodes=rs.N_EPISODES,
                                            seed=700_000 + b)
    n_unique = df_b["sub"].str.split("_b").str[0].nunique()
    return [{
        "boot": b, "n_unique_subs": n_unique,
        "agent_rho": round(float(agent.rho), 4), "env_rho": round(float(env.rho), 4),
        "env_pE": round(float(env.r_state[0] / 12.0), 4), "env_pL": round(float(env.r_state[1] / 12.0), 4),
        "env_EL_early": round(float(env.T_early[0, 1]), 4), "env_EL_late": round(float(env.T_late[0, 1]), 4),
        "policy": p, "net_hits": res[p]["mean_net_hits"],
        "n_interventions": res[p]["mean_interventions"],
    } for p in rs.POLICIES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("LOKY_MAX_CPU_COUNT", 4)))
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = obs_mod.add_eeg_transforms(pd.read_csv(rs.DATA_PATH))
    subs = sorted(df["sub"].unique())

    cache = OUT_DIR / "_cache_15_param_uncertainty"
    cache.mkdir(exist_ok=True)

    def run_cached(b):
        pd.DataFrame(run_boot(b, df, subs)).to_csv(cache / f"boot_{b:03d}.csv", index=False)

    print(f"Parameter-uncertainty evaluation: {args.boots} bootstrap environments, "
          f"n_jobs={args.n_jobs} ...", flush=True)
    for attempt in range(1, 11):
        todo = [b for b in range(args.boots) if not (cache / f"boot_{b:03d}.csv").exists()]
        if not todo:
            break
        print(f"  attempt {attempt}: {len(todo)} resamples to run", flush=True)
        try:
            Parallel(n_jobs=args.n_jobs)(delayed(run_cached)(b) for b in todo)
        except Exception as e:  # intermittent joblib worker SIGSEGV on macOS; retry the rest
            print(f"  worker failure ({type(e).__name__}); retrying remaining resamples", flush=True)
    files = [cache / f"boot_{b:03d}.csv" for b in range(args.boots)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} resamples still missing after retries: {missing[:5]}")
    per = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for f in cache.glob("boot_*.csv"):
        f.unlink()
    cache.rmdir()
    per.to_csv(OUT_DIR / "param_uncertainty_per_boot.csv", index=False)

    piv = per.pivot(index="boot", columns="policy", values="net_hits")
    env_rho = per.drop_duplicates("boot").set_index("boot")["env_rho"]
    rows = []
    for cid, a, b in CONTRASTS:
        d = piv[a] - piv[b]
        rho_s = stats.spearmanr(env_rho.loc[d.index], d)
        rows.append({"id": cid, "contrast": f"{a} - {b}", "n_envs": len(d),
                     "mean": d.mean(), "median": d.median(), "sd": d.std(ddof=1),
                     "pct2.5": d.quantile(0.025), "pct97.5": d.quantile(0.975),
                     "frac_positive": (d > 0).mean(),
                     "spearman_with_env_rho": rho_s.statistic, "spearman_p": rho_s.pvalue})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT_DIR / "param_uncertainty_summary.csv", index=False)

    envs = per.drop_duplicates("boot")
    print(f"\nAgent rho (all 21): {envs['agent_rho'].iloc[0]:.3f}")
    print("Environment parameters across resamples (median [2.5%, 97.5%]):")
    for c in ["env_rho", "env_pE", "env_pL", "env_EL_early", "env_EL_late"]:
        q = envs[c].quantile([0.5, 0.025, 0.975]).values
        print(f"  {c:13s} {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
    print("\n=== Mean net hits across environments ===")
    print(per.groupby("policy")[["net_hits", "n_interventions"]].mean().reindex(rs.POLICIES).round(2).to_string())
    print("\n=== Contrast distribution across environments (not a CI) ===")
    print(summ.round(3).to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
