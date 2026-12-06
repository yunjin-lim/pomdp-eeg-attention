"""
16_permutation_eeg.py
---------------------
EXPLORATORY (ANALYSIS_PLAN.md §5; not pre-specified). Permutation control for the in-sample
EEG gain found by 15_param_uncertainty.py (C2 = PBVI - BlindPBVI = +1.5).

Question: is that gain real EEG-state information (that fails to transfer to new people), or
just the optimism of fitting and evaluating O(o|z) on the same participants?

For each bootstrap index b (same B = 200 and same resampling seeds as 15):
  1. Shuffle `cal5_itpc_mean` across windows WITHIN each participant (seed 20261202 + 80_000 + b).
     This keeps every participant's EEG distribution but breaks any link to attention state.
  2. Agent: the HMM uses hits only, so it is unchanged; refit O(o|z) on the shuffled EEG and
     re-solve PBVI and QMDP (BlindPBVI ignores EEG).
  3. Environment: bootstrap resample b of the shuffled data (same participants as 15), fit the
     HMM and O, build the environment, simulate with the same seed as 15.
Because HMMs, resamples and simulation seeds match 15, each permuted C2 is paired with the
observed C2 of the same resample.

If the permuted C2 is about as large as the observed one, the in-sample gain is optimism
(overfitting). If it falls to ~0, the EEG carries state information within these participants,
and its absence in the held-out analyses (13, 14) reflects between-person differences.

Outputs (output/results/):
  permutation_eeg_per_boot.csv
  permutation_eeg_summary.csv

Run:
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=4 python code/16_permutation_eeg.py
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


pu = _load_mod("pu_mod", "15_param_uncertainty.py")
rs, eval_mod, pomdp_mod = pu.rs, pu.eval_mod, pu.pomdp_mod

PERM_SEED_BASE = rs.SEED_BASE + 80_000
POLS = ["Never", "BlindPBVI", "QMDP", "PBVI"]
_FULL_HMM = None  # agent HMM on all 21 participants; EEG-independent, fit once per worker


def full_hmm(df):
    global _FULL_HMM
    if _FULL_HMM is None:
        _FULL_HMM = eval_mod.fit_hmm_on_subset(df, n_restarts=15, seed=500_000)  # same seed as 15
    return _FULL_HMM


def shuffle_within(df: pd.DataFrame, b: int) -> pd.DataFrame:
    rng = np.random.default_rng(PERM_SEED_BASE + b)
    out = df.copy()
    for col in rs.OBS_COLS:
        for s, idx in out.groupby("sub").groups.items():
            vals = out.loc[idx, col].to_numpy()
            out.loc[idx, col] = rng.permutation(vals)
    return out


def run_boot(b: int, df: pd.DataFrame, subs: list[str]) -> list[dict]:
    hmm, g, _ = full_hmm(df)
    df_p = shuffle_within(df, b)
    # same row order fit_hmm_on_subset uses (sorted subs, windows ascending) so gammas line up
    df_p_ord = pd.concat([df_p[df_p["sub"] == s].sort_values("window") for s in sorted(subs)],
                         ignore_index=True)
    agent, edges = eval_mod.build_pomdp_from_hmm(
        hmm, g, df_p_ord, rs.OBS_COLS, n_bins=rs.N_BINS, mode=rs.OBS_MODE,
        cost=rs.COST, delta=rs.DELTA)
    policies = {
        "Never": (pomdp_mod.NeverIntervenePolicy(), True),
        "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(agent, n_belief_points=101), False),
        "QMDP": (pomdp_mod.QMDPSolver(agent).solve(), False),
        "PBVI": (pomdp_mod.PBVISolver(agent, n_belief_points=101).solve(), False),
    }
    df_b = pu.bootstrap_df(df_p, subs, b)  # same resample as 15 (same seed)
    hmm_b, g_b, df_b_ord = eval_mod.fit_hmm_on_subset(df_b, n_restarts=15, seed=600_000 + b)
    env, _ = eval_mod.build_pomdp_from_hmm(
        hmm_b, g_b, df_b_ord, rs.OBS_COLS, n_bins=rs.N_BINS, mode=rs.OBS_MODE,
        cost=rs.COST, delta=rs.DELTA, edges_override=edges)
    res = eval_mod.evaluate_policies_in_env(env, agent, policies, n_episodes=rs.N_EPISODES,
                                            seed=700_000 + b)
    sep = float(np.abs(np.log(np.clip(agent.O[0], 1e-12, 1) / np.clip(agent.O[1], 1e-12, 1))).max())
    return [{"boot": b, "env_rho": round(float(env.rho), 4), "agent_max_abs_loglr": round(sep, 4),
             "policy": p, "net_hits": res[p]["mean_net_hits"],
             "n_interventions": res[p]["mean_interventions"]} for p in POLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("LOKY_MAX_CPU_COUNT", 4)))
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pu.obs_mod.add_eeg_transforms(pd.read_csv(rs.DATA_PATH))
    subs = sorted(df["sub"].unique())

    cache = OUT_DIR / "_cache_16_permutation"
    cache.mkdir(exist_ok=True)

    def run_cached(b):
        pd.DataFrame(run_boot(b, df, subs)).to_csv(cache / f"boot_{b:03d}.csv", index=False)

    print(f"EEG permutation control: {args.boots} resamples, n_jobs={args.n_jobs} ...", flush=True)
    for attempt in range(1, 11):
        todo = [b for b in range(args.boots) if not (cache / f"boot_{b:03d}.csv").exists()]
        if not todo:
            break
        print(f"  attempt {attempt}: {len(todo)} resamples to run", flush=True)
        try:
            Parallel(n_jobs=args.n_jobs)(delayed(run_cached)(b) for b in todo)
        except Exception as e:
            print(f"  worker failure ({type(e).__name__}); retrying remaining resamples", flush=True)
    files = [cache / f"boot_{b:03d}.csv" for b in range(args.boots)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} resamples still missing after retries: {missing[:5]}")
    per = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for f in cache.glob("boot_*.csv"):
        f.unlink()
    cache.rmdir()
    per.to_csv(OUT_DIR / "permutation_eeg_per_boot.csv", index=False)

    perm = per.pivot(index="boot", columns="policy", values="net_hits")
    obs_all = pd.read_csv(OUT_DIR / "param_uncertainty_per_boot.csv")
    obs = obs_all.pivot(index="boot", columns="policy", values="net_hits").loc[perm.index]
    # sanity: EEG-independent pieces must match 15 exactly
    blind_diff = float((perm["BlindPBVI"] - obs["BlindPBVI"]).abs().max())
    never_diff = float((perm["Never"] - obs["Never"]).abs().max())

    c2_obs = obs["PBVI"] - obs["BlindPBVI"]
    c2_perm = perm["PBVI"] - perm["BlindPBVI"]
    gap = c2_obs - c2_perm
    rows = []
    for name, s in [("C2 observed EEG (from 15)", c2_obs), ("C2 shuffled EEG", c2_perm),
                    ("observed - shuffled (paired)", gap)]:
        rows.append({"quantity": name, "n": len(s), "mean": s.mean(), "median": s.median(),
                     "pct2.5": s.quantile(0.025), "pct97.5": s.quantile(0.975),
                     "frac_positive": (s > 0).mean()})
    # one-sided permutation-style p: how often shuffled C2 >= mean observed C2
    p_perm = float((c2_perm >= c2_obs.mean()).mean())
    summ = pd.DataFrame(rows)
    summ["p_shuffled_ge_observed_mean"] = [np.nan, p_perm, np.nan]
    summ.to_csv(OUT_DIR / "permutation_eeg_summary.csv", index=False)

    print(f"\nSanity (must be 0): max |BlindPBVI diff| = {blind_diff:.2e}, max |Never diff| = {never_diff:.2e}")
    print("\n=== C2 = PBVI - BlindPBVI, observed vs within-participant shuffled EEG ===")
    print(summ.round(3).to_string(index=False))
    print("\nMean interventions (shuffled):")
    print(per.groupby("policy")["n_interventions"].mean().reindex(POLS).round(2).to_string())
    print(f"\nCompleted in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
