"""
08_evaluate_cv.py
-----------------
Stage 5: Out-of-sample evaluation of QMDP and PBVI against the three baselines
(Never, Fixed@60m, MyopicEEG) in simulators built from held-out participants.

Two complementary held-out evaluation protocols (zero data leakage):
  1. 21-fold Leave-One-Participant-Out (LOPO) CV (parallelized across CPU cores):
       - Training fold (20 participants): fit HMM (pi, T_early, T_late, rho, p_hit),
         EEG bin edges, Dirichlet-smoothed O(o|z), tune MyopicEEG, solve QMDP & PBVI.
       - Held-out simulator (1 participant): estimate participant-specific
         (pi_i, T_early_i, T_late_i, rho_i, p_hit_i, O_i) from participant i's own
         40-window sequence via Empirical-Bayes MAP (weak prior so all states/cells
         are well-defined, never touching training labels for participant i's data).
       - Paired t-test & Wilcoxon across all 21 held-out participants.
  2. 3-fold Disjoint Group CV (7 held-out participants per fold):
       - Training fold (14 participants): fit agent POMDP & solve policies.
       - Held-out fold (7 participants): fit an independent, unregularized
         simulator purely on the 7 held-out participants.

Runs for both primary observation models:
  - raw_3pool_NB_3bin  (uncalibrated 3-pool Naive Bayes, highest MI)
  - cal5_3pool_NB_3bin (causal first-10-min baseline-calibrated 3-pool NB)

Outputs (output/results/):
  lopo_per_participant.csv
  lopo_summary.csv
  group3fold_per_fold.csv
  group3fold_summary.csv
"""
import importlib.util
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


hmm_mod = _load_mod("hmm_mod", "05_fit_hmm.py")
obs_mod = _load_mod("obs_mod", "06_observation_model.py")
pomdp_mod = _load_mod("pomdp_mod", "07_pomdp_solvers.py")


def fit_hmm_on_subset(df_sub: pd.DataFrame, n_restarts: int = 12, seed: int = 42):
    subs = sorted(df_sub["sub"].unique())
    Y = np.array([df_sub.loc[df_sub["sub"] == s, "hits"].values for s in subs], dtype=float)
    N = np.array([df_sub.loc[df_sub["sub"] == s, "n_target"].values for s in subs], dtype=float)
    regimes = hmm_mod.build_regimes(Y.shape[1], time_varying=True)
    hmm = hmm_mod.TimeVaryingBinomialHMM(n_states=2, n_regimes=3)
    hmm.fit(Y, N, regimes, n_restarts=n_restarts, seed=seed)
    gammas, _ = hmm.posteriors(Y, N, regimes)
    df_ord = pd.concat([df_sub[df_sub["sub"] == s].sort_values("window") for s in subs], ignore_index=True)
    return hmm, gammas.reshape(-1, 2), df_ord


def build_pomdp_from_hmm(hmm, gamma_flat: np.ndarray, df_ord: pd.DataFrame,
                         obs_cols: list[str], n_bins: int = 3, mode: str = "nb",
                         cost: float = 5.0, delta: float = 0.8, alpha_obs: float = 1.0,
                         edges_override=None):
    if edges_override is None:
        edges_list = [obs_mod.fit_quantile_edges(df_ord[c].values, n_bins) for c in obs_cols]
    else:
        edges_list = edges_override
    if mode == "1d":
        o_idx = obs_mod.digitize_1d(df_ord[obs_cols[0]].values, edges_list[0])
        O = obs_mod.fit_obs_1d(o_idx, gamma_flat, n_bins, alpha=alpha_obs)
    else:
        m_obs = np.column_stack([obs_mod.digitize_1d(df_ord[c].values, e) for c, e in zip(obs_cols, edges_list)])
        O = obs_mod.fit_obs_nb(m_obs, gamma_flat, n_bins, alpha=alpha_obs)
    pomdp = pomdp_mod.AttentionPOMDP(
        pi=hmm.pi.copy(),
        T_early=hmm.A[0].copy(),
        T_late=hmm.A[1].copy(),
        O=O,
        r_state=12.0 * hmm.p,
        rho=float(hmm.A[2, 1, 0]),
        delta=delta,
        cost=cost,
    )
    return pomdp, edges_list


def build_individual_simulator(df_i: pd.DataFrame, hmm_ref, obs_cols: list[str],
                               edges_list: list[np.ndarray], n_bins: int = 3,
                               mode: str = "nb", cost: float = 5.0, delta: float = 0.8,
                               prior_trans_strength: float = 4.0,
                               prior_obs_alpha: float = 2.0):
    """Build a held-out simulator for a single participant i via Empirical-Bayes MAP."""
    df_i = df_i.sort_values("window")
    y = df_i["hits"].values.astype(float)
    n = df_i["n_target"].values.astype(float)
    regimes = hmm_mod.build_regimes(len(y), time_varying=True)

    _, gamma, xi = hmm_ref._forward_backward(y, n, regimes)

    prior_w = 4.0
    num_p = (gamma * y[:, None]).sum(axis=0) + prior_w * (12.0 * hmm_ref.p)
    den_p = (gamma * n[:, None]).sum(axis=0) + prior_w * 12.0
    p_i = np.clip(num_p / den_p, 0.05, 0.98)
    if p_i[0] <= p_i[1]:
        p_i = hmm_ref.p.copy()

    A_i = np.zeros((3, 2, 2))
    for r in range(3):
        mask = (regimes == r)
        counts = xi[mask].sum(axis=0) if np.any(mask) else np.zeros((2, 2))
        strength = prior_trans_strength if r < 2 else 3.0
        post = counts + strength * hmm_ref.A[r]
        A_i[r] = post / post.sum(axis=1, keepdims=True)

    pi_i = gamma[0] + 2.0 * hmm_ref.pi
    pi_i /= pi_i.sum()

    if mode == "1d":
        o_idx = obs_mod.digitize_1d(df_i[obs_cols[0]].values, edges_list[0])
        O_i = obs_mod.fit_obs_1d(o_idx, gamma, n_bins, alpha=prior_obs_alpha)
    else:
        m_obs = np.column_stack([obs_mod.digitize_1d(df_i[c].values, e) for c, e in zip(obs_cols, edges_list)])
        O_i = obs_mod.fit_obs_nb(m_obs, gamma, n_bins, alpha=prior_obs_alpha)

    return pomdp_mod.AttentionPOMDP(
        pi=pi_i,
        T_early=A_i[0],
        T_late=A_i[1],
        O=O_i,
        r_state=12.0 * p_i,
        rho=float(A_i[2, 1, 0]),
        delta=delta,
        cost=cost,
    )


def evaluate_policies_in_env(env_pomdp, agent_pomdp, policies: dict,
                             n_episodes: int = 3000, seed: int = 0) -> dict:
    out = {}
    for name, (pol, obs_only) in policies.items():
        out[name] = pomdp_mod.simulate_episodes(
            env_pomdp, pol, n_episodes=n_episodes, seed=seed,
            agent_pomdp=agent_pomdp, use_obs_only=obs_only,
        )
    return out


def _eval_one_lopo_fold(idx: int, hold_sub: str, df: pd.DataFrame,
                        obs_configs: list[tuple[str, list[str], int, str]],
                        costs: list[float], delta: float, n_episodes: int) -> list[dict]:
    df_tr = df[df["sub"] != hold_sub]
    df_te = df[df["sub"] == hold_sub]

    # Fit training HMM once and reuse across observation models and costs
    hmm_tr, gamma_tr, df_tr_ord = fit_hmm_on_subset(df_tr, n_restarts=10, seed=100 + idx)

    rows = []
    for obs_name, obs_cols, n_bins, mode in obs_configs:
        for cost in costs:
            agent_pomdp, edges_tr = build_pomdp_from_hmm(
                hmm_tr, gamma_tr, df_tr_ord, obs_cols, n_bins=n_bins, mode=mode,
                cost=cost, delta=delta
            )
            qmdp = pomdp_mod.QMDPSolver(agent_pomdp).solve()
            pbvi = pomdp_mod.PBVISolver(agent_pomdp, n_belief_points=101).solve()
            myopic = pomdp_mod.tune_myopic_threshold(agent_pomdp, n_episodes=1500, seed=200 + idx)

            policies = {
                "Never": (pomdp_mod.NeverIntervenePolicy(), True),
                "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
                "MyopicEEG": (myopic, True),
                "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(agent_pomdp, n_belief_points=101), False),
                "QMDP": (qmdp, False),
                "PBVI": (pbvi, False),
                "OracleMDP": (pomdp_mod.OracleMDPPolicy(agent_pomdp), True),
            }

            env_i = build_individual_simulator(
                df_te, hmm_tr, obs_cols, edges_tr, n_bins=n_bins, mode=mode,
                cost=cost, delta=delta
            )
            res = evaluate_policies_in_env(env_i, agent_pomdp, policies, n_episodes=n_episodes, seed=1000 + idx)
            for pol_name, r in res.items():
                rows.append({
                    "obs_model": obs_name,
                    "cost": cost,
                    "sub": hold_sub,
                    "policy": pol_name,
                    "net_hits": r["mean_net_hits"],
                    "gross_hits": r["mean_gross_hits"],
                    "n_interventions": r["mean_interventions"],
                })
    return rows


def _eval_one_group_fold(f_idx: int, test_subs: list[str], df: pd.DataFrame,
                         obs_configs: list[tuple[str, list[str], int, str]],
                         costs: list[float], delta: float, n_episodes: int) -> list[dict]:
    df_tr = df[~df["sub"].isin(test_subs)]
    df_te = df[df["sub"].isin(test_subs)]

    hmm_tr, gamma_tr, df_tr_ord = fit_hmm_on_subset(df_tr, n_restarts=15, seed=300 + f_idx)
    hmm_te, gamma_te, df_te_ord = fit_hmm_on_subset(df_te, n_restarts=15, seed=400 + f_idx)

    rows = []
    for obs_name, obs_cols, n_bins, mode in obs_configs:
        for cost in costs:
            agent_pomdp, edges_tr = build_pomdp_from_hmm(
                hmm_tr, gamma_tr, df_tr_ord, obs_cols, n_bins=n_bins, mode=mode,
                cost=cost, delta=delta
            )
            env_pomdp, _ = build_pomdp_from_hmm(
                hmm_te, gamma_te, df_te_ord, obs_cols, n_bins=n_bins, mode=mode,
                cost=cost, delta=delta, edges_override=edges_tr,
            )
            qmdp = pomdp_mod.QMDPSolver(agent_pomdp).solve()
            pbvi = pomdp_mod.PBVISolver(agent_pomdp, n_belief_points=101).solve()
            myopic = pomdp_mod.tune_myopic_threshold(agent_pomdp, n_episodes=1500, seed=500 + f_idx)

            policies = {
                "Never": (pomdp_mod.NeverIntervenePolicy(), True),
                "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
                "MyopicEEG": (myopic, True),
                "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(agent_pomdp, n_belief_points=101), False),
                "QMDP": (qmdp, False),
                "PBVI": (pbvi, False),
                "OracleMDP": (pomdp_mod.OracleMDPPolicy(agent_pomdp), True),
            }
            res = evaluate_policies_in_env(env_pomdp, agent_pomdp, policies, n_episodes=n_episodes, seed=2000 + f_idx)
            for pol_name, r in res.items():
                rows.append({
                    "obs_model": obs_name,
                    "cost": cost,
                    "fold": f_idx + 1,
                    "policy": pol_name,
                    "net_hits": r["mean_net_hits"],
                    "gross_hits": r["mean_gross_hits"],
                    "n_interventions": r["mean_interventions"],
                })
    return rows


def summarize_lopo(res_df: pd.DataFrame) -> pd.DataFrame:
    order = ["Never", "Fixed@60m", "MyopicEEG", "BlindPBVI", "QMDP", "PBVI", "OracleMDP"]
    summary_rows = []
    for (obs_name, cost), g in res_df.groupby(["obs_model", "cost"]):
        piv = g.pivot(index="sub", columns="policy", values="net_hits")
        piv_int = g.pivot(index="sub", columns="policy", values="n_interventions")
        piv_gr = g.pivot(index="sub", columns="policy", values="gross_hits")

        print(f"\n=== 21-FOLD LOPO HELD-OUT [{obs_name} | c={cost}, delta=0.8] ===", flush=True)
        for pol in order:
            diff_pbvi = piv["PBVI"] - piv[pol]
            if pol == "PBVI":
                p_t, p_w, wins = np.nan, np.nan, np.nan
            else:
                p_t = float(stats.ttest_rel(piv["PBVI"], piv[pol]).pvalue)
                p_w = float(stats.wilcoxon(diff_pbvi).pvalue)
                wins = int((diff_pbvi > 0).sum())
            summary_rows.append({
                "obs_model": obs_name,
                "cost": cost,
                "policy": pol,
                "mean_net_hits": round(float(piv[pol].mean()), 2),
                "sd_across_subs": round(float(piv[pol].std(ddof=1)), 2),
                "mean_gross_hits": round(float(piv_gr[pol].mean()), 2),
                "mean_interventions": round(float(piv_int[pol].mean()), 2),
                "PBVI_gain": round(float(diff_pbvi.mean()), 2),
                "PBVI_wins_of_21": wins,
                "p_paired_t": None if np.isnan(p_t) else round(p_t, 5),
                "p_wilcoxon": None if np.isnan(p_w) else round(p_w, 5),
            })
        sub_rows = [r for r in summary_rows if r["obs_model"] == obs_name and r["cost"] == cost]
        print(pd.DataFrame(sub_rows).to_string(index=False), flush=True)
    return pd.DataFrame(summary_rows)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = obs_mod.add_eeg_transforms(pd.read_csv(DATA_PATH))
    subs = sorted(df["sub"].unique())

    obs_configs = [
        ("raw_3pool_NB_3bin", ["itpc_MF", "itpc_lPO", "itpc_rPO"], 3, "nb"),
        ("cal5_3pool_NB_3bin", ["cal5_itpc_MF", "cal5_itpc_lPO", "cal5_itpc_rPO"], 3, "nb"),
        ("cal5_mean_4bin", ["cal5_itpc_mean"], 4, "1d"),
    ]
    costs = [2.5, 5.0]

    print("Running 21-fold LOPO CV in parallel (n_jobs=8)...", flush=True)
    lopo_chunks = Parallel(n_jobs=8)(
        delayed(_eval_one_lopo_fold)(i, s, df, obs_configs, costs, 0.8, 3000)
        for i, s in enumerate(subs)
    )
    lopo_all = pd.DataFrame([r for chunk in lopo_chunks for r in chunk])
    lopo_all.to_csv(OUT_DIR / "lopo_per_participant.csv", index=False)
    lopo_sum = summarize_lopo(lopo_all)
    lopo_sum.to_csv(OUT_DIR / "lopo_summary.csv", index=False)

    print("\nRunning 3-fold Disjoint Group CV in parallel (n_jobs=3)...", flush=True)
    folds = [subs[f::3] for f in range(3)]
    grp_chunks = Parallel(n_jobs=3)(
        delayed(_eval_one_group_fold)(f, test_subs, df, obs_configs, costs, 0.8, 5000)
        for f, test_subs in enumerate(folds)
    )
    grp_all = pd.DataFrame([r for chunk in grp_chunks for r in chunk])
    grp_agg = (
        grp_all.groupby(["obs_model", "cost", "policy"], sort=False)[["net_hits", "gross_hits", "n_interventions"]]
        .mean()
        .round(2)
        .reset_index()
    )
    grp_all.to_csv(OUT_DIR / "group3fold_per_fold.csv", index=False)
    grp_agg.to_csv(OUT_DIR / "group3fold_summary.csv", index=False)
    print("\n=== 3-FOLD DISJOINT GROUP HELD-OUT EVALUATION (14 train / 7 independent test) ===", flush=True)
    print(grp_agg.to_string(index=False), flush=True)
    print(f"\nCompleted Stage 5 in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
