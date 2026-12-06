"""
12_ablation_and_multifeat.py
----------------------------
Evaluates two key extensions/ablations with strict out-of-sample CV and VOI
decomposition (BlindPBVI & OracleMDP):

Part A — 120-Trial Window Coarsening Ablation (H = 20, 24 targets/window):
  Directly tests Status Update §3's coarsening option using true phase-level
  equalized 120-trial theta ITPC (`all_window120_itpc.csv`).

Part B — Multi-Feature EEG Extension (H = 40, 60-trial windows):
  Tests 6 orthogonal EEG markers (alpha_pre_PO, alpha_post_PO, theta_pow_MF,
  erp_P3_CP, erp_N1_PO, amp_var_PO) alongside theta ITPC (MF, lPO, rPO) with
  strictly causal baseline centering (`cal5_*`), evaluates separation from HMM
  Engaged vs. Lapsed states, and compares discrete observation models:
    - theta_itpc_only (`cal5_mean_4bin`)
    - multifeat_logreg_4bin / 6bin (L2 logistic projection fit strictly on
      training folds -> discretized into 4/6 bins with Dirichlet smoothing)
    - multifeat_NB (3-bin Naive Bayes over top orthogonal markers)

Outputs (output/results/):
  multifeat_separation_tests.csv
  multifeat_obs_comparison.csv
  ablation_120trial_lopo.csv
  ablation_120trial_group3fold.csv
  multifeat_lopo_summary.csv
  multifeat_group3fold_summary.csv
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
EEG_DIR = ROOT / "output" / "eeg_features"
MODEL_DIR = ROOT / "output" / "models"
OUT_DIR = ROOT / "output" / "results"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_mod("eval_mod", "08_evaluate_cv.py")
hmm_mod = eval_mod.hmm_mod
obs_mod = eval_mod.obs_mod
pomdp_mod = eval_mod.pomdp_mod

RAW_FEATS = [
    "itpc_MF", "itpc_lPO", "itpc_rPO", "itpc_mean",
    "alpha_pre_PO", "alpha_post_PO", "theta_pow_MF",
    "erp_P3_CP", "erp_N1_PO", "amp_var_PO",
]


def add_causal_cal(df: pd.DataFrame, cols: list[str], k_cal: int = 5, win_col: str = "window") -> pd.DataFrame:
    df = df.sort_values(["sub", win_col]).copy()
    for col in cols:
        def _causal(s: pd.Series) -> pd.Series:
            vals = s.values.astype(float)
            out = np.empty_like(vals)
            for i in range(len(vals)):
                out[i] = vals[i] - vals[:min(i + 1, k_cal)].mean()
            return pd.Series(out, index=s.index)
        df[f"cal{k_cal}_{col}"] = df.groupby("sub", group_keys=False)[col].apply(_causal)
    return df


# ---------------------------------------------------------------------------
# Part A: 120-Trial Coarsening Ablation (H = 20, 24 targets/window)
# ---------------------------------------------------------------------------
def build_regimes_120() -> np.ndarray:
    """19 transitions for 20 windows of 120 trials (win120=1..20, incentive at 15->16)."""
    reg = np.zeros(19, dtype=int)
    reg[:8] = 0       # early: win 1..8 (~0-32 min)
    reg[8:14] = 1     # late: win 9..14
    reg[14] = 2       # intervene: win 15 -> 16 (60 min!)
    reg[15:] = 1      # post-incentive decay
    return reg


def run_ablation_120trial(cost: float = 2.5, delta: float = 0.8):
    print("\n=== PART A: TRUE PHASE-LEVEL 120-TRIAL ABLATION (H = 20, 24 targets/window) ===", flush=True)
    df120 = pd.read_csv(EEG_DIR / "all_window120_itpc.csv").sort_values(["sub", "win120"]).reset_index(drop=True)
    df120["itpc_mean"] = df120[["itpc_MF", "itpc_lPO", "itpc_rPO"]].mean(axis=1)
    df120 = add_causal_cal(df120, ["itpc_MF", "itpc_lPO", "itpc_rPO", "itpc_mean"], k_cal=3, win_col="win120")

    subs = sorted(df120["sub"].unique())
    Y = np.array([df120.loc[df120["sub"] == s, "hits"].values for s in subs], dtype=float)
    N = np.array([df120.loc[df120["sub"] == s, "n_target"].values for s in subs], dtype=float)
    regimes = build_regimes_120()

    hmm_full = hmm_mod.TimeVaryingBinomialHMM(n_states=2, n_regimes=3).fit(Y, N, regimes, n_restarts=25, seed=42)
    print(f"  120-trial 2-state HMM: p_hit = {np.round(hmm_full.p, 4)} -> E[hits] = {np.round(24*hmm_full.p, 2)}", flush=True)
    print(f"  T_early E->L={hmm_full.A[0,0,1]:.3f}, T_late E->L={hmm_full.A[1,0,1]:.3f}, rho(L->E)={hmm_full.A[2,1,0]:.3f}", flush=True)

    # Compute LOPO decoding AUC on cal3_itpc_mean (4 bins)
    gammas_full, _ = hmm_full.posteriors(Y, N, regimes)
    df120["p_E"] = gammas_full[:, :, 0].reshape(-1)
    df120["p_L"] = gammas_full[:, :, 1].reshape(-1)
    vit = np.concatenate([hmm_full.viterbi(Y[i], N[i], regimes) for i in range(len(subs))])
    df120["vit_E"] = (vit == 0).astype(int)

    # Check within-subject LOPO AUC for cal3_itpc_mean (4 bins)
    lr_te = np.zeros(len(df120))
    for s in subs:
        tr = (df120["sub"] != s).values
        te = ~tr
        edges = obs_mod.fit_quantile_edges(df120.loc[tr, "cal3_itpc_mean"].values, 4)
        O = obs_mod.fit_obs_1d(obs_mod.digitize_1d(df120.loc[tr, "cal3_itpc_mean"].values, edges),
                               df120.loc[tr, ["p_E", "p_L"]].values, 4, alpha=1.0)
        o_te = obs_mod.digitize_1d(df120.loc[te, "cal3_itpc_mean"].values, edges)
        lr_te[te] = np.log(O[0, o_te] / O[1, o_te])
    sub_aucs = [roc_auc_score(df120.loc[df120["sub"] == s, "vit_E"], lr_te[df120["sub"] == s])
                for s in subs if df120.loc[df120["sub"] == s, "vit_E"].nunique() == 2]
    edges_all = obs_mod.fit_quantile_edges(df120["cal3_itpc_mean"].values, 4)
    O_all = obs_mod.fit_obs_1d(obs_mod.digitize_1d(df120["cal3_itpc_mean"].values, edges_all),
                               df120[["p_E", "p_L"]].values, 4, alpha=1.0)
    mi_120 = obs_mod.mutual_information(O_all, df120[["p_E", "p_L"]].values.mean(axis=0))
    print(f"  120-trial cal3_mean_4bin: MI={mi_120:.4f} bits, within-subject LOPO AUC={np.mean(sub_aucs):.4f}", flush=True)

    def _fit_120(df_sub, edges_override=None, seed=42):
        ss = sorted(df_sub["sub"].unique())
        Ys = np.array([df_sub.loc[df_sub["sub"] == s, "hits"].values for s in ss], dtype=float)
        Ns = np.array([df_sub.loc[df_sub["sub"] == s, "n_target"].values for s in ss], dtype=float)
        hm = hmm_mod.TimeVaryingBinomialHMM(n_states=2, n_regimes=3).fit(Ys, Ns, regimes, n_restarts=12, seed=seed)
        gs, _ = hm.posteriors(Ys, Ns, regimes)
        d_ord = pd.concat([df_sub[df_sub["sub"] == s].sort_values("win120") for s in ss], ignore_index=True)
        edges = obs_mod.fit_quantile_edges(d_ord["cal3_itpc_mean"].values, 4) if edges_override is None else edges_override
        O = obs_mod.fit_obs_1d(obs_mod.digitize_1d(d_ord["cal3_itpc_mean"].values, edges), gs.reshape(-1, 2), 4, alpha=1.0)
        pom = pomdp_mod.AttentionPOMDP(
            pi=hm.pi.copy(), T_early=hm.A[0].copy(), T_late=hm.A[1].copy(),
            O=O, r_state=24.0 * hm.p, rho=float(hm.A[2, 1, 0]),
            delta=delta, cost=cost, H=20, early_cutoff=8, K_max=10,
        )
        return pom, hm, edges

    # 3-fold Disjoint Group CV (14 train / 7 independent test)
    folds = [subs[f::3] for f in range(3)]
    grp_rows = []
    for f_idx, test_subs in enumerate(folds):
        ag, _, edges_tr = _fit_120(df120[~df120["sub"].isin(test_subs)], seed=600 + f_idx)
        env, _, _ = _fit_120(df120[df120["sub"].isin(test_subs)], edges_override=edges_tr, seed=700 + f_idx)
        policies = {
            "Never": (pomdp_mod.NeverIntervenePolicy(), True),
            "Fixed@60m": (pomdp_mod.FixedTimePolicy(14), True),
            "MyopicEEG": (pomdp_mod.tune_myopic_threshold(ag, n_episodes=1500, seed=800 + f_idx), True),
            "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(ag, n_belief_points=101), False),
            "QMDP": (pomdp_mod.QMDPSolver(ag).solve(), False),
            "PBVI": (pomdp_mod.PBVISolver(ag, n_belief_points=101).solve(), False),
            "OracleMDP": (pomdp_mod.OracleMDPPolicy(ag), True),
        }
        res = eval_mod.evaluate_policies_in_env(env, ag, policies, n_episodes=5000, seed=4000 + f_idx)
        for pn, r in res.items():
            grp_rows.append({"horizon": 20, "cost": cost, "fold": f_idx + 1, "policy": pn,
                             "net_hits": r["mean_net_hits"], "gross_hits": r["mean_gross_hits"],
                             "n_interventions": r["mean_interventions"]})
    grp_df = pd.DataFrame(grp_rows)
    grp_sum = grp_df.groupby("policy", sort=False)[["net_hits", "gross_hits", "n_interventions"]].mean().round(2).reset_index()
    grp_sum.to_csv(OUT_DIR / "ablation_120trial_group3fold.csv", index=False)
    print(f"\n  120-Trial 3-Fold Disjoint Group CV (c={cost}, delta={delta}):", flush=True)
    print(grp_sum.to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# Part B: Multi-Feature EEG Extension on 60-Trial Windows (H = 40)
# ---------------------------------------------------------------------------
def fit_logreg_obs(df_tr: pd.DataFrame, gamma_tr: np.ndarray, feat_cols: list[str],
                   n_bins: int = 6, alpha_obs: float = 1.0, C: float = 0.25):
    """Fit L2 logistic projection on training folds -> 1D discrete O(o | z) with Dirichlet prior."""
    X_tr = df_tr[feat_cols].values.astype(float)
    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)

    # Soft-weighted binary logistic regression (duplicate rows with weights gamma_E and gamma_L)
    X_dup = np.vstack([Xs, Xs])
    y_dup = np.concatenate([np.ones(len(Xs)), np.zeros(len(Xs))])
    w_dup = np.concatenate([gamma_tr[:, 0], gamma_tr[:, 1]])
    clf = LogisticRegression(C=C, max_iter=500).fit(X_dup, y_dup, sample_weight=w_dup)

    scores_tr = clf.decision_function(Xs)
    edges = obs_mod.fit_quantile_edges(scores_tr, n_bins)
    o_tr = obs_mod.digitize_1d(scores_tr, edges)
    O = obs_mod.fit_obs_1d(o_tr, gamma_tr, n_bins, alpha=alpha_obs)
    return O, scaler, clf, edges


def transform_logreg_obs(df_any: pd.DataFrame, feat_cols: list[str], scaler, clf, edges) -> np.ndarray:
    scores = clf.decision_function(scaler.transform(df_any[feat_cols].values.astype(float)))
    return obs_mod.digitize_1d(scores, edges)


def run_multifeat_extension(cost: float = 2.5, delta: float = 0.8):
    print("\n=== PART B: MULTI-FEATURE EEG EXTENSION (60-trial windows, H = 40) ===", flush=True)
    df = pd.read_csv(EEG_DIR / "all_window_multifeat.csv").sort_values(["sub", "window"]).reset_index(drop=True)
    post = pd.read_csv(MODEL_DIR / "hmm_state_posteriors.csv")[["sub", "window", "p_E_2state", "p_L_2state", "viterbi_2state"]]
    df = df.merge(post, on=["sub", "window"])
    df["itpc_mean"] = df[["itpc_MF", "itpc_lPO", "itpc_rPO"]].mean(axis=1)
    df = add_causal_cal(df, RAW_FEATS, k_cal=5, win_col="window")

    # 1. Separation tests for all extended features (strictly causal cal5)
    sep_rows = []
    y_vit = (df["viterbi_2state"].values == 0).astype(int)
    for col in [f"cal5_{f}" for f in RAW_FEATS]:
        diffs = []
        for sub, g in df.groupby("sub"):
            wE, wL = g["p_E_2state"].values, g["p_L_2state"].values
            if wE.sum() >= 2.0 and wL.sum() >= 2.0:
                mE = np.sum(wE * g[col].values) / wE.sum()
                mL = np.sum(wL * g[col].values) / wL.sum()
                diffs.append(mE - mL)
        diffs = np.array(diffs)
        t_res = stats.ttest_1samp(diffs, 0.0)
        w_res = stats.wilcoxon(diffs)
        auc_raw = roc_auc_score(y_vit, df[col].values)
        auc_dir = max(auc_raw, 1.0 - auc_raw)
        sign = "+" if auc_raw >= 0.5 else "-"
        sep_rows.append({
            "feature": col,
            "mean_E_minus_L": round(float(diffs.mean()), 4),
            "t_stat": round(float(t_res.statistic), 2),
            "p_ttest": round(float(t_res.pvalue), 4),
            "p_wilcoxon": round(float(w_res.pvalue), 4),
            "dir": sign,
            "pooled_AUC": round(float(auc_dir), 4),
        })
    sep_df = pd.DataFrame(sep_rows)
    sep_df.to_csv(OUT_DIR / "multifeat_separation_tests.csv", index=False)
    print("\n  Strictly Causal Multi-Feature Separation (HMM Engaged vs Lapsed):", flush=True)
    print(sep_df.to_string(index=False), flush=True)

    # 2. LOPO Observation Decoding Comparison: Theta ITPC only vs Multi-Feature
    subs = sorted(df["sub"].unique())
    all_cal_feats = [
        "cal5_itpc_MF", "cal5_itpc_lPO", "cal5_itpc_rPO",
        "cal5_alpha_pre_PO", "cal5_alpha_post_PO", "cal5_theta_pow_MF",
        "cal5_erp_P3_CP", "cal5_erp_N1_PO", "cal5_amp_var_PO",
    ]
    pars_feats = ["cal5_itpc_mean", "cal5_erp_N1_PO", "cal5_erp_P3_CP", "cal5_theta_pow_MF"]
    gamma_all = df[["p_E_2state", "p_L_2state"]].values
    pz_all = gamma_all.mean(axis=0)

    obs_eval_rows = []
    for name, fcols, n_bins, kind in [
        ("itpc_only_cal5_4bin", ["cal5_itpc_mean"], 4, "1d"),
        ("parsimonious_4feat_NB_3bin", pars_feats, 3, "nb"),
        ("all9feat_cal5_logreg_4bin", all_cal_feats, 4, "logreg"),
        ("all9feat_cal5_logreg_6bin", all_cal_feats, 6, "logreg"),
    ]:
        lr_te = np.zeros(len(df))
        for s in subs:
            tr = (df["sub"] != s).values
            te = ~tr
            if kind == "1d":
                edges = obs_mod.fit_quantile_edges(df.loc[tr, fcols[0]].values, n_bins)
                O = obs_mod.fit_obs_1d(obs_mod.digitize_1d(df.loc[tr, fcols[0]].values, edges), gamma_all[tr], n_bins, alpha=1.0)
                o_te = obs_mod.digitize_1d(df.loc[te, fcols[0]].values, edges)
            elif kind == "nb":
                es = [obs_mod.fit_quantile_edges(df.loc[tr, c].values, n_bins) for c in fcols]
                m_tr = np.column_stack([obs_mod.digitize_1d(df.loc[tr, c].values, e) for c, e in zip(fcols, es)])
                m_te = np.column_stack([obs_mod.digitize_1d(df.loc[te, c].values, e) for c, e in zip(fcols, es)])
                O = obs_mod.fit_obs_nb(m_tr, gamma_all[tr], n_bins, alpha=1.0)
                o_te = obs_mod.encode_multi(m_te, n_bins)
            else:
                O, sc, clf, edges = fit_logreg_obs(df.loc[tr], gamma_all[tr], fcols, n_bins=n_bins, alpha_obs=1.0)
                o_te = transform_logreg_obs(df.loc[te], fcols, sc, clf, edges)
            lr_te[te] = np.log(O[0, o_te] / O[1, o_te])

        sub_aucs = [roc_auc_score(y_vit[df["sub"] == s], lr_te[df["sub"] == s])
                    for s in subs if len(np.unique(y_vit[df["sub"] == s])) == 2]
        if kind == "1d":
            edges_f = obs_mod.fit_quantile_edges(df[fcols[0]].values, n_bins)
            O_f = obs_mod.fit_obs_1d(obs_mod.digitize_1d(df[fcols[0]].values, edges_f), gamma_all, n_bins, alpha=1.0)
        elif kind == "nb":
            es = [obs_mod.fit_quantile_edges(df[c].values, n_bins) for c in fcols]
            m_all = np.column_stack([obs_mod.digitize_1d(df[c].values, e) for c, e in zip(fcols, es)])
            O_f = obs_mod.fit_obs_nb(m_all, gamma_all, n_bins, alpha=1.0)
        else:
            O_f, _, _, _ = fit_logreg_obs(df, gamma_all, fcols, n_bins=n_bins, alpha_obs=1.0)
        obs_eval_rows.append({
            "model": name,
            "n_obs": int(O_f.shape[1]),
            "MI_bits": round(obs_mod.mutual_information(O_f, pz_all), 5),
            "LOPO_auc_pooled": round(float(roc_auc_score(y_vit, lr_te)), 4),
            "LOPO_auc_within_sub": round(float(np.mean(sub_aucs)), 4),
        })
    obs_comp = pd.DataFrame(obs_eval_rows)
    obs_comp.to_csv(OUT_DIR / "multifeat_obs_comparison.csv", index=False)
    print("\n  Multi-Feature vs Theta-ITPC-Only LOPO Decoding:", flush=True)
    print(obs_comp.to_string(index=False), flush=True)

    # 3. Full POMDP Evaluation (21-fold LOPO & 3-fold Group CV) for parsimonious_4feat_NB_3bin
    def _eval_lopo_mf(idx: int, hold_sub: str):
        df_tr = df[df["sub"] != hold_sub]
        df_te = df[df["sub"] == hold_sub]
        hmm_tr, gamma_tr, df_tr_ord = eval_mod.fit_hmm_on_subset(df_tr, n_restarts=10, seed=100 + idx)
        ag, edges_tr = eval_mod.build_pomdp_from_hmm(
            hmm_tr, gamma_tr, df_tr_ord, pars_feats, n_bins=3, mode="nb", cost=cost, delta=delta
        )
        env_i = eval_mod.build_individual_simulator(
            df_te, hmm_tr, pars_feats, edges_tr, n_bins=3, mode="nb", cost=cost, delta=delta
        )
        policies = {
            "Never": (pomdp_mod.NeverIntervenePolicy(), True),
            "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
            "MyopicEEG": (pomdp_mod.tune_myopic_threshold(ag, n_episodes=1500, seed=200 + idx), True),
            "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(ag, n_belief_points=101), False),
            "QMDP": (pomdp_mod.QMDPSolver(ag).solve(), False),
            "PBVI": (pomdp_mod.PBVISolver(ag, n_belief_points=101).solve(), False),
            "OracleMDP": (pomdp_mod.OracleMDPPolicy(ag), True),
        }
        res = eval_mod.evaluate_policies_in_env(env_i, ag, policies, n_episodes=3000, seed=1000 + idx)
        return [{"sub": hold_sub, "policy": pn, "net_hits": r["mean_net_hits"],
                 "gross_hits": r["mean_gross_hits"], "n_interventions": r["mean_interventions"]}
                for pn, r in res.items()]

    print(f"\n  Running 21-fold LOPO for parsimonious_4feat_NB_3bin (c={cost}, delta={delta})...", flush=True)
    lopo_chunks = Parallel(n_jobs=8)(delayed(_eval_lopo_mf)(i, s) for i, s in enumerate(subs))
    lopo_df = pd.DataFrame([r for c in lopo_chunks for r in c])
    piv = lopo_df.pivot(index="sub", columns="policy", values="net_hits")
    piv_i = lopo_df.pivot(index="sub", columns="policy", values="n_interventions")
    order = ["Never", "Fixed@60m", "MyopicEEG", "BlindPBVI", "QMDP", "PBVI", "OracleMDP"]
    srows = []
    for p in order:
        diff = piv["PBVI"] - piv[p]
        p_t = np.nan if p == "PBVI" else float(stats.ttest_rel(piv["PBVI"], piv[p]).pvalue)
        p_w = np.nan if p == "PBVI" else float(stats.wilcoxon(diff).pvalue)
        srows.append({
            "policy": p,
            "mean_net_hits": round(float(piv[p].mean()), 2),
            "mean_interventions": round(float(piv_i[p].mean()), 2),
            "PBVI_gain": round(float(diff.mean()), 2),
            "PBVI_wins_of_21": None if p == "PBVI" else int((diff > 0).sum()),
            "p_paired_t": None if np.isnan(p_t) else round(p_t, 5),
            "p_wilcoxon": None if np.isnan(p_w) else round(p_w, 5),
        })
    lopo_sum = pd.DataFrame(srows)
    lopo_sum.to_csv(OUT_DIR / "multifeat_lopo_summary.csv", index=False)
    print(lopo_sum.to_string(index=False), flush=True)

    # 3-Fold Disjoint Group CV for parsimonious_4feat_NB_3bin
    folds = [subs[f::3] for f in range(3)]
    grp_rows = []
    for f_idx, test_subs in enumerate(folds):
        df_tr = df[~df["sub"].isin(test_subs)]
        df_te = df[df["sub"].isin(test_subs)]
        hmm_tr, g_tr, df_tr_ord = eval_mod.fit_hmm_on_subset(df_tr, n_restarts=15, seed=300 + f_idx)
        hmm_te, g_te, df_te_ord = eval_mod.fit_hmm_on_subset(df_te, n_restarts=15, seed=400 + f_idx)
        ag, edges_tr = eval_mod.build_pomdp_from_hmm(
            hmm_tr, g_tr, df_tr_ord, pars_feats, n_bins=3, mode="nb", cost=cost, delta=delta
        )
        env, _ = eval_mod.build_pomdp_from_hmm(
            hmm_te, g_te, df_te_ord, pars_feats, n_bins=3, mode="nb", cost=cost, delta=delta,
            edges_override=edges_tr,
        )
        policies = {
            "Never": (pomdp_mod.NeverIntervenePolicy(), True),
            "Fixed@60m": (pomdp_mod.FixedTimePolicy(29), True),
            "MyopicEEG": (pomdp_mod.tune_myopic_threshold(ag, n_episodes=1500, seed=500 + f_idx), True),
            "BlindPBVI": (pomdp_mod.BlindPBVIPolicy(ag, n_belief_points=101), False),
            "QMDP": (pomdp_mod.QMDPSolver(ag).solve(), False),
            "PBVI": (pomdp_mod.PBVISolver(ag, n_belief_points=101).solve(), False),
            "OracleMDP": (pomdp_mod.OracleMDPPolicy(ag), True),
        }
        res = eval_mod.evaluate_policies_in_env(env, ag, policies, n_episodes=5000, seed=2000 + f_idx)
        for pn, r in res.items():
            grp_rows.append({"fold": f_idx + 1, "policy": pn, "net_hits": r["mean_net_hits"],
                             "gross_hits": r["mean_gross_hits"], "n_interventions": r["mean_interventions"]})
    grp_sum = pd.DataFrame(grp_rows).groupby("policy", sort=False)[["net_hits", "gross_hits", "n_interventions"]].mean().round(2).reset_index()
    grp_sum.to_csv(OUT_DIR / "multifeat_group3fold_summary.csv", index=False)
    print(f"\n  Parsimonious 4-Feature NB 3-Fold Disjoint Group CV (c={cost}, delta={delta}):", flush=True)
    print(grp_sum.to_string(index=False), flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_ablation_120trial(cost=2.5, delta=0.8)
    run_multifeat_extension(cost=2.5, delta=0.8)
    print(f"\nCompleted Step 3 ablations & multi-feature evaluation in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
