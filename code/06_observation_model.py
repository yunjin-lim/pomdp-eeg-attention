"""
06_observation_model.py
-----------------------
Stage 3: Link per-window EEG theta ITPC observations to the HMM-inferred hidden
attention state z in {E, L} and estimate O(o | z) via MLE with a Dirichlet prior.

Evaluates:
  1. Separation of EEG features between Engaged (E) and Lapsed (L) windows
     (soft-posterior weighted paired tests across participants, ROC-AUC, MI).
  2. Calibration variants:
       - raw:         uncalibrated ITPC (no subject baseline needed)
       - cal_init5:   causal baseline-centered using participant's first 5 windows (10 min)
       - z_full:      within-participant z-scored across session (oracle calibration bound)
  3. Observation discretization & structure:
       - 1D composite (mean of MF, lPO, rPO) with K in {3, 4, 5} quantile bins
       - 3-pool Naive Bayes (MF, lPO, rPO each discretized into 3 bins -> 27 joint obs)
       - 3-pool Joint / full categorical (3 bins x 3 pools with Dirichlet smoothing)
  4. 21-fold LOPO held-out ROC-AUC & log-likelihood (bin edges and O(o|z) fit strictly
     on training participants).

Outputs (output/models/):
  obs_separation_tests.csv
  obs_model_comparison.csv
  obs_model_params.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "output" / "models"
POST_PATH = MODEL_DIR / "hmm_state_posteriors.csv"
POOLS = ["itpc_MF", "itpc_lPO", "itpc_rPO"]


def add_eeg_transforms(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["sub", "window"]).copy()
    df["itpc_mean"] = df[POOLS].mean(axis=1)

    # Strictly causal baseline-centered: at window t, subtract mean of windows 1..min(t, 5)
    # (zero lookahead during windows 1..4; locks to first-10-min calibration mean for t >= 5)
    for col in POOLS + ["itpc_mean"]:
        def _causal_cal5(s: pd.Series) -> pd.Series:
            vals = s.values.astype(float)
            out = np.empty_like(vals)
            for idx in range(len(vals)):
                ref_end = min(idx + 1, 5)
                out[idx] = vals[idx] - vals[:ref_end].mean()
            return pd.Series(out, index=s.index)

        df[f"cal5_{col}"] = df.groupby("sub", group_keys=False)[col].apply(_causal_cal5)

        # Oracle full-session within-subject z-score (upper bound, non-causal)
        df[f"zfull_{col}"] = df.groupby("sub")[col].transform(
            lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-8)
        )

    df["cal5_zpool_mean"] = df[[f"cal5_{c}" for c in POOLS]].mean(axis=1)
    df["zfull_pool_mean"] = df[[f"zfull_{c}" for c in POOLS]].mean(axis=1)
    return df


def fit_quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.quantile(values, qs)


def digitize_1d(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.digitize(values, edges, right=False)


def fit_obs_1d(obs_idx: np.ndarray, gamma: np.ndarray, n_bins: int, alpha: float = 1.0) -> np.ndarray:
    """Estimate O(o | z) of shape (n_states, n_bins) using soft HMM posteriors + Dirichlet prior."""
    n_states = gamma.shape[1]
    counts = np.full((n_states, n_bins), alpha, dtype=float)
    for z in range(n_states):
        np.add.at(counts[z], obs_idx, gamma[:, z])
    return counts / counts.sum(axis=1, keepdims=True)


def fit_obs_nb(obs_mat: np.ndarray, gamma: np.ndarray, n_bins: int, alpha: float = 1.0) -> np.ndarray:
    """Naive Bayes observation model over D features -> joint O(o | z) of shape (n_states, n_bins**D)."""
    n_states = gamma.shape[1]
    D = obs_mat.shape[1]
    marginals = [fit_obs_1d(obs_mat[:, d], gamma, n_bins, alpha=alpha) for d in range(D)]
    joint = np.ones((n_states, n_bins ** D), dtype=float)
    for idx in range(n_bins ** D):
        tmp = idx
        digits = []
        for _ in range(D):
            digits.append(tmp % n_bins)
            tmp //= n_bins
        digits = digits[::-1]
        for z in range(n_states):
            p = 1.0
            for d, b in enumerate(digits):
                p *= marginals[d][z, b]
            joint[z, idx] = p
    joint /= joint.sum(axis=1, keepdims=True)
    return joint


def encode_multi(obs_mat: np.ndarray, n_bins: int) -> np.ndarray:
    D = obs_mat.shape[1]
    code = np.zeros(len(obs_mat), dtype=int)
    for d in range(D):
        code = code * n_bins + obs_mat[:, d]
    return code


def mutual_information(O: np.ndarray, pz: np.ndarray) -> float:
    """Mutual information I(O; Z) in bits."""
    p_oz = O * pz[:, None]
    p_o = p_oz.sum(axis=0)
    mi = 0.0
    for z in range(O.shape[0]):
        for o in range(O.shape[1]):
            if p_oz[z, o] > 0 and p_o[o] > 0 and pz[z] > 0:
                mi += p_oz[z, o] * np.log2(p_oz[z, o] / (pz[z] * p_o[o]))
    return float(mi)


def eval_obs_lopo(df: pd.DataFrame, cols: list[str], n_bins: int, mode: str = "1d",
                  alpha: float = 1.0) -> dict:
    """21-fold LOPO evaluation of observation model O(o | z)."""
    subs = sorted(df["sub"].unique())
    gamma_all = df[["p_E_2state", "p_L_2state"]].values
    y_vit = (df["viterbi_2state"].values == 0).astype(int)  # 1 = Engaged

    heldout_ll = 0.0
    heldout_lr = np.zeros(len(df))
    heldout_pE = np.zeros(len(df))

    for s in subs:
        tr = (df["sub"] != s).values
        te = ~tr
        g_tr = gamma_all[tr]
        g_te = gamma_all[te]
        pz_tr = g_tr.mean(axis=0)

        if mode == "1d":
            c = cols[0]
            edges = fit_quantile_edges(df.loc[tr, c].values, n_bins)
            o_tr = digitize_1d(df.loc[tr, c].values, edges)
            o_te = digitize_1d(df.loc[te, c].values, edges)
            O = fit_obs_1d(o_tr, g_tr, n_bins, alpha=alpha)
        elif mode == "nb":
            edges_list = [fit_quantile_edges(df.loc[tr, c].values, n_bins) for c in cols]
            m_tr = np.column_stack([digitize_1d(df.loc[tr, c].values, e) for c, e in zip(cols, edges_list)])
            m_te = np.column_stack([digitize_1d(df.loc[te, c].values, e) for c, e in zip(cols, edges_list)])
            O = fit_obs_nb(m_tr, g_tr, n_bins, alpha=alpha)
            o_te = encode_multi(m_te, n_bins)
        elif mode == "joint":
            edges_list = [fit_quantile_edges(df.loc[tr, c].values, n_bins) for c in cols]
            m_tr = np.column_stack([digitize_1d(df.loc[tr, c].values, e) for c, e in zip(cols, edges_list)])
            m_te = np.column_stack([digitize_1d(df.loc[te, c].values, e) for c, e in zip(cols, edges_list)])
            o_tr = encode_multi(m_tr, n_bins)
            o_te = encode_multi(m_te, n_bins)
            O = fit_obs_1d(o_tr, g_tr, n_bins ** len(cols), alpha=alpha)
        else:
            raise ValueError(mode)

        # Held-out expected log-likelihood under soft HMM state labels
        p_o_given_E = O[0, o_te]
        p_o_given_L = O[1, o_te]
        heldout_ll += float(np.sum(g_te[:, 0] * np.log(p_o_given_E) + g_te[:, 1] * np.log(p_o_given_L)))
        heldout_lr[te] = np.log(p_o_given_E / p_o_given_L)
        post_E = (p_o_given_E * pz_tr[0]) / (p_o_given_E * pz_tr[0] + p_o_given_L * pz_tr[1])
        heldout_pE[te] = post_E

    # Fit full model for MI & inspection
    pz_full = gamma_all.mean(axis=0)
    if mode == "1d":
        edges = fit_quantile_edges(df[cols[0]].values, n_bins)
        o_all = digitize_1d(df[cols[0]].values, edges)
        O_full = fit_obs_1d(o_all, gamma_all, n_bins, alpha=alpha)
        edges_out = edges.tolist()
    else:
        edges_list = [fit_quantile_edges(df[c].values, n_bins) for c in cols]
        m_all = np.column_stack([digitize_1d(df[c].values, e) for c, e in zip(cols, edges_list)])
        if mode == "nb":
            O_full = fit_obs_nb(m_all, gamma_all, n_bins, alpha=alpha)
        else:
            O_full = fit_obs_1d(encode_multi(m_all, n_bins), gamma_all, n_bins ** len(cols), alpha=alpha)
        edges_out = [e.tolist() for e in edges_list]

    auc_pooled = float(roc_auc_score(y_vit, heldout_lr))
    # Mean within-subject LOPO AUC (only subjects visiting both states)
    sub_aucs = []
    for s in subs:
        idx = (df["sub"] == s).values
        if len(np.unique(y_vit[idx])) == 2:
            sub_aucs.append(roc_auc_score(y_vit[idx], heldout_lr[idx]))

    return {
        "n_obs": int(O_full.shape[1]),
        "MI_bits": round(mutual_information(O_full, pz_full), 5),
        "LOPO_auc_pooled": round(auc_pooled, 4),
        "LOPO_auc_within_sub": round(float(np.mean(sub_aucs)), 4),
        "LOPO_ll": round(heldout_ll, 2),
        "O_full": O_full,
        "edges": edges_out,
    }


def main():
    df = add_eeg_transforms(pd.read_csv(POST_PATH))

    # 1. Separation tests between HMM Engaged (E) and Lapsed (L) states
    print("=== STAGE 3A: EEG SEPARATION OF HMM ENGAGED (E) vs LAPSED (L) STATES ===")
    test_cols = [
        "itpc_MF", "itpc_lPO", "itpc_rPO", "itpc_mean",
        "cal5_itpc_MF", "cal5_itpc_lPO", "cal5_itpc_rPO", "cal5_itpc_mean",
        "zfull_itpc_MF", "zfull_itpc_lPO", "zfull_itpc_rPO", "zfull_pool_mean",
    ]
    sep_rows = []
    y_vit = (df["viterbi_2state"].values == 0).astype(int)
    for col in test_cols:
        # Soft-weighted E vs L mean within each subject (for subjects with >= 2 effective windows in each state)
        diffs = []
        for sub, g in df.groupby("sub"):
            wE = g["p_E_2state"].values
            wL = g["p_L_2state"].values
            if wE.sum() >= 2.0 and wL.sum() >= 2.0:
                mE = np.sum(wE * g[col].values) / wE.sum()
                mL = np.sum(wL * g[col].values) / wL.sum()
                diffs.append(mE - mL)
        diffs = np.array(diffs)
        t_res = stats.ttest_1samp(diffs, 0.0)
        w_res = stats.wilcoxon(diffs)
        auc_all = roc_auc_score(y_vit, df[col].values)
        sep_rows.append({
            "feature": col,
            "n_subs": len(diffs),
            "mean_E_minus_L": round(float(diffs.mean()), 4),
            "pos_frac": round(float((diffs > 0).mean()), 3),
            "t_stat": round(float(t_res.statistic), 2),
            "p_ttest": round(float(t_res.pvalue), 4),
            "p_wilcoxon": round(float(w_res.pvalue), 4),
            "pooled_AUC": round(float(auc_all), 4),
        })
    sep_df = pd.DataFrame(sep_rows)
    sep_df.to_csv(MODEL_DIR / "obs_separation_tests.csv", index=False)
    print(sep_df.to_string(index=False))

    # 2. Compare candidate discrete observation models O(o | z) via 21-fold LOPO CV
    print("\n=== STAGE 3B: DISCRETE OBSERVATION MODEL COMPARISON (21-fold LOPO, alpha=1.0) ===")
    candidates = [
        ("raw_mean_3bin",       ["itpc_mean"],                            3, "1d"),
        ("raw_mean_4bin",       ["itpc_mean"],                            4, "1d"),
        ("raw_mean_5bin",       ["itpc_mean"],                            5, "1d"),
        ("raw_3pool_NB_3bin",   ["itpc_MF", "itpc_lPO", "itpc_rPO"],      3, "nb"),
        ("cal5_mean_3bin",      ["cal5_itpc_mean"],                       3, "1d"),
        ("cal5_mean_4bin",      ["cal5_itpc_mean"],                       4, "1d"),
        ("cal5_mean_5bin",      ["cal5_itpc_mean"],                       5, "1d"),
        ("cal5_3pool_NB_3bin",  ["cal5_itpc_MF", "cal5_itpc_lPO", "cal5_itpc_rPO"], 3, "nb"),
        ("cal5_3pool_Joint_3bin", ["cal5_itpc_MF", "cal5_itpc_lPO", "cal5_itpc_rPO"], 3, "joint"),
        ("zfull_mean_3bin",     ["zfull_pool_mean"],                      3, "1d"),
        ("zfull_mean_4bin",     ["zfull_pool_mean"],                      4, "1d"),
        ("zfull_3pool_NB_3bin", ["zfull_itpc_MF", "zfull_itpc_lPO", "zfull_itpc_rPO"], 3, "nb"),
    ]

    comp_rows = []
    saved_models = {}
    for name, cols, nb, mode in candidates:
        res = eval_obs_lopo(df, cols, nb, mode=mode, alpha=1.0)
        comp_rows.append({
            "model": name,
            "mode": mode,
            "n_obs": res["n_obs"],
            "MI_bits": res["MI_bits"],
            "LOPO_auc_pooled": res["LOPO_auc_pooled"],
            "LOPO_auc_within_sub": res["LOPO_auc_within_sub"],
            "LOPO_ll": res["LOPO_ll"],
        })
        saved_models[name] = {
            "cols": cols,
            "n_bins": nb,
            "mode": mode,
            "alpha": 1.0,
            "edges": res["edges"],
            "O_E": res["O_full"][0].tolist(),
            "O_L": res["O_full"][1].tolist(),
            "MI_bits": res["MI_bits"],
            "LOPO_auc_pooled": res["LOPO_auc_pooled"],
            "LOPO_auc_within_sub": res["LOPO_auc_within_sub"],
        }

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(MODEL_DIR / "obs_model_comparison.csv", index=False)
    print(comp_df.to_string(index=False))

    # Inspect primary causal model (cal5_mean_4bin & cal5_3pool_NB_3bin) and zfull bound
    (MODEL_DIR / "obs_model_params.json").write_text(json.dumps(saved_models, indent=2))
    for key in ["cal5_mean_4bin", "cal5_3pool_NB_3bin", "zfull_mean_4bin", "zfull_3pool_NB_3bin"]:
        m = saved_models[key]
        print(f"\n[{key}]  MI={m['MI_bits']:.4f} bits | LOPO AUC pooled={m['LOPO_auc_pooled']:.4f}, within={m['LOPO_auc_within_sub']:.4f}")
        if len(m["O_E"]) <= 5:
            print(f"  O(o | E): {np.round(m['O_E'], 3)}")
            print(f"  O(o | L): {np.round(m['O_L'], 3)}")
            print(f"  LR E/L  : {np.round(np.array(m['O_E']) / np.array(m['O_L']), 3)}")


if __name__ == "__main__":
    main()
