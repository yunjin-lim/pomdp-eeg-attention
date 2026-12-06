"""
04_eeg_diagnostics.py
---------------------
Stage 1: Diagnostic gate on per-window EEG theta ITPC vs. behavioral hit rate.

Checks:
1. Within-participant correlation between 60-trial ITPC (MF, lPO, rPO, composite)
   and windowed hit rate (both raw and detrended by time-on-task).
2. Time-on-task decline and post-incentive boost in EEG ITPC (windows 1-15, 16-30,
   window 30 -> 31, block 6 -> 7).
3. Lag-1 autocorrelation of ITPC (proxy for signal-to-noise / temporal smoothness).
4. Comparison with coarsened 120-trial windows (averaged ITPC quick check).

Outputs:
    output/results/eeg_diagnostics_summary.csv
    output/results/eeg_diagnostics_per_sub.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "output" / "eeg_features" / "all_window_itpc.csv"
OUT_DIR = ROOT / "output" / "results"


def fisher_ttest(rs):
    rs = np.asarray(rs, dtype=float)
    rs = rs[np.isfinite(rs)]
    zs = np.arctanh(np.clip(rs, -0.999, 0.999))
    t = stats.ttest_1samp(zs, 0.0)
    w = stats.wilcoxon(rs)
    return {
        "n": len(rs),
        "mean_r": float(np.mean(rs)),
        "median_r": float(np.median(rs)),
        "pos_frac": float(np.mean(rs > 0)),
        "t_fisher": float(t.statistic),
        "p_fisher": float(t.pvalue),
        "p_wilcoxon": float(w.pvalue),
    }


def partial_corr_detrended(x, y, t):
    """Correlation of residuals of x and y after linear detrending on window t."""
    rx = x - np.polyval(np.polyfit(t, x, 1), t)
    ry = y - np.polyval(np.polyfit(t, y, 1), t)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH).sort_values(["sub", "window"]).reset_index(drop=True)

    # Composite ITPC: mean of the three pools (and within-subject z-scored composite)
    pools = ["itpc_MF", "itpc_lPO", "itpc_rPO"]
    df["itpc_mean"] = df[pools].mean(axis=1)
    for col in pools:
        df[f"z_{col}"] = df.groupby("sub")[col].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    df["itpc_zmean"] = df[[f"z_{c}" for c in pools]].mean(axis=1)

    features = ["itpc_MF", "itpc_lPO", "itpc_rPO", "itpc_mean", "itpc_zmean"]
    per_sub_rows = []
    for sub, g in df.groupby("sub"):
        g = g.sort_values("window")
        row = {
            "sub": sub,
            "n_cr_used": int(g["n_cr_used"].iloc[0]),
            "hit_rate_mean": float(g["hit_rate"].mean()),
            "hit_rate_sd": float(g["hit_rate"].std()),
        }
        t = g["window"].values.astype(float)
        hr = g["hit_rate"].values
        pre = g["window"].values <= 30

        for f in features:
            x = g[f].values
            row[f"r_{f}"] = float(np.corrcoef(x, hr)[0, 1])
            row[f"rho_{f}"] = float(stats.spearmanr(x, hr).statistic)
            row[f"r_detrend_{f}"] = partial_corr_detrended(x[pre], hr[pre], t[pre])
            row[f"autocorr1_{f}"] = float(np.corrcoef(x[:-1], x[1:])[0, 1])
            row[f"slope_pre_{f}"] = float(np.polyfit(t[pre], x[pre], 1)[0])
            row[f"jump_30_31_{f}"] = float(x[30] - x[29])  # window 31 - window 30
            row[f"jump_b6_b7_{f}"] = float(x[30:35].mean() - x[25:30].mean())

        # Coarsened 120-trial windows (20 windows per subject)
        g2 = g.copy()
        g2["win120"] = (g2["window"] - 1) // 2 + 1
        agg = g2.groupby("win120")[["hit_rate"] + features].mean()
        for f in features:
            row[f"r120_{f}"] = float(np.corrcoef(agg[f].values, agg["hit_rate"].values)[0, 1])

        per_sub_rows.append(row)

    per_sub = pd.DataFrame(per_sub_rows)
    per_sub.to_csv(OUT_DIR / "eeg_diagnostics_per_sub.csv", index=False)

    print("=== STAGE 1: EEG DIAGNOSTICS (60-trial windows, N=21 participants) ===")
    summary_rows = []
    for f in features:
        st_r = fisher_ttest(per_sub[f"r_{f}"])
        st_det = fisher_ttest(per_sub[f"r_detrend_{f}"])
        st_ac = fisher_ttest(per_sub[f"autocorr1_{f}"])
        st_r120 = fisher_ttest(per_sub[f"r120_{f}"])
        t_slope = stats.ttest_1samp(per_sub[f"slope_pre_{f}"], 0.0)
        t_j31 = stats.ttest_1samp(per_sub[f"jump_30_31_{f}"], 0.0)
        t_jb7 = stats.ttest_1samp(per_sub[f"jump_b6_b7_{f}"], 0.0)

        srow = {
            "feature": f,
            "mean_r_60": round(st_r["mean_r"], 4),
            "pos_frac_60": round(st_r["pos_frac"], 3),
            "p_r_60": round(st_r["p_fisher"], 4),
            "mean_r_detrend": round(st_det["mean_r"], 4),
            "p_detrend": round(st_det["p_fisher"], 4),
            "mean_autocorr1": round(st_ac["mean_r"], 4),
            "p_autocorr1": round(st_ac["p_fisher"], 4),
            "mean_r_120": round(st_r120["mean_r"], 4),
            "p_r_120": round(st_r120["p_fisher"], 4),
            "pre_slope_mean": round(float(per_sub[f"slope_pre_{f}"].mean()), 5),
            "p_slope": round(float(t_slope.pvalue), 4),
            "jump_30_31_mean": round(float(per_sub[f"jump_30_31_{f}"].mean()), 4),
            "p_jump_30_31": round(float(t_j31.pvalue), 4),
            "jump_b6_b7_mean": round(float(per_sub[f"jump_b6_b7_{f}"].mean()), 4),
            "p_jump_b6_b7": round(float(t_jb7.pvalue), 4),
        }
        summary_rows.append(srow)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "eeg_diagnostics_summary.csv", index=False)
    print(summary.to_string(index=False))

    # Also check pooled correlations after within-subject z-scoring hit_rate
    df["z_hr"] = df.groupby("sub")["hit_rate"].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    print("\n=== Pooled within-subject z-scored correlation with z(hit_rate) (N=840) ===")
    for f in features:
        z_f = df.groupby("sub")[f].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        r, p = stats.pearsonr(z_f, df["z_hr"])
        print(f"  {f:12s}: r = {r:+.4f}  (p = {p:.4e})")

    # Check high vs low hit-rate median split within each participant
    print("\n=== Within-subject high vs low hit-rate window separation (paired t-test, N=21) ===")
    for f in features:
        diffs = []
        for sub, g in df.groupby("sub"):
            med = g["hit_rate"].median()
            hi = g.loc[g["hit_rate"] > med, f].mean()
            lo = g.loc[g["hit_rate"] <= med, f].mean()
            diffs.append(hi - lo)
        diffs = np.array(diffs)
        t = stats.ttest_1samp(diffs, 0.0)
        print(f"  {f:12s}: mean(hi - lo) = {diffs.mean():+.4f}  t = {t.statistic:+.2f}  p = {t.pvalue:.4f}  pos = {(diffs > 0).sum()}/21")


if __name__ == "__main__":
    main()
