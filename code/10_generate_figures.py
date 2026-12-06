"""
10_generate_figures.py
----------------------
Stage 6B: Generate publication-grade figures summarizing the entire CS238
EEG-POMDP workflow and results.

Outputs (OSF/output/figures/):
  fig1_hmm_and_eeg_trajectory.png  Group hit rate, HMM P(E), EEG ITPC + example PBVI belief rollout
  fig2_observation_model.png       EEG separation (E vs L), O(o|z) likelihoods, and LOPO AUC comparison
  fig3_policy_thresholds.png       PBVI vs QMDP belief thresholds b*(E; t, k) across time and k
  fig4_heldout_evaluation.png      21-fold LOPO & 3-fold Group held-out net hits + paired PBVI gains
  fig5_sensitivity_heatmaps.png    Out-of-sample heatmaps over (c, delta) and (c, rho)
"""
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cs238")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "output" / "models"
RES_DIR = ROOT / "output" / "results"
FIG_DIR = ROOT / "output" / "figures"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pomdp_mod = _load_mod("pomdp_mod", "07_pomdp_solvers.py")


def fig1_hmm_and_eeg_trajectory():
    post = pd.read_csv(MODEL_DIR / "hmm_state_posteriors.csv")
    post["itpc_mean"] = post[["itpc_MF", "itpc_lPO", "itpc_rPO"]].mean(axis=1)
    grp = post.groupby("window").agg(
        hit_rate=("hit_rate", "mean"),
        hit_se=("hit_rate", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        p_E=("p_E_2state", "mean"),
        p_E_se=("p_E_2state", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        itpc=("itpc_mean", "mean"),
        itpc_se=("itpc_mean", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
    ).reset_index()

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.2), sharex=True)
    w = grp["window"].values

    # Panel A: Group hit rate & HMM P(Engaged)
    ax = axes[0]
    ax.plot(w, grp["hit_rate"], color="#1f77b4", lw=2.2, label="Observed hit rate")
    ax.fill_between(w, grp["hit_rate"] - grp["hit_se"], grp["hit_rate"] + grp["hit_se"],
                    color="#1f77b4", alpha=0.18)
    ax.plot(w, grp["p_E"], color="#d62728", lw=2.2, ls="--", label="HMM posterior P(Engaged)")
    ax.fill_between(w, grp["p_E"] - grp["p_E_se"], grp["p_E"] + grp["p_E_se"],
                    color="#d62728", alpha=0.15)
    ax.axvline(15.5, color="gray", ls=":", lw=1.2, label="Early/late regime split (30 min)")
    ax.axvline(30.5, color="#2ca02c", ls="-.", lw=1.6, label="Incentive onset (60 min)")
    ax.set_ylabel("Probability / Rate")
    ax.set_ylim(0.15, 0.98)
    ax.set_title("A. Group Behavioral Hit Rate & 2-State HMM Posterior P(Engaged) (N = 21)")
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=9)

    # Panel B: Group mean theta ITPC
    ax = axes[1]
    ax.plot(w, grp["itpc"], color="#9467bd", lw=2.2, label="Mean theta ITPC (MF + lPO + rPO)")
    ax.fill_between(w, grp["itpc"] - grp["itpc_se"], grp["itpc"] + grp["itpc_se"],
                    color="#9467bd", alpha=0.20)
    ax.axvline(15.5, color="gray", ls=":", lw=1.2)
    ax.axvline(30.5, color="#2ca02c", ls="-.", lw=1.6)
    ax.set_ylabel("Theta ITPC")
    ax.set_title("B. Per-Window EEG Theta Inter-Trial Phase Clustering (60-Trial Windows)")
    ax.legend(loc="upper right", frameon=True, fontsize=9)

    # Panel C: Illustrative single simulated session under PBVI (c=2.5, delta=0.8)
    pomdp = pomdp_mod.load_fitted_pomdp("cal5_mean_4bin", cost=2.5, delta=0.8)
    pbvi = pomdp_mod.PBVISolver(pomdp, n_belief_points=101).solve()
    rng = np.random.default_rng(7)
    z = 0
    o_cdf = np.cumsum(pomdp.O, axis=1)
    o = int((rng.random() > o_cdf[z]).sum())
    b = pomdp.initial_belief_update(o)
    k = 0
    b_hist = [b[0]]
    z_hist = [1 - z]  # 1=E, 0=L
    int_steps = []
    for t in range(pomdp.n_decisions):
        a = pbvi.act(b, t, k)
        if a == 1:
            int_steps.append(t + 1.5)
        T = pomdp.transition_matrix(t, a, k)
        z = int(rng.random() >= T[z, 0])
        o = int((rng.random() > o_cdf[z]).sum())
        b = pomdp.belief_update(b, t, a, k, o)
        k += a
        b_hist.append(b[0])
        z_hist.append(1 - z)

    ax = axes[2]
    ax.step(w, z_hist, where="mid", color="#7f7f7f", lw=1.5, alpha=0.7, label="True latent state (1=E, 0=L)")
    ax.plot(w, b_hist, color="#ff7f0e", lw=2.2, label="POMDP belief b(Engaged) from EEG")
    for idx_i, ts in enumerate(int_steps):
        ax.axvline(ts, color="#2ca02c", ls="--", lw=1.6, label="PBVI intervention" if idx_i == 0 else None)
    ax.set_xlabel("60-Trial Window (t = 1..40, 2 min/window)")
    ax.set_ylabel("State / Belief")
    ax.set_ylim(-0.08, 1.08)
    ax.set_title("C. Example PBVI Belief-Tracking Rollout (cal5_mean_4bin, c = 2.5, δ = 0.8)")
    ax.legend(loc="lower left", frameon=True, ncol=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hmm_and_eeg_trajectory.png", dpi=300)
    plt.close(fig)


def fig2_observation_model():
    sep = pd.read_csv(MODEL_DIR / "obs_separation_tests.csv")
    comp = pd.read_csv(MODEL_DIR / "obs_model_comparison.csv")
    obs_params = json.loads((MODEL_DIR / "obs_model_params.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel A: Within-subject E - L separation for raw pools
    sub_sep = sep[sep["feature"].isin(["itpc_MF", "itpc_lPO", "itpc_rPO", "itpc_mean"])].copy()
    labels = ["MF", "lPO", "rPO", "Mean"]
    ax = axes[0]
    bars = ax.bar(labels, sub_sep["mean_E_minus_L"], color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"], width=0.58)
    for bar, (_, r) in zip(bars, sub_sep.iterrows()):
        p_txt = f"p={r['p_ttest']:.3f}" if r["p_ttest"] >= 0.001 else "p<.001"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0012, p_txt,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Mean ΔITPC (Engaged − Lapsed)")
    ax.set_ylim(0, 0.041)
    ax.set_title("A. EEG Separation of HMM States")

    # Panel B: cal5_mean_4bin O(o | E) vs O(o | L)
    m = obs_params["cal5_mean_4bin"]
    x = np.arange(4)
    w = 0.36
    ax = axes[1]
    ax.bar(x - w / 2, m["O_E"], width=w, label="O(o | Engaged)", color="#2a9d8f")
    ax.bar(x + w / 2, m["O_L"], width=w, label="O(o | Lapsed)", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"])
    ax.set_ylabel("Observation Probability")
    ax.set_ylim(0, 0.38)
    ax.set_title("B. Observation Model O(o | z) [cal5_mean_4bin]")
    ax.legend(frameon=True, fontsize=9)

    # Panel C: LOPO within-subject AUC comparison
    keep = ["raw_mean_4bin", "raw_3pool_NB_3bin", "cal5_mean_4bin", "cal5_3pool_NB_3bin",
            "cal5_3pool_Joint_3bin", "zfull_3pool_NB_3bin"]
    sub_c = comp[comp["model"].isin(keep)].copy()
    sub_c["short"] = sub_c["model"].replace({
        "raw_mean_4bin": "Raw 1D (4b)",
        "raw_3pool_NB_3bin": "Raw 3-Pool NB",
        "cal5_mean_4bin": "Cal5 1D (4b)",
        "cal5_3pool_NB_3bin": "Cal5 3-Pool NB",
        "cal5_3pool_Joint_3bin": "Cal5 Joint (27b)",
        "zfull_3pool_NB_3bin": "Z-Full NB (Oracle)",
    })
    ax = axes[2]
    y_pos = np.arange(len(sub_c))
    ax.barh(y_pos, sub_c["LOPO_auc_within_sub"], color="#4c72b0", height=0.58)
    ax.axvline(0.5, color="gray", ls="--", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub_c["short"])
    ax.set_xlim(0.48, 0.68)
    ax.set_xlabel("21-Fold LOPO Within-Subject ROC-AUC")
    ax.set_title("C. Out-of-Sample Observation Decoding")
    for i, v in enumerate(sub_c["LOPO_auc_within_sub"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_observation_model.png", dpi=300)
    plt.close(fig)


def fig3_policy_thresholds():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    ts = np.arange(39)
    windows = ts + 1  # decision after window t+1

    for ax, cost, title in [
        (axes[0], 2.5, "A. Moderate Intervention Cost (c = 2.5, δ = 0.8)"),
        (axes[1], 5.0, "B. High Intervention Cost (c = 5.0, δ = 0.8)"),
    ]:
        pomdp = pomdp_mod.load_fitted_pomdp("cal5_mean_4bin", cost=cost, delta=0.8)
        qmdp = pomdp_mod.QMDPSolver(pomdp).solve()
        pbvi = pomdp_mod.PBVISolver(pomdp, n_belief_points=101).solve()

        colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
        for kv, col in zip([0, 1, 2, 3], colors):
            th_p = [max(0.0, pbvi.threshold_pE(t, kv)) for t in ts]
            th_q = [max(0.0, qmdp.threshold_pE(t, kv)) for t in ts]
            ax.plot(windows, th_p, color=col, lw=2.2, label=f"PBVI (k={kv})")
            if kv in (0, 2):
                ax.plot(windows, th_q, color=col, lw=1.6, ls="--", alpha=0.8, label=f"QMDP (k={kv})")

        ax.axvline(15.5, color="gray", ls=":", lw=1.1)
        ax.set_xlabel("Decision Time Step (after window t)")
        ax.set_title(title)
        ax.set_ylim(-0.02, 0.72)
        ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8.5)

    axes[0].set_ylabel("Intervention Threshold b*(Engaged)\n(Intervene when b(E) ≤ threshold)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_policy_thresholds.png", dpi=300)
    plt.close(fig)


def fig4_heldout_evaluation():
    lopo = pd.read_csv(RES_DIR / "lopo_summary.csv")
    lopo_sub = pd.read_csv(RES_DIR / "lopo_per_participant.csv")
    grp = pd.read_csv(RES_DIR / "group3fold_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    pol_order = ["Never", "Fixed@60m", "MyopicEEG", "BlindPBVI", "QMDP", "PBVI", "OracleMDP"]
    palette = {
        "Never": "#999999", "Fixed@60m": "#56b4e9", "MyopicEEG": "#e69f00",
        "BlindPBVI": "#7f7f7f", "QMDP": "#009e73", "PBVI": "#d55e00", "OracleMDP": "#2b4c7e",
    }

    # Panel A: 21-fold LOPO at c=2.5 (cal5_mean_4bin)
    sub_l = lopo[(lopo["obs_model"] == "cal5_mean_4bin") & (lopo["cost"] == 2.5)].set_index("policy").loc[pol_order]
    ax = axes[0]
    bars = ax.bar(pol_order, sub_l["mean_net_hits"], color=[palette[p] for p in pol_order], width=0.62)
    ax.set_ylim(248, 277)
    ax.set_ylabel("Mean Net Hits (40-Window Session)")
    ax.set_title("A. 21-Fold LOPO Held-Out\n(Causal cal5_mean_4bin, c = 2.5)")
    ax.tick_params(axis="x", rotation=28)
    for b, v in zip(bars, sub_l["mean_net_hits"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)

    # Panel B: 3-Fold Disjoint Group CV at c=2.5 (cal5_mean_4bin) — shows VOI ladder
    sub_g = grp[(grp["obs_model"] == "cal5_mean_4bin") & (grp["cost"] == 2.5)].set_index("policy").loc[pol_order]
    ax = axes[1]
    bars = ax.bar(pol_order, sub_g["net_hits"], color=[palette[p] for p in pol_order], width=0.62)
    ax.set_ylim(248, 276)
    ax.set_ylabel("Mean Net Hits (7 Independent Test Subjects)")
    ax.set_title("B. 3-Fold Disjoint Group CV (VOI Ladder)\n(Causal cal5_mean_4bin, c = 2.5)")
    ax.tick_params(axis="x", rotation=28)
    for b, v in zip(bars, sub_g["net_hits"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)

    # Panel C: Paired per-participant gain (PBVI - baseline) in 21-fold LOPO (c=2.5, cal5_mean_4bin)
    piv = lopo_sub[(lopo_sub["obs_model"] == "cal5_mean_4bin") & (lopo_sub["cost"] == 2.5)].pivot(
        index="sub", columns="policy", values="net_hits"
    )
    diffs = pd.DataFrame({
        "vs Never": piv["PBVI"] - piv["Never"],
        "vs Fixed@60m": piv["PBVI"] - piv["Fixed@60m"],
        "vs MyopicEEG": piv["PBVI"] - piv["MyopicEEG"],
        "vs QMDP": piv["PBVI"] - piv["QMDP"],
    })
    ax = axes[2]
    sns.boxplot(data=diffs, ax=ax, color="#f4a582", width=0.48, fliersize=0)
    sns.stripplot(data=diffs, ax=ax, color="#b2182b", size=4.5, alpha=0.75)
    ax.axhline(0, color="black", ls="--", lw=1.1)
    ax.set_ylabel("PBVI Net-Hit Gain per Held-Out Subject")
    ax.set_title("C. Paired PBVI Gains Across 21 Subjects\n(Causal cal5_mean_4bin, c = 2.5)")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_heldout_evaluation.png", dpi=300)
    plt.close(fig)


def fig6_ablations_and_multifeat():
    sep = pd.read_csv(RES_DIR / "multifeat_separation_tests.csv")
    ab120 = pd.read_csv(RES_DIR / "ablation_120trial_group3fold.csv").set_index("policy")
    grp60 = pd.read_csv(RES_DIR / "group3fold_summary.csv")
    g60 = grp60[(grp60["obs_model"] == "cal5_mean_4bin") & (grp60["cost"] == 2.5)].set_index("policy")
    mf_grp = pd.read_csv(RES_DIR / "multifeat_group3fold_summary.csv").set_index("policy")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    # Panel A: Orthogonal EEG feature t-statistics (HMM Engaged vs Lapsed)
    keep = ["cal5_itpc_mean", "cal5_erp_N1_PO", "cal5_erp_P3_CP", "cal5_theta_pow_MF",
            "cal5_amp_var_PO", "cal5_alpha_pre_PO", "cal5_alpha_post_PO"]
    sub = sep[sep["feature"].isin(keep)].copy()
    sub["abs_t"] = sub["t_stat"].abs()
    sub = sub.sort_values("abs_t", ascending=True)
    name_map = {
        "cal5_itpc_mean": "Theta ITPC (Mean)",
        "cal5_erp_N1_PO": "Visual N1 (PO)*",
        "cal5_erp_P3_CP": "P300 (CP)",
        "cal5_theta_pow_MF": "Theta Power (MF)",
        "cal5_amp_var_PO": "ERP Trial SD (PO)",
        "cal5_alpha_pre_PO": "Pre-stim Alpha (PO)",
        "cal5_alpha_post_PO": "Post-stim Alpha (PO)",
    }
    ax = axes[0]
    cols_bar = ["#2a9d8f" if p < 0.06 else "#bdbdbd" for p in sub["p_ttest"]]
    ax.barh([name_map[f] for f in sub["feature"]], sub["abs_t"], color=cols_bar, height=0.58)
    ax.axvline(2.10, color="#d62728", ls="--", lw=1.2, label="p = 0.05 (df = 18)")
    ax.set_xlabel("|t|-statistic (HMM Engaged vs. Lapsed, N = 19 mixed subs)")
    ax.set_title("A. Orthogonal EEG Feature Separation (Causal cal5)")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(r["abs_t"] + 0.06, i, f"p={r['p_ttest']:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, 4.4)

    # Panel B: 3-Fold Group CV Comparison — 60-trial ITPC vs 120-trial ITPC vs 4-Feature NB
    ax = axes[1]
    pols = ["Fixed@60m", "BlindPBVI", "QMDP", "PBVI", "OracleMDP"]
    x = np.arange(len(pols))
    w = 0.25
    ax.bar(x - w, [g60.loc[p, "net_hits"] for p in pols], width=w, label="60-trial Theta ITPC (H=40)", color="#d55e00")
    ax.bar(x,     [ab120.loc[p, "net_hits"] for p in pols], width=w, label="120-trial Theta ITPC (H=20)", color="#56b4e9")
    ax.bar(x + w, [mf_grp.loc[p, "net_hits"] for p in pols], width=w, label="60-trial 4-Feat NB (ITPC+N1+P3+θ)", color="#009e73")
    ax.set_xticks(x)
    ax.set_xticklabels(pols, rotation=15)
    ax.set_ylim(255, 274)
    ax.set_ylabel("Mean Net Hits (3-Fold Disjoint Group CV, c = 2.5)")
    ax.set_title("B. Window-Size & Multi-Feature Ablations")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_ablations_and_multifeat.png", dpi=300)
    plt.close(fig)


def fig5_sensitivity_heatmaps():
    df_cd = pd.read_csv(RES_DIR / "sensitivity_c_delta.csv")
    df_cr = pd.read_csv(RES_DIR / "sensitivity_c_rho.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    p1 = df_cd.pivot(index="cost", columns="delta", values="PBVI_vs_best_baseline")
    sns.heatmap(p1, annot=True, fmt="+.1f", center=0, cmap="RdYlGn", ax=axes[0],
                cbar_kws={"label": "Net Hits"})
    axes[0].set_title("A. PBVI Gain Over Best Baseline\n(Cost c × Decay δ, ρ = 0.613)")
    axes[0].set_xlabel("Repetition Decay δ")
    axes[0].set_ylabel("Intervention Cost c (hits)")

    p2 = df_cd.pivot(index="cost", columns="delta", values="PBVI_vs_QMDP")
    sns.heatmap(p2, annot=True, fmt="+.1f", center=0, cmap="RdYlGn", ax=axes[1],
                cbar_kws={"label": "Net Hits"})
    axes[1].set_title("B. PBVI Gain Over QMDP\n(Cost c × Decay δ, ρ = 0.613)")
    axes[1].set_xlabel("Repetition Decay δ")
    axes[1].set_ylabel("")

    p3 = df_cr.pivot(index="cost", columns="rho", values="PBVI_vs_best_baseline")
    sns.heatmap(p3, annot=True, fmt="+.1f", center=0, cmap="RdYlGn", ax=axes[2],
                cbar_kws={"label": "Net Hits"})
    axes[2].set_title("C. PBVI Gain Over Best Baseline\n(Cost c × Efficacy ρ, δ = 0.8)")
    axes[2].set_xlabel("Base Efficacy ρ")
    axes[2].set_ylabel("")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_sensitivity_heatmaps.png", dpi=300)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_hmm_and_eeg_trajectory()
    fig2_observation_model()
    fig3_policy_thresholds()
    fig4_heldout_evaluation()
    fig5_sensitivity_heatmaps()
    fig6_ablations_and_multifeat()
    print(f"Saved 6 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
