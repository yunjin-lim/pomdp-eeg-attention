"""
17_paper_figures.py
-------------------
Publication figures for the final paper. Reads saved results (13-16) and the full-data
model; writes PNG (300 dpi) and PDF to output/figures/paper/.

  fig1_task_behavior     task timeline: hit rate and theta ITPC per window, incentive marked
  fig2_pomdp_structure   decision network of the intervention POMDP
  fig3_schedule          what the planners do: P(lapsed) without intervention and
                         P(intervene) per window for Fixed@60m, BlindPBVI, PBVI, QMDP
  fig4_primary           per-split held-out contrasts with corrected 95% CIs (Table 1)
  fig5_robustness        C1 and C2 under wrong rho, wrong delta and cost sweep
  fig6_eeg_value         value of EEG (C2): held-out vs in-sample vs shuffled EEG

Run:
  OMP_NUM_THREADS=1 python code/17_paper_figures.py
"""
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "output" / "results"
OUT = ROOT / "output" / "figures" / "paper"

BLUE, GREY, DARK, LIGHT = "#2563eb", "#6b7280", "#111827", "#d1d5db"
RED = "#dc2626"
POL_COL = {"Never": "#9ca3af", "Fixed@60m": "#f59e0b", "MyopicEEG": "#a855f7",
           "QMDP": "#10b981", "BlindPBVI": "#6b7280", "PBVI": BLUE}
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.bbox": "tight"})
SINGLE, DOUBLE = 3.4, 7.0


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def _load_mod(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- fig 1
def fig1_task_behavior(df):
    df = df.copy()
    df["itpc_mean"] = df[["itpc_MF", "itpc_lPO", "itpc_rPO"]].mean(axis=1)
    g = df.groupby("window")
    n = df["sub"].nunique()
    hr_m, hr_se = g["hit_rate"].mean(), g["hit_rate"].std() / np.sqrt(n)
    it_m, it_se = g["itpc_mean"].mean(), g["itpc_mean"].std() / np.sqrt(n)
    w = hr_m.index.values

    fig, axes = plt.subplots(2, 1, figsize=(SINGLE, 3.3), sharex=True)
    for ax, m, se, lab in [(axes[0], hr_m, hr_se, "Hit rate"),
                           (axes[1], it_m, it_se, "Theta ITPC\n(mean of 3 pools)")]:
        ax.fill_between(w, m - se, m + se, color=DARK, alpha=0.12, lw=0)
        ax.plot(w, m, color=DARK, lw=1.2)
        ax.axvline(30.5, color=BLUE, ls="--", lw=1)
        ax.set_ylabel(lab)
    axes[0].text(31, axes[0].get_ylim()[1], "incentive\nannounced", color=BLUE,
                 va="top", fontsize=7)
    axes[1].set_xlabel("Window (60 trials, about 2 min each)")
    # window k spans minutes 2(k-1)..2k and is plotted at x = k (its midpoint, 2k-1 min),
    # so minutes = 2x - 1; the incentive line at x = 30.5 then falls exactly on 60 min.
    sec = axes[0].secondary_xaxis("top", functions=(lambda x: 2 * x - 1, lambda m: (m + 1) / 2))
    sec.set_xlabel("Minutes")
    save(fig, "fig1_task_behavior")


# ---------------------------------------------------------------- fig 2
def fig2_pomdp_structure():
    """Dynamic decision network in the textbook's notation (Kochenderfer et al., Fig. 19.1), laid out
    like its crying-baby example: chance nodes are circles, the decision a square, the utility a
    diamond, the observed node shaded, and each node labelled in words on the left. Informational
    edges into the action node are omitted, as in the textbook."""
    from matplotlib.patches import Circle, Polygon, Rectangle
    fig, ax = plt.subplots(figsize=(SINGLE, 2.9))
    ax.set_xlim(-0.6, 8.2)
    ax.set_ylim(0.3, 7.4)
    ax.set_aspect("equal")
    ax.axis("off")
    R = 0.55           # circle radius; squares and diamonds use the same half-size
    XT, XN = 4.3, 7.3  # slice t and the next state
    YA, YR, YS, YO = 6.6, 4.8, 3.0, 1.1
    shapes = {}

    def node(name, x, y, kind, lab, shaded=False):
        fc = "#d1d5db" if shaded else "white"
        if kind == "chance":
            p = Circle((x, y), R, fc=fc, ec=DARK, lw=0.9)
        elif kind == "decision":
            p = Rectangle((x - R, y - R), 2 * R, 2 * R, fc=fc, ec=DARK, lw=0.9)
        else:  # utility
            d = R * 1.25
            p = Polygon([(x, y + d), (x + d, y), (x, y - d), (x - d, y)], closed=True,
                        fc=fc, ec=DARK, lw=0.9)
        ax.add_patch(p)
        ax.text(x, y, lab, ha="center", va="center", fontsize=8.5, color=DARK)
        shapes[name] = (p, (x, y))

    node("a0", XT, YA, "decision", r"$a_t$")
    node("r0", XT, YR, "utility", r"$r_t$")
    node("s0", XT, YS, "chance", r"$s_t$")
    node("o0", XT, YO, "chance", r"$o_t$", shaded=True)
    node("s1", XN, YS, "chance", r"$s_{t+1}$")

    def arrow(a, b):
        (pa, ca), (pb, cb) = shapes[a], shapes[b]
        ax.add_patch(FancyArrowPatch(ca, cb, patchA=pa, patchB=pb, arrowstyle="-|>",
                                     mutation_scale=8, shrinkA=0, shrinkB=1, lw=0.9, color=DARK))

    arrow("a0", "r0")
    arrow("s0", "r0")
    arrow("s0", "s1")
    arrow("s0", "o0")
    arrow("a0", "s1")

    # word labels on the left, as in the textbook's crying-baby figure
    LX = XT - R - 0.45
    LF, SF = 7.2, 6.3  # label font; smaller font for the known parts of the state
    ax.text(LX, YA, "continue / intervene", ha="right", va="center", fontsize=LF)
    ax.text(LX, YR, "net hits", ha="right", va="center", fontsize=LF)
    ax.text(LX, YS + 0.08, r"$z_t$: engaged / lapsed", ha="right", va="bottom", fontsize=LF)
    ax.text(LX, YS - 0.08, r"+ window $t$, count $k_t$", ha="right", va="top", fontsize=SF,
            color=GREY)
    ax.text(LX, YO, "theta ITPC bin", ha="right", va="center", fontsize=LF)
    save(fig, "fig2_pomdp_structure")


# ---------------------------------------------------------------- fig 3
def fig3_schedule():
    pu = _load_mod("pu_mod", "15_param_uncertainty.py")
    df = pu.obs_mod.add_eeg_transforms(pd.read_csv(pu.rs.DATA_PATH))
    agent, _, pols = pu.get_agent(df)
    res = pu.eval_mod.evaluate_policies_in_env(agent, agent, pols, n_episodes=20000, seed=1)
    D = agent.n_decisions
    # decision index d is taken after window d+1 and affects window d+2
    after_window = np.arange(1, D + 1)

    b = np.array(agent.pi, float)
    p_lapse = [b[1]]
    for t in range(D):
        T = agent.T_early if t < agent.early_cutoff else agent.T_late
        b = b @ T
        p_lapse.append(b[1])

    fig, axes = plt.subplots(2, 1, figsize=(SINGLE, 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.6]})
    axes[0].plot(np.arange(1, D + 2), p_lapse, color=DARK, lw=1.2)
    axes[0].axhline(0.5, color=LIGHT, lw=0.8, zorder=0)
    axes[0].set_ylabel("P(lapsed)\nno intervention")
    axes[0].set_ylim(0, 0.85)

    ax = axes[1]
    # BlindPBVI and Fixed@60m both intervene after window 30, so their bars sit side by side
    # (BlindPBVI left, Fixed@60m right) instead of overlapping; solid colours, no blending.
    BW = 0.42
    rf = res["Fixed@60m"]["int_rate_by_t"]
    ax.bar(after_window + BW / 2, rf, width=BW, color=POL_COL["Fixed@60m"],
           label="Fixed@60m (1.00/session)")
    for name, ls in [("QMDP", "-"), ("PBVI", "-")]:
        r = res[name]["int_rate_by_t"]
        ax.plot(after_window, r, color=POL_COL[name], lw=1.2, ls=ls,
                label=f"{name} ({res[name]['mean_interventions']:.2f}/session)")
    rb = res["BlindPBVI"]["int_rate_by_t"]
    ax.bar(after_window - BW / 2, rb, width=BW, color="#c4c7cd",
           label=f"BlindPBVI ({res['BlindPBVI']['mean_interventions']:.2f}/session)")
    ax.set_ylabel("P(intervene after window)")
    ax.set_xlabel("Window")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper left")
    for a in axes:
        a.axvline(30.5, color=BLUE, ls=":", lw=0.8)
    axes[0].text(30.0, 0.05, "incentive", color=BLUE, fontsize=7, ha="right", va="bottom")
    save(fig, "fig3_schedule")
    return {k: (res[k]["mean_net_hits"], res[k]["mean_interventions"]) for k in res}


# ---------------------------------------------------------------- fig 4
def fig4_primary():
    per = pd.read_csv(RES / "repeated_splits_per_split.csv")
    con = pd.read_csv(RES / "repeated_splits_contrasts.csv")
    con = con[con["subset"] == "all_splits"]
    piv = per.pivot(index="split", columns="policy", values="net_hits")
    order = ["C1", "C2", "S1", "S2", "S3", "S4"]
    labels = {"C1": "C1  PBVI − Never", "C2": "C2  PBVI − BlindPBVI",
              "S1": "PBVI − Fixed@60m", "S2": "PBVI − MyopicEEG",
              "S3": "PBVI − QMDP", "S4": "BlindPBVI − Never"}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.8))
    for i, cid in enumerate(order):
        row = con[con["id"] == cid].iloc[0]
        a, b = row["contrast"].split(" - ")
        d = (piv[a] - piv[b]).values
        y = len(order) - 1 - i
        col = BLUE if cid == "C1" else (DARK if cid == "C2" else GREY)
        ax.scatter(d, y + rng.uniform(-0.18, 0.18, len(d)), s=4, color=col, alpha=0.25, lw=0)
        ax.errorbar(row["mean"], y, xerr=[[row["mean"] - row["ci95_low"]], [row["ci95_high"] - row["mean"]]],
                    fmt="o", color=col, ms=4, capsize=2, lw=1.2)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[c] for c in order[::-1]])
    ax.set_xlabel("Difference in net hits per session (held-out)")
    save(fig, "fig4_primary")


# ---------------------------------------------------------------- fig 5
def fig5_robustness():
    con = pd.read_csv(RES / "robustness_contrasts.csv")
    agent_rho = pd.read_csv(RES / "repeated_splits_per_split.csv").drop_duplicates("split")["agent_rho"].mean()
    # (key, panel letter, x-axis label, reference value, reference label); categorical (equally spaced) x
    panels = [("env_rho", "(a)", "True \u03c1 (test environment)", agent_rho,
               f"agent's fitted \u03c1\n(mean {agent_rho:.2f})"),
              ("env_delta", "(b)", "True \u03b4 (test environment)", 0.8, "agent's \u03b4 = 0.8\n(= primary)"),
              ("cost", "(c)", "Cost c (agent and environment)", 2.5, "c = 2.5\n(= primary)")]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.5), sharey=True)
    for ax, (chk, letter, xlab, ref, ref_lab) in zip(axes, panels):
        vals = np.sort(con.loc[con["check"] == chk, "value"].unique().astype(float))
        pos = np.arange(len(vals))
        off = 0.15
        ref_x = float(np.interp(ref, vals, pos))  # position of the reference value on the categorical axis
        ax.axvline(ref_x, color=RED, ls="--", lw=0.9, zorder=0)
        left = chk == "env_rho"  # keep the label clear of the tall rho = 0.9 interval
        ax.text(ref_x - 0.08 if left else ref_x + 0.08, 31.5, ref_lab, fontsize=7, color=RED, va="top",
                ha="right" if left else "left")
        for cid, col, sgn in [("C1", BLUE, -1), ("C2", GREY, 1)]:
            g = con[(con["check"] == chk) & (con["id"] == cid)].sort_values("value")
            x = pos + sgn * off
            excl = ((g["ci95_low"] > 0) | (g["ci95_high"] < 0)).to_numpy()
            ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["ci95_low"], g["ci95_high"] - g["mean"]],
                        fmt="none", ecolor=col, capsize=0, lw=1.1)
            ax.scatter(x[~excl], g["mean"].to_numpy()[~excl], s=16, facecolor="white", edgecolor=col, lw=1.1, zorder=3)
            ax.scatter(x[excl], g["mean"].to_numpy()[excl], s=16, color=col, zorder=3)
        ax.axhline(0, color=DARK, lw=0.8)
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{v:g}" for v in vals])
        ax.set_xlim(-0.5, len(vals) - 0.5)
        ax.set_xlabel(xlab)
        ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
                ha="right", va="bottom")
    axes[0].set_ylim(-10, 32)
    axes[0].set_ylabel("Difference in net hits per session")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", mfc="white", lw=1.1, label="C1 = PBVI \u2212 Never (scheduling)"),
               Line2D([], [], color=GREY, marker="o", mfc="white", lw=1.1, label="C2 = PBVI \u2212 BlindPBVI (EEG)"),
               Line2D([], [], color=DARK, marker="o", ls="none", label="filled marker: 95% CI excludes 0")]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17))
    save(fig, "fig5_robustness")


# ---------------------------------------------------------------- fig 6
def fig6_eeg_value():
    held = pd.read_csv(RES / "repeated_splits_per_split.csv").pivot(index="split", columns="policy", values="net_hits")
    obs = pd.read_csv(RES / "param_uncertainty_per_boot.csv").pivot(index="boot", columns="policy", values="net_hits")
    shf = pd.read_csv(RES / "permutation_eeg_per_boot.csv").pivot(index="boot", columns="policy", values="net_hits")
    groups = [("Same people\nreal EEG", (obs["PBVI"] - obs["BlindPBVI"]).values, BLUE),
              ("Same people\nshuffled EEG", (shf["PBVI"] - shf["BlindPBVI"]).values, GREY),
              ("New people\n(held-out)", (held["PBVI"] - held["BlindPBVI"]).values, DARK)]
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    for i, (lab, d, col) in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(d)), np.clip(d, -6.9, None), s=4, color=col, alpha=0.3, lw=0)
        ax.plot([i - 0.28, i + 0.28], [d.mean()] * 2, color=col, lw=2)
        ax.text(i, 6.3, f"mean {d.mean():+.2f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=7.5, color=col)
        n_out = int((d < -7).sum())
        if n_out:
            ax.annotate(f"{n_out} splits below \u22127 (min \u2212{abs(d.min()):.1f})", (i, -6.95), (i, -5.6),
                        ha="center", va="bottom", fontsize=6.5, color=GREY,
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.6))
    ax.axhline(0, color=DARK, lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-7, 7.4)
    ax.set_ylabel("C2 (net hits per session)")
    save(fig, "fig6_eeg_value")


def main():
    df = pd.read_csv(ROOT / "output" / "eeg_features" / "all_window_itpc.csv")
    fig1_task_behavior(df)
    fig2_pomdp_structure()
    summary = fig3_schedule()
    fig4_primary()
    fig5_robustness()
    fig6_eeg_value()
    print("full-data model (net hits, interventions):", {k: tuple(round(v, 2) for v in s) for k, s in summary.items()})


if __name__ == "__main__":
    main()
