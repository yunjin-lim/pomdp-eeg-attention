"""
01_behavior_analysis.py
-----------------------
Behavioral analyses for the POMDP project (Reteig et al., 2019 dataset).

Input : data_in_use/behavior/S??_pertrial.txt  (21 participants, 2400 trials each)
        data_in_use/behavior/SDT.csv, data_in_use/behavior/motivation_aversion.csv  (authors' summaries)
Output: output/behavior_windows.csv       (participant x 60-trial window table)
        printed results used in the progress report / status update

Run from the repository root:
    python code/01_behavior_analysis.py

pertrial.txt columns (tab-separated, no header, Windows line endings):
    miniblock (1-120), position in miniblock (1-20), target (0/1),
    response (0/1), RT (ms, 0 if no response), outcome text
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]          # .../OSF
BEH_DIR = ROOT / "data_in_use" / "behavior"
WIN = 60                                             # trials per POMDP step
BLOCK = 300                                          # trials per 10-min block


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
def load_all() -> pd.DataFrame:
    frames = []
    for f in sorted(BEH_DIR.glob("S??_pertrial.txt")):
        d = pd.read_csv(f, sep="\t", header=None,
                        names=["miniblock", "pos", "target", "response", "rt", "outcome"])
        d["outcome"] = d["outcome"].str.strip()       # remove '\r' from CRLF
        d["sub"] = f.name[:3]                         # 'S01'
        d["trial"] = np.arange(1, len(d) + 1)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["block"] = (d.trial - 1) // BLOCK + 1           # 1..8
    d["window"] = (d.trial - 1) // WIN + 1            # 1..40
    return d


def ttest_report(a, b, label):
    t = stats.ttest_rel(a, b)
    print(f"  {label}: {a.mean():.3f} -> {b.mean():.3f}  "
          f"diff={(b - a).mean():+.3f}  t={t.statistic:.2f}  p={t.pvalue:.3f}  "
          f"improved={(b > a).sum()}/{len(a)}")


def main():
    d = load_all()
    subs = d["sub"].unique()
    print(f"Loaded {len(subs)} participants: {', '.join(subs)}")

    # ------------------------------------------------------------------------
    # 2. Verify against the authors' block-level hit rates (SDT.csv)
    # ------------------------------------------------------------------------
    sdt = pd.read_csv(BEH_DIR / "SDT.csv")
    hit_blk = d[d.target == 1].groupby(["sub", "block"]).response.mean().unstack()
    ref = sdt.pivot(index="participant", columns="time", values="hit_rate")
    max_err = (hit_blk.values - ref.loc[hit_blk.index].values).__abs__().max()
    print(f"\n[Check] max |hit rate - SDT.csv| over 21x8 blocks = {max_err:.2e}")

    # ------------------------------------------------------------------------
    # 3. Target schedule and possible learning of it
    # ------------------------------------------------------------------------
    print("\n[Target schedule]")
    per_mb = d.groupby(["sub", "miniblock"]).target.sum()
    print("  targets per 20-trial miniblock:", per_mb.value_counts().to_dict())
    print("  targets per 60-trial window:",
          d.groupby(["sub", "window"]).target.sum().value_counts().to_dict())
    print("  targets per 30-trial (1-min) window:",
          d.groupby(["sub", (d.trial - 1) // 30]).target.sum().value_counts().sort_index().to_dict())
    print("  P(target) by position 1..20:",
          d.groupby("pos").target.mean().round(2).tolist())

    # number of targets already seen earlier in the same miniblock
    d["seen"] = d.groupby(["sub", "miniblock"]).target.cumsum() - d.target
    nt = d[d.target == 0]
    fa = nt.groupby(["sub", nt.seen == 4]).response.mean().unstack()
    t = stats.ttest_rel(fa[False], fa[True])
    print(f"  FA rate, <4 targets seen: {fa[False].mean():.4f}  all 4 seen: {fa[True].mean():.4f}  "
          f"(paired t p={t.pvalue:.3f})")
    hit_by_seen = d[d.target == 1].groupby(["sub", "seen"]).response.mean().unstack().mean()
    print("  hit rate by # targets already seen (0..3):", hit_by_seen.round(3).tolist())

    # ------------------------------------------------------------------------
    # 4. Window table (one row per participant x 60-trial window)
    # ------------------------------------------------------------------------
    d["is_hit"] = (d.target == 1) & (d.response == 1)
    d["is_fa"] = (d.target == 0) & (d.response == 1)
    d["is_nt"] = d.target == 0
    d["rt_hit"] = d.rt.where(d.is_hit)               # NaN unless hit
    g = d.groupby(["sub", "window"])
    win = pd.DataFrame({
        "block": g.block.first(),
        "n_target": g.target.sum(),
        "hits": g.is_hit.sum(),
        "false_alarms": g.is_fa.sum(),
        "n_nontarget": g.is_nt.sum(),
        "mean_rt_hits": g.rt_hit.mean(),
    }).reset_index()
    win["hit_rate"] = win.hits / win.n_target
    win["fa_rate"] = win.false_alarms / win.n_nontarget
    win["post_incentive"] = (win.window > 30).astype(int)
    out = ROOT / "output" / "behavior_windows.csv"
    out.parent.mkdir(exist_ok=True)
    win.to_csv(out, index=False)
    print(f"\n[Saved] {out.relative_to(ROOT)}  ({len(win)} rows)")

    W = win.pivot(index="sub", columns="window", values="hit_rate")
    print("\n[Group mean hit rate per window] (rows = 10-min blocks)")
    print(np.round(W.mean().values.reshape(8, 5), 2))

    # ------------------------------------------------------------------------
    # 5. Time-on-task: slope of hit rate per window, 0-30 min vs 30-60 min
    # ------------------------------------------------------------------------
    print("\n[Time-on-task slopes] (linear fit per participant, then t-test across participants)")
    x = np.arange(1, 41)
    slopes = {}
    for lo, hi in [(1, 15), (16, 30)]:
        s = np.array([np.polyfit(x[lo - 1:hi], W.loc[sub].values[lo - 1:hi], 1)[0] for sub in W.index])
        slopes[(lo, hi)] = s
        t = stats.ttest_1samp(s, 0)
        print(f"  windows {lo:2d}-{hi:2d}: mean slope {s.mean():+.4f}/window  t={t.statistic:.2f}  p={t.pvalue:.4f}")
    t = stats.ttest_rel(slopes[(1, 15)], slopes[(16, 30)])
    print(f"  early vs late slope (paired): t={t.statistic:.2f}  p={t.pvalue:.4f}")

    # ------------------------------------------------------------------------
    # 6. Incentive (intervention) effect and the 'rebound' question
    # ------------------------------------------------------------------------
    print("\n[Incentive effect, hit rate]")
    hb = hit_blk
    for a, b in [(1, 6), (6, 7), (7, 8), (6, 8), (1, 7), (1, 8)]:
        ttest_report(hb[a], hb[b], f"block {a} vs {b}")
    pre = W[list(range(26, 31))].mean(axis=1)
    ttest_report(W[30], W[31], "window 30 vs 31")
    ttest_report(pre, W[[32, 33]].mean(axis=1), "windows 26-30 vs 32-33")
    ttest_report(pre, W[list(range(36, 41))].mean(axis=1), "windows 26-30 vs 36-40")

    A = sdt.pivot(index="participant", columns="time", values="a_prime")
    print("[Incentive effect, A' (authors' values)]")
    for a, b in [(6, 7), (6, 8), (1, 8)]:
        ttest_report(A[a], A[b], f"block {a} vs {b}")

    # ------------------------------------------------------------------------
    # 7. Do the 6-s rating pauses (every 300 trials) boost performance?
    # ------------------------------------------------------------------------
    print("\n[Rating pauses: first window of a block vs previous 5 windows]")
    for w0 in [6, 11, 16, 21, 26]:
        ttest_report(W[list(range(w0 - 5, w0))].mean(axis=1), W[w0], f"window {w0}")

    # ------------------------------------------------------------------------
    # 8. Noise level of a single window's hit rate (split-half reliability)
    # ------------------------------------------------------------------------
    tg = d[d.target == 1].copy()
    tg["half"] = tg.groupby(["sub", "window"]).cumcount() % 2
    hh = tg.groupby(["sub", "window", "half"]).response.mean().unstack()
    r = hh.groupby("sub").apply(lambda x: np.corrcoef(x[0], x[1])[0, 1])
    print(f"\n[Split-half r of 60-trial hit rate] mean over participants = {r.mean():.2f}")

    # ------------------------------------------------------------------------
    # 9. Motivation / aversion ratings
    # ------------------------------------------------------------------------
    mot = pd.read_csv(BEH_DIR / "motivation_aversion.csv")
    print("\n[Ratings, group mean]")
    print(mot.groupby("time", sort=False)[["motivation", "aversion"]].mean().round(2).T)


if __name__ == "__main__":
    main()
