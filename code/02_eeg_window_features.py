"""
02_eeg_window_features.py
-------------------------
Per-window theta ITPC (the POMDP observation) for ONE participant, computed
directly from the authors' preprocessed EEG file in Python (no MATLAB needed).

Input : data_in_use/eeg_processed/S??_ready4level1.mat   (MATLAB v7.3 = HDF5, ~1.5 GB)
        data_in_use/behavior/S??_pertrial.txt
Output: output/eeg_features/S??_window_itpc.csv   (40 rows, one per 60-trial window)
        output/eeg_features/S??_block_itpc.csv    (8 rows, 10-min blocks, for validation)

Usage (from the repository root):
    python code/02_eeg_window_features.py S11
    python code/02_eeg_window_features.py S11 --delete-raw   # delete the .mat after success

Method (follows Analysis/func/MFBrain_level1.m and Reteig et al. 2019 §2.5-2.6):
  * Morlet wavelets: 30 log-spaced frequencies 2-80 Hz, 3-12 cycles.
  * Theta window: 3-7 Hz, 150-500 ms; participant-specific peak, then a box of
    +-1 Hz and +-60 ms around the peak (as in the paper).
  * Electrode pools: mid-frontal (FCz FC1 FC2), left PO (PO7 P5 P7), right PO (PO8 P6 P8).
  * Correct-rejection trials only; trial counts equalized across windows by
    random subsampling (ITPC is biased by trial count), repeated REPS times.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
WIN, BLOCK, REPS = 60, 300, 200
POOLS = {"MF": ["FCz", "FC1", "FC2"], "lPO": ["PO7", "P5", "P7"], "rPO": ["PO8", "P6", "P8"]}
STATS_FILES = {"MF": "FCzFC1FC2", "lPO": "PO7P5P7", "rPO": "PO8P6P8"}
rng = np.random.default_rng(0)


# ----------------------------------------------------------------------------
# HDF5 helpers (MATLAB v7.3 stores strings as uint16 arrays, structs as groups)
# ----------------------------------------------------------------------------
def h5str(h, ref):
    a = np.array(h[ref]).flatten()
    return "".join(map(chr, a)) if a.dtype.kind == "u" else str(int(a[0])) if a.size else ""


def h5num(h, ref):
    a = np.array(h[ref]).flatten()
    return float(a[0]) if a.size else np.nan


def map_epochs_to_trials(h, beh):
    """Return a DataFrame: epoch index (0-based) -> trial number (1..2400) and condition code.

    Each epoch's time-locking event keeps a pointer (urevent) to the original
    continuous recording. Trial-onset markers in that recording are the odd
    codes 43..63; counting them gives the trial number.
    """
    E = h["EEG"]
    pnts = int(np.array(E["pnts"]).item())
    t0 = int(np.argmin(np.abs(np.array(E["times"]).flatten())))   # sample of time 0
    ev = E["event"]
    ty = np.array([h5str(h, r[0]) for r in ev["type"]])
    ep = np.array([int(h5num(h, r[0])) for r in ev["epoch"]])
    lat = np.array([h5num(h, r[0]) for r in ev["latency"]])
    ur = np.array([h5num(h, r[0]) for r in ev["urevent"]])
    U = E["urevent"]
    uty = np.array([h5str(h, r[0]) for r in U["type"]])
    ulat = np.array([h5num(h, r[0]) for r in U["latency"]])

    cond_codes = {str(c) for c in [*range(71, 79), *range(81, 89), *range(91, 99)]}
    is_lock = np.isin(ty, list(cond_codes)) & (np.abs((lat - 1) - (ep - 1) * pnts - t0) < 2)
    marker_lat = ulat[np.isin(uty, [str(c) for c in range(43, 64, 2)])]

    rows = []
    for i in np.where(is_lock)[0]:
        if np.isnan(ur[i]):
            continue
        L = ulat[int(ur[i]) - 1]
        k = int(np.argmin(np.abs(marker_lat - L)))
        rows.append((ep[i] - 1, int(ty[i]), k, L - marker_lat[k]))
    m = pd.DataFrame(rows, columns=["epoch", "code", "marker_idx", "lat_offset"])

    # choose the index offset that best matches the behavioral outcomes
    expected = m.code.map(lambda c: "Correct rejection" if c < 80 else "Hit" if c < 90 else "Miss")
    best = None
    for off in range(-2, 3):
        trial = m.marker_idx + 1 - off
        ok = (trial >= 1) & (trial <= len(beh))
        match = np.zeros(len(m), bool)
        match[ok] = beh.outcome.values[trial[ok] - 1] == expected[ok].values
        if best is None or match.mean() > best[1]:
            best = (off, match.mean(), trial, match)
    off, rate, trial, match = best
    m["trial"], m["match"] = trial, match
    print(f"  epochs with a time-locking event: {len(m)} / {int(np.array(E['trials']).item())}")
    print(f"  marker offset={off}, outcome match with pertrial.txt = {rate:.3f}")
    # keep only verified matches whose onset coincides with a trial marker
    # (this keeps the correct-rejection epochs used below)
    n_epochs, n_locked = int(np.array(E["trials"]).item()), len(m)
    m = m[m.match & (np.abs(m.lat_offset) < 10)].copy()
    print(f"  verified epochs kept: {len(m)} (correct rejections: {(m.code < 80).sum()})")
    m.attrs.update(n_epochs=n_epochs, n_locked=n_locked, marker_offset=off, match_rate=rate)
    return m


def theta_phase(h, chan_idx, epochs, times_ms):
    """Unit phase vectors e^{i*phi}: array (n_epochs, n_freq, n_time) for one channel."""
    srate = float(np.array(h["EEG"]["srate"]).item())
    frex = np.logspace(np.log10(2), np.log10(80), 30)
    s = np.logspace(np.log10(3), np.log10(12), 30) / (2 * np.pi * frex)
    fi = np.arange(np.argmin(abs(frex - 3)), np.argmin(abs(frex - 7)) + 1)
    ti = np.where((times_ms >= 90) & (times_ms <= 560))[0]          # 150-500 ms +- 60 ms
    tw = np.arange(-1, 1 + 1 / srate, 1 / srate)
    # h5py: MATLAB (chan, time, trial) is stored as (trial, time, chan)
    x = np.asarray(h["EEG"]["data"][:, :, chan_idx], dtype=np.float64)[epochs]  # (n_ep, time)
    out = np.empty((len(epochs), len(fi), len(ti)), np.complex64)
    for j, f in enumerate(frex[fi]):
        w = np.exp(2j * np.pi * f * tw) * np.exp(-tw ** 2 / (2 * s[fi][j] ** 2))
        conv = fftconvolve(x, w[None, :], mode="same", axes=1)
        out[:, j, :] = np.exp(1j * np.angle(conv[:, ti]))
    return out, frex[fi], times_ms[ti]


def itpc(ph):
    return np.abs(ph.mean(axis=0))                      # (n_freq, n_time)


def equalized_itpc(ph, groups, box, reps=REPS):
    """ITPC per group with the same trial count in every group (random subsampling)."""
    fsel, tsel = box
    labels = np.unique(groups)
    n = min((groups == g).sum() for g in labels)
    res = {}
    for g in labels:
        idx = np.where(groups == g)[0]
        vals = [itpc(ph[rng.choice(idx, n, replace=False)])[np.ix_(fsel, tsel)].mean()
                for _ in range(reps)]
        res[g] = (np.mean(vals), (groups == g).sum())
    return res, n


def process(sub, delete_raw=False):
    """Compute and save window/block ITPC for one participant; return a summary dict."""
    num = int(str(sub).lstrip("S"))
    summary = {"sub": f"S{num:02d}"}
    eeg_file = ROOT / "data_in_use" / "eeg_processed" / f"S{num:02d}_ready4level1.mat"
    beh_file = ROOT / "data_in_use" / "behavior" / f"S{num:02d}_pertrial.txt"
    out_dir = ROOT / "output" / "eeg_features"
    out_dir.mkdir(exist_ok=True)

    beh = pd.read_csv(beh_file, sep="\t", header=None,
                      names=["miniblock", "pos", "target", "response", "rt", "outcome"])
    beh["outcome"] = beh.outcome.str.strip()

    print(f"[S{num:02d}] reading {eeg_file.name}")
    with h5py.File(eeg_file, "r") as h:
        E = h["EEG"]
        labels = [h5str(h, r[0]) for r in E["chanlocs"]["labels"]]
        times_ms = np.array(E["times"]).flatten()
        m = map_epochs_to_trials(h, beh)
        summary.update(m.attrs)
        cr = m[m.code < 80].sort_values("trial")
        cr_window = ((cr.trial.values - 1) // WIN + 1)
        cr_block = ((cr.trial.values - 1) // BLOCK + 1)
        per_win = np.bincount(cr_window, minlength=41)[1:]
        print(f"  CR epochs: {len(cr)}  per window: min {per_win.min()}, "
              f"median {int(np.median(per_win))}")
        summary.update(n_cr=len(cr), cr_per_window_min=int(per_win.min()),
                       cr_per_window_median=float(np.median(per_win)))

        win_rows = {w: {"window": w} for w in range(1, 41)}
        blk_rows = {b: {"block": b} for b in range(1, 9)}
        for pool, chans in POOLS.items():
            # phase per channel; ITPC is computed per channel and then averaged over the pool
            per_chan = []
            for c in chans:
                p, fr, tm = theta_phase(h, labels.index(c), cr.epoch.values, times_ms)
                per_chan.append(p)

            # participant-specific peak inside 150-500 ms, 3-7 Hz (all CR trials)
            grand = np.mean([itpc(pc) for pc in per_chan], axis=0)
            core_t = (tm >= 150) & (tm <= 500)
            g2 = np.where(core_t[None, :], grand, -np.inf)
            pf, pt = np.unravel_index(np.argmax(g2), g2.shape)
            fsel = np.where(np.abs(fr - fr[pf]) <= 1.0)[0]
            tsel = np.where(np.abs(tm - tm[pt]) <= 60)[0]
            print(f"  {pool}: peak {fr[pf]:.2f} Hz, {tm[pt]:.0f} ms")
            summary[f"peak_{pool}_Hz"], summary[f"peak_{pool}_ms"] = round(fr[pf], 2), round(tm[pt])

            for grp, rows, key in [(cr_window, win_rows, "window"), (cr_block, blk_rows, "block")]:
                vals = [equalized_itpc(pc, grp, (fsel, tsel)) for pc in per_chan]
                n_eq = vals[0][1]
                for g in rows:
                    rows[g][f"itpc_{pool}"] = np.mean([v[0][g][0] for v in vals])
                    rows[g]["n_cr_available"] = vals[0][0][g][1]
                    rows[g]["n_cr_used"] = n_eq

    win_df = pd.DataFrame(win_rows.values())
    blk_df = pd.DataFrame(blk_rows.values())
    win_df.insert(0, "sub", f"S{num:02d}")
    blk_df.insert(0, "sub", f"S{num:02d}")
    win_df.to_csv(out_dir / f"S{num:02d}_window_itpc.csv", index=False)
    blk_df.to_csv(out_dir / f"S{num:02d}_block_itpc.csv", index=False)
    print(f"  saved {out_dir.relative_to(ROOT)}/S{num:02d}_window_itpc.csv and _block_itpc.csv")

    # ---- validation against the authors' block-level statistics ----
    sub_order = [str(s) for s in loadmat(ROOT / "data_in_use" / "behavior" / "MFBrain_behav_data.mat",
                                         squeeze_me=True)["sublist"]]
    row = sub_order.index(f"S{num}")
    for pool, tag in STATS_FILES.items():
        st = pd.read_csv(ROOT / "data_in_use" / "eeg_statistics" / "ITPC" /
                         f"10m_peak_ITPC_{tag}_[150_500]ms_[3_7]Hz.txt", sep="\t")
        cols = [c for c in st.columns if c.endswith("_f37")]
        ref = st.iloc[row][cols].values.astype(float)
        mine = blk_df[f"itpc_{pool}"].values
        r = np.corrcoef(mine, ref)[0, 1]
        print(f"  [validate {pool}] r(mine, authors) over 8 blocks = {r:.2f}; "
              f"mean mine {mine.mean():.3f} vs authors {ref.mean():.3f}")
        summary[f"r_authors_{pool}"] = round(r, 3)
        summary[f"mean_diff_{pool}"] = round(mine.mean() - ref.mean(), 3)

    if delete_raw:
        eeg_file.unlink()
        print(f"  deleted {eeg_file.name}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub", help="participant ID, e.g. S11 or S1")
    ap.add_argument("--delete-raw", action="store_true",
                    help="delete the .mat file after the outputs are saved")
    a = ap.parse_args()
    process(a.sub, a.delete_raw)


if __name__ == "__main__":
    main()
