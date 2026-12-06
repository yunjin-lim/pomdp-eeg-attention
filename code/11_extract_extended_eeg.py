"""
11_extract_extended_eeg.py
--------------------------
Fast parallel single-pass extractor over all 21 local preprocessed EEG `.mat` files
(31 GB total, ~30-45 s across 4 M1 Max workers by reading `EEG/data` ONCE per
subject into unified RAM instead of rescanning HDF5 per channel).

Computes:
1. True phase-level 120-trial equalized theta ITPC (20 windows/subject) —
   directly implements the 120-trial coarsening ablation from Status Update §3.
2. Odd/even trial split-half reliability of 60-trial vs. 120-trial theta ITPC.
3. Orthogonal 60-trial EEG features (explicitly labeled multi-feature extension)
   on the same verified correct-rejection epochs:
     - alpha_pre_PO:   log bandpower 8-14 Hz, -800..0 ms over PO7/PO8/PO3/PO4/POz/O1/O2
     - alpha_post_PO:  log bandpower 8-14 Hz, 150..600 ms over PO7/PO8/PO3/PO4/POz/O1/O2
     - theta_pow_MF:   log bandpower 3-7 Hz, 150..500 ms over FCz/FC1/FC2
     - erp_P3_CP:      baseline-corrected (-200..0 ms) mean ERP 300..550 ms over Pz/CPz/P1/P2
     - erp_N1_PO:      baseline-corrected (-200..0 ms) mean ERP 130..220 ms over lPO+rPO
     - amp_var_PO:     across-trial SD of post-stimulus voltage (150..500 ms) over lPO+rPO

Outputs (output/eeg_features/):
  all_window120_itpc.csv          21 x 20 = 420 rows (behavior + true phase 120-trial ITPC)
  all_window_multifeat.csv        21 x 40 = 840 rows (all_window_itpc.csv + extended EEG features)
  itpc_splithalf_reliability.csv  per-participant split-half r at 60-trial vs 120-trial
"""
import importlib.util
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, welch

ROOT = Path(__file__).resolve().parents[1]
SUBS = [1, 3, 4, 5, 6, 7, 8, 11, 12, 15, 16, 18, 19, 21, 22, 23, 25, 27, 28, 29, 30]

POOLS_ITPC = {"MF": ["FCz", "FC1", "FC2"], "lPO": ["PO7", "P5", "P7"], "rPO": ["PO8", "P6", "P8"]}
PO_ALPHA_CHANS = ["PO7", "PO8", "PO3", "PO4", "POz", "O1", "O2"]
CP_P3_CHANS = ["Pz", "CPz", "P1", "P2"]
PO_ERP_CHANS = ["PO7", "P5", "P7", "PO8", "P6", "P8"]


def _load_eegfeat():
    spec = importlib.util.spec_from_file_location("eegfeat", ROOT / "code" / "02_eeg_window_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _theta_phase_from_array(x: np.ndarray, srate: float, times_ms: np.ndarray):
    """Morlet wavelet theta unit phase vectors e^{i*phi} from in-memory (n_ep, n_time) array."""
    frex = np.logspace(np.log10(2), np.log10(80), 30)
    s = np.logspace(np.log10(3), np.log10(12), 30) / (2 * np.pi * frex)
    fi = np.arange(np.argmin(abs(frex - 3)), np.argmin(abs(frex - 7)) + 1)
    ti = np.where((times_ms >= 90) & (times_ms <= 560))[0]
    tw = np.arange(-1, 1 + 1 / srate, 1 / srate)
    x64 = x.astype(np.float64, copy=False)
    out = np.empty((len(x64), len(fi), len(ti)), np.complex64)
    for j, f in enumerate(frex[fi]):
        w = np.exp(2j * np.pi * f * tw) * np.exp(-tw ** 2 / (2 * s[fi][j] ** 2))
        conv = fftconvolve(x64, w[None, :], mode="same", axes=1)
        out[:, j, :] = np.exp(1j * np.angle(conv[:, ti]))
    return out, frex[fi], times_ms[ti]


def _bandpower_welch(x: np.ndarray, srate: float, fmin: float, fmax: float) -> np.ndarray:
    """Per-epoch log bandpower via Welch PSD on x of shape (n_ep, n_time)."""
    nperseg = min(x.shape[1], int(round(0.5 * srate)))
    freqs, psd = welch(x, fs=srate, nperseg=nperseg, axis=1)
    mask = (freqs >= fmin) & (freqs <= fmax)
    bp = np.trapezoid(psd[:, mask], freqs[mask], axis=1)
    return np.log(np.maximum(bp, 1e-12))


def _split_half_itpc_r(per_chan: list[np.ndarray], groups: np.ndarray, box, n_groups: int) -> float:
    """Odd-vs-even CR trial split-half correlation of ITPC across windows."""
    fsel, tsel = box
    h0 = np.full(n_groups, np.nan)
    h1 = np.full(n_groups, np.nan)
    for g in range(1, n_groups + 1):
        idx = np.where(groups == g)[0]
        if len(idx) < 4:
            continue
        i0, i1 = idx[0::2], idx[1::2]
        m = min(len(i0), len(i1))
        i0, i1 = i0[:m], i1[:m]
        v0 = np.mean([np.abs(pc[i0].mean(axis=0))[np.ix_(fsel, tsel)].mean() for pc in per_chan])
        v1 = np.mean([np.abs(pc[i1].mean(axis=0))[np.ix_(fsel, tsel)].mean() for pc in per_chan])
        h0[g - 1], h1[g - 1] = v0, v1
    ok = np.isfinite(h0) & np.isfinite(h1)
    if ok.sum() < 4:
        return np.nan
    return float(np.corrcoef(h0[ok], h1[ok])[0, 1])


def process_subject(num: int) -> dict:
    ts0 = time.time()
    eegfeat = _load_eegfeat()
    eegfeat.rng = np.random.default_rng(num)
    sub_str = f"S{num:02d}"
    eeg_file = ROOT / "data_in_use" / "eeg_processed" / f"{sub_str}_ready4level1.mat"
    beh_file = ROOT / "data_in_use" / "behavior" / f"{sub_str}_pertrial.txt"

    beh = pd.read_csv(
        beh_file, sep="\t", header=None,
        names=["miniblock", "pos", "target", "response", "rt", "outcome"],
    )
    beh["outcome"] = beh.outcome.str.strip()

    with h5py.File(eeg_file, "r") as h:
        E = h["EEG"]
        srate = float(np.array(E["srate"]).item())
        labels = [eegfeat.h5str(h, r[0]) for r in E["chanlocs"]["labels"]]
        times_ms = np.array(E["times"]).flatten()
        m = eegfeat.map_epochs_to_trials(h, beh)
        cr = m[m.code < 80].sort_values("trial")
        ep_idx = cr.epoch.values
        cr_w60 = (cr.trial.values - 1) // 60 + 1
        cr_w120 = (cr.trial.values - 1) // 120 + 1

        # Read the ENTIRE EEG data cube ONCE into RAM (1.4 GB -> ~1-2 s) and keep only CR epochs
        needed_chans = sorted(
            set(
                PO_ALPHA_CHANS + CP_P3_CHANS + PO_ERP_CHANS
                + POOLS_ITPC["MF"] + POOLS_ITPC["lPO"] + POOLS_ITPC["rPO"]
            )
        )
        chan_indices = [labels.index(c) for c in needed_chans]
        raw_full = E["data"][:]  # single contiguous HDF5 read: (n_trials, n_time, 64)
        cr_cube = raw_full[ep_idx][:, :, chan_indices]  # (n_cr, n_time, len(needed_chans))
        del raw_full

    chan_data = {c: cr_cube[:, :, i] for i, c in enumerate(needed_chans)}
    del cr_cube

    # 1. True phase-level 120-trial equalized ITPC + split-half reliability
    w120_rows = {w: {"sub": sub_str, "win120": w} for w in range(1, 21)}
    rel_row = {"sub": sub_str, "n_cr": int(len(cr))}
    for pool, chans in POOLS_ITPC.items():
        per_chan = []
        for c in chans:
            p, fr, tm = _theta_phase_from_array(chan_data[c], srate, times_ms)
            per_chan.append(p)
        grand = np.mean([eegfeat.itpc(pc) for pc in per_chan], axis=0)
        core_t = (tm >= 150) & (tm <= 500)
        pf, pt = np.unravel_index(np.argmax(np.where(core_t[None, :], grand, -np.inf)), grand.shape)
        fsel = np.where(np.abs(fr - fr[pf]) <= 1.0)[0]
        tsel = np.where(np.abs(tm - tm[pt]) <= 60)[0]

        vals = [eegfeat.equalized_itpc(pc, cr_w120, (fsel, tsel), reps=200) for pc in per_chan]
        n_eq = vals[0][1]
        for g in range(1, 21):
            w120_rows[g][f"itpc_{pool}"] = float(np.mean([v[0][g][0] for v in vals]))
            w120_rows[g]["n_cr_available"] = int(vals[0][0][g][1])
            w120_rows[g]["n_cr_used"] = int(n_eq)

        r60 = _split_half_itpc_r(per_chan, cr_w60, (fsel, tsel), 40)
        r120 = _split_half_itpc_r(per_chan, cr_w120, (fsel, tsel), 20)
        rel_row[f"r_half60_{pool}"] = round(r60, 4)
        rel_row[f"r_sb60_{pool}"] = round(2 * r60 / (1 + r60), 4) if r60 > -0.99 else np.nan
        rel_row[f"r_half120_{pool}"] = round(r120, 4)
        rel_row[f"r_sb120_{pool}"] = round(2 * r120 / (1 + r120), 4) if r120 > -0.99 else np.nan

    # 2. Orthogonal 60-trial EEG features
    t_pre = (times_ms >= -800) & (times_ms <= 0)
    t_base = (times_ms >= -200) & (times_ms <= 0)
    t_alpha_post = (times_ms >= 150) & (times_ms <= 600)
    t_theta_post = (times_ms >= 150) & (times_ms <= 500)
    t_n1 = (times_ms >= 130) & (times_ms <= 220)
    t_p3 = (times_ms >= 300) & (times_ms <= 550)

    alpha_pre = np.mean([_bandpower_welch(chan_data[c][:, t_pre], srate, 8.0, 14.0) for c in PO_ALPHA_CHANS], axis=0)
    alpha_post = np.mean([_bandpower_welch(chan_data[c][:, t_alpha_post], srate, 8.0, 14.0) for c in PO_ALPHA_CHANS], axis=0)
    theta_mf = np.mean([_bandpower_welch(chan_data[c][:, t_theta_post], srate, 3.0, 7.0) for c in POOLS_ITPC["MF"]], axis=0)

    erp_p3_ep = np.mean([
        (chan_data[c][:, t_p3] - chan_data[c][:, t_base].mean(axis=1, keepdims=True)).mean(axis=1)
        for c in CP_P3_CHANS
    ], axis=0)
    erp_n1_ep = np.mean([
        (chan_data[c][:, t_n1] - chan_data[c][:, t_base].mean(axis=1, keepdims=True)).mean(axis=1)
        for c in PO_ERP_CHANS
    ], axis=0)
    po_bc = np.stack([
        chan_data[c][:, t_theta_post] - chan_data[c][:, t_base].mean(axis=1, keepdims=True)
        for c in PO_ERP_CHANS
    ], axis=0)

    mf_rows = []
    for w in range(1, 41):
        mask = (cr_w60 == w)
        amp_var = float(po_bc[:, mask, :].std(axis=1, ddof=1).mean()) if mask.sum() > 1 else np.nan
        mf_rows.append({
            "sub": sub_str,
            "window": w,
            "alpha_pre_PO": float(alpha_pre[mask].mean()),
            "alpha_post_PO": float(alpha_post[mask].mean()),
            "theta_pow_MF": float(theta_mf[mask].mean()),
            "erp_P3_CP": float(erp_p3_ep[mask].mean()),
            "erp_N1_PO": float(erp_n1_ep[mask].mean()),
            "amp_var_PO": amp_var,
        })

    print(f"  [{sub_str}] done in {time.time() - ts0:.1f}s", flush=True)
    return {
        "sub": sub_str,
        "w120_rows": list(w120_rows.values()),
        "mf_rows": mf_rows,
        "rel_row": rel_row,
    }


def main():
    t0 = time.time()
    out_dir = ROOT / "output" / "eeg_features"
    print(f"Extracting 120-trial ITPC + split-half reliability + extended EEG features ({len(SUBS)} subjects, 4 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(process_subject, SUBS))

    rel_df = pd.DataFrame([r["rel_row"] for r in results]).sort_values("sub")
    rel_df.to_csv(out_dir / "itpc_splithalf_reliability.csv", index=False)
    print("\n=== Split-Half Reliability of Theta ITPC (Mean across 21 subjects) ===", flush=True)
    for col in [c for c in rel_df.columns if c.startswith("r_")]:
        print(f"  {col:16s}: mean = {rel_df[col].mean():+.3f}, median = {rel_df[col].median():+.3f}", flush=True)

    w120_itpc = pd.DataFrame([row for r in results for row in r["w120_rows"]])
    beh60 = pd.read_csv(ROOT / "output" / "behavior_windows.csv")
    beh60["win120"] = (beh60["window"] - 1) // 2 + 1
    beh120 = beh60.groupby(["sub", "win120"], as_index=False).agg(
        n_target=("n_target", "sum"),
        hits=("hits", "sum"),
        false_alarms=("false_alarms", "sum"),
        n_nontarget=("n_nontarget", "sum"),
        mean_rt_hits=("mean_rt_hits", "mean"),
    )
    beh120["hit_rate"] = beh120["hits"] / beh120["n_target"]
    beh120["fa_rate"] = beh120["false_alarms"] / beh120["n_nontarget"]
    beh120["post_incentive"] = (beh120["win120"] > 15).astype(int)
    all120 = beh120.merge(w120_itpc, on=["sub", "win120"], how="left")
    all120.to_csv(out_dir / "all_window120_itpc.csv", index=False)

    mf_df = pd.DataFrame([row for r in results for row in r["mf_rows"]])
    base60 = pd.read_csv(out_dir / "all_window_itpc.csv")
    multi60 = base60.merge(mf_df, on=["sub", "window"], how="left")
    multi60.to_csv(out_dir / "all_window_multifeat.csv", index=False)

    print(f"\nSaved all_window120_itpc.csv ({len(all120)} rows) and all_window_multifeat.csv ({len(multi60)} rows) in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
