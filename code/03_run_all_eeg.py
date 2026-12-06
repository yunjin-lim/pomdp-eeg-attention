"""
03_run_all_eeg.py
-----------------
Run 02_eeg_window_features.process() for all 21 participants and collect
(1) a validation summary and (2) one combined window table for modeling.

Run from the repository root:
    python code/03_run_all_eeg.py            # all 21 participants
    python code/03_run_all_eeg.py S04 S05    # only these

Outputs (output/eeg_features/):
    eeg_validation_summary.csv   one row per participant (trial matching, CR counts,
                                 peaks, correlation with the authors' block ITPC)
    all_window_itpc.csv          21 x 40 rows, joined with output/behavior_windows.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBS = [1, 3, 4, 5, 6, 7, 8, 11, 12, 15, 16, 18, 19, 21, 22, 23, 25, 27, 28, 29, 30]

# import 02_eeg_window_features.py (its file name starts with a digit)
spec = importlib.util.spec_from_file_location("eegfeat", ROOT / "code" / "02_eeg_window_features.py")
eegfeat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eegfeat)


def main():
    subs = [int(s.lstrip("S")) for s in sys.argv[1:]] or SUBS
    out_dir = ROOT / "output" / "eeg_features"
    rows = []
    for n in subs:
        t0 = time.time()
        try:
            s = eegfeat.process(n)
            s["status"] = "ok"
        except Exception as e:                      # keep going; report the failure
            s = {"sub": f"S{n:02d}", "status": f"error: {e}"}
            print(f"[S{n:02d}] FAILED: {e}")
        s["seconds"] = round(time.time() - t0)
        rows.append(s)

    summ = pd.DataFrame(rows)
    summ_path = out_dir / "eeg_validation_summary.csv"
    if len(subs) < len(SUBS) and summ_path.exists():   # partial run: update existing rows
        old = pd.read_csv(summ_path)
        summ = pd.concat([old[~old["sub"].isin(summ["sub"])], summ]).sort_values("sub")
    summ.to_csv(summ_path, index=False)

    # combined table: all participants' window ITPC + behavior
    win = pd.concat([pd.read_csv(f) for f in sorted(out_dir.glob("S??_window_itpc.csv"))])
    beh = pd.read_csv(ROOT / "output" / "behavior_windows.csv")
    allw = beh.merge(win, on=["sub", "window"], how="left")
    allw.to_csv(out_dir / "all_window_itpc.csv", index=False)

    cols = ["sub", "status", "match_rate", "n_cr", "cr_per_window_min",
            "r_authors_MF", "r_authors_lPO", "r_authors_rPO"]
    print("\n" + summ[[c for c in cols if c in summ]].to_string(index=False))
    print(f"\nsaved {summ_path.relative_to(ROOT)} and all_window_itpc.csv ({len(allw)} rows)")


if __name__ == "__main__":
    main()
