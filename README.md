# When to Intervene on Lapsing Attention: A POMDP Analysis of EEG-Guided Timing

Code, results and paper source for an AA228/CS238 (Stanford, *Decision Making under Uncertainty*) final project.

Attention declines over long tasks, and a well-timed intervention can restore it, but each intervention has a cost and its effect may fade with repetition. We cast intervention timing as a finite-horizon POMDP:

- **Hidden state:** engaged vs. lapsed attention.
- **Observation:** an EEG marker (theta inter-trial phase coherence, ITPC).
- **Decision:** once per 60-trial window, whether to intervene.

The model is fit to an open 80-minute EEG dataset of 21 participants (Reteig et al., 2019) and solved with point-based value iteration (PBVI). BlindPBVI, the same planner with the EEG removed, isolates the value of the EEG.

## Main results

All results come from a held-out evaluation over 100 random group splits (14 training / 7 test participants), specified in [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md) before it was run.

| Contrast (net hits per session) | Mean | Corrected 95% CI | Splits > 0 |
|---|---|---|---|
| **C1** PBVI − Never (does planned intervention help?) | +7.5 | [−4.6, 19.7] | 86% |
| **C2** PBVI − BlindPBVI (does EEG add value?) | −0.07 | [−5.1, 4.9] | 63% |

- **Scheduling.** Belief-based planning tended to beat never intervening, but the gain was not statistically established. It grew with intervention efficacy and shrank with cost.
- **EEG.** There was no evidence that the EEG added value for new participants. C2 stayed between −0.3 and +1.0 in every robustness condition.
- **Permutation control.** Within the participants it was fit to, the EEG did carry state information (+1.5 hits, removed by a within-participant shuffle), but this did not transfer across people.

See [`paper/`](paper/) for the full write-up.

## Repository layout

```
ANALYSIS_PLAN.md       pre-specified analysis plan (committed before the main analyses)
requirements.txt       pinned Python dependencies
code/                  analysis pipeline, scripts 01–17 (run in numeric order)
output/
  results/             evaluation results (CSV)
  models/              fitted HMM and observation-model parameters
  figures/paper/       figures used in the paper (PNG + PDF)
paper/                 LaTeX source (IEEE conference format), bibliography and figures
data_in_use/           place the downloaded dataset here (not included; see below)
```

## Data

This repository does **not** include the dataset. It belongs to its authors and is available from their OSF project: <https://osf.io/emf9h/>.

> Reteig, L. C., van den Brink, R. L., Prinssen, S., Cohen, M. X., & Slagter, H. A. (2019). Sustaining attention for a prolonged period of time increases temporal variability in cortical responses. *Cortex*, 117, 16–32. <https://doi.org/10.1016/j.cortex.2019.02.016>

Download the files below from the OSF project and place them as follows. Folder names must match, because the scripts use these paths.

```
data_in_use/
  behavior/
    S??_pertrial.txt            per-trial behavior, 21 participants
    MFBrain_behav_data.mat
    SDT.csv
    motivation_aversion.csv
  eeg_statistics/ITPC/
    10m_peak_ITPC_*.txt          authors' block-level ITPC (used to validate our pipeline)
  eeg_processed/
    S??_ready4level1.mat         preprocessed EEG, MATLAB v7.3 (~1.5 GB each, ~31 GB total)
```

The preprocessed EEG is only needed for scripts 02, 03 and 11, which build `output/eeg_features/`. Every later script reads `output/eeg_features/all_window_itpc.csv`.

## Setup

Python 3.13.

```bash
git clone https://github.com/yunjin-lim/pomdp-eeg-attention.git
cd pomdp-eeg-attention
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run all scripts from the repository root. Each script writes to `output/`.

| Scripts | What they do | Outputs |
|---|---|---|
| `01` | Per-window behavior; incentive effect and hit-rate slope tests | `output/behavior_windows.csv` |
| `02`–`03` | Theta ITPC per 60-trial window from the preprocessed EEG; validation against the authors' block ITPC | `output/eeg_features/` |
| `04` | EEG diagnostics | `output/results/eeg_diagnostics_*.csv` |
| `05` | 2- and 3-state Binomial HMMs (model comparison, Table I) | `output/models/hmm_*` |
| `06` | Observation model O(o \| z) | `output/models/obs_*` |
| `07` | POMDP model, PBVI / QMDP solvers and baseline policies (library used by later scripts) | — |
| `08`–`12` | Earlier exploratory analyses: leave-one-participant-out and 3-fold evaluation, sensitivity, extensions (paper Appendix B) | `output/results/` |
| `13` | **Primary analysis:** 100 repeated group splits (Table II, Fig. 3) | `output/results/repeated_splits_*.csv` |
| `14` | Pre-specified robustness checks (Fig. 5) | `output/results/robustness_*.csv` |
| `15` | Parameter-uncertainty evaluation (200 bootstrap environments) | `output/results/param_uncertainty_*.csv` |
| `16` | Exploratory EEG permutation control (Fig. 6) | `output/results/permutation_eeg_*.csv` |
| `17` | All paper figures | `output/figures/paper/` |

Example:

```bash
python code/01_behavior_analysis.py
python code/03_run_all_eeg.py            # calls 02 for all 21 participants
python code/05_fit_hmm.py
# ...
python code/13_repeated_splits.py
python code/17_paper_figures.py
```

**macOS:** run scripts 08, 09 and 13–16 with

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=4 python code/13_repeated_splits.py
```

Otherwise parallel workers crash intermittently. Scripts 14–16 cache per-split results and resume after a crash.

**Run time** on a 12-core laptop: script 13 takes about 3 minutes; scripts 15 and 16 take about 13 minutes each.

**Reproducibility.** All random seeds are fixed (paper Appendix A). A full rerun reproduced the evaluation result files byte-for-byte and all other outputs to numerical precision.

### Paper figure ↔ file

| Paper | File |
|---|---|
| Fig. 1 | `fig1_task_behavior` |
| Fig. 2 | `fig2_pomdp_structure` |
| Fig. 3 | `fig4_primary` |
| Fig. 4 | `fig3_schedule` |
| Fig. 5 | `fig5_robustness` |
| Fig. 6 | `fig6_eeg_value` |

## License

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The dataset is not covered by this license; it belongs to Reteig et al. and is available from their OSF project.
