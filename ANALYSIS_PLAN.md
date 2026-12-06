# Pre-specified Analysis Plan

Fixed on 2026-11-23, before running any of the analyses below. Results already computed by
`08_evaluate_cv.py`, `09_sensitivity.py` and `12_ablation_and_multifeat.py` are prior work and are not
re-labelled as confirmatory.

The report's main claims come only from the **primary analysis** (§2). Everything in §3 is a
pre-specified robustness check, and everything in §4 is exploratory and is labelled as such in the
report.

## 1. Fixed model settings

| Setting | Value | Note |
|---|---|---|
| Data | 21 participants × 40 windows of 60 trials (`output/eeg_features/all_window_itpc.csv`) | |
| Latent state | z ∈ {Engaged, Lapsed}, 2-state time-varying Binomial HMM, regimes early (windows 0–14), late, intervene (29) | as in `05_fit_hmm.py` |
| Observation model | `cal5_mean_4bin`: mean theta ITPC over MF/lPO/rPO, causal baseline = mean of first 5 windows, 4 quantile bins from training data | **Chosen after seeing LOPO and 3-fold results; the report states this.** |
| Intervention cost | c = 2.5 hits | |
| Repetition decay | δ = 0.8 (agent and environment, except in §3.1) | |
| Horizon | 40 windows, 39 decisions | |
| Solvers | PBVI with 101 belief points; QMDP | |
| Episodes | 3000 per policy per environment, the same seed for every policy (common random numbers) | |

Policies: Never, Fixed@60m, MyopicEEG, BlindPBVI (same POMDP, EEG ignored), QMDP, PBVI, and
OracleMDP. OracleMDP sees the true state and is shown only as a reference. It is not a valid
upper bound when the model is wrong.

## 2. Primary analysis: repeated random group splits

**Protocol** (new script `13_repeated_splits.py`, reusing functions from `08_evaluate_cv.py`):

1. Run R = 100 splits. For split r, use `numpy.random.default_rng(20261202 + r)` to draw 7 test
   participants. The remaining 14 are the training set.
2. Training set: fit the HMM (15 restarts), the bin edges and O(o|z). Build the agent POMDP, then
   solve PBVI and QMDP and tune MyopicEEG.
3. Test set: fit an independent HMM on the 7 test participants only. Build the environment POMDP
   using the training bin edges. This matches `_eval_one_group_fold` in `08_evaluate_cv.py`.
4. Simulate every policy in the test environment and record mean net hits per policy.

**Primary contrasts** (net hits, policy A minus policy B):

| ID | Contrast | Question |
|---|---|---|
| C1 | PBVI − Never | Does planned intervention improve sustained attention? |
| C2 | PBVI − BlindPBVI | Does EEG add value beyond intervention scheduling alone (VOI)? |

Secondary contrasts (reported, not used for the main claim): PBVI − Fixed@60m, PBVI − MyopicEEG,
PBVI − QMDP, BlindPBVI − Never.

**Statistics.**
- Splits share participants, so a plain t-test over the 100 splits would be too optimistic.
- Instead, use the corrected resampled t-test (Nadeau & Bengio, 2003):
  - Variance: var × (1/R + n_test/n_train) = var × (1/100 + 7/14).
  - Report the mean contrast, the corrected 95% CI and the corrected p-value.
- Also report the 2.5–97.5 percentile range of the contrast across splits, and the fraction of
  splits where the contrast is above 0.
- Correct the two primary contrasts with Holm's method. Secondary contrasts are not corrected and
  are marked as such.

**Decision rules (fixed now).**
- C1 supported if the Holm-adjusted corrected p < .05 and the mean is above 0.
- C2 supported if the Holm-adjusted corrected p < .05 and the mean is above 0. If the CI includes
  0, the report says "no evidence that EEG adds value beyond scheduling at c = 2.5". It does not
  say EEG "helps" or "trends toward helping".

**Data-quality rule.**
- Keep every split. Report how many splits had a test-environment ρ < 0.05, which is the
  fold-1 situation seen in the 3-fold CV.
- Repeat C1 and C2 without those splits as a sensitivity check only.

**Kept as secondary evidence.** The existing 21-fold LOPO results in `output/results/lopo_summary.csv`
stay as they are. They use individual Empirical-Bayes simulators whose ρ is mostly set by the prior,
so they are not the primary test.

## 3. Pre-specified robustness checks

All checks use the same R = 100 splits and seeds as §2. If compute time is tight, they use the first
30 splits, and the report says so.

### 3.1 Wrong δ assumption
- The agent always plans with δ = 0.8.
- The test environment uses δ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}.
- Report C1 and C2 for each environment δ.
- Repeated-intervention decay is not identified by the data, which is why this check matters.

### 3.2 Wrong ρ assumption
- The agent keeps its fitted ρ.
- Only the environment's ρ is set to {0.30, 0.45, 0.60, 0.75, 0.90}.
- This replaces the current c–ρ grid in `09_sensitivity.py`. That grid overrides the agent and the
  environment with the same value, so it is not a mismatch test.

### 3.3 Cost sweep
- Set c ∈ {1, 2, 2.5, 3, 4, 5, 6, 8}.
- Report C1, C2, and PBVI minus the best baseline. **BlindPBVI is counted as a baseline here**,
  unlike in `09_sensitivity.py`.

## 4. Parameter-uncertainty evaluation (planned for 2026-12-03; robustness, not out-of-sample)

- Solve the policies once on all 21 participants.
- Draw B = 200 bootstrap resamples of participants. Fit a 2-state HMM to each resample and use it as
  an environment.
- Report how C1 and C2 are distributed across those environments.
- This answers "does the policy ranking survive the uncertainty in ρ (95% CI [0.31, 0.89]) and in
  the transition rates?". It is not a held-out test, and the report says so.

## 5. Exploratory only

None of these can change the primary conclusion:
- the other observation models (`raw_3pool_NB_3bin`, `cal5_3pool_NB_3bin`)
- the multi-feature model
- the 120-trial windows
- the 3-state HMM
- a time-conditioned O(o|z, t) or detrended ITPC, if time allows

## 6. Wording rules for the report

- Do not say "EEG proves", "empirical proof" or "captures X% of the Oracle gap".
- Say "Oracle" only as a reference under a correctly specified model.
- Disclose that `cal5_mean_4bin` was chosen after the earlier results were seen.
- State that the EEG–state separation shrinks after per-participant time detrending: p = .0019
  becomes p = .052, and the mean difference drops from .0216 to .0089.

## 7. Running

On this Mac, joblib workers can segfault in numpy matrix products. Limit threads and workers when
running; this does not change the results:

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=4 python OSF/code/13_repeated_splits.py
```

Outputs go to `OSF/output/results/`.
