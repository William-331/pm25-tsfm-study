# Project Implementation TODO List

**Project:** Beijing PM2.5 Time-Series Foundation Model Study  
**Purpose:** Track every major task from data validation to the final report while preserving strict train/validation/test isolation.  
**Status legend:** `[ ]` not started · `[~]` in progress · `[x]` completed · `[!]` blocked or requires a decision

> This list is an execution checklist, not evidence that a task has already been completed. Future model and experiment directories remain empty until their corresponding tasks are implemented.

---

## 0. Governance and reproducibility

- [x] Create the project directory structure.
- [x] Preserve existing Word and PDF report deliverables.
- [x] Preserve the existing time-series figure.
- [x] Write the data-isolation protocol.
- [x] Write the controlled data-access module.
- [x] Write the initial data audit script.
- [x] Implement the common 72-hour sample builder with horizon alignment tests.
- [x] Implement Persistence and Seasonal Naive development baselines.
- [x] Implement development-only regression metrics.
- [x] Run the first Training/Validation baseline experiment without loading Test targets.
- [x] Record the canonical raw-file hash in a machine-readable configuration file.
- [x] Decide how the second raw CSV differs from the canonical CSV.
- [x] Create an experiment manifest format containing code version, data hash, random seed, configuration, and outputs.
- [x] Define naming conventions for runs, predictions, tables, figures, and logs.
- [x] Define which files are development-only and which files are formal results.
- [x] Add a final pre-test freeze checklist and sign-off record (`experiments/final_evaluation/freeze.py`); amendments archive the previous record in `experiments/final_evaluation/freeze_history/`.
- [ ] Ensure every formal result can be regenerated without using a notebook state.

## 1. Data inventory and raw-data validation

- [x] Place the candidate raw files in `data/raw/`.
- [x] Place the existing derived feature file in `data/processed/` without treating it as trusted.
- [x] Identify the canonical raw CSV currently used by the access layer.
- [x] Compare both raw CSV files by:
  - [x] row count;
  - [x] column names and order;
  - [x] timestamp coverage;
  - [x] duplicate timestamps;
  - [x] missing values by column;
  - [x] PM2.5 values and summary statistics;
  - [x] meteorological values;
  - [ ] exact row-level differences (not yet timestamp-aligned; current audit records this limitation).
- [x] Write the comparison result to a permanent audit record.
- [ ] Verify whether `data/raw/beijing_pm25.zip` is a valid archive; do not execute files from it.
- [ ] Record the source and provenance of the selected raw CSV.
- [x] Add checks that reject unexpected schema, duplicate timestamps, unsorted timestamps, and missing years.
- [ ] Confirm that the selected file is never modified in place.

## 2. Dataset and partition policy

- [x] Fix the chronological split:
  - [x] Training: 2010–2012;
  - [x] Validation: 2013;
  - [x] Test: 2014.
- [x] Verify that the three partitions are disjoint and exhaustive.
- [x] Seal test targets during development access.
- [ ] Add explicit partition metadata to the experiment configuration.
- [ ] Decide whether validation can be used repeatedly for tuning and document the limitation.
- [ ] Define the exact forecast-origin eligibility rule for each horizon.
- [ ] Define how missing observations invalidate an input window.
- [ ] Define how missing target values affect each metric's denominator.
- [ ] Define whether an input window may cross the boundary between partitions.
- [ ] Ensure no scaler, encoder, threshold, or imputation parameter is fitted outside Training.

## 3. Data preprocessing and feature construction

- [ ] Implement a reproducible raw-data loader in `src/data/`.
- [x] Construct a validated timestamp column.
- [x] Convert `NA` to missing values without silently changing target semantics.
- [x] Preserve the original PM2.5 target separately from any model input representation.
- [x] Define short-gap input handling using only information available before the forecast origin.
- [x] Define long-gap handling and invalid-window rules.
- [x] Keep missingness indicators where appropriate.
- [x] Implement past-only lag features.
- [x] Implement past-only rolling features with explicit right-aligned windows.
- [x] Prohibit centered rolling windows and future-looking interpolation.
- [x] Implement cyclic calendar features using timestamp metadata only.
- [x] Handle categorical wind-direction encoding without fitting on Validation or Test.
- [x] Fit target and feature scalers on Training only.
- [ ] Serialize Training-fitted preprocessing parameters.
- [ ] Add unit tests for leakage cases:
  - [ ] future target changes cannot alter an input at time `t`;
  - [ ] Validation/Test statistics cannot change Training scalers;
  - [ ] a centered rolling window is rejected;
  - [ ] an invalid missing-target window is excluded.
- [ ] Audit `data/processed/air_clean(1).csv`; do not use it formally until its generation process is verified.

## 4. Forecasting sample builder

- [x] Implement a common sample builder for all model families.
- [x] Use the preliminary input window of 72 hours.
- [x] Support forecast horizons of 1, 6, 12, and 24 hours.
- [x] Represent every sample with:
  - [x] forecast origin;
  - [x] target time;
  - [x] horizon;
  - [x] input values;
  - [ ] input missingness indicators;
  - [x] target value or target-validity flag;
  - [ ] partition name.
- [x] Prevent a sample from reading beyond its forecast origin.
- [x] Ensure all models use identical forecast origins and valid targets.
- [x] Add tests for off-by-one errors and horizon alignment.
- [x] Add a leakage audit that checks the maximum timestamp visible in every input window (asserted in `make_requests`).

## 5. Baseline models

- [ ] Implement Persistence in `src/models/baselines/`.
- [ ] Implement Seasonal Naive using the previous-day same-hour value.
- [ ] Specify behavior when the required historical value is missing.
- [ ] Ensure baselines do not access future values.
- [ ] Create baseline experiment runners in `experiments/baselines/`.
- [ ] Save predictions with origin, target time, horizon, model name, and validity flags.
- [ ] Run baselines on Training/Validation development workflows only at first.
- [ ] Choose any baseline-specific rule using Validation, never Test.
- [ ] Freeze baseline configuration before final Test evaluation.

## 6. Evaluation metrics and event definitions

- [ ] Implement overall MAE.
- [ ] Implement overall RMSE.
- [ ] Implement optional probabilistic metrics only if probabilistic outputs are available.
- [ ] Compute metrics separately for horizons 1, 6, 12, and 24.
- [ ] Compute Training-only Q90 and Q95 thresholds.
- [ ] Confirm threshold units and strict/non-strict exceedance convention.
- [x] Define missing-value behavior for threshold analysis.
- [x] Define event merging (`max_gap`) before looking at Test results.
- [x] Define minimum event duration if one is used.
- [x] Implement extreme-period MAE and RMSE.
- [x] Implement mean bias during high-concentration periods.
- [x] Implement peak error and peak timing error (`src/evaluation/episode_metrics.py`).
- [x] Implement Precision, Recall, and F1 for pointwise exceedance (these are hour-level, not episode-level).
- [x] Implement episode hits, misses, false alarms, hit rate, false alarm ratio, CSI and warning lead time (3-hour matching tolerance, set in the configuration).
- [x] Record the gap since the previous episode so lead times can be reported for isolated episodes; short gaps let a carried-over level count as a warning.
- [x] Correct and test the current episode function so NaN handling matches its documented rule.
- [x] Add metric unit tests with hand-computed examples.
- [ ] Ensure Test labels are loaded only by the final-evaluation entry point.

## 7. Trained target-series models

### 7.1 LightGBM

- [ ] Define the exact past-only feature set.
- [ ] Fit only on Training samples.
- [ ] Select hyperparameters using Training/Validation.
- [ ] Record early stopping rules.
- [ ] Evaluate one horizon at a time or document the multi-output design.
- [ ] Save model configuration and predictions.

### 7.1a Exploratory HistGradientBoosting (not LightGBM)

- [x] Use target-only features from exactly 72 observed hours, including the latest value.
- [x] Fit only on Training; disable random internal early stopping.
- [x] Compare two predeclared candidates using Validation MAE per horizon.
- [x] Evaluate Persistence, Seasonal Naive and the tree on identical samples.
- [x] Save full Validation predictions, candidate scores, selected settings and a hashed run manifest.
- [x] Calculate Q90/Q95 regression errors and pointwise exceedance classification scores.
- [x] Pass eight synthetic pipeline tests without accessing real Test data.
- [x] Persist model checkpoints for final evaluation; the runner reloads the checkpoint and checks that every Validation prediction is identical.

**Correction:** Earlier checks under LightGBM referred to the exploratory sklearn model, not actual LightGBM. Peak/timing error has since been implemented in `episode_metrics.py`. Older tree results used weather features and different sample eligibility and must not be directly compared with target-only baselines.

**Access limitation:** Isolation is enforced in project code (split files, hash checks, origin-scoped harness, static scan), not by OS permissions. An interactive session can still open the raw or sealed files. Historical 2014 exploratory statistics were previously inspected; this must be disclosed rather than claiming the entire test period has never been seen.

### 7.2 LSTM-MSE

- [x] Define input tensor shape and missingness representation.
- [x] Fit only on Training windows.
- [x] Select architecture and training hyperparameters using Validation.
- [x] Set and record random seeds.
- [x] Use deterministic Training-only training control (fixed seed and a fixed 30 epochs; no early stopping).
- [x] Save the best checkpoint and training log.
- [x] Save predictions in the common format.

### 7.3 Optional LSTM-Quantile

- [ ] Decide whether project time permits probabilistic forecasting.
- [ ] Define quantiles and pinball loss before testing.
- [ ] Validate interval coverage and interval width.
- [ ] Keep this model optional and do not let it delay the core comparison.

## 8. Zero-shot time-series foundation models

- [x] Confirm package and environment requirements for TimesFM 3.0.2 (actual TimesFM 2.5 API) and Chronos-2 2.3.2.
- [x] Record model versions and pretrained checkpoint identifiers.
- [x] Verify input frequency and input-format requirements.
- [x] Verify context-length requirements.
- [x] Verify output horizon behavior.
- [x] Implement one wrapper per model under `src/models/tsfm/`.
- [x] Pass only context ending at the forecast origin.
- [x] Prevent wrappers from loading held-out target values during development.
- [x] Use Validation only for evaluation; wrappers are zero-shot and have no tuned settings.
- [x] Record inference time and resource requirements (CPU and RTX 5070 GPU, local-only).
- [x] Clearly distinguish zero-shot inference from fine-tuning.
- [x] Treat fine-tuning as optional and Training-only.
- [x] Document pretrained checkpoint hashes and local-only limitation.
- [x] Implement multi-model final preparation gates for tree/LSTM joblib and TSFM local artifacts, with identical-request evaluation design and prediction-first output ordering.
- [x] Full GPU Validation run (`20261110T112553Z_09d6633c`) completed with reload verification and the metadata required by the final gate.

## 9. Optional meteorological-covariate experiments

- [ ] Decide whether covariates are part of the core experiment or an extension.
- [ ] Use `DEWP`, `TEMP`, `PRES`, `cbwd`, `Iws`, `Is`, and `Ir` only under an explicit availability assumption.
- [ ] Distinguish historical observations from future weather forecasts.
- [ ] Do not use future observed weather as if it were available at prediction time.
- [ ] Compare target-only and covariate-enabled models under the same split and origins.
- [ ] Report the covariate experiment separately from the main comparison.

## 10. Experiment management

- [ ] Create frozen configuration files for each model family.
- [ ] Include data hash, split, horizon, context length, preprocessing, seed, and model settings.
- [ ] Create a development run command that cannot unlock Test targets.
- [ ] Create a separate final-evaluation command requiring an explicit frozen configuration.
- [ ] Record stdout/stderr and runtime metadata.
- [ ] Save predictions before calculating summary metrics.
- [ ] Prevent result files from being used as model inputs.
- [ ] Add a run manifest to every output directory.
- [ ] Mark any exploratory run as `development_only`.
- [ ] Stop and invalidate a run if an access-policy error occurs.

## 11. Final test evaluation

- [x] Freeze model list, hyperparameters, preprocessing, event rules, and metric definitions (six models; see `freeze_record.json`).
- [ ] Confirm that no Test metric has been used for model selection.
- [x] Record the final configuration hash (implemented in the freeze record; applied when the freeze is run).
- [x] Unlock Test targets only through the final-evaluation entry point (`run_final_evaluation.py`, refuses to run unless the freeze record matches).
- [x] Generate Test predictions for every selected model and horizon through the gated entry point.
- [x] Store raw prediction records and validity flags.
- [x] Generate overall and high-concentration metrics.
- [x] Generate event-detection metrics.
- [x] Do not modify the model after viewing final Test results (any code, configuration, split or checkpoint change blocks the evaluation; a completed evaluation cannot be repeated).
- [ ] If a change is necessary, mark the previous result as development-only and repeat the freeze procedure.

## 12. Results, figures, and interpretation

- [x] Create machine-readable result tables in `results/tables/` (`reports/build_final_tables.py`).
- [ ] Create figures in `results/figures/` only from saved prediction files.
- [ ] Keep exploratory figures separate from formal result figures.
- [ ] Report uncertainty or repeated-run variation for stochastic models where feasible.
- [ ] Compare overall and high-concentration performance separately.
- [ ] Check for systematic peak underestimation.
- [ ] Check for onset delay and peak timing error.
- [ ] Check whether model ranking changes with horizon.
- [ ] Avoid claiming city-wide or current operational forecasting.
- [ ] Avoid calling Q90/Q95 events official pollution levels without a justified standard.
- [ ] Report limitations, especially single-station scope and airport meteorological context.

## 13. Report and presentation

- [ ] Preserve the original Word report.
- [ ] Locate or recreate the genuine LaTeX source without overwriting existing deliverables.
- [ ] Compile the final PDF only after the experimental results are stable.
- [ ] Keep the six-section report structure:
  1. Abstract;
  2. Introduction;
  3. Related Works;
  4. Methodology;
  5. Progress/Results;
  6. Next Steps/Limitations.
- [ ] Keep approximately five or six references.
- [ ] Use undergraduate-appropriate wording.
- [ ] Clearly separate completed work from planned work.
- [ ] Keep the existing time-series plot unless a replacement is justified.
- [ ] Do not present planned experiments as completed results.
- [ ] State the data split and leakage controls clearly.
- [ ] State that the study uses one historical Beijing monitoring series.
- [ ] Include the final data-access and evaluation limitations.

## 14. Final quality checks

- [ ] Run all unit tests.
- [ ] Run the raw-data audit.
- [ ] Run the leakage tests.
- [x] Verify no model imports the sealed Test-target function during training (static scan in `src/data/test_data_isolation.py`).
- [ ] Verify all formal results have matching configurations and prediction files.
- [ ] Verify all figures can be regenerated from saved outputs.
- [ ] Verify the report numbers match the final result tables.
- [ ] Verify no uncommitted temporary or lock files are included in formal deliverables.
- [ ] Verify no secrets, credentials, or unrelated files are included.
- [ ] Archive the final configuration, code version, data hash, results, and report.

## Data isolation (code level)

- [x] Physically split the canonical CSV into `data/splits/` and `data/sealed/` with a hash manifest.
- [x] Make the access layer read only split files and verify their hashes.
- [x] Add a static scan that fails if project code bypasses the access layer.
- [x] Give models only the 72-hour context for each forecast origin during evaluation (`src/evaluation/harness.py`; models in `src/models/` may not import the data-access layer).
- [ ] Optional: OS-level isolation (separate account or container without access to `data/raw/` and `data/sealed/`).

## Current next actions

1. Review the final report draft (`reports/final_report/Final_Report.docx`).
2. Produce the PDF only after the group approves the draft.
