# UCI 501 external evaluation

The completed study evaluates all six frozen models on all 12 Beijing stations in 2015 and 2016. It contains 514,489 scored station-origin-horizon pairs per model and 3,086,934 saved predictions. No external refitting or model selection was performed.

## Results

- External-result summary and figures: [reports/external_evaluation/](../reports/external_evaluation/).
- Primary evidence: results/external/uci501_2015_2016/.
- Source data: data/external/uci501/.
- Current tools: scripts/external_evaluation/.
- Exact source executed during prediction and initial scoring: results/external/uci501_2015_2016/source_snapshot/.

The 24-hour overall/Q90 station-macro MAEs are 55.38/131.30 for persistence, 54.63/175.42 for HistGB, and 53.64/171.72 for LSTM (ug/m3). Overall improvement combined with Q90 degradation occurs in 9/12 HistGB stations and 11/12 LSTM stations. Persistence now leads Q90 at 6 and 12 hours, whereas Chronos-2 led these conditions on the original series. See the complete report for year differences and coverage.

## Recompute saved evidence without foundation-model weights

From the code root, with NumPy and pandas installed:

    python scripts/external_evaluation/verify_saved.py

This verifies all recorded output hashes and independently recomputes all 2,592 station-period regression rows and station-macro means. It does not load checkpoints or rerun inference. The scores and counts must match exactly within the recorded floating-point tolerance.

## Original checks and a small external-interface check

With requirements-core.txt installed:

    python scripts/run_checks.py
    python scripts/external_evaluation/test_external.py
    python scripts/verify_results.py

The 59 original checks and three new checks passed. The original source, model weights, experiment configuration and saved 2014 predictions remain unchanged. The test suite does not replace the full saved-score audit.

## Resume inference or regenerate summaries

The original environment used an RTX 5070 and the recorded core/TSFM packages. Large foundation weights are excluded from delivery; restore their exact revisions with scripts/download_pretrained.py when needed. The complete runtime package versions are recorded in results/external/uci501_2015_2016/Environment.json.

    python scripts/download_pretrained.py
    python scripts/external_evaluation/restore_uci501_archive.py
    python scripts/external_evaluation/run_batched.py
    python scripts/external_evaluation/summarize_external.py

The repository includes the 12 extracted station CSVs. The restore command recovers the original archive and verifies its frozen hash for the GPU runner. The runner checks the frozen inputs and sources, skips hash-verified completed jobs and writes new jobs atomically. In the delivered completed run, all 144 jobs should be skipped. Do not delete completed predictions to repeat an evaluation silently. A new scientific evaluation requires a separate run directory and protocol.

TimesFM batching was changed from the library default of 1 to 256 after an original-validation equivalence check. The four horizon calls are retained. Maximum absolute difference across 256 original-validation predictions was 0.00042725 ug/m3; both threshold flags matched. The exact amendment and probe predictions are included. Chronos-2 uses the original adapter unchanged.

## Organization and provenance

The new tools initially ran under experiments/external_evaluation. The original static isolation scanner restricts that tree to its 2010-2014 access-layer protocol. External-data ingestion and result analysis were subsequently placed under scripts/external_evaluation, alongside other artifact/data utilities, while preserving the original scanner. Relocation_Record.json identifies the active files and the exact executed source snapshot. Import paths and source-resolution paths changed; predictions and score definitions did not.

Source: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

The official outer archive contains additional files. Only the 12 original PRSA_Data_*_20130301-20170228.csv station files in the nested PRSA2017 archive are used. The downloaded archive and each selected station file are hashed in freeze.json. The original UCI 381 data and checkpoints are retained in the reproduction package because frozen model provenance and original regression checks depend on them.

For the final 24-hour Chronos-2 alert comparison, run `python scripts/external_evaluation/compare_chronos2_alert_rules.py --output-dir alert_rule_check`. This CPU check uses saved forecasts and keeps the formal output files unchanged. See the [project overview](../README.md) for the full experiment sequence.
