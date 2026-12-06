# Original head-only fine-tuning

Freeze each backbone and train independent native output deltas for 1/6/12/24 h (5,120 TimesFM or 3,072 Chronos-2 independent coefficients). Compare ordinary and 3× weighting for training targets >218. Validation selects 3×, epoch 3 for TimesFM and 3×, epoch 1 for Chronos-2. Choose on 2013 using both overall and high-hour +24h errors; freeze before rescoring 2014 and the external 12 sites. These periods had previously been studied; they are not blind prospective tests. Predictions are not blended or post-processed by another predictor.

From `03_Code/`, run `python scripts/verify_finetuning.py` for the saved results. To train again, use the matching GPU environment and downloaded base checkpoints. In PowerShell:

```powershell
$env:PM25_PROJECT=(Resolve-Path .).Path
$folder=Join-Path $env:PM25_PROJECT 'supplemental_studies/foundation_head_v1'
$env:PM25_RUN=Join-Path $folder 'new_run'
python "$folder/code/train.py"
python "$folder/code/evaluate.py"
python "$folder/code/summarize.py"
```

The run directory must initially be empty. `run/freeze.json` records versions and hashes. The recorded run, its 25 prediction partitions and primary comparison are included. `run/tables/primary_24h.csv` contains all-hours and high-hours comparisons versus both zero-shot and persistence. The example file consists of 72 source validation readings ending 2013-01-08 03:00.
