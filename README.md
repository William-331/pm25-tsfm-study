# Beijing PM2.5 forecasting: when do model rankings transfer?

我们用 UCI 381 单站数据开发六种预测方法，再用 UCI 501 的 12 个北京站点检验冻结模型。相对持续性基线，24 小时预测中，LSTM 在 11/12 站、HistGB 在 9/12 站降低了总体 MAE，却提高了高污染小时的 MAE。Chronos-2 在原站 6、12 小时的 Q90 优势在外部站点平均结果中未复现。

[整合版论文（第 IV-I 节、表 XII）](reports/final_report/Final_Report.pdf) · [答辩 PPT（第 16 页）](reports/presentation/Sky_Clouds/PM25_Sky_Clouds.pptx) · [中文讲稿](reports/presentation/Sky_Clouds/Presentation_Notes_ZH.md) · [外部验证说明](docs/EXTERNAL_EVALUATION.md)

## How to review the experiment

Start at the repository root, with the core dependencies installed as described below.

| Purpose | Command |
|---|---|
| Run the two baselines and the fitted tree/LSTM on 32 validation requests | `python scripts/demo.py` |
| Verify the frozen 2014 scores from saved predictions | `python scripts/verify_results.py` |
| Verify 144 external prediction files and recompute station and network regression scores | `python scripts/external_evaluation/verify_saved.py` |

These commands do not need foundation-model weights. The external score check alone requires only NumPy and pandas. To check the code, run `python scripts/run_checks.py` and `python scripts/external_evaluation/test_external.py`.

## Data and protocol

- **Source:** [UCI 381](https://doi.org/10.24432/C5JS49). Train on 2010–2012, select on 2013 and evaluate on 2014. The paper documents prior test exposure and the LSTM correction.
- **External:** [UCI 501](https://doi.org/10.24432/C5RK5G). At each of 12 sites in 2015–2016, use 72 hours of observed PM2.5 to predict 1, 6, 12 or 24 hours ahead. Keep the source parameters, scaling and thresholds (>218 and >274 μg/m³) fixed. Compute each site's MAE over both years, then average the 12 station MAEs equally. See [external tables](results/external/uci501_2015_2016/tables).
- **Implementation:** [William-331/pm25-tsfm-study](https://github.com/William-331/pm25-tsfm-study). The Word drafts and earlier runs are historical; the PDF, slides and result paths above identify the current study.

## Environment and quick start

Recorded environment: Windows 11, Python 3.14.5, PyTorch 2.15.0+cu132, RTX 5070. environment/requirements-recorded.txt is the installed-package snapshot on 2026-11-22, not a cross-platform lock. Each historical run manifest records its original package versions. A new environment has not been installed from scratch on another machine.

Create a Python virtual environment and install requirements-core.txt for the tests, preprocessing audit, score verification and demo. PyTorch's CPU/CUDA wheel must match the target OS/hardware; the full recorded CUDA version is in the snapshot. Install requirements-tsfm.txt for foundation-model inference. No virtual environment is bundled.

Run from this folder with the configured Python:

~~~powershell
python scripts/run_checks.py
python scripts/verify_results.py
python scripts/demo.py
python scripts/reconstruct_preprocessing.py --self-test
python scripts/reconstruct_preprocessing.py --verify-model-inputs
~~~

run_checks.py runs existing unittest classes, ordinary test functions and script checks in separate processes. Real-weight inference is optional. verify_results.py verifies frozen source/configuration/checkpoint/output hashes, then recomputes the saved scores from test_predictions.csv. It does not read sealed Test labels or run models. demo.py loads the included tree/LSTM checkpoints after hash verification, reproduces 32 saved Validation predictions, and displays four-model forecasts without training.

## Dataset and preprocessing

Source: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data
DOI: https://doi.org/10.24432/C5JS49
Attribution: Song Chen, Beijing PM2.5, UCI Machine Learning Repository (2015), CC BY 4.0. PM2.5 is measured at the US Embassy, while source meteorology is from Beijing Capital International Airport.

data/raw/PRSA_data_2010.1.1-2014.12.31(1).csv is the canonical source with 43,824 hourly rows and 13 columns. The other raw CSV has 38,780 rows; it is retained for the existing comparison script and is not used for fitting. data/processed/air_clean(1).csv is the supplied 38-column derived table. Its reconstruction is exact within tolerance, but formal experiments use only equivalent timestamp/PM2.5 values. Complete hourly grids and missing positions are retained. Missing context values invalidate windows; missing targets are not scored. See docs/PREPROCESSING_RECONSTRUCTION.md. Supplied features and splits are derived from the attributed source.

## Code map

- src/data/: splits, controlled access, 72-hour sample construction.
- src/models/: naive baselines, HistGradientBoosting, PyTorch LSTM and two foundation-model adapters.
- src/evaluation/: common prediction requests, regression, threshold and episode metrics.
- experiments/trained_models/: development runners and candidate selection.
- experiments/final_evaluation/: original one-way final gate and freeze history.
- scripts/: checks, demo, reconstruction, download, saved-score verification and table rebuilding.
- results/final/20261110T155715Z/: the 2014 source-series run used by the paper and slides (older runs remain for provenance).
- results/development/: development runs; the freeze record identifies the selected checkpoints.
- results/tables/final_test_*: final tables; rebuild with python scripts/build_final_tables.py.

## Training and foundation-model weights

For a new development run, set PYTHONPATH to this folder, then run experiments/trained_models/run_tree_development.py, run_lstm_development.py, or run_tsfm_development.py --device cuda. Runners create new development directories. Training takes longer than the demo.

Large foundation-model weights are omitted. Model cards/configs, exact revisions and hashes are included. To restore them from the official model repositories:

~~~powershell
python scripts/download_pretrained.py
python scripts/run_checks.py --local-inference
~~~

The downloader fixes revisions and verifies weights/config hashes. Internet access and TSFM dependencies are required. Small real-checkpoint CPU inference passed on the original machine. The downloader was syntax-checked; a fresh network download was not repeated. See docs/TSFM_SETUP.md for repositories and settings.

Final Test evaluation has completed and its original gate refuses a repeat. Packaging preserves frozen sources byte-for-byte. Use saved-score verification or Validation replay for the demonstration. Earlier Test exposure and the amended LSTM evaluation are disclosed in the paper and freeze history.

