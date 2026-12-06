# Forecasting Beijing PM2.5 During High-Pollution Hours

How reliable are pretrained time series models when pollution is high? We compare six methods that use the same **72 hours of PM2.5 readings** to forecast concentrations **1, 6, 12, and 24 hours ahead**. We evaluate two tasks separately: how far the concentration forecast is from the observed value, and whether the forecast triggers a useful alert.

**AI 3003: Neural Networks and Deep Learning · Group 21**

## What we found

| Experiment | Main result |
| --- | --- |
| **Original station (2014)** | At 24 hours, HistGB had lower overall MAE than persistence (**58.76 vs. 66.07**) but higher MAE during high pollution (**170.24 vs. 128.01**). [Overall MAE](results/tables/final_test_overall_mae.csv) · [High-pollution MAE](results/tables/final_test_q90_mae.csv) |
| **External evaluation (12 stations, 2015–2016)** | With the models and settings fixed, this 24-hour ranking reversal appeared at **9 of 12 stations** for HistGB and **11 of 12** for LSTM. [Station counts](results/external/uci501_2015_2016/tables/reversal_counts.csv) · [External error chart](reports/external_evaluation/external_macro_mae.png) |
| **Output-layer fine-tuning** | On the original station, 24-hour high-pollution MAE fell from **155.77 to 127.99** for TimesFM and from **142.17 to 135.28** for Chronos-2; TimesFM was effectively tied with persistence (**128.01**). Across the external stations, both models improved (**157.97 to 134.63** and **147.26 to 141.67**, respectively) but neither matched persistence (**131.30**). [Fine-tuning results](supplemental_studies/foundation_head_v1/run/tables/primary_24h.csv) |
| **Quantile alerts** | For zero-shot Chronos-2 at 24 hours, switching from the median to the predicted 90th percentile raised external recall from **29.14% to 75.23%** and the false-alarm rate from **3.60% to 19.87%**. Lowering the median alert cutoff on validation data gave **40.51%** recall and a **5.89%** false-alarm rate. [Alert comparison](results/external/uci501_2015_2016/alert_rule_comparison/external_macro.csv) |

## Data and workflow

| Dataset | How it is used |
| --- | --- |
| [UCI 381: Beijing PM2.5](https://doi.org/10.24432/C5JS49) | Hourly readings from the U.S. Embassy station. We use **2010–2012** for training and fine-tuning, **2013** for selecting configurations and the alternative alert cutoff, and **2014** for original-station evaluation. |
| [UCI 501: Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) | Hourly readings from Beijing's municipal monitoring network. We use **2015–2016** at all **12 stations** for external evaluation, with model settings, scaling, and alert rules fixed. External summary metrics give each station equal weight. |

1. **Prepare the data.** Put records in hourly order, keep missing readings as gaps, and use only windows with 72 consecutive observed PM2.5 values. The models receive PM2.5 history only.
2. **Compare six methods.** Persistence and seasonal naive provide simple baselines. Histogram gradient boosting (HistGB) uses lag and rolling features, while a PyTorch LSTM reads the sequence directly. TimesFM 2.5 and Chronos-2 run with pretrained weights in the main comparison.
3. **Score the forecasts.** Overall mean absolute error (MAE) averages error across all scored hours. High-pollution MAE averages error only when **observed PM2.5 exceeds 218 µg/m³**, the training-set 90th percentile. The training-set 95th percentile (**274 µg/m³**) provides a second analysis cutoff.
4. **Test fine-tuning and alerts.** Fine-tuning updates a small part of each model's existing output layer. The alert experiment uses the **zero-shot Chronos-2 forecasts**: the median or an upper quantile triggers an alert based on its forecast value. Later observations determine hits and false alarms. The actual event cutoff remains **218 µg/m³** for every rule.

The findings describe historical observations from Beijing. The 2014 evaluation had prior inspection and a test run before the LSTM correction, so it was not a first blind test. Possible overlap with the foundation models' pretraining data remains unknown.

## Reproduce the results

From the repository root, use the [recorded core dependencies](requirements-core.txt):

```bash
python -m pip install -r requirements-core.txt
python scripts/verify_results.py
python scripts/external_evaluation/verify_saved.py
python scripts/verify_finetuning.py
python scripts/external_evaluation/compare_chronos2_alert_rules.py --output-dir alert_rule_check
```

These CPU checks recalculate the reported metrics from saved forecasts. To rerun foundation-model inference, see the [model setup](docs/TSFM_SETUP.md) and [external evaluation instructions](docs/EXTERNAL_EVALUATION.md). Model checkpoint revisions and download instructions are documented there.

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Data loading, window construction, model interfaces, and metrics. |
| [`experiments/`](experiments/) | Baseline runs, model training, validation selection, and frozen original-station evaluation. |
| [`scripts/`](scripts/) | Preprocessing, external evaluation, alert analysis, and result verification. |
| [`supplemental_studies/foundation_head_v1/`](supplemental_studies/foundation_head_v1/) | Output-layer fine-tuning code, checkpoints, and paired forecasts. |
| [`results/`](results/) | Scored predictions, result tables, and configuration records used to reproduce the findings. |
