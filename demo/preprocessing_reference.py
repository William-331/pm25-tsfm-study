"""Reconstruct the observable transformations in air_clean(1).csv.

This is an independently reconstructed preprocessing implementation, not the
recovered original training script. It is not used by the frozen experiments.
Run from the project root. Reconstruction needs pandas and numpy; the optional
model-input audit needs the project environment to read saved model artifacts.

    python scripts/reconstruct_preprocessing.py --self-test
    python scripts/reconstruct_preprocessing.py --audit-json audit.json
    python scripts/reconstruct_preprocessing.py --verify-model-inputs
    python scripts/reconstruct_preprocessing.py --output new_features.csv

Existing files are never overwritten. The reference is read only for
verification, never as an input to feature generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd


RAW_COLUMNS = ["No", "year", "month", "day", "hour", "pm2.5", "DEWP",
               "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]
VALUE_COLUMNS = ["pm25", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]
LAGS = (1, 2, 3, 6, 12, 24, 48)
ROLLING_WINDOWS = (3, 6, 12, 24)
OUTPUT_COLUMNS = (
    ["datetime", "year", "month", "day", "hour"] + VALUE_COLUMNS
    + [f"{c}_isna" for c in VALUE_COLUMNS]
    + ["hour_sin", "hour_cos", "month_sin", "month_cos", "dow"]
    + [f"pm25_lag{n}" for n in LAGS]
    + [f"pm25_roll{n}" for n in ROLLING_WINDOWS]
    + ["pm25_trainable"]
)
CANONICAL_SHA256 = "4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c"
REFERENCE_SHA256 = "2467f964578ecbbdc3fe723260c98bded0ed08eaed7c55ce952fea9c3ff9e9b0"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build all 38 observed columns without dropping rows or filling values.

    Lags and rolling means use strictly earlier rows. On a valid hourly grid,
    row lags equal hour lags. Features deliberately continue across year
    boundaries to reproduce the supplied historical feature file.
    """
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing raw columns: {sorted(missing)}")
    frame = raw[RAW_COLUMNS].copy().rename(columns={"pm2.5": "pm25"})
    dates = pd.to_datetime(frame[["year", "month", "day", "hour"]], errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Timestamps must be valid and unique")
    if not dates.is_monotonic_increasing:
        raise ValueError("Input must already be in chronological order")
    if len(dates) > 1 and not dates.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Input must contain a complete hourly grid")
    frame.insert(0, "datetime", dates)
    frame = frame.drop(columns="No")
    for column in VALUE_COLUMNS:
        frame[f"{column}_isna"] = frame[column].isna().astype("int64")
    # The observed categorical change is cv -> CV; all other labels stay equal.
    frame["cbwd"] = frame["cbwd"].astype("string").str.upper()
    hour = frame["datetime"].dt.hour
    month = frame["datetime"].dt.month
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["month_sin"] = np.sin(2 * np.pi * month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * month / 12)
    frame["dow"] = frame["datetime"].dt.day_of_week
    target = frame["pm25"]
    for lag in LAGS:
        frame[f"pm25_lag{lag}"] = target.shift(lag)
    for window in ROLLING_WINDOWS:
        frame[f"pm25_roll{window}"] = target.shift(1).rolling(
            window=window, min_periods=1
        ).mean()
    # This flag only indicates an observed current target, not complete inputs.
    frame["pm25_trainable"] = target.notna().astype("int64")
    return frame[OUTPUT_COLUMNS]


def compare_frames(actual: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Compare every cell with absolute numeric tolerance 1e-10.

    NaN positions, dates, categories and integer columns must match exactly.
    Floating point differences below the tolerance reflect CSV round trips.
    """
    shape_match = actual.shape == reference.shape
    columns_match = actual.columns.tolist() == reference.columns.tolist()
    result = {"actual_shape": list(actual.shape), "reference_shape": list(reference.shape),
              "column_order_matches": columns_match, "absolute_tolerance": 1e-10,
              "relative_tolerance": 0.0, "columns": {}}
    if not shape_match or not columns_match:
        result["passed"] = False
        return result
    for column in actual:
        left, right = actual[column], reference[column]
        na_match = left.isna().eq(right.isna())
        max_error = None
        if pd.api.types.is_numeric_dtype(left):
            a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
            if pd.api.types.is_integer_dtype(left):
                matches = (a == b) | (np.isnan(a) & np.isnan(b))
            else:
                matches = np.isclose(a, b, rtol=0.0, atol=1e-10, equal_nan=True)
            finite = np.isfinite(a) & np.isfinite(b)
            max_error = float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.0
        else:
            matches = (left.eq(right) | (left.isna() & right.isna())).fillna(False).to_numpy(bool)
        bad = np.flatnonzero(~matches)
        result["columns"][column] = {
            "mismatched_cells": int(len(bad)),
            "missing_mask_mismatches": int((~na_match).sum()),
            "max_absolute_error": max_error,
            "first_mismatched_rows_zero_based": bad[:5].tolist(),
        }
    result["cells_compared"] = int(actual.size)
    result["total_mismatched_cells"] = sum(v["mismatched_cells"] for v in result["columns"].values())
    result["passed"] = result["total_mismatched_cells"] == 0
    return result


def make_audit(raw_path: Path, reference_path: Path, raw: pd.DataFrame,
               rebuilt: pd.DataFrame, reference: pd.DataFrame) -> dict:
    feature_columns = [c for c in OUTPUT_COLUMNS if c.startswith(("pm25_lag", "pm25_roll"))]
    flagged = rebuilt["pm25_trainable"].eq(1)
    complete = rebuilt[feature_columns].notna().all(axis=1)
    source_dates = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    return {
        "purpose": "historical_preprocessing_reconstruction_with_optional_model_input_audit",
        "original_script_recovered": False,
        "formal_experiments_changed": False,
        "sources": {
            "raw": {"path": str(raw_path.resolve()), "sha256": sha256(raw_path),
                    "matches_project_canonical_hash": sha256(raw_path) == CANONICAL_SHA256},
            "reference": {"path": str(reference_path.resolve()), "sha256": sha256(reference_path),
                          "matches_audited_reference_hash": sha256(reference_path) == REFERENCE_SHA256},
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "comparison": compare_frames(rebuilt, reference),
        "findings": {
            "input_rows": int(len(raw)), "output_rows": int(len(rebuilt)),
            "source_columns": raw.columns.tolist(), "output_columns": rebuilt.columns.tolist(),
            "start": str(source_dates.min()), "end": str(source_dates.max()),
            "timestamps_preserved": bool(source_dates.reset_index(drop=True).equals(rebuilt.datetime.reset_index(drop=True))),
            "pm25_missing_before": int(raw['pm2.5'].isna().sum()),
            "pm25_missing_after": int(rebuilt.pm25.isna().sum()),
            "pm25_observed_values_changed": int((raw['pm2.5'].notna() & raw['pm2.5'].ne(rebuilt.pm25)).sum()),
            "wind_labels_changed": int(raw.cbwd.ne(rebuilt.cbwd).fillna(False).sum()),
            "trainable_rows": int(flagged.sum()),
            "trainable_rows_with_missing_lag_or_rolling_features": int((flagged & ~complete).sum()),
            "target_and_all_lag_rolling_features_present": int((flagged & complete).sum()),
            "lag_hours": list(LAGS), "rolling_hours": list(ROLLING_WINDOWS),
            "rolling_shift": 1, "rolling_min_periods": 1,
            "month_angle": "2*pi*month/12 (month is 1..12, not zero-based)",
            "history_resets_at_year_boundary": False,
        },
        "limitations": [
            "Matching observed outputs does not identify a unique original implementation.",
            "No original train/validation split, scaler, model training or downstream row filtering can be inferred from this feature file alone.",
            "Non-PM2.5 source fields have no missing values, so their hypothetical missing-value handling cannot be identified.",
            "Feature availability is defined relative to the row timestamp; raw current pm25 must not be used to predict that same pm25.",
            "Historical features cross year boundaries; this differs from the frozen experiment's partition-contained 72-hour windows.",
        ],
    }


def self_test() -> None:
    dates = pd.date_range("2012-12-28", periods=200, freq="h")
    raw = pd.DataFrame({"No": np.arange(len(dates))+1,
                        "year": dates.year, "month": dates.month, "day": dates.day,
                        "hour": dates.hour, "pm2.5": np.arange(len(dates), dtype=float),
                        "DEWP": -5, "TEMP": 10.0, "PRES": 1000.0,
                        "cbwd": "cv", "Iws": 1.0, "Is": 0, "Ir": 0})
    raw.loc[50, "pm2.5"] = np.nan
    a = reconstruct_features(raw)
    assert len(a) == len(raw) and a.columns.tolist() == OUTPUT_COLUMNS
    assert pd.isna(a.loc[50, "pm25"]) and a.loc[50, "pm25_isna"] == 1
    # Sparse windows skip missing history, rather than requiring three values.
    assert a.loc[52, "pm25_roll3"] == (49.0+51.0)/2
    # A finite target can be marked trainable despite missing lagged inputs.
    assert a.loc[51, "pm25_trainable"] == 1 and pd.isna(a.loc[51, "pm25_lag1"])
    assert a.loc[0, "cbwd"] == "CV"
    # Future and current target changes must not alter historical-only features at t.
    changed = raw.copy()
    changed.loc[120:, "pm2.5"] = -10000
    b = reconstruct_features(changed)
    history = [c for c in OUTPUT_COLUMNS if c.startswith(("pm25_lag", "pm25_roll"))]
    pd.testing.assert_frame_equal(a.loc[:120, history], b.loc[:120, history])
    # Reproduction preserves history across the 2012/2013 boundary.
    boundary = a.index[a.datetime.eq(pd.Timestamp('2013-01-01'))][0]
    assert a.loc[boundary, "pm25_lag1"] == raw.loc[boundary-1, "pm2.5"]
    for bad in [raw.iloc[::-1].reset_index(drop=True), raw.drop(index=80).reset_index(drop=True),
                pd.concat([raw.iloc[:80], raw.iloc[79:]], ignore_index=True)]:
        try:
            reconstruct_features(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid hourly input was not rejected")
    tampered = a.copy()
    tampered.loc[130, "pm25_lag1"] += 1
    assert not compare_frames(tampered, a)["passed"]
    print("PASS: alignment, missingness, partial rolling windows, temporal isolation, year boundary and rejection tests")


def verify_model_inputs(root: Path, raw: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Post-hoc audit of existing inputs; no model fitting or evaluation run.

    Checks stored splits and the raw-to-clean target projection, rebuilds
    sample eligibility, and verifies the selected LSTM's saved scalers.
    Real data are read here solely for the user-requested preprocessing audit.
    """
    config_path = root/'experiments/experiment_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    manifest = json.loads((root/'data/splits/split_manifest.json').read_text(encoding='utf-8'))
    frozen = json.loads((root/'experiments/final_evaluation/freeze_record.json').read_text(encoding='utf-8'))
    frozen_source_unchanged = all(sha256(root/name)==digest
                                  for name,digest in frozen['source_sha256'].items())
    if not frozen_source_unchanged:
        raise AssertionError('Frozen source code has changed; review the pipeline before claiming equivalence')
    if config['context_length_hours'] != 72:
        raise AssertionError('This audit describes the frozen 72-hour pipeline')

    sys.path.insert(0, str(root))
    from experiments.final_evaluation.freeze import config_fingerprint
    from src.data.split_data import build_split_tables
    from src.data.sample_builder import build_samples
    from src.evaluation.event_metrics import training_quantile_thresholds
    from src.models.checkpoint import load_checkpoint
    from src.models.trained.hist_gradient_boosting import context_features

    # The freeze fingerprints experiment settings, excluding its status/token.
    if config_fingerprint(config) != frozen['config_sha256']:
        raise AssertionError('Frozen experiment configuration has changed')

    source = raw.copy()
    source['timestamp'] = pd.to_datetime(source[['year','month','day','hour']])
    expected_splits = build_split_tables(source, config['partitions'])
    checks = {}
    for name, expected in expected_splits.items():
        entry = manifest['files'][name]
        path = root/entry['path']
        if sha256(path) != entry['sha256'] or entry['sha256'] != frozen['split_file_sha256'][name]:
            raise AssertionError(f'Split hash mismatch: {name}')
        stored = pd.read_csv(path, na_values=['NA'], keep_default_na=False, parse_dates=['timestamp'])
        pd.testing.assert_frame_equal(expected, stored, check_dtype=False, check_exact=False,
                                      rtol=0, atol=1e-10)
        checks[name] = {'rows': len(stored), 'sha256_matches': True,
                        'matches_raw_partition': True}

    lstm_spec = next(m for m in frozen['models'] if m['id']=='lstm_mse')
    lstm = load_checkpoint(root/lstm_spec['checkpoint']['path'], lstm_spec['checkpoint']['sha256'])
    rows, scaler_rows = [], []
    for partition, (first, last) in config['partitions'].items():
        raw_part = source.loc[source.year.between(first,last)].reset_index(drop=True)
        clean_part = reference.loc[reference.year.between(first,last), ['datetime','pm25']].rename(
            columns={'datetime':'timestamp','pm25':'pm2.5'}).reset_index(drop=True)
        pd.testing.assert_frame_equal(raw_part[['timestamp','pm2.5']], clean_part,
                                      check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
        raw_samples = build_samples(raw_part, context_length=72, horizons=config['forecast_horizons_hours'])
        clean_samples = build_samples(clean_part, context_length=72, horizons=config['forecast_horizons_hours'])
        pd.testing.assert_frame_equal(raw_samples.drop(columns='inputs'),clean_samples.drop(columns='inputs'),
                                      check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
        for horizon in config['forecast_horizons_hours']:
            a = raw_samples.loc[raw_samples.horizon.eq(horizon)]
            b = clean_samples.loc[clean_samples.horizon.eq(horizon)]
            inputs = np.stack(a.inputs.to_list())
            np.testing.assert_array_equal(inputs, np.stack(b.inputs.to_list()))
            scored = a.loc[a.target_valid]
            rows.append({'partition': partition, 'horizon': int(horizon),
                         'requested': len(a), 'valid_targets': len(scored),
                         'missing_targets': int((~a.target_valid).sum()),
                         'context_shape': list(inputs.shape),
                         'raw_and_clean_contexts_identical': True})
            # Execute the real feature transformer to verify the model dimension.
            if context_features(inputs[:3]).shape != (3,18):
                raise AssertionError('Unexpected tree feature dimension')
            if partition == 'train':
                x = np.stack(scored.inputs.to_list()).astype(np.float32)
                mean, scale = float(x.mean()), float(x.std()) or 1.0
                model = lstm.models[int(horizon)]
                if mean != model.mean or scale != model.scale:
                    raise AssertionError(f'Saved LSTM scaler differs from Training windows: h={horizon}')
                scaler_rows.append({'horizon': int(horizon), 'training_samples': len(scored),
                                    'mean': mean, 'population_std': scale,
                                    'matches_saved_checkpoint': True})
    return {'purpose': 'post_hoc_input_equivalence_audit_no_training_or_new_evaluation',
            'passed': True, 'split_checks': checks,
            'clean_table_consumed_by_frozen_runners': False,
            'clean_pm25_projection_equals_frozen_pm25_input': True,
            'sample_counts': rows, 'lstm_scalers': scaler_rows,
            'tree_features': {'dimension': 18, 'offsets_from_origin_hours': [0,1,2,5,11,23,47,71],
                              'rolling_windows_hours': [3,6,12,24,72],
                              'statistics': ['mean','population_std'], 'includes_origin': True},
            'thresholds': training_quantile_thresholds(expected_splits['train']),
            'source_sha256_unchanged': frozen_source_unchanged,
            'frozen_configuration_unchanged': True}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=root/'data/raw/PRSA_data_2010.1.1-2014.12.31(1).csv')
    parser.add_argument("--reference", type=Path, default=root/'data/processed/air_clean(1).csv')
    parser.add_argument("--output", type=Path, help="Optional new CSV; refuses to overwrite any existing file")
    parser.add_argument("--audit-json", type=Path, help="Optional new verification record; refuses to overwrite")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--verify-model-inputs", action="store_true",
                        help="Also audit stored partitions, model inputs and saved LSTM scalers; needs project environment")
    parser.add_argument("--project-root", type=Path, default=root)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    for path in [args.output, args.audit_json]:
        if path is not None and path.exists():
            parser.error(f"Output already exists: {path}")
    if args.output and args.audit_json and args.output.resolve() == args.audit_json.resolve():
        parser.error("CSV output and audit record must have different paths")
    raw = pd.read_csv(args.raw, na_values=["NA"])
    reference = pd.read_csv(args.reference, parse_dates=["datetime"])
    rebuilt = reconstruct_features(raw)
    audit = make_audit(args.raw, args.reference, raw, rebuilt, reference)
    if args.verify_model_inputs:
        if not audit['comparison']['passed']:
            raise ValueError('Reconstruction must match before auditing model inputs')
        audit['formal_pipeline'] = verify_model_inputs(args.project_root, raw, reference)
    if args.audit_json:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_json.open('x', encoding='utf-8') as stream:
            json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
    comparison = audit['comparison']
    print(json.dumps({k:v for k,v in comparison.items() if k != 'columns'}, ensure_ascii=False, indent=2))
    if args.verify_model_inputs:
        print(json.dumps(audit['formal_pipeline'], ensure_ascii=False, indent=2))
    if not comparison['passed']:
        print("FAIL: reconstruction differs from the reference; no feature CSV was written", file=sys.stderr)
        return 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='') as stream:
            rebuilt.to_csv(stream, index=False, date_format='%Y-%m-%d %H:%M:%S', lineterminator='\n')
        print(f"Saved a new reconstructed CSV: {args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
