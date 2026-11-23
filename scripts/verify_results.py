"""Verify frozen artifacts and recompute scores from saved predictions only.

This does not run models or read the sealed Test-label file.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.evaluation.summary import summarize
from src.evaluation.episode_metrics import episode_summary
from experiments.final_evaluation.freeze import config_fingerprint

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def equal(left, right, keys):
    left = left.sort_values(keys).reset_index(drop=True)
    right = right.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[right.columns], right, check_dtype=False,
                                  check_exact=False, rtol=1e-9, atol=1e-9)

def main():
    freeze = json.loads((ROOT/'experiments/final_evaluation/freeze_record.json').read_text())
    config = json.loads((ROOT/'experiments/experiment_config.json').read_text())
    assert config_fingerprint(config) == freeze['config_sha256'], 'Configuration changed'
    for name, expected in freeze['source_sha256'].items():
        assert sha256(ROOT/name) == expected, 'Frozen source changed: '+name
    for spec in freeze['models']:
        if spec['kind'] == 'joblib':
            assert sha256(ROOT/spec['checkpoint']['path']) == spec['checkpoint']['sha256']
    attempts = [a for a in freeze['attempts'] if a['status'] == 'completed']
    assert len(attempts) == 1
    run = ROOT/attempts[0]['output'].replace('\\','/')
    manifest = json.loads((run/'manifest.json').read_text())
    for name, expected in manifest['outputs'].items():
        assert sha256(run/name) == expected, 'Saved output changed: '+name
    pred = pd.read_csv(run/'test_predictions.csv', parse_dates=['forecast_origin','target_time'])
    equal(summarize(pred, manifest['thresholds'], 'test'), pd.read_csv(run/'metrics.csv'),
          ['model','horizon','scope'])
    episodes, leads = episode_summary(pred, manifest['thresholds'], 'test',
                                     max_gap=config['event_rule']['max_gap_hours'],
                                     tolerance=config['event_rule']['match_tolerance_hours'])
    equal(episodes, pd.read_csv(run/'episode_metrics.csv'), ['model','horizon','scope'])
    equal(leads, pd.read_csv(run/'episode_lead_times.csv',parse_dates=['onset_time']),
          ['model','scope','onset_time'])
    print(f'PASS: frozen source, configuration, checkpoints and four saved output hashes; {len(pred):,} predictions.')
    print('PASS: regression, exceedance classification, episode and warning scores reproduced from saved predictions.')

if __name__ == '__main__':
    main()
