"""Replay saved local model checkpoints on a few Validation requests (CPU).

No fitting, Test-label access, or foundation weights are needed.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data.data_access import load_inputs_for_development
from src.evaluation.harness import make_requests
from src.models.baselines.naive import persistence_forecaster, seasonal_naive_forecaster
from src.models.checkpoint import load_checkpoint

def main():
    frame = load_inputs_for_development('validation').iloc[:500].copy()
    requests, held_out = make_requests(frame, (1, 6, 12, 24))
    requests, held_out = requests[:32], held_out.iloc[:32].copy()
    if not requests:
        raise RuntimeError('No complete Validation contexts')
    record = json.loads((ROOT/'experiments/final_evaluation/freeze_record.json').read_text())
    models = [persistence_forecaster(), seasonal_naive_forecaster()]
    for spec in record['models']:
        if spec['kind'] == 'joblib':
            model = load_checkpoint(ROOT/spec['checkpoint']['path'], spec['checkpoint']['sha256'])
            saved = pd.read_csv(ROOT/'results/development'/spec['run_id']/'validation_predictions.csv',
                                parse_dates=['forecast_origin', 'target_time'])
            saved = saved.loc[saved.model.eq(model.name)]
            pred = model.predict(requests)
            compared = held_out.assign(prediction=pred).merge(
                saved[['forecast_origin','target_time','horizon','prediction']],
                on=['forecast_origin','target_time','horizon'],suffixes=('_replay','_saved'))
            if len(compared) != int(held_out.target_valid.sum()):
                raise AssertionError('Saved Validation rows do not match demo requests')
            np.testing.assert_allclose(compared.prediction_replay, compared.prediction_saved,
                                       rtol=1e-6, atol=1e-4)
            print(spec['id'] + ': saved Validation predictions reproduced')
            models.append(model)
    output = held_out[['forecast_origin','target_time','horizon','target']].copy()
    for model in models:
        values = model.predict(requests)
        if not np.isfinite(values).all():
            raise AssertionError(model.name + ' returned nonfinite predictions')
        output[model.name] = values
    print(output.head(12).to_string(index=False, float_format=lambda value: f'{value:.3f}'))
    print('PASS: four model interfaces, 32 Validation requests, no retraining or Test evaluation.')

if __name__ == '__main__':
    main()
