"""Forecast PM2.5 at +24h using one foundation model and its own frozen output head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def check(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Frozen file has changed: {path}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['timesfm', 'chronos2'])
    parser.add_argument('--input', required=True, type=Path, help='JSON array: 72 consecutive hourly readings, oldest first')
    args = parser.parse_args()
    import numpy as np
    readings = np.asarray(json.loads(args.input.read_text(encoding='utf-8-sig')), dtype=np.float32)
    if readings.shape != (72,) or not np.isfinite(readings).all() or (readings < 0).any():
        parser.error('Expected 72 finite, nonnegative hourly PM2.5 readings in chronological order.')
    study = ROOT / 'supplemental_studies' / 'foundation_head_v1'
    code, run = study / 'code', study / 'run'
    meta = json.loads((run / 'freeze.json').read_text(encoding='utf-8-sig'))
    head = run / (args.model + '_head.pt')
    check(head, meta['head_sha256'][args.model])
    check(code / 'common.py', meta['code_sha256']['common.py'])
    check(ROOT / 'pretrained_downloads_28fa52bdd1fe' / args.model / 'model.safetensors', meta['base_sha256'][args.model])
    os.environ['PM25_PROJECT'], os.environ['PM25_RUN'] = str(ROOT), str(run)
    sys.path.insert(0, str(code))
    from common import getmodel, merge, torch
    torch.set_num_threads(4)
    model = getmodel(args.model)
    merge(args.model, model, torch.load(head, weights_only=True)['delta'])
    with torch.inference_mode():
        if args.model == 'timesfm':
            predicted = model.forecast(horizon=24, inputs=[readings.copy()])[0][0, -1]
        else:
            forecast = model.predict([readings.copy()], prediction_length=24, context_length=72, batch_size=1)
            predicted = np.median(forecast[0].numpy()[0, :, -1])
    result = {'model': args.model, 'head': 'original_v1', 'horizon_hours': 24, 'pm25_ug_m3': float(predicted)}
    print(json.dumps(result))

if __name__ == '__main__':
    main()
