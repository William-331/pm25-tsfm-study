"""External-data adapter; original training and evaluation sources remain frozen."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'data/external/uci501'
OUT = ROOT / 'results/external/uci501_2015_2016'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)

def load_station(path, year):
    raw = pd.read_csv(path)
    if raw.station.nunique() != 1:
        raise ValueError('Each file must contain one station')
    timestamps = pd.to_datetime(raw[['year', 'month', 'day', 'hour']])
    frame = pd.DataFrame({'timestamp': timestamps, 'pm2.5': pd.to_numeric(raw['PM2.5'], errors='raise')})
    if timestamps.duplicated().any():
        raise ValueError('Duplicate station timestamps')
    if (frame['pm2.5'].dropna() < 0).any() or np.isinf(frame['pm2.5']).any():
        raise ValueError('Invalid PM2.5 value')
    frame = frame.loc[frame.timestamp.dt.year.eq(year)].sort_values('timestamp')
    grid = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='h', inclusive='left')
    frame = frame.set_index('timestamp').reindex(grid).rename_axis('timestamp').reset_index()
    return str(raw.station.iloc[0]), frame

def original_source_path(name):
    if name.startswith('experiments/external_evaluation/'):
        return OUT/'source_snapshot'/name
    return ROOT/name

def verify_freeze():
    record = read_json(OUT/'freeze.json')
    for name, expected in record['sha256'].items():
        if digest(original_source_path(name)) != expected:
            raise ValueError('Frozen artifact changed: ' + name)
    relocation=OUT/'Relocation_Record.json'
    if relocation.exists():
        for name, expected in read_json(relocation)['current_sha256'].items():
            if digest(ROOT/name)!=expected:
                raise ValueError('Relocated source changed: '+name)
    return record
