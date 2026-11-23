"""Download UCI 501 and freeze the external protocol before model evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import io
import urllib.request
import zipfile
from datetime import datetime, timezone
from scripts.external_evaluation.common import ROOT, HERE, DATA, OUT, digest, read_json, write_json, load_station

def main():
    if (OUT/'freeze.json').exists():
        raise SystemExit('External freeze already exists; do not overwrite.')
    protocol = read_json(HERE/'protocol.json')
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA/'uci501.zip'
    if not archive.exists():
        print('Downloading official UCI archive...', flush=True)
        with urllib.request.urlopen(protocol['download_url'], timeout=120) as r:
            payload = r.read()
        archive.write_bytes(payload)
    csv_payloads = {}
    def collect(payload):
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            if z.testzip() is not None:
                raise ValueError('Archive CRC failure')
            for item in z.infolist():
                if Path(item.filename).name.startswith('PRSA_Data_') and item.filename.lower().endswith('_20130301-20170228.csv'):
                    name = Path(item.filename).name
                    if name in csv_payloads:
                        raise ValueError('Duplicate archive CSV basename')
                    csv_payloads[name] = z.read(item)
                elif item.filename.lower().endswith('.zip'):
                    collect(z.read(item))
    collect(archive.read_bytes())
    if len(csv_payloads) != 12:
        raise ValueError(f'Expected 12 station files, got {len(csv_payloads)}')
    stations = {}
    for name, payload in sorted(csv_payloads.items()):
        path = DATA/name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError('Existing data differs')
        path.write_bytes(payload)
        station, _ = load_station(path, 2015)
        if station in stations:
            raise ValueError('Duplicate station')
        stations[station] = path.relative_to(ROOT).as_posix()
    original = read_json(ROOT/protocol['original_freeze'])
    hashes = dict(original['source_sha256'])
    for name, expected in hashes.items():
        if digest(ROOT/name) != expected:
            raise ValueError('Original frozen source changed: '+name)
    for spec in original['models']:
        if spec['kind'] == 'joblib':
            path, expected = spec['checkpoint']['path'], spec['checkpoint']['sha256']
            if digest(ROOT/path) != expected:
                raise ValueError('Checkpoint changed')
            hashes[path] = expected
        else:
            for filename, key in [('model.safetensors','weights_sha256'),('config.json','config_sha256')]:
                path = spec['model_dir']+'/'+filename
                if digest(ROOT/path) != spec[key]:
                    raise ValueError('Foundation weights/config changed')
                hashes[path] = spec[key]
    for path in [*HERE.glob('*.py'), HERE/'protocol.json', archive, ROOT/protocol['original_freeze'], *[ROOT/p for p in stations.values()]]:
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    write_json(OUT/'freeze.json', {'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': protocol, 'stations': stations, 'models': original['models'], 'sha256': hashes,
        'status_at_freeze': 'No external model predictions or scores computed',
        'archive_selection': '12 PRSA_Data_*_20130301-20170228.csv files from nested PRSA2017 archive; outer data.csv/test.csv/JPG are not station inputs',
        'software': {'python':sys.version}})
    print('Frozen protocol, 12 station files, original sources and model weights.', flush=True)

if __name__ == '__main__':
    main()
