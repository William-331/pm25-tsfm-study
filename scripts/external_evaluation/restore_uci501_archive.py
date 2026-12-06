"""Restore the exact UCI 501 archive required by the frozen GPU runner."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = 'data/external/uci501/uci501.zip'
FREEZE = ROOT / 'results/external/uci501_2015_2016/freeze.json'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Use a locally downloaded original ZIP.')
    args = parser.parse_args()
    target = ROOT / ARCHIVE
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    expected = freeze['sha256'][ARCHIVE]

    if target.exists():
        payload = target.read_bytes()
    elif args.archive:
        payload = args.archive.read_bytes()
    else:
        with urlopen(freeze['protocol']['download_url'], timeout=120) as f:
            payload = f.read()

    if sha256(payload).hexdigest() != expected:
        raise SystemExit('The UCI ZIP does not match the frozen experiment hash. Check the original archive; no file was replaced.')
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    print(f'PASS: {ARCHIVE} matches the original SHA-256.')


if __name__ == '__main__':
    main()
