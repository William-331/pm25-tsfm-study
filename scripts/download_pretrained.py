"""Download the two recorded checkpoints at fixed revisions and verify hashes."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
REPOS = {'timesfm_2p5': 'google/timesfm-2.5-200m-pytorch', 'chronos_2': 'amazon/chronos-2'}

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def main():
    from huggingface_hub import snapshot_download
    record = json.loads((ROOT/'experiments/final_evaluation/freeze_record.json').read_text())
    for spec in record['models']:
        if spec['id'] not in REPOS:
            continue
        folder = ROOT/spec['model_dir']
        snapshot_download(repo_id=REPOS[spec['id']], revision=spec['revision'], local_dir=str(folder),
                          allow_patterns=['README.md','config.json','model.safetensors'])
        for name, key in [('model.safetensors','weights_sha256'),('config.json','config_sha256')]:
            if sha256(folder/name) != spec[key]:
                raise ValueError(f'Checkpoint hash mismatch: {folder/name}')
        print('PASS: ' + spec['id'] + ' revision and hashes')

if __name__ == '__main__':
    main()
