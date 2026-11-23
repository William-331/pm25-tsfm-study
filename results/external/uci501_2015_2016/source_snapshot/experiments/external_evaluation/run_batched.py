"""Resume the unchanged external runner with a validated TimesFM batching adapter."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.external_evaluation.common import ROOT,OUT,read_json,digest
from experiments.external_evaluation.runtime_batching import BatchedTimesFMForecaster
from experiments.external_evaluation import run

if __name__=='__main__':
    amendment=read_json(OUT/'runtime_amendment.json')
    for path,expected in amendment['sha256'].items():
        if digest(ROOT/path)!=expected:raise ValueError('Runtime amendment code changed')
    run.TimesFMForecaster=BatchedTimesFMForecaster
    run.main()
