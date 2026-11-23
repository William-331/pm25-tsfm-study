"""Validate runtime batching on the original 2013 validation partition only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import time
import numpy as np
import torch
import pandas as pd
from datetime import datetime,timezone
from scripts.external_evaluation.common import ROOT,HERE,OUT,read_json,write_json,digest
from src.data.data_access import load_inputs_for_development
from src.evaluation.harness import make_requests
from src.models.tsfm.timesfm import TimesFMForecaster

def main():
    torch.set_num_threads(4)
    requests,_=make_requests(load_inputs_for_development('validation'),(1,6,12,24))
    # Evenly sampled old-validation origins, never selected by external targets or scores.
    origins=list(dict.fromkeys(r.origin for r in requests))
    chosen={origins[i] for i in np.linspace(0,len(origins)-1,64,dtype=int)}
    selected=[r for r in requests if r.origin in chosen]
    model=TimesFMForecaster(ROOT/'pretrained_downloads_28fa52bdd1fe/timesfm',device='cuda')
    model._load();start=time.monotonic();original=model.predict(selected);old_time=time.monotonic()-start
    model._model.global_batch_size=256
    start=time.monotonic();batched=model.predict(selected);new_time=time.monotonic()-start
    np.testing.assert_allclose(original,batched,rtol=1e-5,atol=0.002)
    for threshold in [218.,274.]:
        np.testing.assert_array_equal(original>threshold,batched>threshold)
    pd.DataFrame({'origin':[r.origin for r in selected],'horizon':[r.horizon for r in selected],
        'original':original,'batched':batched,'difference':batched-original}).to_csv(OUT/'runtime_batching_validation.csv',index=False)
    write_json(OUT/'runtime_amendment.json',{'recorded_at_utc':datetime.now(timezone.utc).isoformat(),
        'reason':'TimesFM installed default global batch is 1, causing low GPU utilization; use 256 without changing weights, normalization, horizon calls or metrics',
        'stage':'Original runner interrupted during first TimesFM job; no external score summaries inspected; four CPU models already completed',
        'validation_partition':'Original UCI 381, year 2013 only', 'requests':len(selected),
        'original_seconds':old_time,'batched_seconds':new_time,'max_abs_difference':float(np.max(np.abs(original-batched))),
        'mean_abs_difference':float(np.mean(np.abs(original-batched))), 'rtol':1e-5,'atol':0.002,
        'threshold_flags_equal':True,'sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in [HERE/'runtime_batching.py',HERE/'check_runtime_batching.py',HERE/'run_batched.py']}})
    print(read_json(OUT/'runtime_amendment.json'),flush=True)

if __name__=='__main__':main()
