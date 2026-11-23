"""Resumable, no-refit inference; saves each station-year-model atomically."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import gc
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
from scripts.external_evaluation.common import ROOT, OUT, verify_freeze, load_station, digest, write_json, read_json
from src.evaluation.harness import make_requests
from src.models.checkpoint import load_checkpoint
from src.models.baselines.naive import persistence_forecaster, seasonal_naive_forecaster
from src.models.tsfm import TimesFMForecaster, Chronos2Forecaster

def main(model_filter=None):
    freeze = verify_freeze()
    protocol = freeze['protocol']
    torch.set_num_threads(protocol['inference']['torch_cpu_threads'])
    log = OUT/'run_events.jsonl'
    def event(**values):
        with log.open('a', encoding='utf-8') as f:
            f.write(__import__('json').dumps({'utc':datetime.now(timezone.utc).isoformat(), **values})+'\n')
    event(event='run_start', model_filter=model_filter, torch=torch.__version__, cuda=torch.cuda.get_device_name(0))
    specs = {s['id']:s for s in freeze['models']}
    chunk_size = protocol['inference']['origin_batch_size'] * len(protocol['forecast_horizons_hours'])
    for model_id in protocol['models']:
        if model_filter and model_id not in model_filter:
            continue
        jobs = [(station, path, year) for station,path in sorted(freeze['stations'].items()) for year in protocol['years']]
        pending=[]
        for station,path,year in jobs:
            target=OUT/'predictions'/f'{station}_{year}_{model_id}.csv.gz'
            marker=target.with_suffix('.json')
            if marker.exists():
                if not target.exists() or digest(target)!=read_json(marker)['sha256']:
                    raise ValueError('Completed output changed')
            else:
                if target.exists():
                    raise ValueError('Uncommitted output requires explicit inspection: '+str(target))
                pending.append((station,path,year,target,marker))
        if not pending:
            print('SKIP completed '+model_id, flush=True)
            continue
        print('LOAD '+model_id, flush=True)
        if model_id=='persistence': model=persistence_forecaster()
        elif model_id=='seasonal_naive': model=seasonal_naive_forecaster()
        elif specs[model_id]['kind']=='joblib':
            spec=specs[model_id]
            model=load_checkpoint(ROOT/spec['checkpoint']['path'],spec['checkpoint']['sha256'])
        else:
            spec=specs[model_id]
            cls=TimesFMForecaster if model_id=='timesfm_2p5' else Chronos2Forecaster
            kwargs={'horizons':spec['horizons'],'device':'cuda'}
            if model_id=='chronos_2':kwargs['point_statistic']=spec['point_statistic']
            model=cls(ROOT/spec['model_dir'],**kwargs)
        for station,path,year,target,marker in pending:
            start=time.monotonic()
            _,frame=load_station(ROOT/path,year)
            requests, held=make_requests(frame, protocol['forecast_horizons_hours'], protocol['context_length_hours'])
            if not requests: raise ValueError('No eligible requests')
            event(event='job_start',model=model_id,station=station,year=year,requests=len(requests))
            values=np.empty(len(requests),dtype=float)
            last_print=time.monotonic()
            for first in range(0,len(requests),chunk_size):
                batch=requests[first:first+chunk_size]
                pred=np.asarray(model.predict(batch),dtype=float)
                if pred.shape!=(len(batch),) or not np.isfinite(pred).all():
                    raise ValueError('Prediction shape/nonfinite error')
                values[first:first+len(batch)]=pred
                if time.monotonic()-last_print>30:
                    print(f'PROGRESS {model_id} {station} {year}: {first+len(batch)}/{len(requests)}',flush=True)
                    last_print=time.monotonic()
            table=held.assign(prediction=values,model=model_id,station=station,year=year,partition='external')
            table=table.loc[table.target_valid].copy()
            target.parent.mkdir(parents=True, exist_ok=True)
            temp=target.with_suffix('.tmp')
            table.to_csv(temp,index=False,compression='gzip')
            temp.replace(target)
            meta={'model':model_id,'station':station,'year':year,'requests':len(requests),'scored_rows':len(table),
                  'raw_hours':len(frame),'finite_raw_targets':int(frame['pm2.5'].notna().sum()),
                  'sha256':digest(target),'seconds':round(time.monotonic()-start,3)}
            write_json(marker,meta)
            event(event='job_completed',**meta)
            print(f'DONE {model_id} {station} {year}: {len(table)} scored rows, {meta["seconds"]} s',flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    event(event='run_finished')
    print('Requested inference jobs completed.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+')
    main(parser.parse_args().models)
