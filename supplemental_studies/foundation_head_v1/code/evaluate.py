from common import *
from scripts.external_evaluation.common import load_station
RUN=P/'results/external/uci501_2015_2016'; freeze=json.loads((O/'freeze.json').read_text());assert freeze['protocol_sha256']==filehash(D/'protocol.json')
for n,h in freeze['code_sha256'].items():assert filehash(D/n)==h
for k in MODELS:assert filehash(O/f'{k}_head.pt')==freeze['head_sha256'][k] and filehash(P/'pretrained_downloads_28fa52bdd1fe'/k/'model.safetensors')==freeze['base_sha256'][k]
if (O/'evaluation_complete.json').exists():raise RuntimeError('Evaluation already completed; use saved predictions and summary.')
from src.data.config import load_config
from src.data.data_access import load_test_targets_for_final_evaluation
source=load_test_targets_for_final_evaluation(load_config()['final_evaluation_approval']); origpred=pd.read_csv(P/'results/final/20261110T155715Z/test_predictions.csv',parse_dates=['forecast_origin']); jobs=[('source','source',2014,None)]+[('external',f.name.split('_')[2],yr,f) for f in sorted((P/'data/external/uci501').glob('PRSA_Data_*.csv')) for yr in (2015,2016)];assert len(jobs)==25
from scripts.external_evaluation.common import digest,read_json
manifest=read_json(RUN/'results_manifest.json');models={k:getmodel(k) for k in MODELS};selected={k:torch.load(O/f'{k}_head.pt',weights_only=True)['delta'] for k in MODELS};(O/'predictions').mkdir(exist_ok=True);checks=[]
for dataset,station,year,path in jobs:
 f=source if path is None else load_station(path,year)[1];x,y,orig=windows(f['pm2.5'],f.timestamp);iv,jv=np.where(np.isfinite(y)); out=pd.DataFrame({'dataset':dataset,'station':station,'year':year,'origin':orig[iv],'horizon':H[jv],'target':y[iv,jv],'persistence':x[iv,-1]});raw=pd.Series(f['pm2.5'].to_numpy(dtype=float),index=pd.to_datetime(f.timestamp)); out['target']=raw.reindex(out.origin+pd.to_timedelta(out.horizon,unit='h')).to_numpy();out['persistence']=raw.reindex(out.origin).to_numpy();index=pd.MultiIndex.from_arrays([out.origin,out.horizon]);assert index.is_unique
 drift={};
 for k,m in models.items():
  if path is None:old=origpred.loc[origpred.model.eq(MODELS[k])]
  else:
   ref=RUN/'predictions'/f'{station}_{year}_{MODELS[k]}.csv.gz';assert digest(ref)==manifest['prediction_sha256'][ref.relative_to(RUN).as_posix()];old=pd.read_csv(ref,parse_dates=['forecast_origin'])
  old=old.set_index(['forecast_origin','horizon']);assert old.index.is_unique and len(old)==len(index);old=old.reindex(index);assert np.array_equal(old.target.to_numpy(),out.target.to_numpy());fs=encode(k,m,x);d=selected[k];zz=forecast(k,fs,torch.zeros_like(d)).numpy()[iv,jv];new=forecast(k,fs,d).numpy()[iv,jv];assert np.isfinite(new).all();dif=float(np.max(abs(zz-old.prediction.to_numpy())));drift[k]=dif;assert dif<.03,(k,dataset,station,year,dif);out[k+'_zero']=old.prediction.to_numpy();out[k+'_tuned']=new
 name=f'{station}_{year}.csv.gz';out.to_csv(O/'predictions'/name,index=False,compression={'method':'gzip','compresslevel':3,'mtime':0},float_format='%.10g');checks.append({'dataset':dataset,'station':station,'year':year,' pairs':len(out),'max_zero_diff':drift,'sha256':filehash(O/'predictions'/name)});log(dataset,station,year,len(out),drift)
write(O/'evaluation_complete.json',{'freeze_sha256':filehash(O/'freeze.json'),'evaluation_code_sha256':filehash(D/'evaluate.py'),'completed_utc':pd.Timestamp.now(tz='UTC').isoformat(),'partitions':checks});log('completed all evaluations')
