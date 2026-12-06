from common import *
import platform,importlib.metadata as meta
assert not (O/'freeze.json').exists(),'Use a new run directory.'
def met(pred,y):
 e=np.abs(pred-y);return {s:[float(np.mean(e[:,i][mask[:,i]])) for i in range(4)] for s,mask in {'overall':np.isfinite(y),'non_high':y<=218,'Q90':y>218,'Q95':y>274}.items()}
@torch.no_grad()
def predict(k,fs,d):return forecast(k,fs,d).cpu().numpy()
def train(k):
 t=time.time();obj=getmodel(k);xt,yt,_=dev('train');xv,yv,orig=dev('validation');log(k,'feature extraction',len(xt),len(xv));ft=tuple(v.cuda() for v in encode(k,obj,xt));fv=tuple(v.cuda() for v in encode(k,obj,xv));dim=ft[0].shape[-1];zero=torch.zeros(4,dim,device='cuda');bz=predict(k,fv,zero);base=met(bz,yv);norm=np.nanmean(abs(yt-xt[:,-1,None]),axis=0);scale=torch.tensor(norm,device='cuda');y=torch.tensor(yt,device='cuda'); valid=torch.isfinite(y);clean=y.nan_to_num();hist=[];best=None
 archived=pd.read_csv(P/'results/development/20261110T112553Z_09d6633c/validation_predictions.csv',parse_dates=['forecast_origin']);archived=archived.loc[archived.model.eq(MODELS[k])&archived.target_valid];ai=pd.Index(orig).get_indexer(archived.forecast_origin);aj=np.searchsorted(H,archived.horizon);assert (ai>=0).all() and len(ai)==np.isfinite(yv).sum();drift=np.max(abs(bz[ai,aj]-archived.prediction));assert drift<.03,drift
 for wt in [1.,3.]:
  delta=nn.Parameter(zero.clone());opt=torch.optim.AdamW([delta],lr=.00015,weight_decay=0);rng=torch.Generator().manual_seed(3003);weight=torch.where(clean>218,wt,1.)*valid
  for ep in range(1,7):
   for ix in torch.randperm(len(y),generator=rng).split(128):
    ix=ix.cuda();pp=forecast(k,tuple(v[ix] for v in ft),delta);ww=weight[ix];loss=(((pp-clean[ix]).abs()*ww).sum(0)/ww.sum(0).clamp_min(1)/scale).mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step()
   if ep in [1,3,6]:
    metr=met(predict(k,fv,delta),yv);score=.5*(metr['overall'][-1]/base['overall'][-1]+metr['Q90'][-1]/base['Q90'][-1]);hist.append(dict(tail_weight=wt,epoch=ep,score=score,metrics=metr));
    if best is None or score<best[0]:best=(score,len(hist)-1,delta.detach().cpu().clone())
 d=best[2];torch.save({'model':k,'delta':d,'horizons':H.tolist()},O/f'{k}_head.pt');merge(k,obj,d);ix=np.linspace(0,len(xv)-1,128).astype(int);public=official(k,obj,xv[ix]);estimate=forecast(k,tuple(v[ix] for v in fv),d.cuda()).detach().cpu().numpy();drift_tuned=float(np.max(abs(public-estimate)));assert drift_tuned<.03
 r={'model':k,'valid_zero':base,'train_origins':len(xt),'train_pairs':np.isfinite(yt).sum(0).tolist(),'validation_origins':len(xv),'validation_pairs':np.isfinite(yv).sum(0).tolist(),'candidates':hist,'selected':hist[best[1]],'independent_parameters':d.numel(),'delta_norm':d.norm().item(),'archived_zero_validation_max_abs_diff':float(drift),'merged_checkpoint_public_api_probe_128x4_max_abs_diff':drift_tuned,'seconds':round(time.time()-t,2)};write(O/f'{k}_selection.json',r);log(k,'selected',hist[best[1]]['tail_weight'],hist[best[1]]['epoch'],'24h',hist[best[1]]['metrics']['overall'][-1],hist[best[1]]['metrics']['Q90'][-1], 'secs', r['seconds']);return r
for k in MODELS:train(k);torch.cuda.empty_cache()
freeze={'utc':pd.Timestamp.now(tz='UTC').isoformat(),'protocol_sha256':filehash(D/'protocol.json'),'code_sha256':{n:filehash(D/n) for n in ['common.py','train.py']},'inputs':{n:filehash(P/'data/splits'/n) for n in ['train.csv','validation.csv']},'base_sha256':{k:filehash(P/'pretrained_downloads_28fa52bdd1fe'/k/'model.safetensors') for k in MODELS},'head_sha256':{k:filehash(O/f'{k}_head.pt') for k in MODELS},'selection_sha256':{k:filehash(O/f'{k}_selection.json') for k in MODELS},'gpu':torch.cuda.get_device_name(),'python':platform.python_version(),'packages':{k:meta.version(k) for k in ['torch','timesfm','chronos-forecasting','transformers','numpy','pandas']}};write(O/'freeze.json',freeze);log('both models frozen')
