from pathlib import Path
import os,sys,json,hashlib,time,math
import numpy as np,pandas as pd,torch
from torch import nn
P=Path(os.environ['PM25_PROJECT']); D=Path(__file__).resolve().parent; O=Path(os.environ.get('PM25_RUN',str(D/'run')));O.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(P)); H=np.array([1,6,12,24]); MODELS={'timesfm':'timesfm_2p5','chronos2':'chronos_2'}; CFG=json.loads((D/'protocol.json').read_text('utf-8'))
def filehash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def log(*x):print(time.strftime('%H:%M:%S'),*x,flush=True)
def windows(v,dt):
 v=np.array(v,dtype=np.float32); dt=np.asarray(pd.to_datetime(dt),'datetime64[ns]');assert np.all(np.diff(dt)==np.timedelta64(1,'h')); o=np.flatnonzero(np.isfinite(np.lib.stride_tricks.sliding_window_view(v,72)).all(axis=1))+71; o=o[o+1<len(v)]; ids=o[:,None]+H; y=np.where(ids<len(v),v[np.minimum(ids,len(v)-1)],np.nan); ok=np.isfinite(y).any(axis=1);o=o[ok];return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(v,72)[o-71]),y[ok],dt[o]
def dev(split):
 from src.data.data_access import load_inputs_for_development
 d=load_inputs_for_development(split);return windows(d['pm2.5'],d.timestamp)
def getmodel(k):
 path=P/'pretrained_downloads_28fa52bdd1fe'/k
 if k=='timesfm':
  from scripts.external_evaluation.runtime_batching import BatchedTimesFMForecaster
  obj=BatchedTimesFMForecaster(path,device='cuda')._load()
 else:
  from src.models.tsfm.chronos2 import Chronos2Forecaster
  obj=Chronos2Forecaster(path,device='cuda')._load()
 obj.model.eval().requires_grad_(False);return obj
@torch.no_grad()
def features(k,obj,x):
 m=obj.model;b=len(x);ix=[0,5,11,23]
 if k=='timesfm':
  from timesfm.torch.util import revin
  pad=torch.nn.functional.pad(x,(24,0));mask=torch.zeros_like(pad,dtype=torch.bool);mask[:,:24]=True
  a=pad.mean(-1,keepdim=True);s=pad.std(-1,keepdim=True);v=revin(pad,a,s); record=[]
  def grab(module,inputs,out):record.append((inputs[0][:,-1].detach(),out[:,-1].reshape(b,m.o,m.q)[:,ix,m.aridx].detach()))
  hook=m.output_projection_point.register_forward_hook(grab)
  try:
   m.decode(24,v,mask);m.decode(24,-v,mask)
  finally:hook.remove()
  emb=(record[0][0]-record[1][0])*.5;base=(record[0][1]-record[1][1])*.5
  return emb[:,None,:],base,x.mean(1,keepdim=True),x.std(1,unbiased=False,keepdim=True)
 else:
  feats=[];zs=[]
  for npatch,offs in [(1,[0,5,11]),(2,[7])]:
   enc,(loc,sc),_,_=m.encode(context=x,num_output_patches=npatch);e=enc.last_hidden_state[:,-1];raw=m.output_patch_embedding(e).reshape(b,m.num_quantiles,16);z=raw.median(dim=1).values[:,offs];zs.append(z);feats.append(e)
  return torch.stack(feats,1),torch.cat(zs,1),loc.reshape(b,1),sc.reshape(b,1)
def forecast(k,fs,delta):
 e,z,loc,sc=fs
 if k=='timesfm':shift=e[:,0]@delta.T
 else:shift=torch.cat([e[:,0]@delta[:3].T,e[:,1]@delta[3:].T],1)
 u=z+shift
 return (loc+sc*u).clamp(min=0) if k=='timesfm' else loc+sc*torch.sinh(u)
@torch.no_grad()
def encode(k,m,x,batch=128):
 chunks=[[] for _ in range(4)]
 for i in range(0,len(x),batch):
  for dest,a in zip(chunks,features(k,m,torch.tensor(x[i:i+batch],device='cuda'))):dest.append(a.cpu())
 return tuple(torch.cat(t) for t in chunks)
@torch.no_grad()
def merge(k,obj,delta):
 m=obj.model
 if k=='timesfm':
  w=m.output_projection_point.residual_layer.weight
  for row,h in enumerate(H):w[(h-1)*m.q+m.aridx].add_(delta[row].to(w))
 else:
  w=m.output_patch_embedding.residual_layer.weight
  for row,h in enumerate(H):w[(h-1)%16::16].add_(delta[row].to(w))
@torch.no_grad()
def official(k,obj,x):
 if k=='timesfm':return np.stack([obj.forecast(horizon=int(h),inputs=[v.copy() for v in x])[0][:,h-1] for h in H],1)
 return np.stack([np.array([np.median(t.numpy()[0,:,-1]) for t in obj.predict([v.copy() for v in x],prediction_length=int(h),context_length=72,batch_size=128)]) for h in H],1)
