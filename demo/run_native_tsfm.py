"""Run actual foundation models in the original project's separate GPU environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--project', type=Path, required=True)
p.add_argument('--context', type=Path, required=True, help='JSON array of 72 PM2.5 values; no target is passed')
p.add_argument('--demo-fit-heads',action='store_true',help='Run a small, isolated training and validation pass for each head')
a=p.parse_args()
project=a.project.resolve()
study=project/'supplemental_studies/foundation_head_v1'
freeze=json.loads((study/'run/freeze.json').read_text(encoding='utf-8-sig'))

with tempfile.TemporaryDirectory() as temp:
    os.environ.update(PM25_PROJECT=str(project), PM25_RUN=temp, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(study/'code'))
    from common import getmodel, features, forecast, merge, dev, np, torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available(): raise RuntimeError('The project foundation-model environment needs a CUDA GPU.')
    x=np.asarray(json.loads(a.context.read_text(encoding='utf-8-sig')),dtype=np.float32)
    assert x.shape==(72,) and np.isfinite(x).all()
    result={'frozen_inference':[],'head_fit_demo':[]}
    if a.demo_fit_heads:
        def subsample(split):
            X,Y,_=dev(split)
            ids=np.flatnonzero(np.isfinite(Y[:,-1]))
            i=ids[np.linspace(0,len(ids)-1,96).astype(int)]
            assert (Y[i,-1]>218).any(); return X[i],Y[i]
        xt, yt=subsample('train'); xv, yv=subsample('validation')
    for key,label in [('timesfm','TimesFM 2.5'),('chronos2','Chronos-2')]:
        head=study/'run'/f'{key}_head.pt'
        weights=project/'pretrained_downloads_28fa52bdd1fe'/key/'model.safetensors'
        checks=[(head,freeze['head_sha256'][key]),(weights,freeze['base_sha256'][key]),(study/'code/common.py',freeze['code_sha256']['common.py'])]
        for path,expected in checks:
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected: raise ValueError(f'Artifact hash mismatch: {path}')
        obj=getmodel(key)
        def point():
            with torch.inference_mode():
                if key=='timesfm': return float(obj.forecast(horizon=24,inputs=[x.copy()])[0][0,-1])
                return float(np.median(obj.predict([x.copy()],prediction_length=24,context_length=72,batch_size=1)[0].numpy()[0,:,-1]))
        zero_prediction=point()
        if a.demo_fit_heads:
            ft=features(key,obj,torch.as_tensor(xt,device='cuda')); fv=features(key,obj,torch.as_tensor(xv,device='cuda'))
            zero=torch.zeros(4,ft[0].shape[-1],device='cuda'); yf=torch.as_tensor(yt,device='cuda')
            valid=yf.isfinite(); clean=yf.nan_to_num(); scale=torch.tensor(np.nanmean(abs(yt-xt[:,-1,None]),axis=0),device='cuda').clamp_min(1e-6)
            for w in (1,3):
                delta=torch.nn.Parameter(zero.clone()); opt=torch.optim.AdamW([delta],lr=.00015,weight_decay=0)
                weight=torch.where(clean>218,float(w),1.)*valid
                pred=forecast(key,ft,delta)
                loss=(((pred-clean).abs()*weight).sum(0)/weight.sum(0).clamp_min(1)/scale).mean()
                assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step()
                assert delta.detach().norm().item()>0
                with torch.no_grad(): err=abs(forecast(key,fv,delta).cpu().numpy()[:,-1]-yv[:,-1])
                result['head_fit_demo'].append({'Model':label,'Tail weight':w,'One training step loss':float(loss.detach()),'Validation MAE':float(err.mean()),'Validation high-pollution MAE':float(err[yv[:,-1]>218].mean())})
            del ft,fv
        merge(key,obj,torch.load(head,weights_only=True)['delta'])
        result['frozen_inference'].append({'Model':label,'Zero-shot':zero_prediction,'Frozen fine-tuned head':point()})
        del obj
        torch.cuda.empty_cache()
    print('DEMO_JSON='+json.dumps(result,allow_nan=False))
