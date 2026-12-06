from common import *
import argparse
ap=argparse.ArgumentParser(description='Replay a validation example with zero-shot and fine-tuned weights through each original library.');ap.add_argument('--origin',default='2013-01-03 23:00:00');args=ap.parse_args()
f=json.loads((O/'freeze.json').read_text());x,y,orig=dev('validation');idx=np.where(orig==np.datetime64(args.origin))[0];assert len(idx)==1,'Choose a validation origin with 72 complete hours';x=x[idx];out=pd.DataFrame({'horizon':H,'observed':y[idx][0]})
for k in MODELS:
 ck=O/f'{k}_head.pt';assert filehash(ck)==f['head_sha256'][k] and filehash(P/'pretrained_downloads_28fa52bdd1fe'/k/'model.safetensors')==f['base_sha256'][k];obj=getmodel(k);out[k+'_zero']=official(k,obj,x)[0];merge(k,obj,torch.load(ck,weights_only=True)['delta']);out[k+'_tuned']=official(k,obj,x)[0];del obj
print(out.round(3).to_string(index=False))
