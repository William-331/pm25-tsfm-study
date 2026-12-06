from common import *
for k in MODELS:
 m=getmodel(k);x,y,orig=dev('validation'); x=x[np.linspace(0,len(x)-1,64).astype(int)];f=encode(k,m,x);delta=torch.zeros(4,f[0].shape[-1]);a=official(k,m,x);b=forecast(k,f,delta).numpy();print(k,'zero',np.max(abs(a-b),axis=0),flush=True);torch.manual_seed(3003);delta.normal_(std=.0007);merge(k,m,delta);a=official(k,m,x);b=forecast(k,f,delta).numpy();print(k,'modified',np.max(abs(a-b),axis=0),flush=True);assert np.max(abs(a-b))<0.02
