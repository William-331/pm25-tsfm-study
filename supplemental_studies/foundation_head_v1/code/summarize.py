from common import *
run=json.loads((O/'evaluation_complete.json').read_text());assert run['freeze_sha256']==filehash(O/'freeze.json');outdir=O/'tables';outdir.mkdir(exist_ok=True);preds=[]
for part in run['partitions']:
 p=O/'predictions'/f"{part['station']}_{part['year']}.csv.gz";assert filehash(p)==part['sha256'];dd=pd.read_csv(p);assert not dd.duplicated(['station','year','origin','horizon']).any();preds.append(dd)
a=pd.concat(preds,ignore_index=True);assert len(a.query("dataset=='external'"))==514489 and len(a.query("dataset=='source'"))==26851
models=['persistence','timesfm_zero','timesfm_tuned','chronos2_zero','chronos2_tuned']; by=[]; yearly=[]
for scope,rows in [('overall',a),('non_high',a[a.target<=218]),('Q90',a[a.target>218]),('Q95',a[a.target>274])]:
 for keys,records in [(['dataset','station','horizon'],by),(['dataset','station','year','horizon'],yearly)]:
  for group,v in rows.groupby(keys):
   for name in models:
    error=v[name]-v.target;records.append(dict(zip(keys,group))|{'scope':scope,'model':name,'n':len(v),'mae':error.abs().mean(),'bias':error.mean(),'rmse':np.sqrt((error**2).mean())})
s=pd.DataFrame(by);s.to_csv(outdir/'station_metrics.csv',index=False);years=pd.DataFrame(yearly);years.to_csv(outdir/'station_year_metrics.csv',index=False)
mac=s.groupby(['dataset','horizon','scope','model'],as_index=False).agg(mae=('mae','mean'),bias=('bias','mean'),rmse=('rmse','mean'),n=('n','sum'),stations=('station','nunique'));mac.to_csv(outdir/'macro_metrics.csv',index=False);years.groupby(['dataset','year','horizon','scope','model'],as_index=False).mae.mean().to_csv(outdir/'year_macro_mae.csv',index=False)
comp=[]
for (ds,h,scope),a0 in s.groupby(['dataset','horizon','scope']):
 wide=a0.pivot(index='station',columns='model',values='mae');
 for k in MODELS:
  z=wide[k+'_zero'];ft=wide[k+'_tuned'];p=wide.persistence;comp.append({'dataset':ds,'horizon':h,'scope':scope,'model':k,'zero_mae':z.mean(),'tuned_mae':ft.mean(),'persistence_mae':p.mean(),'change_tuned_minus_zero':(ft-z).mean(),'improvement_pct':(1-ft.mean()/z.mean())*100,'stations_better_than_zero':int((ft<z).sum()),'stations_better_than_persistence':int((ft<p).sum()),'stations':len(z)})
c=pd.DataFrame(comp);c.to_csv(outdir/'paired_comparison.csv',index=False);c[c.horizon.eq(24)].to_csv(outdir/'primary_24h.csv',index=False)
source=pd.read_csv(P/'results/final/20261110T155715Z/metrics.csv');ext=pd.read_csv(P/'results/external/uci501_2015_2016/tables/macro_metrics.csv'); refname={'timesfm_zero':MODELS['timesfm'],'chronos2_zero':MODELS['chronos2'],'persistence':'persistence'};refs=[]
for row in mac.itertuples():
 if row.model not in refname or row.scope=='non_high':continue
 ref=source if row.dataset=='source' else ext[ext.period.astype(str).eq('2015-2016')]; r=ref.loc[ref.model.eq(refname[row.model])&ref.horizon.eq(row.horizon)&ref.scope.eq(row.scope)];assert len(r)==1;diff=abs(row.mae-float(r.mae.iloc[0]));assert diff<1e-5,diff;refs.append(diff)
write(O/'verification.json',{'partitions':len(preds),'pair_counts':a.groupby('dataset').size().to_dict(),'checks_against_archived_maes':len(refs),'max_abs_archived_mae_diff':max(refs),'status':'passed'});print(c[c.horizon.eq(24)&c.scope.isin(['overall','Q90','Q95'])].round(3).to_string(index=False));print('external by horizon');print(c[c.dataset.eq('external')&c.scope.isin(['overall','Q90'])].pivot(index=['horizon','scope'],columns='model',values='change_tuned_minus_zero').round(2))
