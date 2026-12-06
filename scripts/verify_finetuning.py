"""CPU-only replay of the delivered 24h head comparison from the hourly predictions."""
import csv,gzip,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; study=ROOT/'supplemental_studies/foundation_head_v1'; out=study/'run'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,what):
    if not ok:raise ValueError(what)
def main():
    freeze=json.loads((out/'freeze.json').read_text());ev=json.loads((out/'evaluation_complete.json').read_text());require(sha(out/'freeze.json')==ev['freeze_sha256'],'freeze hash');require(all(sha(out/f'{k}_head.pt')==v for k,v in freeze['head_sha256'].items()),'head hashes');parts=ev['partitions'];require(len(parts)==25,'partition count');stats={};n=0
    for section in parts:
        site=section['station'];path=out/'predictions'/f"{site}_{section['year']}.csv.gz";require(sha(path)==section['sha256'],str(path));
        with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                n+=1
                if section['dataset']!='external' or int(row['horizon'])!=24:continue
                target=float(row['target']);scopes=['overall']+(['Q90'] if target>218 else [])
                for scope in scopes:
                    for model in ['persistence','timesfm_zero','timesfm_tuned','chronos2_zero','chronos2_tuned']:
                        agg=stats.setdefault((site,scope,model),[0.,0]);agg[0]+=abs(float(row[model])-target);agg[1]+=1
    expected=list(csv.DictReader((out/'tables/primary_24h.csv').open(encoding='utf-8')));sites={k[0] for k in stats};require(len(sites)==12 and n==541340,'rows or sites');count=0
    for row in expected:
        if row['dataset']!='external' or row['scope'] not in ('overall','Q90'):continue
        for ix,tag in [('zero_mae',row['model']+'_zero'),('tuned_mae',row['model']+'_tuned'),('persistence_mae','persistence')]:
            vals=[stats[(site,row['scope'],tag)] for site in sites];val=sum(v/n for v,n in vals)/len(vals);require(math.isclose(val,float(row[ix]),rel_tol=0,abs_tol=1e-6),ix);count+=1
    require(count==12,'expected 12 comparisons');print(f'PASS: {n:,} paired forecasts; 25 partitions; 12 stations; all 12 headline MAE checks reproduced.')
if __name__=='__main__':main()
