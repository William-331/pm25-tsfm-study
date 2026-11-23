"""Recompute all external scores and equal-station summaries from saved predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.external_evaluation.common import ROOT,OUT,verify_freeze,read_json,write_json,digest
from src.evaluation.summary import summarize
from src.evaluation.episode_metrics import episode_summary

def main():
    freeze=verify_freeze();p=freeze['protocol'];thresholds=p['thresholds']
    analysis_freeze=read_json(OUT/'analysis_freeze.json')
    if analysis_freeze['script_sha256']!=digest(OUT/'source_snapshot/experiments/external_evaluation/summarize_external.py'):raise ValueError('Analysis source changed')
    dst=OUT/'tables';dst.mkdir(exist_ok=True)
    metrics=[];episodes=[];leads=[];coverage=[];prediction_hashes={}
    for station in sorted(freeze['stations']):
        year_tables=[]
        for year in p['years']:
            tables=[];reference=None
            for model in p['models']:
                path=OUT/'predictions'/f'{station}_{year}_{model}.csv.gz'
                meta=read_json(path.with_suffix('.json'))
                if digest(path)!=meta['sha256']:raise ValueError('Prediction changed')
                prediction_hashes[path.relative_to(OUT).as_posix()]=meta['sha256']
                data=pd.read_csv(path,parse_dates=['forecast_origin','target_time'])
                if not data.model.eq(model).all() or not data.station.eq(station).all() or not data.year.eq(year).all():raise ValueError('Identity mismatch')
                if not np.isfinite(data[['target','prediction']].to_numpy()).all():raise ValueError('Nonfinite scored data')
                if data.duplicated(['forecast_origin','horizon']).any():raise ValueError('Duplicate scored key')
                key=data[['forecast_origin','target_time','horizon','target']].reset_index(drop=True)
                if reference is None:
                    reference=key
                    for h,g in data.groupby('horizon'):
                        coverage.append({'station':station,'year':year,'horizon':h,'raw_hours':meta['raw_hours'],
                          'finite_raw_targets':meta['finite_raw_targets'],'scored_pairs':len(g),
                          'coverage_fraction':len(g)/meta['raw_hours'],
                          'Q90_targets':int(g.target.gt(thresholds['Q90']).sum()),'Q95_targets':int(g.target.gt(thresholds['Q95']).sum())})
                else:pd.testing.assert_frame_equal(reference,key,check_dtype=False)
                tables.append(data)
            combined=pd.concat(tables,ignore_index=True);year_tables.append(combined)
            def score(frame,period):
                metrics.append(summarize(frame,thresholds,'external').assign(station=station,period=str(period)))
                ep,lt=episode_summary(frame,thresholds,'external',max_gap=p['event_rule']['max_gap_hours'],tolerance=p['event_rule']['match_tolerance_hours'])
                episodes.append(ep.assign(station=station,period=str(period)))
                leads.append(lt.assign(station=station,period=str(period)))
            score(combined,year)
        score(pd.concat(year_tables,ignore_index=True),'2015-2016')
        print('SCORED '+station,flush=True)
    metrics=pd.concat(metrics,ignore_index=True);episodes=pd.concat(episodes,ignore_index=True);leads=pd.concat(leads,ignore_index=True)
    coverage=pd.DataFrame(coverage)
    metrics.to_csv(dst/'station_metrics.csv',index=False);episodes.to_csv(dst/'station_episode_metrics.csv',index=False)
    leads.to_csv(dst/'station_episode_lead_times.csv',index=False);coverage.to_csv(dst/'coverage.csv',index=False)
    keys=['period','model','horizon','scope']
    columns=['mae','rmse','bias']+[c for c in metrics if c.startswith('pointwise_') and c not in ['pointwise_tp','pointwise_fp','pointwise_fn','pointwise_tn']]
    macro=metrics.groupby(keys)[columns].mean().reset_index()
    counts=metrics.groupby(keys).agg(stations=('station','nunique'),stations_with_mae=('mae','count')).reset_index()
    macro=macro.merge(counts,on=keys);macro.to_csv(dst/'macro_metrics.csv',index=False)
    epcols=['csi','hit_rate','false_alarm_ratio','peak_bias','peak_mae','peak_timing_mean_h','peak_timing_mae_h']
    episodes.groupby(keys)[epcols].mean().reset_index().to_csv(dst/'macro_episode_metrics.csv',index=False)
    lead_rows=[]
    for (station,period,model,scope),g in leads.groupby(['station','period','model','scope']):
        for label,sub in [('all',g),('isolated',g.loc[g.gap_since_previous_h.ge(p['event_rule']['isolated_quiet_hours'])])]:
            lead_rows.append({'station':station,'period':period,'model':model,'scope':scope,'subset':label,'episodes':len(sub),
                'mean_lead_h':sub.lead_time_h.mean(),'fraction_advance':sub.lead_time_h.gt(0).mean() if len(sub) else np.nan})
    lead=pd.DataFrame(lead_rows);lead.to_csv(dst/'station_warning_summary.csv',index=False)
    lead.groupby(['period','model','scope','subset'])[['mean_lead_h','fraction_advance']].mean().reset_index().to_csv(dst/'macro_warning_summary.csv',index=False)
    ref=metrics.loc[metrics.model.eq('persistence'),['station','period','horizon','scope','mae']].rename(columns={'mae':'persistence_mae'})
    relative=metrics.merge(ref,on=['station','period','horizon','scope'],validate='many_to_one')
    relative['mae_skill_pct']=100*(1-relative.mae/relative.persistence_mae)
    relative.to_csv(dst/'relative_to_persistence.csv',index=False)
    wide=relative.pivot(index=['station','period','model','horizon'],columns='scope',values='mae_skill_pct').reset_index()
    wide['reversal_Q90']=wide.overall.gt(0)&wide.Q90.lt(0)
    wide['reversal_Q95']=wide.overall.gt(0)&wide.Q95.lt(0)
    wide.to_csv(dst/'ranking_reversal.csv',index=False)
    wide.groupby(['period','model','horizon'])[['reversal_Q90','reversal_Q95']].sum().reset_index().to_csv(dst/'reversal_counts.csv',index=False)
    metrics['rank_mae']=metrics.groupby(['station','period','horizon','scope']).mae.rank(method='min')
    metrics[['station','period','model','horizon','scope','mae','rank_mae']].to_csv(dst/'station_ranks.csv',index=False)
    findings={'models':len(p['models']),'stations':len(freeze['stations']),'years':p['years'],
        'prediction_files':len(prediction_hashes),'scored_pairs_per_model':int(coverage.scored_pairs.sum()),
        'total_saved_predictions':int(coverage.scored_pairs.sum())*len(p['models']),
        'all_models_same_scored_pairs':True,'expected_raw_station_hours':int(coverage.loc[coverage.horizon.eq(1),'raw_hours'].sum()),
        'coverage_range':coverage.coverage_fraction.agg(['min','max']).to_dict(),
        'h24_macro':macro.loc[macro.period.eq('2015-2016') & macro.horizon.eq(24),['model','scope','mae','rmse','bias']].to_dict('records'),
        'h24_reversal_counts':wide.loc[wide.period.eq('2015-2016') & wide.horizon.eq(24)].groupby('model')[['reversal_Q90','reversal_Q95']].sum().to_dict('index')}
    write_json(OUT/'findings.json',findings)
    write_json(OUT/'results_manifest.json',{'prediction_sha256':prediction_hashes,'tables_sha256':{x.name:digest(x) for x in dst.glob('*.csv')},
      'analysis_script_sha256':digest(__file__),'freeze_sha256':digest(OUT/'freeze.json'),'findings_sha256':digest(OUT/'findings.json')})
    print(__import__('json').dumps(findings,indent=2),flush=True)

if __name__=='__main__':main()
