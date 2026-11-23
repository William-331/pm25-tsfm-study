"""Verify external artifacts and independently recompute regression/macro metrics; no weights needed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
import pandas as pd
from scripts.external_evaluation.common import OUT,read_json,digest,write_json

def main():
    manifest=read_json(OUT/'results_manifest.json')
    assert digest(OUT/'freeze.json')==manifest['freeze_sha256']
    assert digest(OUT/'findings.json')==manifest['findings_sha256']
    for name,h in manifest['tables_sha256'].items():assert digest(OUT/'tables'/name)==h,name
    rows=[];prediction_count=0
    for name,h in manifest['prediction_sha256'].items():
        path=OUT/name;assert digest(path)==h,name
        d=pd.read_csv(path)
        prediction_count+=len(d)
        rows.append(d[['station','year','model','horizon','target','prediction']])
    frame=pd.concat(rows,ignore_index=True)
    expected=pd.read_csv(OUT/'tables/station_metrics.csv',dtype={'period':str})
    groups={key:g for key,g in frame.groupby(['station','model','horizon'])}
    checks=0
    for row in expected.itertuples():
        group=groups[(row.station,row.model,row.horizon)]
        if row.period!='2015-2016':group=group.loc[group.year.eq(int(row.period))]
        if row.scope!='overall':group=group.loc[group.target.gt(218 if row.scope=='Q90' else 274)]
        error=group.prediction.to_numpy()-group.target.to_numpy()
        assert len(error)==row.n
        np.testing.assert_allclose([np.abs(error).mean(),np.sqrt(np.mean(error**2)),error.mean()],
            [row.mae,row.rmse,row.bias],rtol=1e-10,atol=1e-10)
        checks+=1
    macro=pd.read_csv(OUT/'tables/macro_metrics.csv',dtype={'period':str})
    independent=expected.groupby(['period','model','horizon','scope'])[['mae','rmse','bias']].mean().sort_index()
    actual=macro.set_index(['period','model','horizon','scope'])[['mae','rmse','bias']].sort_index()
    pd.testing.assert_frame_equal(independent,actual,rtol=1e-10,atol=1e-10)
    counts=frame.groupby(['station','year','model','horizon']).size().unstack('model')
    assert counts.nunique(axis=1).eq(1).all()
    # Algebraic invariant for a 24-hour daily seasonal baseline.
    a=frame.loc[frame.model.eq('persistence')&frame.horizon.eq(24),'prediction'].to_numpy()
    b=frame.loc[frame.model.eq('seasonal_naive')&frame.horizon.eq(24),'prediction'].to_numpy()
    np.testing.assert_array_equal(a,b)
    result={'prediction_files':len(rows),'saved_predictions':prediction_count,'independent_regression_rows':checks,
        'macro_average_recomputed':True,'equal_sample_counts':True,'h24_baselines_identical':True,
        'all_output_hashes_match':True,'status':'passed'}
    write_json(OUT/'Verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
