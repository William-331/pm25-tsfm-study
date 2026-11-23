"""Tests for new station/year boundaries, source scaling and output identity."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tempfile
import unittest
import numpy as np
import pandas as pd
from scripts.external_evaluation.common import load_station, ROOT, read_json
from src.evaluation.harness import make_requests
from src.models.checkpoint import load_checkpoint

class ExternalTests(unittest.TestCase):
    def test_year_boundary_and_missing_hour(self):
        t=pd.date_range('2014-12-28', '2015-01-10', freq='h')
        raw=pd.DataFrame({'year':t.year,'month':t.month,'day':t.day,'hour':t.hour,'PM2.5':100.,'station':'synthetic'})
        raw=raw.drop(raw.index[(t==pd.Timestamp('2015-01-05'))])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'station.csv';raw.to_csv(p,index=False)
            station,frame=load_station(p,2015)
            self.assertEqual(station,'synthetic')
            self.assertEqual(len(frame),8760)
            requests,held=make_requests(frame,(1,6,12,24))
            self.assertGreater(len(requests),0)
            self.assertGreaterEqual(min(r.origin for r in requests),pd.Timestamp('2015-01-03 23:00'))
            self.assertFalse(any(pd.Timestamp('2015-01-05') <= r.origin <= pd.Timestamp('2015-01-07 23:00') for r in requests))
            self.assertTrue(all(r.origin.year==2015 for r in requests))
            self.assertTrue((held.target_time.dt.year==2015).all())
            self.assertTrue(all(len(r.context)==72 and not r.context.flags.writeable for r in requests))
    def test_mixed_station_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.csv'
            pd.DataFrame({'year':[2015,2015],'month':[1,1],'day':[1,1],'hour':[0,1],'PM2.5':[1,2],'station':['A','B']}).to_csv(p,index=False)
            with self.assertRaises(ValueError):load_station(p,2015)
    def test_batching_preserves_source_checkpoint(self):
        record=read_json(ROOT/'experiments/final_evaluation/freeze_record.json')
        frame=pd.DataFrame({'timestamp':pd.date_range('2015-01-01',periods=100,freq='h'), 'pm2.5':np.arange(100,dtype=float)+10})
        requests,_=make_requests(frame,(1,6,12,24))
        for spec in record['models']:
            if spec['kind']!='joblib':continue
            model=load_checkpoint(ROOT/spec['checkpoint']['path'],spec['checkpoint']['sha256'])
            whole=model.predict(requests)
            batched=np.concatenate([model.predict(requests[i:i+13]) for i in range(0,len(requests),13)])
            np.testing.assert_allclose(whole,batched,rtol=1e-6,atol=1e-4)
            if spec['id']=='lstm_mse':
                self.assertTrue(all(m.mean>90 and m.scale>80 for m in model.models.values()))

if __name__=='__main__':unittest.main()
