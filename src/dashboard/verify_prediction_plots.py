import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import json,sqlite3,threading,hashlib
from pathlib import Path
from adapter import HousingAdapter
from range_jobs import RangeAdapter
from prediction_plots import plotting_data

def main():
    root=Path(__file__).resolve().parent.parent;a=HousingAdapter(root);service=RangeAdapter(a)
    toy=[{'raw_id':1,'price_wan':10,'prediction_wan':12},{'raw_id':2,'price_wan':20,'prediction_wan':18},{'raw_id':3,'price_wan':30,'prediction_wan':30}]
    d=plotting_data(toy,cap=2);assert d['n']==3 and d['plotted_n']==2 and d['price_max']==30
    assert d['positive_n']==d['negative_n']==d['zero_n']==1 and d['max_abs_residual']==2
    assert d==plotting_data(list(reversed(toy)),cap=2)
    r=a.analyze(a.normalize({'scheme':'time'}),threading.Event(),lambda *args:None);d=r['plot']
    assert d['n']==43906 and len(d['points'])==2000 and len({p['raw_id'] for p in d['points']})==2000
    with a.connect() as c:
        values={r['raw_id']:dict(r) for r in c.execute("SELECT raw_id,price_wan,prediction_wan FROM predictions WHERE scheme='time' AND model='LightGBM' AND level='full' AND variant='main'")}
    for p in d['points']:
        v=values[p['raw_id']];assert p['price_wan']==v['price_wan'] and p['prediction_wan']==v['prediction_wan']
        assert p['residual_wan']==v['prediction_wan']-v['price_wan'] and p['absolute_error_wan']==abs(p['residual_wan'])
    assert d['max_abs_residual']==max(abs(v['prediction_wan']-v['price_wan']) for v in values.values())
    assert d['positive_n']+d['negative_n']+d['zero_n']==len(values)
    filtered=a.analyze(a.normalize({'start':'2026-02','end':'2026-02'}),threading.Event(),lambda *args:None)
    assert filtered['plot']['n']==filtered['plot']['plotted_n']==941
    cached=service.saved({'scheme':'time','price_min':400,'price_max':None});assert cached['status']=='ready'
    ident=cached['result']['run_id'];p=service.plot(ident);b=service.plot(ident,'baseline')
    assert p['n']==b['n']==2106 and [r['raw_id'] for r in p['points']]==[r['raw_id'] for r in b['points']]
    with sqlite3.connect(Path(cached['result']['artifacts']['database']).resolve().as_uri()+'?mode=ro',uri=True) as c:
        records={rid:(actual,estimate,base) for rid,actual,estimate,base in c.execute('SELECT raw_id,price_wan,interval_prediction_wan,baseline_prediction_wan FROM test_predictions')}
    for graph,index in ((p,1),(b,2)):
        for point in graph['points']:
            row=records[point['raw_id']];assert point['price_wan']==row[0] and point['prediction_wan']==row[index]
    with a.db.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.database_sha256
    return {'status':'passed','checks':['signed_residual_toy_and_zero','order_independent_sampling','full_cohort_axes_and_counts','original_test_only_exact_predictions','February_all_941_points','range_and_baseline_same_sample_ids','original_database_unchanged'],'original_n':d['n'],'plot_n':d['plotted_n'],'range_n':p['n'],'database_sha256':a.database_sha256}
if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False,indent=2))
