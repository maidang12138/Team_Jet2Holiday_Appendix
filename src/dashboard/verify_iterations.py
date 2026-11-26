"""Independent checks of the three iteration contracts; no database writes."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import hashlib
import json
import math
import threading
from pathlib import Path
from adapter import HousingAdapter, Cancelled

def main():
    a=HousingAdapter(Path(__file__).resolve().parent.parent)
    event=threading.Event(); checks=[]
    def analyze(query):return a.analyze(a.normalize(query),event,lambda *args:None)
    r=analyze({'scheme':'time'})
    assert sum(x['n'] for x in r['pricebands'])==r['sample']['n']==43906
    assert abs(sum(x['bias_wan']*x['n'] for x in r['pricebands'])/43906-r['summary']['bias_wan'])<1e-10
    for row in r['bootstrap']:
        base=next(x for x in r['comparison'] if x['label']==row['label'].split(' − ')[1])
        assert abs(row['difference_mae_wan']-(r['summary']['mae_wan']-base['mae_wan']))<1e-9
    assert not analyze({'scheme':'time','district':'吴中区'})['bootstrap']
    checks.append('price_band_count_weighted_bias_and_full_cohort_intervals')
    for model in a.describe()['models']:
        assert sum(next(x['n'] for x in rows if x['label']==model) for rows in r['monthly_comparison'].values())==43906
    for month,rows in r['monthly_comparison'].items():
        frame=next(x for x in rows if x['label']=='LightGBM')
        trend=next(x for x in r['trend'] if x['label']==month)
        assert frame['n']==trend['n'] and frame['mae_wan']==trend['mae_wan']
    checks.append('monthly_four_model_counts_and_metrics')
    full=analyze({'operation':'map','scheme':'time','display_month':None})
    again=analyze({'operation':'map','scheme':'time','display_month':None})
    assert full['n']==full['valid_coord_n']==sum(x['n'] for x in full['cells'])==43906
    assert len(full['points'])==len({x['raw_id'] for x in full['points']})==1500
    assert full['points']==again['points'] and full['excluded_coord_n']==0
    assert all(x['median_price_wan'] is None and x['mae_wan'] is None for x in full['cells'] if x['n']<30)
    checks.append('all_grid_count_deterministic_unique_1500_point_cap_low_n')
    filtered=analyze({'operation':'map','display_month':'2026-02','district':'吴中区','use':'普通住宅'})
    feb=analyze({'operation':'map','display_month':'2026-02'})
    assert feb['n']==feb['valid_coord_n']==len(feb['points'])==941
    assert abs(feb['summary']['mae_wan']-next(x['mae_wan'] for x in r['trend'] if x['label']=='2026-02'))<1e-9
    with a.connect() as c:
        source=c.execute('SELECT p.raw_id,p.price_wan,p.prediction_wan FROM predictions p WHERE p.scheme=? AND p.model=? AND p.level=? AND p.variant=? AND p.district=? AND p."use"=? AND p.dealDate>=? AND p.dealDate<?',('time','LightGBM','full','main','吴中区','普通住宅','2026-02-01','2026-03-01')).fetchall()
        manual={x['raw_id']:dict(x) for x in source}
        coords={x['raw_id']:dict(x) for x in c.execute('SELECT raw_id,Lat,Lng FROM model_source_snapshot')}
        for key in manual:manual[key].update(coords[key])
    assert filtered['n']==len(manual)==sum(x['n'] for x in filtered['cells'])
    for p in filtered['points']:
        s=manual[p['raw_id']]
        assert (p['lat'],p['lng'],p['price_wan'],p['prediction_wan'])==(s['Lat'],s['Lng'],s['price_wan'],s['prediction_wan'])
        assert p['absolute_error_wan']==abs(s['prediction_wan']-s['price_wan'])
    assert math.isclose(filtered['summary']['mae_wan'],sum(abs(s['prediction_wan']-s['price_wan']) for s in manual.values())/len(manual),abs_tol=1e-9)
    checks.append('february_941_and_filtered_map_manual_SQL_coordinates_errors')
    try:a.normalize({'operation':'map','start':'2025-01','end':'2025-02','display_month':'2026-02'})
    except ValueError:pass
    else:raise AssertionError('out_of_scope_month_accepted')
    empty=analyze({'operation':'map','start':'2014-01','end':'2014-02','display_month':'2014-01'})
    assert empty['status']=='source_absent' and not empty['points'] and not empty['cells']
    cancelled=threading.Event();cancelled.set()
    try:a.analyze(a.normalize({'operation':'map'}),cancelled,lambda *args:None)
    except Cancelled:pass
    else:raise AssertionError('cancel_not_observed')
    checks.append('invalid_month_empty_source_and_cancel')
    with a.db.open('rb') as f:after=hashlib.file_digest(f,'sha256').hexdigest()
    assert after==a.database_sha256
    return {'status':'passed','checks':checks,'database_sha256':after,'boundary_sha256':a.boundary_sha256,'full_map_n':full['n'],'point_n':1500,'february_map_n':941,'filtered_map_n':filtered['n']}

if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False,indent=2))
