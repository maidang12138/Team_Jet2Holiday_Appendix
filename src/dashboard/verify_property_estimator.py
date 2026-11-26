import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import sys,json,sqlite3,threading,hashlib,math
from pathlib import Path
r=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent;sys.path[:0]=[str(r/'interactive_dashboard'),str(r/'scripts')]
from adapter import HousingAdapter
from estimator import PropertyEstimator
from prediction_plots import plotting_data
a=HousingAdapter(r);e=PropertyEstimator(a)
assert len(e.communities)==len(e.catalog['communities'])
b=e.load()
assert len(b['train_ids'])==205996
with a.connect() as c:
    predictions=dict(c.execute("SELECT raw_id,prediction_wan FROM predictions WHERE scheme='time' AND model='LightGBM' AND level='full' AND variant='main' ORDER BY raw_id LIMIT 20"))
    rows=[dict(x) for x in c.execute('SELECT * FROM model_source_snapshot WHERE raw_id IN ('+','.join('?' for _ in predictions)+') ORDER BY raw_id',list(predictions))]
    for row in rows:row['prediction_wan']=predictions[row['raw_id']]
import pandas as pd,numpy as np
frame=pd.DataFrame(rows);actual=np.exp(b['pipeline'].predict(frame))*b['smearing']
assert np.allclose(actual,frame.prediction_wan,rtol=1e-12,atol=1e-10)
v=rows[0]
q={k:v[k] for k in ['area','bedrooms','living_rooms','bathrooms','total_floors','inside_area_m2','district','Lat','Lng','dealDate','floor_position','Building type','use','renovation','structure','Ownership','elevator_original']}
for k,values in e.catalog['categories'].items():
    if q[k] is None:q[k]='缺失'
q['subway_original']='有证据' if v['subway_original']==1 else '未知';q['community_id']=None
result=e.predict(q);assert result['prediction_wan']>0 and result['semantic_feature_n']==23
# Fully observed manual location matches direct application to the same normalized inputs.
direct=np.exp(b['pipeline'].predict(pd.DataFrame([result['inputs']]).assign(inside_area_m2=lambda d:pd.to_numeric(d.inside_area_m2))))[0]*b['smearing']
assert math.isclose(result['prediction_wan'],direct,rel_tol=1e-12)
community=e.catalog['communities'][0];cq={**q,'community_id':community['key'],'district':community['district']}
cr=e.predict(cq);assert cr['inputs']['Lat']==community['lat'] and cr['inputs']['Lng']==community['lng']
for changes in [{'area':0},{'inside_area_m2':20000},{'bedrooms':1.5},{'Lat':float('nan')},{'dealDate':'2026-10-14'},{'district':'假区'},{'age':20},{'community_id':'bad'}]:
    try:e.predict({**q,**changes})
    except ValueError:pass
    else:raise AssertionError(changes)
d=a.analyze(a.normalize({'scheme':'time'}),threading.Event(),lambda *args:None)['plot']
assert 0<d['focus']['scatter']['outside_n']<d['n']*.02
assert 0<d['focus']['residual']['outside_n']<d['n']*.03
with a.connect() as c:points=[dict(x) for x in c.execute("SELECT raw_id,price_wan,prediction_wan FROM predictions WHERE scheme='time' AND model='LightGBM' AND level='full' AND variant='main'")]
focus=d['focus'];assert sum(max(x['price_wan'],x['prediction_wan'])>focus['scatter']['price_max'] for x in points)==focus['scatter']['outside_n']
assert sum(x['price_wan']>focus['residual']['price_max'] or abs(x['prediction_wan']-x['price_wan'])>focus['residual']['residual_max'] for x in points)==focus['residual']['outside_n']
assert plotting_data(points)==plotting_data(list(reversed(points)))
out=r/'outputs/property_estimator';report={'status':'passed','training_n':205996,'catalog_communities':len(e.communities),'saved_test_prediction_matches':20,'semantic_features':23,'manual_prediction_wan':result['prediction_wan'],'community_prediction_wan':cr['prediction_wan'],'focus':focus,'full_n':d['n'],'invalid_input_checks':8,'age_supported':False,'database_sha256':a.database_sha256}
(out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
