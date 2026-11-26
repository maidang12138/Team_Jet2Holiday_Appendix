"""Independent audit of saved artifacts; no model selection or retuning."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
import sys,sqlite3,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
sys.path.insert(0,str(__import__('project_config').BASELINES))
from experiment_v3 import HousingFeatures,SOURCES,sha
ROOT=__import__('project_config').DATA_ROOT
OUT=ROOT/'outputs'/'experiment_20261014_v3'

def run_checks():
    base={c:[None]*4 for c in SOURCES}
    base.update(raw_id=[1,2,3,4],community_id=['a','a','a','b'],
                area=[100.,105.,95.,100.],elevator_original=['有','有',None,'无'],
                subway_original=[1.,1.,None,None],dealDate=['2023-01-01']*4,
                bathrooms_missing_assumed_zero=[0]*4)
    train=pd.DataFrame(base)
    target=train.iloc[[2]].copy();target.raw_id=999
    f=HousingFeatures().fit(train);pred=f.transform(target)
    assert pred.elevator_status.iloc[0]=='有' and pred.subway_status.iloc[0]=='有证据'
    # Unseen evaluation rows cannot vote for one another or alter the fitted peers.
    extra=pd.concat([target]*20,ignore_index=True)
    extra.raw_id=np.arange(1000,1020);extra.elevator_original='无';extra.subway_original=np.nan
    augmented=pd.concat([target,extra],ignore_index=True)
    result=f.transform(augmented)
    assert result.elevator_status.iloc[0]=='有' and result.subway_status.iloc[0]=='有证据'
    assert set(f.fit_ids_)=={1,2,3,4}
    assert np.array_equal(f.elevator_peers_['a'][0],[100.,105.])
    unknown=target.copy();unknown.community_id='unseen'
    unknown_pred=f.transform(unknown)
    assert unknown_pred.elevator_status.iloc[0]=='未知' and unknown_pred.subway_status.iloc[0]=='未知'
    explicit=target.copy();explicit.elevator_original='无'
    assert f.transform(explicit).elevator_status.iloc[0]=='无'
    check={'test_rows_do_not_vote':True,'unknown_is_not_no_subway':True,
           'explicit_no_elevator_preserved':True,'unseen_community_stays_unknown':True}
    c=sqlite3.connect('file:'+str(OUT/'experiment.db').replace('\\','/')+'?mode=ro',uri=True)
    source=pd.read_sql_query('SELECT * FROM model_source_snapshot',c)
    for scheme in ['time','community']:
        ids=pd.read_sql_query('SELECT raw_id FROM splits WHERE scheme=? AND role=?',c,params=[scheme,'test']).raw_id
        for name in ['OLS','Ridge','XGBoost','LightGBM']:
            stored=pd.read_sql_query('SELECT raw_id, prediction_log, prediction_wan FROM predictions WHERE scheme=? AND model=? AND variant=?',c,params=[scheme,name,'main'])
            assert set(stored.raw_id)==set(ids)
            bundle=joblib.load(OUT/'models'/f'{scheme}_{name}_full_main.joblib')
            sample=stored.sample(n=25,random_state=2026)
            x=source.set_index('raw_id',drop=False).loc[sample.raw_id]
            logpred=bundle['pipeline'].predict(x)
            assert np.allclose(logpred,sample.prediction_log,atol=1e-7)
            assert np.allclose(np.exp(logpred)*bundle['smearing'],sample.prediction_wan,atol=1e-6)
            assert set(bundle['pipeline']['features'].fit_ids_)==set(bundle['train_ids'])
            assert set(bundle['train_ids']).isdisjoint(ids)
        check[f'{scheme}_saved_models_reproduce_predictions']=True
    # Independently recompute all main metrics from persisted individual predictions.
    met=pd.read_sql_query('SELECT * FROM metrics WHERE variant=?',c,params=['main'])
    for _,row in met.iterrows():
        p=pd.read_sql_query('SELECT price_wan,prediction_log,prediction_wan FROM predictions WHERE scheme=? AND model=? AND variant=?',c,params=[row.scheme,row.model,'main'])
        mae=np.mean(np.abs(p.price_wan-p.prediction_wan))
        rmse=np.sqrt(np.mean((p.price_wan-p.prediction_wan)**2))
        y=np.log(p.price_wan);r2=1-np.sum((y-p.prediction_log)**2)/np.sum((y-y.mean())**2)
        assert np.isclose(mae,row.mae_wan) and np.isclose(rmse,row.rmse_wan) and np.isclose(r2,row.r2_log)
    check['independent_metric_recalculation']=True
    check['sqlite_integrity']=c.execute('PRAGMA integrity_check').fetchone()[0]=='ok';c.close()
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'database'/'housing.db')==manifest['source_database_sha256']
    check['source_database_hash_unchanged']=True
    (OUT/'independent_validation.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    print(json.dumps(check))

if __name__=='__main__':run_checks()
