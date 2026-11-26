"""Independent assertions for saved conditional models. Original files remain read-only."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
from pathlib import Path
import sys,json,hashlib,sqlite3
import numpy as np
import pandas as pd
import joblib
from adapter import HousingAdapter
from range_jobs import RangeAdapter

def main():
    root=Path(__file__).resolve().parent.parent
    sys.path.insert(0,str(root/'scripts'));import experiment_v3 as exp
    original=HousingAdapter(root);service=RangeAdapter(original);checks=[]
    for query in ({'price_min':-1},{'price_min':400,'price_max':400},{'price_min':'nan'},{'price_max':'inf'},{'scheme':'random_reference'},{'district':'吴中区'}):
        try:service.normalize(query)
        except ValueError:pass
        else:raise AssertionError(query)
    checks.append('reject_invalid_ranges_nonfinite_schemes_and_scope_fields')
    results=[]
    with original.connect() as c:
        source=pd.read_sql_query('SELECT * FROM model_source_snapshot ORDER BY raw_id',c)
        all_roles=pd.read_sql_query('SELECT * FROM splits',c)
    for file in sorted((root/'outputs'/'price_range_models').glob('*/result.json')):
        result=json.loads(file.read_text(encoding='utf-8'));q=result['query']
        if q['code_sha256']!=service.code_sha256:continue
        out=file.parent
        for name,expected in result['artifact_sha256'].items():
            with (out/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
        with sqlite3.connect(out/'interval.db') as c:
            pred=pd.read_sql_query('SELECT * FROM test_predictions',c)
            membership=pd.read_sql_query('SELECT * FROM split_membership',c)
        mask=source.price_wan.ge(q['price_min']) & (True if q['price_max'] is None else source.price_wan.lt(q['price_max']))
        selected=source[mask].merge(all_roles[all_roles.scheme.eq(q['scheme'])],on='raw_id',validate='one_to_one')
        assert set(selected.raw_id)==set(membership.raw_id)
        for role,count in result['counts'].items():
            assert len(selected[selected.role.eq(role)])==count
            assert set(selected.loc[selected.role.eq(role),'raw_id'])==set(membership.loc[membership.role.eq(role),'raw_id'])
        assert set(pred.raw_id)==set(selected.loc[selected.role.eq('test'),'raw_id'])
        if q['scheme']=='community':
            train_groups=set(membership.loc[membership.role.ne('test'),'community_id']);test_groups=set(membership.loc[membership.role.eq('test'),'community_id']);assert train_groups.isdisjoint(test_groups)
        bundle=joblib.load(out/'model.joblib');p=bundle['pipeline'];train=selected[selected.role.ne('test')].copy()
        assert set(p['features'].fit_ids_)==set(train.raw_id)==set(bundle['train_ids'])
        assert set(bundle['train_ids']).isdisjoint(bundle['test_ids'])
        test=pred[['raw_id']].merge(source,on='raw_id',validate='one_to_one')
        calculated=p.predict(test)
        assert np.allclose(calculated,pred.interval_prediction_log,atol=1e-12)
        assert np.allclose(np.exp(calculated)*bundle['smearing'],pred.interval_prediction_wan,atol=1e-9)
        for prefix,key in [('interval','metrics'),('baseline','baseline_metrics')]:
            actual=pred.price_wan.to_numpy();estimate=pred[prefix+'_prediction_wan'].to_numpy()
            assert abs(np.mean(np.abs(estimate-actual))-result[key]['mae_wan'])<1e-9
            assert abs(np.median(np.abs(estimate/actual-1))-result[key]['median_ape'])<1e-12
        num,cat=exp.feature_columns('full')
        assert len(result['features'])==23 and set(f['feature'] for f in result['features'])==set(num+cat)
        encoded=p['preprocess'].get_feature_names_out().tolist()
        assert len(encoded)==result['encoded_feature_n']
        assert abs(sum(f['gain_share'] for f in result['features'])-1)<1e-8
        transformed=p['features'].transform(train)
        with np.errstate(all='ignore'):
            # SimpleImputer median uses 0 for entirely missing columns with keep_empty_features.
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(transformed[num].to_numpy(),axis=0)
        assert np.allclose(np.nan_to_num(median,nan=0),p['preprocess'].named_transformers_['num']['imputer'].statistics_)
        assert service.saved({k:q[k] for k in ('scheme','price_min','price_max')})['result']['run_id']==result['run_id']
        results.append({'run_id':result['run_id'],'scheme':q['scheme'],'lower':q['price_min'],'upper':q['price_max'],'test_n':len(pred),'encoded_columns':len(encoded),'status':'passed'})
    assert results,'no_finished_model'
    with original.db.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==original.database_sha256
    return {'status':'passed','checks':checks+['exact_interval_membership_and_original_split','reloaded_model_reproduces_test_predictions','manual_currency_and_percentage_metrics','same_test_baseline','23_semantic_features_and_encoded_count','training_only_imputer_and_feature_fit_ids','artifact_hashes_cache_and_original_database_unchanged'],'database_sha256':original.database_sha256,'models':results}
if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False,indent=2))
