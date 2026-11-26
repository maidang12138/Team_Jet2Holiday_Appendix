"""Compare spatial routing and neighborhood physical clusters on shared holdouts."""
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
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '3'

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import spatial_trial_v1 as v1

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

ROOT=v1.FORMAL
OUT=__import__('project_config').GROUP_OUTPUT/'实验产物'
OUT.mkdir(parents=True, exist_ok=True)
EXP=ROOT/v1.EXPERIMENT
sys.path.insert(0,str(ROOT/'scripts'))
import experiment_v3 as exp

MIN_ROWS=2000
BASE='全市LightGBM'
PHYS='全市+物理簇'
ADMIN='行政区LightGBM'
ADMIN_XGB='行政区XGBoost'
ADMIN_PHYS='行政区+物理簇'
ADMIN_SEL='行政区逐区选模'
GEOS={k:f'{k}空间区LightGBM' for k in (4,5)}
GEOP={k:f'{k}空间区+物理簇' for k in (4,5)}
HYBRID='组合模型'


class WithCluster(BaseEstimator, TransformerMixin):
    def __init__(self, base):
        self.base=base

    def fit(self,X,y=None):
        self.base.fit(X,y)
        return self

    def transform(self,X):
        out=self.base.transform(X)
        out['physical_cluster']=X.physical_cluster
        return out


def physical(train,target):
    # Only observations in the current fit are eligible for the community profile.
    g=train.assign(renovated=train.renovation.eq('精装').where(train.renovation.notna()),
                   slab=train['Building type'].eq('板楼').where(train['Building type'].notna()),
                   lift=train.elevator_original.eq('有').where(train.elevator_original.notna()),
                   metro=train.subway_original.eq(1))
    profile=g.groupby('community_id',dropna=True).agg(
        area=('area','mean'), dispersion=('area','std'), bedrooms=('bedrooms','mean'),
        floors=('total_floors','mean'), renovated=('renovated','mean'), slab=('slab','mean'),
        lift=('lift','mean'), metro=('metro','mean'), lat=('Lat','median'),lng=('Lng','median'))
    fit=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),
                      KMeans(n_clusters=3,n_init=20,random_state=42))
    cluster=pd.Series(fit.fit_predict(profile).astype(str),index=profile.index)
    return train.community_id.map(cluster),target.community_id.map(cluster)


def geography(train,target,k):
    lat=float(train.Lat.median())
    a,ok=v1.locations(train,lat)
    b,found=v1.locations(target,lat)
    fit=KMeans(n_clusters=k,n_init=10,random_state=42).fit(a[ok])
    labels=np.full(len(train),-1)
    labels[ok]=fit.labels_
    test=np.full(len(target),-1)
    test[found]=fit.predict(b[found])
    for n,c in enumerate(fit.cluster_centers_):
        radius=np.linalg.norm(a[labels==n]-c,axis=1).max()
        test[(test==n)&(np.linalg.norm(b-c,axis=1)>radius+1e-10)]=-1
    return labels,test


def model(train,target,algorithm,params,with_phys=False):
    pipe=exp.make_pipeline(algorithm,params[algorithm])
    if with_phys:
        pipe.set_params(features=WithCluster(pipe['features']))
        pipe['preprocess'].transformers.append(('physical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['physical_cluster']))
    y=np.log(train.price_wan.to_numpy())
    pipe.fit(train,y)
    raw=pipe.predict(target)
    smear=np.exp(y-pipe.predict(train)).mean()
    pred=np.exp(raw)*smear
    assert np.isfinite(pred).all() and (pred>0).all()
    return pred


def routed(train,target,groups,fallback,params,algorithm='LightGBM'):
    labels,test_labels=groups
    plain=fallback.copy()
    with_cluster=fallback.copy()
    local_coverage=np.zeros(len(target),dtype=bool)
    known=target.physical_cluster.notna().to_numpy()
    for region in np.unique(labels):
        if region in (-1,'__unknown__'):
            continue
        ix=np.flatnonzero(labels==region)
        jx=np.flatnonzero(test_labels==region)
        if len(ix)<MIN_ROWS or not len(jx):
            continue
        local=train.iloc[ix]
        plain[jx]=model(local,target.iloc[jx],algorithm,params)
        local_coverage[jx]=True
        if algorithm=='LightGBM':
            jj=jx[known[jx]]
            if len(jj):
                with_cluster[jj]=model(local,target.iloc[jj],algorithm,params,True)
    with_cluster[~(local_coverage&known)]=plain[~(local_coverage&known)]
    return plain,with_cluster,local_coverage


def fold(scheme, label):
    warnings.filterwarnings('ignore', message='X does not have valid feature names.*')
    warnings.filterwarnings('ignore', message='Found unknown categories.*')
    file=OUT/f'{scheme}_{label}_逐笔.csv'
    if file.is_file():
        return pd.read_csv(file)
    settings=json.loads((EXP/'selected_models.json').read_text(encoding='utf-8'))[scheme]
    params={name:settings[name]['params'] for name in ('LightGBM','XGBoost')}
    frame,test,_=v1.data(ROOT,scheme,'LightGBM')
    train,target=(frame.loc[frame.role.ne('test')],test) if label=='测试' else next((t,v) for name,t,v in v1.folds(frame,scheme) if name==label)
    assert set(train.raw_id).isdisjoint(target.raw_id)
    if scheme=='time':
        assert train.dealDate.max()<target.dealDate.min()
    else:
        assert set(train.community_id).isdisjoint(target.community_id)
    tc,vc=physical(train,target)
    train=train.assign(physical_cluster=tc.fillna('未知'))
    target=target.assign(physical_cluster=vc)
    result=target[['raw_id','community_id','dealDate','district','price_wan']].copy()
    result['physical_available']=vc.notna().to_numpy()
    result[BASE]=model(train,target,'LightGBM',params)
    base=result[BASE].to_numpy()
    p=base.copy()
    known=np.flatnonzero(vc.notna())
    if len(known):
        p[known]=model(train,target.iloc[known],'LightGBM',params,True)
    result[PHYS]=p
    for k in (4,5):
        g=geography(train,target,k)
        result[GEOS[k]],result[GEOP[k]],result[f'空间{k}可用']=routed(train,target,g,base,params)
    groups=tuple(x.district.fillna('__unknown__').to_numpy() for x in (train,target))
    result[ADMIN],result[ADMIN_PHYS],result['行政区可用']=routed(train,target,groups,base,params)
    result[ADMIN_XGB],_,_=routed(train,target,groups,base,params,'XGBoost')
    result.to_csv(file,index=False,encoding='utf-8-sig')
    print(f'{scheme} / {label} 完成，共 {len(result):,} 条，同区画像覆盖 {len(known):,} 条。',flush=True)
    return result


def mae(frame,pred):
    return float(np.abs(pred-frame.price_wan).mean())


def admin_select(validation):
    choices={}
    for district,group in validation.groupby('district',dropna=False):
        choices[str(district)]=min((ADMIN,ADMIN_XGB),key=lambda name:mae(group,group[name])) if len(group)>=100 else ADMIN
    return choices


def admin_prediction(frame, choices):
    choose=frame.district.map(choices).eq(ADMIN_XGB)
    return np.where(choose,frame[ADMIN_XGB],frame[ADMIN])


def selection(validation):
    k=min((4,5),key=lambda size:mae(validation,validation[GEOS[size]]))
    route=admin_select(validation)
    validation[ADMIN_SEL]=admin_prediction(validation,route)
    candidates=[BASE,PHYS,GEOS[k],ADMIN,ADMIN_SEL,GEOP[k],ADMIN_PHYS]
    scores={name:mae(validation,validation[name]) for name in candidates}
    pairs=[(a,b,w) for a,b in [(GEOP[k],ADMIN_PHYS),(GEOS[k],ADMIN_SEL),(BASE,GEOP[k]),(BASE,ADMIN_PHYS)] for w in (.25,.5,.75)]
    best=min(pairs,key=lambda x:mae(validation,x[2]*validation[x[0]]+(1-x[2])*validation[x[1]]))
    validation[HYBRID]=best[2]*validation[best[0]]+(1-best[2])*validation[best[1]]
    scores[HYBRID]=mae(validation,validation[HYBRID])
    return {'k':k,'admin_choices':route,'blend':list(best),'validation_mae':scores,
            'selected':min(scores,key=scores.get),'geo_validation_mae':{str(p):mae(validation,validation[GEOS[p]]) for p in (4,5)}}


def evaluate(scheme,validation,test,choice):
    test[ADMIN_SEL]=admin_prediction(test,choice['admin_choices'])
    a,b,w=choice['blend']
    test[HYBRID]=w*test[a]+(1-w)*test[b]
    k=choice['k']
    candidates=[BASE,PHYS,GEOS[k],ADMIN,ADMIN_XGB,ADMIN_SEL,GEOP[k],ADMIN_PHYS,HYBRID]
    metrics=[]
    for band, frame in [('全样本',test),('真实总价≥400万元',test.loc[test.price_wan.ge(400)]),('工业园区',test.loc[test.district.eq('苏州工业园区')])]:
        if frame.empty:
            continue
        for name in candidates:
            y=frame.price_wan.to_numpy()
            estimate=frame[name].to_numpy()
            metric=v1.measure(y,estimate)
            log=np.log(y)
            metric['r2_log_reported']=float(1-np.square(np.log(estimate)-log).sum()/np.square(log-log.mean()).sum())
            metric.update(scheme=scheme,band=band,method=name)
            if band=='全样本' and name != BASE:
                metric.update(v1.compare_bootstrap(y,frame[BASE].to_numpy(),estimate,frame.community_id))
                if name==HYBRID:
                    gain=v1.compare_bootstrap(y,frame[GEOS[k]].to_numpy(),estimate,frame.community_id)
                    metric.update({f'vs_geo_{key}':value for key,value in gain.items()})
            metrics.append(metric)
    test.to_csv(OUT/f'{scheme}_统一测试逐笔.csv',index=False,encoding='utf-8-sig')
    v1.dump(OUT/f'{scheme}_选参.json',choice|{'n':len(test),'physical_coverage':int(test.physical_available.sum()),
                'admin_coverage':int(test['行政区可用'].sum()),'geo_coverage':int(test[f'空间{k}可用'].sum())})
    return metrics


def main():
    db=EXP/'experiment.db'
    before=v1.file_sha(db)
    assert before==json.loads((ROOT/'配置/bundle_settings.json').read_text(encoding='utf-8'))['database_sha256']
    plan={'time':('2023','2024'),'community':('小区验证',)}
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures={(s,l):pool.submit(fold,s,l) for s,labels in plan.items() for l in labels}
        choices={}
        validations={}
        for scheme,labels in plan.items():
            validation=pd.concat([futures[scheme,l].result() for l in labels],ignore_index=True)
            validations[scheme]=validation
            choices[scheme]=selection(validation)
            v1.dump(OUT/f'{scheme}_验证锁定.json',choices[scheme])
        print('两套验证选型已锁定，开始最终重拟合与测试。',flush=True)
        final={s:pool.submit(fold,s,'测试') for s in plan}
        metrics=[]
        for s in plan:
            metrics.extend(evaluate(s,validations[s],final[s].result(),choices[s]))
    assert v1.file_sha(db)==before
    v1.csv(OUT/'统一测试指标.csv',metrics)
    v1.dump(OUT/'运行说明.json',{'source_database_sha256':before,'split_rows':{'time':43906,'community':32617},'min_region_train':MIN_ROWS})
    print('统一比较完成。',flush=True)


if __name__=='__main__':
    main()
