"""Reproducible housing experiments in the configured submission workspace.

Target: log(transaction price in 10,000 CNY). No label imputation/winsorization.
Community votes, imputation, scaling and category learning are fit inside Pipeline.
"""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_k,'4')
import sys, json, hashlib, sqlite3, argparse, time, warnings, platform
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
sys.modules['experiment_v3'] = sys.modules[__name__]
ROOT=__import__('project_config').DATA_ROOT
SEED=42
NUM0=['log_area','bedrooms','living_rooms','bathrooms','total_floors',
      'inside_ratio','bathrooms_missing_assumed_zero']
CAT0=['floor_position','building_type','asset_use','renovation','structure','ownership']
LEVELS=['physical','geography','geography_time','full']
SOURCES=['raw_id','houseCode','community_id','dealDate','price_wan','area','bedrooms',
         'living_rooms','bathrooms','total_floors','inside_area_m2',
         'bathrooms_missing_assumed_zero','floor_position','Building type','use',
         'renovation','structure','Ownership','district','Lat','Lng',
         'elevator_original','subway_original']

def feature_columns(level, no_subway=False):
    num=list(NUM0); cat=list(CAT0)
    if LEVELS.index(level)>=1:
        num+=['latitude','longitude']; cat+=['district']
    if LEVELS.index(level)>=2:
        num+=['month_index','month_sin','month_cos']
    if level=='full':
        num+=['elevator_inferred'];cat+=['elevator_status']
        if not no_subway:
            num+=['subway_inferred'];cat+=['subway_status']
    return num,cat

class HousingFeatures(BaseEstimator,TransformerMixin):
    """Feature creation and user-defined votes, using only fitted training rows."""
    def __init__(self,level='full',observed_only=False,no_subway=False):
        self.level=level;self.observed_only=observed_only;self.no_subway=no_subway
    def fit(self,X,y=None):
        self.fit_ids_=X.raw_id.astype(int).to_numpy()
        self.subway_yes_={};self.elevator_peers_={}
        if self.level=='full' and not self.observed_only:
            s=X.groupby('community_id',dropna=True).subway_original.agg(
                total='size',yes=lambda a:int(a.eq(1).sum()))
            self.subway_yes_={str(k):bool(v.yes*2>v.total) for k,v in s.iterrows()}
            known=X[X.elevator_original.isin(['有','无'])]
            for cid,g in known.groupby('community_id',dropna=True):
                idx=np.argsort(g.area.to_numpy(),kind='stable')
                area=g.area.to_numpy()[idx]
                yes=g.elevator_original.eq('有').to_numpy()[idx].astype(int)
                self.elevator_peers_[str(cid)]=(area,np.r_[0,np.cumsum(yes)])
        return self
    def transform(self,X):
        d=pd.DataFrame(index=X.index)
        d['log_area']=np.log(X.area)
        for k in ['bedrooms','living_rooms','bathrooms','total_floors',
                  'bathrooms_missing_assumed_zero']:d[k]=X[k].astype(float)
        d['inside_ratio']=X.inside_area_m2/X.area
        for dest,src in [('floor_position','floor_position'),('building_type','Building type'),
                         ('asset_use','use'),('renovation','renovation'),
                         ('structure','structure'),('ownership','Ownership')]:
            d[dest]=X[src].fillna('缺失').astype(str)
        if LEVELS.index(self.level)>=1:
            d['latitude']=X.Lat;d['longitude']=X.Lng
            d['district']=X.district.fillna('缺失').astype(str)
        if LEVELS.index(self.level)>=2:
            dt=pd.to_datetime(X.dealDate)
            d['month_index']=(dt.dt.year-2014)*12+dt.dt.month-1
            d['month_sin']=np.sin(2*np.pi*dt.dt.month/12)
            d['month_cos']=np.cos(2*np.pi*dt.dt.month/12)
        if self.level=='full':
            elevator=X.elevator_original.fillna('未知').astype(str).copy()
            ei=np.zeros(len(X),dtype=int)
            if not self.observed_only:
                missing=X.elevator_original.isna().to_numpy()
                for cid,loc in X.groupby('community_id',dropna=True).indices.items():
                    loc=np.asarray(loc);loc=loc[missing[loc]]
                    if not len(loc) or str(cid) not in self.elevator_peers_:continue
                    areas,prefix=self.elevator_peers_[str(cid)]
                    a=X.area.iloc[loc].to_numpy()
                    lo=np.searchsorted(areas,.9*a-1e-10,side='left')
                    hi=np.searchsorted(areas,1.1*a+1e-10,side='right')
                    votes=prefix[hi]-prefix[lo]
                    chosen=loc[(hi>lo)&(2*votes>hi-lo)]
                    elevator.iloc[chosen]='有';ei[chosen]=1
            d['elevator_status']=elevator;d['elevator_inferred']=ei
            if not self.no_subway:
                positive=X.subway_original.eq(1).to_numpy()
                propagated=X.community_id.map(self.subway_yes_).fillna(False).astype(bool).to_numpy()
                final=positive|propagated
                d['subway_status']=np.where(final,'有证据','未知')
                d['subway_inferred']=(propagated&~positive).astype(int)
        num,cat=feature_columns(self.level,self.no_subway)
        return d[num+cat]
HousingFeatures.__module__='experiment_v3'

def make_pipeline(name,params,level='full',observed_only=False,no_subway=False):
    num,cat=feature_columns(level,no_subway)
    steps=[('imputer',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True))]
    if name in ('OLS','Ridge'):steps.append(('scale',StandardScaler()))
    prep=ColumnTransformer([
        ('num',Pipeline(steps),num),
        ('cat',OneHotEncoder(handle_unknown='ignore',drop='first',sparse_output=False),cat)
    ],verbose_feature_names_out=True)
    if name=='OLS':m=LinearRegression()
    elif name=='Ridge':m=Ridge(**params)
    elif name=='XGBoost':m=XGBRegressor(objective='reg:squarederror',tree_method='hist',
                                     random_state=SEED,n_jobs=4,**params)
    else:m=LGBMRegressor(objective='regression',random_state=SEED,n_jobs=4,
                        verbosity=-1,subsample_freq=1,**params)
    return Pipeline([('features',HousingFeatures(level,observed_only,no_subway)),
                     ('preprocess',prep),('model',m)])

CANDIDATES={
 'OLS':[{}], 'Ridge':[{'alpha':.1},{'alpha':10.},{'alpha':1000.}],
 'XGBoost':[
  {'n_estimators':250,'max_depth':4,'learning_rate':.06,'subsample':.8,'colsample_bytree':.8,'reg_lambda':1},
  {'n_estimators':400,'max_depth':5,'learning_rate':.05,'subsample':.8,'colsample_bytree':.8,'reg_lambda':3},
  {'n_estimators':500,'max_depth':6,'learning_rate':.04,'subsample':.8,'colsample_bytree':.8,'reg_lambda':5}],
 'LightGBM':[
  {'n_estimators':250,'num_leaves':15,'learning_rate':.06,'min_child_samples':50,'subsample':.8,'colsample_bytree':.8,'reg_lambda':1},
  {'n_estimators':400,'num_leaves':31,'learning_rate':.05,'min_child_samples':80,'subsample':.8,'colsample_bytree':.8,'reg_lambda':3},
  {'n_estimators':500,'num_leaves':63,'learning_rate':.04,'min_child_samples':120,'subsample':.8,'colsample_bytree':.8,'reg_lambda':5}]
}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
                         default=lambda a:a.item() if isinstance(a,np.generic) else str(a),
                         allow_nan=False),encoding='utf-8')
def csv(path,frame):frame.to_csv(path,index=False,encoding='utf-8-sig')
def metrics(y,logpred,smear=1.):
    y=np.asarray(y);logpred=np.asarray(logpred)
    price=np.exp(logpred)*smear
    assert np.isfinite(price).all()
    return dict(n=len(y),r2_log=float(r2_score(np.log(y),logpred)),
                rmse_log=float(np.sqrt(mean_squared_error(np.log(y),logpred))),
                mae_wan=float(mean_absolute_error(y,price)),
                rmse_wan=float(np.sqrt(mean_squared_error(y,price))),
                r2_wan=float(r2_score(y,price)),
                median_ape=float(np.median(np.abs(price/y-1))),smearing=smear)
def self_check():
    a=pd.DataFrame(dict(raw_id=[1,2,3],community_id=['a','a','b'],area=[100.,105.,100.],
                       elevator_original=['有','无','有'],subway_original=[1.,np.nan,np.nan]))
    b=a.copy();b.raw_id=[4,5,6];b.elevator_original=None;b.subway_original=np.nan
    f=HousingFeatures().fit(a)
    assert f.subway_yes_['a'] is False and f.subway_yes_['b'] is False
    p,pr=f.elevator_peers_['a'];assert pr[-1]==1 and len(p)==2
    f2=HousingFeatures().fit(a.iloc[[0,2]])
    assert f2.subway_yes_['a'] is True
    assert set(f2.fit_ids_).isdisjoint(b.raw_id)
    assert metrics([10,20,30],np.log([10,20,30]))['mae_wan']<1e-12
    return {'strict_majority_tie_unchanged':True,'only_training_vote_ids':True,
            'yuan_log_roundtrip':True}

def splits(df):
    date=pd.to_datetime(df.dealDate)
    time_roles=np.where(date<'2024-01-01','train',np.where(date<'2025-01-01','validation','test'))
    tr,tmp=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=SEED).split(df,groups=df.community_id))
    va0,te0=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+1).split(df.iloc[tmp],groups=df.community_id.iloc[tmp]))
    group_roles=np.full(len(df),'train',dtype=object)
    group_roles[tmp[va0]]='validation';group_roles[tmp[te0]]='test'
    tr,tmp=train_test_split(np.arange(len(df)),test_size=.3,random_state=SEED)
    va,te=train_test_split(tmp,test_size=.5,random_state=SEED)
    random_roles=np.full(len(df),'train',dtype=object);random_roles[va]='validation';random_roles[te]='test'
    return {'time':time_roles,'community':group_roles,'random_reference':random_roles}

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    for sub in ['models','figures','explanations']: (out/sub).mkdir(exist_ok=True)
    def progress(stage,**kwargs):
        print(stage,json.dumps(kwargs,ensure_ascii=False),flush=True)
        dump(out/'progress.json',{'stage':stage,'updated_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),**kwargs})
    start=time.time();db=ROOT/'database'/'housing.db'
    source_hash=sha(db);excel_hash=sha(ROOT/'数据'/'苏州市副本.xlsx')
    c=sqlite3.connect('file:'+db.as_posix()+'?mode=ro',uri=True)
    df=pd.read_sql_query('SELECT '+','.join('"'+x+'"' for x in SOURCES)+' FROM clean_transactions ORDER BY raw_id',c);c.close()
    assert len(df)==249902 and df.raw_id.is_unique and df.houseCode.is_unique
    assert df.price_wan.gt(0).all() and df.area.gt(0).all() and df.community_id.notna().all()
    assert df.subway_original.dropna().eq(1).all()
    rolemap=splits(df);checks=self_check()
    checks.update(source_rows=len(df),target_positive=True,no_house_duplicates=True)
    split_frames=[];split_summary=[]
    for scheme,roles in rolemap.items():
        split_frames.append(pd.DataFrame({'scheme':scheme,'raw_id':df.raw_id,'role':roles}))
        for role in ['train','validation','test']:
            d=df[roles==role]
            split_summary.append(dict(scheme=scheme,role=role,n=len(d),communities=d.community_id.nunique(),
                                      date_min=d.dealDate.min(),date_max=d.dealDate.max()))
        sets=[set(df.community_id[roles==r]) for r in ['train','validation','test']]
        if scheme=='community':
            assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
            checks['community_sets_disjoint']=True
    checks['time_ordered']=bool(df.dealDate[rolemap['time']=='train'].max()<df.dealDate[rolemap['time']=='validation'].min()
                                     and df.dealDate[rolemap['time']=='validation'].max()<df.dealDate[rolemap['time']=='test'].min())
    csv(out/'split_summary.csv',pd.DataFrame(split_summary))
    store=sqlite3.connect(out/'experiment.db')
    pd.concat(split_frames).to_sql('splits',store,index=False,if_exists='replace')
    df.to_sql('model_source_snapshot',store,index=False,if_exists='replace')
    progress('DATA_AND_SPLITS_READY',rows=len(df))
    sys.path.insert(0,str(__import__('project_config').VENDOR))
    from profile_data import profile_data,render_report
    prof=profile_data(df[['price_wan','area','total_floors','bedrooms','living_rooms','bathrooms','inside_area_m2','district','use']],group_cols=['district','use'])
    dump(out/'data_profile.json',prof)
    (out/'data_profile.md').write_text(render_report(prof),encoding='utf-8')
    import importlib
    versions={n:importlib.import_module(n).__version__ for n in ['numpy','pandas','scipy','sklearn','statsmodels','xgboost','lightgbm','shap','matplotlib','joblib']}
    dump(out/'environment.json',dict(python=sys.version,executable=sys.executable,packages=versions,platform=platform.platform()))
    (out/'requirements.txt').write_text('\n'.join((('scikit-learn' if k=='sklearn' else k)+'=='+v) for k,v in versions.items())+'\n',encoding='utf-8')
    selected={};tuning=[];all_metrics=[];predictions=[];bundles={}
    dates=pd.to_datetime(df.dealDate)
    for scheme in ['time','community']:
        roles=rolemap[scheme]
        if scheme=='time':
            folds=[(np.flatnonzero(dates<'2023-01-01'),np.flatnonzero((dates>='2023-01-01')&(dates<'2024-01-01'))),
                   (np.flatnonzero(dates<'2024-01-01'),np.flatnonzero((dates>='2024-01-01')&(dates<'2025-01-01')))]
        else:folds=[(np.flatnonzero(roles=='train'),np.flatnonzero(roles=='validation'))]
        selected[scheme]={}
        for name,candidates in CANDIDATES.items():
            scores=[]
            for ci,params in enumerate(candidates):
                rows=[]
                for fi,(tr,va) in enumerate(folds):
                    cache=out/'models'/f'tune_{scheme}_{name}_{ci}_{fi}.json'
                    if cache.exists():m=json.loads(cache.read_text(encoding='utf-8'))
                    else:
                        p=make_pipeline(name,params)
                        p.fit(df.iloc[tr],np.log(df.price_wan.iloc[tr]))
                        assert set(p['features'].fit_ids_).isdisjoint(df.raw_id.iloc[va])
                        lp=p.predict(df.iloc[va]);m=metrics(df.price_wan.iloc[va],lp)
                        dump(cache,m)
                    row={'scheme':scheme,'model':name,'candidate':ci,'fold':fi,'parameters':json.dumps(params),**m}
                    rows.append(row);tuning.append(row)
                    progress('VALIDATION_FIT_DONE',scheme=scheme,model=name,candidate=ci,fold=fi,rmse_log=m['rmse_log'])
                scores.append(float(np.mean([r['rmse_log'] for r in rows])))
            best=int(np.argmin(scores))
            selected[scheme][name]={'params':candidates[best],'validation_rmse_log':scores[best]}
        selected[scheme]['winner']=min(CANDIDATES,key=lambda n:selected[scheme][n]['validation_rmse_log'])
        dump(out/'selected_models.json',selected)
    csv(out/'tuning_results.csv',pd.DataFrame(tuning))
    pd.DataFrame(tuning).to_sql('tuning',store,index=False,if_exists='replace')
    progress('MODEL_SELECTION_LOCKED',winners={s:selected[s]['winner'] for s in selected})
    def fit_eval(scheme,name,level='full',variant='main',observed_only=False,no_subway=False,ordinary_only=False):
        roles=rolemap[scheme];mask=(df['use'].eq('普通住宅').to_numpy() if ordinary_only else np.ones(len(df),bool))
        tr=np.flatnonzero((roles!='test')&mask);te=np.flatnonzero((roles=='test')&mask)
        selection=selected['time' if scheme=='random_reference' else scheme][name]
        key=f'{scheme}_{name}_{level}_{variant}';path=out/'models'/(key+'.joblib')
        if path.exists():bundle=joblib.load(path)
        else:
            p=make_pipeline(name,selection['params'],level,observed_only,no_subway)
            p.fit(df.iloc[tr],np.log(df.price_wan.iloc[tr]))
            assert set(p['features'].fit_ids_)==set(df.raw_id.iloc[tr])
            train_pred=p.predict(df.iloc[tr])
            smear=float(np.exp(np.log(df.price_wan.iloc[tr])-train_pred).mean())
            bundle={'pipeline':p,'smearing':smear,'target':'ln(price_wan)',
                    'model':name,'scheme':scheme,'variant':variant,'level':level,
                    'train_ids':df.raw_id.iloc[tr].to_numpy(),'test_ids':df.raw_id.iloc[te].to_numpy(),
                    'parameters':selection['params'],'source_sha256':source_hash}
            joblib.dump(bundle,path,compress=3)
        assert set(bundle['train_ids']).isdisjoint(bundle['test_ids'])
        p=bundle['pipeline'];lp=p.predict(df.iloc[te]);smear=bundle['smearing']
        m={'scheme':scheme,'model':name,'level':level,'variant':variant,**metrics(df.price_wan.iloc[te],lp,smear)}
        raw=metrics(df.price_wan.iloc[te],lp)
        m.update(mae_wan_raw_exp=raw['mae_wan'],rmse_wan_raw_exp=raw['rmse_wan'],train_n=len(tr))
        all_metrics.append(m)
        pred=df.iloc[te][['raw_id','community_id','district','dealDate','use','price_wan']].copy()
        pred['scheme']=scheme;pred['model']=name;pred['level']=level;pred['variant']=variant
        pred['prediction_log']=lp;pred['prediction_wan_raw']=np.exp(lp)
        pred['prediction_wan']=np.exp(lp)*smear
        predictions.append(pred);bundles[key]=bundle
        progress('TEST_EVALUATION_DONE',**m)
        return bundle,pred
    for scheme in rolemap:
        for name in CANDIDATES:fit_eval(scheme,name)
    for level in LEVELS[:-1]:
        for name in dict.fromkeys(['OLS',selected['time']['winner']]):
            fit_eval('time',name,level,'feature_ablation')
    for scheme in ['time','community']:
        name=selected[scheme]['winner']
        fit_eval(scheme,name,variant='observed_only',observed_only=True)
    fit_eval('time',selected['time']['winner'],variant='without_subway',no_subway=True)
    fit_eval('time',selected['time']['winner'],variant='ordinary_residential',ordinary_only=True)
    metric_df=pd.DataFrame(all_metrics);pred_df=pd.concat(predictions,ignore_index=True)
    csv(out/'model_metrics.csv',metric_df)
    metric_df.to_sql('metrics',store,index=False,if_exists='replace')
    pred_df.to_sql('predictions',store,index=False,if_exists='replace',chunksize=10000)
    subgroup=[]
    for scheme in ['time','community']:
        winner=selected[scheme]['winner'];d=pred_df[(pred_df.scheme==scheme)&(pred_df.model==winner)&(pred_df.variant=='main')]
        groups={'district':d.district,'asset_use':d['use'],'year':d.dealDate.str[:4],
                'price_band':pd.cut(d.price_wan,[0,100,200,400,800,np.inf],right=False).astype(str)}
        for typ,g in groups.items():
            for label,idx in g.groupby(g).groups.items():
                x=d.loc[idx]
                if len(x)<2:continue
                subgroup.append({'scheme':scheme,'model':winner,'group_type':typ,'group':str(label),
                                 **metrics(x.price_wan,x.prediction_log,float(metric_df[(metric_df.scheme==scheme)&(metric_df.model==winner)&(metric_df.variant=='main')].smearing.iloc[0]))})
    csv(out/'subgroup_errors.csv',pd.DataFrame(subgroup))
    pd.DataFrame(subgroup).to_sql('subgroup_errors',store,index=False,if_exists='replace')
    # Paired community bootstrap: uncertainty conditional on this held-out cohort.
    bootstrap=[]
    for scheme in ['time','community']:
        winner=selected[scheme]['winner']
        a=pred_df[(pred_df.scheme==scheme)&(pred_df.model==winner)&(pred_df.variant=='main')]
        b=pred_df[(pred_df.scheme==scheme)&(pred_df.model=='OLS')&(pred_df.variant=='main')]
        pair=a[['raw_id','community_id','price_wan','prediction_wan']].merge(b[['raw_id','prediction_wan']],on='raw_id',suffixes=('_winner','_ols'))
        pair['difference']=np.abs(pair.prediction_wan_winner-pair.price_wan)-np.abs(pair.prediction_wan_ols-pair.price_wan)
        g=pair.groupby('community_id').difference.agg(['sum','size'])
        rng=np.random.default_rng(SEED);values=[]
        for _ in range(500):
            ids=rng.integers(0,len(g),len(g));values.append(float(g['sum'].to_numpy()[ids].sum()/g['size'].to_numpy()[ids].sum()))
        bootstrap.append({'scheme':scheme,'winner':winner,'difference_mae_wan':float(pair.difference.mean()),
                          'ci_low':float(np.quantile(values,.025)),'ci_high':float(np.quantile(values,.975)),
                          'replicates':500,'resampling_unit':'community','interpretation':'conditional_on_heldout_cohort'})
    csv(out/'paired_bootstrap.csv',pd.DataFrame(bootstrap))
    checks['all_main_models_same_test_rows']=all(
        all(set(bundles[f'{s}_{n}_full_main']['test_ids'])==set(bundles[f'{s}_OLS_full_main']['test_ids']) for n in CANDIDATES) for s in rolemap)
    checks['all_fit_ids_exclude_test']=all(set(b['train_ids']).isdisjoint(b['test_ids']) for b in bundles.values())
    progress('OLS_INFERENCE_START')
    ols_inference(df,bundles['time_OLS_full_main'],out,store,checks)
    explain(df,rolemap,selected,bundles,out,store,checks,progress)
    figures(metric_df,pred_df,selected,out,checks)
    checks['source_database_unchanged']=sha(db)==source_hash
    checks['raw_excel_unchanged']=sha(ROOT/'数据'/'苏州市副本.xlsx')==excel_hash
    assert all(v is True for k,v in checks.items() if isinstance(v,bool)),checks
    dump(out/'validation.json',checks)
    manifest={'run_id':out.name,'source_database':str(db),'source_database_sha256':source_hash,
              'raw_excel_sha256':excel_hash,'rows':len(df),'seed':SEED,
              'selection_metric':'mean validation RMSE on log price; never test',
              'scope':'all retained asset types; ordinary-residential subgroup and refit sensitivity',
              'elapsed_seconds':time.time()-start,'status':'complete'}
    dump(out/'manifest.json',manifest)
    pd.DataFrame([{'key':k,'value':json.dumps(v,ensure_ascii=False)} for k,v in manifest.items()]).to_sql('metadata',store,index=False,if_exists='replace')
    store.execute('CREATE INDEX IF NOT EXISTS idx_predictions ON predictions(scheme,model,variant,raw_id)')
    store.commit();assert store.execute('PRAGMA integrity_check').fetchone()[0]=='ok';store.close()
    report(out,metric_df,pd.DataFrame(subgroup),selected,bootstrap,manifest,versions)
    dump(ROOT/'latest_experiment.json',{'run_id':out.name,'output_dir':str(out),'report':str(out/'实验报告.md'),'database':str(out/'experiment.db')})
    progress('COMPLETE',output_dir=str(out),elapsed_minutes=round((time.time()-start)/60,2))

def ols_inference(df,bundle,out,store,checks):
    import statsmodels.api as sm
    from scipy.linalg import qr
    p=bundle['pipeline'];tr=df[df.raw_id.isin(bundle['train_ids'])]
    f=p['features'].transform(tr);z=p['preprocess'].transform(f)
    names=['const']+list(p['preprocess'].get_feature_names_out());x=np.c_[np.ones(len(z)),z]
    # Drop exact dependencies (e.g., bedroom and living-room missingness indicators).
    gram=x.T@x;_,r,piv=qr(gram,pivoting=True)
    rank=int(np.sum(np.abs(np.diag(r))>np.abs(r[0,0])*1e-10));keep=sorted(piv[:rank])
    xx=x[:,keep];names_keep=[names[k] for k in keep]
    result=sm.OLS(np.log(tr.price_wan.to_numpy()),xx,missing='raise').fit()
    difference=float(np.max(np.abs(result.predict(xx)-p.predict(tr))))
    assert difference<1e-5,difference
    clustered=result.get_robustcov_results(cov_type='cluster',groups=tr.community_id.to_numpy())
    hc3=result.get_robustcov_results(cov_type='HC3')
    ci=clustered.conf_int();tss=((xx-xx.mean(0))**2).sum(0)
    vif=np.diag(np.linalg.inv(xx.T@xx))*tss
    frame=pd.DataFrame(dict(feature=names_keep,coefficient=result.params,
                           se_cluster=clustered.bse,p_cluster=clustered.pvalues,
                           ci_low_cluster=ci[:,0],ci_high_cluster=ci[:,1],se_HC3=hc3.bse,VIF=vif))
    csv(out/'ols_coefficients.csv',frame);frame.to_sql('ols_coefficients',store,index=False,if_exists='replace')
    (out/'ols_summary.txt').write_text(clustered.summary().as_text()+'\n\nDropped exact-dependent columns: '+str([n for i,n in enumerate(names) if i not in keep]),encoding='utf-8')
    dump(out/'ols_diagnostics.json',{'training_rows':len(tr),'clusters':tr.community_id.nunique(),
         'design_rank':rank,'original_columns':len(names),'prediction_match_max_error':difference,
         'dropped_columns':[n for i,n in enumerate(names) if i not in keep],
         'training_r2_only':result.rsquared,'condition_number':result.condition_number,
         'covariance':'community-cluster with HC3 comparison; association, not causal'})
    checks['ols_statsmodels_predictions_match']=True

def explain(df,rolemap,selected,bundles,out,store,checks,progress):
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visual_qa import audit_layout
    global_rows=[];local_rows=[];stability=[]
    label={'log_area':'建筑面积','bedrooms':'卧室数量','living_rooms':'客厅数量','bathrooms':'卫生间数量',
           'total_floors':'楼栋总层数','inside_ratio':'套内面积比例','floor_position':'楼层位置',
           'building_type':'建筑类型','asset_use':'用途','renovation':'装修','structure':'结构',
           'ownership':'权属','latitude':'纬度','longitude':'经度','district':'区县',
           'month_index':'成交时间趋势','month_sin':'月份正弦','month_cos':'月份余弦',
           'elevator_status':'电梯状态','subway_status':'地铁证据','elevator_inferred':'电梯补值标记',
           'subway_inferred':'地铁补值标记','bathrooms_missing_assumed_zero':'卫生间缺失标记'}
    for scheme in ['time','community']:
        name=selected[scheme]['winner'];bundle=bundles[f'{scheme}_{name}_full_main'];p=bundle['pipeline']
        test=df[rolemap[scheme]=='test'];sample=test.sample(n=min(2000,len(test)),random_state=SEED)
        features=p['features'].transform(sample);z=p['preprocess'].transform(features)
        encoded=p['preprocess'].get_feature_names_out();model=p['model']
        progress('SHAP_START',scheme=scheme,model=name,sample_n=len(sample))
        if name in ('XGBoost','LightGBM'):
            explainer=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
            explanation=explainer(z,check_additivity=True)
        else:
            background=df[df.raw_id.isin(bundle['train_ids'])].sample(n=500,random_state=SEED)
            bg=p['preprocess'].transform(p['features'].transform(background))
            explanation=shap.LinearExplainer(model,bg)(z)
        vals=explanation.values;base=np.asarray(explanation.base_values).reshape(-1)
        if len(base)==1:base=np.repeat(base,len(z))
        add_error=float(np.max(np.abs(base+vals.sum(1)-p.predict(sample))))
        assert add_error<1e-4,add_error
        checks[f'shap_{scheme}_additivity']=True
        semantic=feature_columns('full')[0]+feature_columns('full')[1]
        grouped=np.zeros((len(z),len(semantic)))
        for j,enc in enumerate(encoded):
            raw=enc.split('__',1)[1]
            raw=raw.removeprefix('missingindicator_')
            k=next(k for k in sorted(semantic,key=len,reverse=True) if raw==k or raw.startswith(k+'_'))
            grouped[:,semantic.index(k)]+=vals[:,j]
        frame=pd.DataFrame(grouped,columns=semantic);frame.insert(0,'raw_id',sample.raw_id.to_numpy())
        csv(out/'explanations'/f'{scheme}_shap_values.csv',frame)
        np.savez_compressed(out/'explanations'/f'{scheme}_encoded_shap.npz',values=vals,base=base,
                            raw_ids=sample.raw_id.to_numpy(),encoded_features=encoded)
        for j,k in enumerate(semantic):global_rows.append(dict(scheme=scheme,model=name,feature=k,
            feature_zh=label.get(k,k),mean_abs_shap=float(np.abs(grouped[:,j]).mean()),n=len(sample)))
        for typ,series in [('year',sample.dealDate.str[:4]),('district',sample.district)]:
            for group,positions in series.reset_index(drop=True).groupby(series.reset_index(drop=True)).indices.items():
                if len(positions)<50:continue
                for j,k in enumerate(semantic):stability.append(dict(scheme=scheme,group_type=typ,group=group,
                    feature=k,n=len(positions),mean_abs_shap=float(np.abs(grouped[positions,j]).mean())))
        errors=np.abs(np.exp(p.predict(sample))*bundle['smearing']-sample.price_wan.to_numpy())
        locs=[int(np.argsort(errors)[len(errors)//2]),int(np.argmax(errors))]
        for case,loc in zip(['median_absolute_error','largest_sample_absolute_error'],locs):
            for j,k in enumerate(semantic):local_rows.append(dict(scheme=scheme,case=case,raw_id=int(sample.raw_id.iloc[loc]),
                feature=k,shap_log=float(grouped[loc,j]),base_log=float(base[loc]),actual_wan=float(sample.price_wan.iloc[loc]),
                predicted_wan=float(np.exp(p.predict(sample.iloc[[loc]])[0])*bundle['smearing'])))
        plt.rcParams.update({'font.sans-serif':['SimHei','Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                             'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'stix','mathtext.fallback':'stix'})
        imp=np.abs(grouped).mean(0);ids=np.argsort(imp)[-15:]
        fig,ax=plt.subplots(figsize=(7.2,5.4),layout='constrained')
        ax.barh([label.get(semantic[i],semantic[i]) for i in ids],imp[ids],color='#0072B2')
        ax.set_xlabel('平均绝对 SHAP（对数总价单位）');ax.set_title(f'{name}：'+('未来成交' if scheme=='time' else '未见小区'))
        save_figure(fig,out/'figures'/f'shap_{scheme}',checks)
        fig,ax=plt.subplots(figsize=(7.2,4.5),layout='constrained')
        ax.scatter(sample.area,grouped[:,semantic.index('log_area')],s=7,alpha=.3,color='#0072B2',rasterized=True)
        ax.set_xscale('log');ax.set_xlabel('建筑面积（平方米，对数坐标）');ax.set_ylabel('面积 SHAP（对数总价单位）')
        ax.set_title('面积对模型预测的贡献：'+('未来成交' if scheme=='time' else '未见小区'))
        save_figure(fig,out/'figures'/f'shap_area_{scheme}',checks)
        dump(out/'explanations'/f'{scheme}_metadata.json',dict(model=name,sample_n=len(sample),
             output_unit='log price_wan, before separate Duan smearing',additivity_max_error=add_error,
             grouping='sum encoded contributions within semantic feature, then mean absolute value',
             dependence='tree_path_dependent for trees; correlated inputs can share attribution; no causal claims'))
    for file,rows,table in [('shap_global.csv',global_rows,'shap_global'),('shap_local.csv',local_rows,'shap_local'),
                            ('shap_stability.csv',stability,'shap_stability')]:
        f=pd.DataFrame(rows);csv(out/file,f);f.to_sql(table,store,index=False,if_exists='replace')

def save_figure(fig,path,checks):
    from visual_qa import audit_layout
    from PIL import Image
    import matplotlib.pyplot as plt
    issues=audit_layout(fig)
    assert not any(s=='FAIL' for s,_ in issues),issues
    dump(str(path)+'_layout.json',{'issues':issues})
    fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight')
    fig.savefig(str(path)+'.pdf',bbox_inches='tight')
    Image.open(str(path)+'.png').convert('L').save(str(path)+'_gray.png')
    plt.close(fig)
    checks['figure_glyph_checks_passed']=True

def figures(metrics_df,pred,selected,out,checks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['SimHei','Microsoft YaHei','DejaVu Sans'],
                        'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,
                        'mathtext.fontset':'stix','mathtext.fallback':'stix'})
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,scheme in zip(axes,['time','community']):
        d=metrics_df[(metrics_df.scheme==scheme)&(metrics_df.variant=='main')].set_index('model').loc[list(CANDIDATES)]
        ax.bar(d.index,d.mae_wan,color=['#999999','#E69F00','#009E73','#0072B2'])
        ax.set_ylim(bottom=0);ax.set_ylabel('MAE（万元）');ax.set_title('未来成交' if scheme=='time' else '未见小区')
        ax.tick_params(axis='x',labelrotation=20)
    save_figure(fig,out/'figures'/'model_comparison',checks)
    winner=selected['time']['winner']
    d=pred[(pred.scheme=='time')&(pred.model==winner)&(pred.variant=='main')].copy()
    d['abs_error']=np.abs(d.prediction_wan-d.price_wan)
    monthly=d.groupby(d.dealDate.str[:7]).agg(n=('raw_id','size'),mae=('abs_error','mean'))
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    ax.plot(np.arange(len(monthly)),monthly.mae,marker='o',color='#0072B2')
    ax.set_xticks(np.arange(len(monthly))[::2],monthly.index[::2],rotation=35)
    ax.set_ylim(bottom=0);ax.set_ylabel('MAE（万元）');ax.set_xlabel('成交月份')
    ax.set_title(f'{winner}：未来成交的逐月预测误差')
    save_figure(fig,out/'figures'/'monthly_error',checks)
    csv(out/'monthly_errors.csv',monthly.reset_index(names='month'))
    fig,ax=plt.subplots(figsize=(7.2,4.5),layout='constrained')
    for name,style in [(n,s) for n,s in zip(dict.fromkeys(['OLS',winner]),['o-','s--'])]:
        x=metrics_df[(metrics_df.scheme=='time')&(metrics_df.model==name)&(metrics_df.variant.isin(['main','feature_ablation']))].set_index('level').loc[LEVELS]
        ax.plot(np.arange(4),x.rmse_log,style,label=name)
    ax.set_xticks(np.arange(4),['房屋属性','＋区位','＋时间','＋电梯/地铁'])
    ax.set_ylabel('测试集 RMSE（对数总价）');ax.set_ylim(bottom=0);ax.legend()
    ax.set_title('逐组加入特征后的预测误差（固定模型参数）')
    save_figure(fig,out/'figures'/'feature_ablation',checks)

def report(out,m,sub,selected,bootstrap,manifest,versions):
    def table(frame,cols):
        lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
        for _,r in frame.iterrows():lines.append('| '+' | '.join(f'{r[c]:.4f}' if isinstance(r[c],float) else str(r[c]) for c in cols)+' |')
        return '\n'.join(lines)
    main=m[m.variant=='main'];sh=pd.read_csv(out/'shap_global.csv')
    winner=selected['time']['winner'];time_main=main[main.scheme=='time'].set_index('model')
    top=sh[sh.scheme=='time'].sort_values('mean_abs_shap',ascending=False).head(5)
    text = '# Experiment output\n\nSee the English submission documentation for the method and evaluation protocol. Numeric results, record-level predictions, audit tables, and validation choices are saved alongside this report. Read the CSV and JSON artifacts to inspect this run.\n'
    (out/'实验报告.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:print(json.dumps(self_check()));sys.exit(0)
    output=args.output or ROOT/'outputs'/('experiment_'+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'))
    assert output.resolve().is_relative_to((ROOT/'outputs').resolve())
    run(output)
