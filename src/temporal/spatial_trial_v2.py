"""Four follow-up experiments using the frozen formal release and v1 predictions."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '4'

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0,str(Path(__file__).resolve().parent))
import spatial_trial_v1 as v1


ROOT = v1.FORMAL
PREVIOUS = v1.TARGET
OUTPUT = __import__('project_config').TEMPORAL_OUTPUT
POLICIES = ('full', 'recent24', 'decay12')
WEIGHTS = (.25, .50, .75)
THRESHOLDS = (300, 400)
QUARTERS = ('2025-01-01','2025-04-01','2025-07-01','2025-10-01','2026-01-01','2026-04-01')
IDENTITY = ['raw_id','dealDate','community_id','price_wan']
LABEL = {'full':'四区 LightGBM · 全历史','recent24':'四区 LightGBM · 最近 24 个月',
         'decay12':'四区 LightGBM · 近期加权','rolling':'验证选定训练策略 · 季度更新',
         'rolling_full':'全历史策略 · 季度更新','global':'全市 LightGBM','xgb':'四区 XGBoost',
         'calibrated':'四区 LightGBM · 高价校准','blend_algorithms':'四区 LightGBM 与 XGBoost 混合',
         'blend_spatial':'全市与片区 LightGBM 混合'}


def original_module():
    if str(ROOT/'scripts') not in sys.path:
        sys.path.insert(0, str(ROOT/'scripts'))
    import experiment_v3
    return experiment_v3


def params(scheme, model):
    selected=json.loads((ROOT/v1.EXPERIMENT/'selected_models.json').read_text(encoding='utf-8'))
    return selected[scheme][model]['params']


def prior(scheme, model, test):
    raw=pd.read_csv(PREVIOUS/f'{scheme}_{model}'/'逐笔测试预测.csv')
    aligned=test[['raw_id','price_wan']].merge(raw[['raw_id','price_wan','prediction_wan_hard','region']],on='raw_id',how='left',validate='one_to_one',sort=False)
    assert len(aligned)==len(raw) and np.array_equal(aligned.raw_id,test.raw_id)
    assert np.allclose(aligned.price_wan_x,aligned.price_wan_y) and aligned.prediction_wan_hard.notna().all()
    return aligned.prediction_wan_hard.to_numpy(), aligned.region.to_numpy()


def geography(train, test, k=4):
    lat0=float(train.Lat.median())
    train_xy,train_ok=v1.locations(train,lat0)
    test_xy,test_ok=v1.locations(test,lat0)
    fitted=KMeans(n_clusters=k,n_init=10,random_state=v1.SEED).fit(train_xy[train_ok])
    train_group=np.full(len(train),-1)
    train_group[train_ok]=fitted.labels_
    test_group=np.full(len(test),-1)
    test_group[test_ok]=fitted.predict(test_xy[test_ok])
    # Use the same training support rule as v1.
    for cluster,center in enumerate(fitted.cluster_centers_):
        radius=np.linalg.norm(train_xy[train_group==cluster]-center,axis=1).max()
        test_group[(test_group==cluster)&(np.linalg.norm(test_xy-center,axis=1)>radius+1e-10)]=-1
    return train_group,test_group


def fit_policy(algorithm, scheme, train, test, baseline, groups, policy, cutoff):
    assert len(test)==len(baseline) and set(train.raw_id).isdisjoint(test.raw_id)
    module=original_module()
    settings=params(scheme,algorithm)
    train_group,test_group=groups
    begin=(pd.Timestamp(cutoff)-pd.DateOffset(months=24)).strftime('%Y-%m-%d') if policy=='recent24' else None
    result=np.array(baseline,copy=True)
    counts=[]
    for cluster in range(4):
        eligible=train_group==cluster
        if begin is not None:
            eligible &= train.dealDate.ge(begin).to_numpy()
        local=train.iloc[np.flatnonzero(eligible)]
        positions=np.flatnonzero(test_group==cluster)
        fitted=len(local)>=v1.MIN_ROWS and len(positions)>0
        counts.append({'cluster_id':cluster,'train_n':len(local),'local_prediction_n':len(positions) if fitted else 0})
        if not fitted:
            continue
        if policy=='decay12':
            ages=(pd.Timestamp(cutoff)-pd.to_datetime(local.dealDate)).dt.days.to_numpy()
            assert (ages>0).all()
            weight=np.exp2(-ages/365.25)
            pipe=module.make_pipeline(algorithm,settings)
            target=np.log(local.price_wan.to_numpy())
            pipe.fit(local,target,model__sample_weight=weight)
            assert np.array_equal(pipe['features'].fit_ids_,local.raw_id.to_numpy())
            bundle=pipe,float(np.average(np.exp(target-pipe.predict(local)),weights=weight))
        else:
            bundle=v1.price_model(module,algorithm,settings,local)
        result[positions]=v1.predict(bundle,test.iloc[positions])
    assert np.isfinite(result).all() and (result>0).all()
    return result,counts


def time_validation(year, output):
    path=output/f'时间验证_{year}.csv'
    if path.exists():
        return pd.read_csv(path)
    module=original_module()
    frame,test,_=v1.data(ROOT,'time','LightGBM')
    fold,train,valid=next(item for item in v1.folds(frame,'time') if item[0]==str(year))
    assert set(test.raw_id).isdisjoint(valid.raw_id) and set(test.raw_id).isdisjoint(train.raw_id)
    result=valid[IDENTITY].copy()
    groups=geography(train,valid)
    cutoff=f'{year}-01-01'
    lg_base=v1.predict(v1.price_model(module,'LightGBM',params('time','LightGBM'),train),valid)
    for policy in POLICIES:
        result[policy],_=fit_policy('LightGBM','time',train,valid,lg_base,groups,policy,cutoff)
        print(f'{fold} 验证 · {LABEL[policy]} 完成',flush=True)
    xgb_base=v1.predict(v1.price_model(module,'XGBoost',params('time','XGBoost'),train),valid)
    result['xgb'],_=fit_policy('XGBoost','time',train,valid,xgb_base,groups,'full',cutoff)
    result['fold']=year
    result.to_csv(path,index=False,encoding='utf-8-sig')
    print(f'{fold} 验证 · 四区 XGBoost 完成',flush=True)
    return result


def absolute_error(frame, pred):
    return float(np.abs(frame.price_wan.to_numpy()-pred).mean())


def choose_blend(frame, first, second):
    scores=[]
    for weight in (0,*WEIGHTS,1):
        pred=weight*frame[first]+(1-weight)*frame[second]
        scores.append({'weight_first':weight,'mae_wan':absolute_error(frame,pred)})
    interior=min(scores[1:-1],key=lambda r:r['mae_wan'])
    return interior['weight_first'],scores


def community_trial(output):
    path=output/'小区测试预测.csv'
    choice_path=output/'小区混合选参.json'
    if path.exists() and choice_path.exists():
        return pd.read_csv(path),json.loads(choice_path.read_text(encoding='utf-8'))
    module=original_module()
    frame,test,saved_global=v1.data(ROOT,'community','LightGBM')
    _,train,valid=next(v1.folds(frame,'community'))
    assert set(test.community_id).isdisjoint(train.community_id) and set(test.community_id).isdisjoint(valid.community_id)
    oof=valid[IDENTITY].copy()
    oof['global']=v1.predict(v1.price_model(module,'LightGBM',params('community','LightGBM'),train),valid)
    oof['full'],_=fit_policy('LightGBM','community',train,valid,oof['global'].to_numpy(),geography(train,valid),'full','2026-02-15')
    weight,scores=choose_blend(oof,'full','global')
    oof.to_csv(output/'小区验证预测.csv',index=False,encoding='utf-8-sig')
    result=test[IDENTITY].copy()
    result['global']=saved_global
    result['full'],result['region']=prior('community','LightGBM',test)
    result['blend_spatial']=weight*result['full']+(1-weight)*result['global']
    choice={'local_weight':weight,'global_weight':1-weight,'validation':scores}
    v1.dump(choice_path,choice)
    result.to_csv(path,index=False,encoding='utf-8-sig')
    print('未见小区 · 全市与片区混合完成',flush=True)
    return result,choice


def gate(pred, threshold):
    return np.clip((pred-threshold)/100,0,1)


def fit_calibrator(frame, threshold):
    base=frame['full'].to_numpy()
    actual=frame.price_wan.to_numpy()
    signal=base*gate(base,threshold)
    # Search a small bounded range on older validation predictions only.
    grid=np.linspace(-.20,.20,81)
    mask=signal>0
    assert mask.any()
    losses=[float(np.abs(base[mask]+a*signal[mask]-actual[mask]).mean()) for a in grid]
    return float(grid[int(np.argmin(losses))])


def calibrate(pred,threshold,amount):
    return pred*(1+amount*gate(pred,threshold))


def price_calibration(old,new):
    assert old.dealDate.max()<new.dealDate.min()
    real_high=new.price_wan.ge(400).to_numpy()
    values=[]
    for threshold in THRESHOLDS:
        adjustment=fit_calibrator(old,threshold)
        prediction=calibrate(new['full'].to_numpy(),threshold,adjustment)
        values.append({'threshold_wan':threshold,'older_adjustment':adjustment,
                       'validation_mae':absolute_error(new,prediction),
                       'validation_high_mae':absolute_error(new.loc[real_high],prediction[real_high]),
                       'validation_other_mae':absolute_error(new.loc[~real_high],prediction[~real_high])})
    base=new['full'].to_numpy()
    other_base=absolute_error(new.loc[~real_high],base[~real_high])
    eligible=[r for r in values if r['validation_other_mae']<=other_base*1.01]
    best=min(eligible or values,key=lambda r:r['validation_high_mae'])
    both=pd.concat([old,new],ignore_index=True)
    return {'threshold_wan':best['threshold_wan'],'adjustment':fit_calibrator(both,best['threshold_wan']),
            'validation':values,'ordinary_mae_guard_passed':bool(eligible),
            'validation_base_high_mae':absolute_error(new.loc[real_high],base[real_high]),'validation_base_other_mae':other_base}


def frozen_windows(output):
    path=output/'固定窗口预测.csv'
    if path.exists(): return pd.read_csv(path)
    frame,test,saved_global=v1.data(ROOT,'time','LightGBM')
    train=frame.loc[frame.role.ne('test')]
    assert train.dealDate.max()<test.dealDate.min()
    groups=geography(train,test)
    result=test[IDENTITY].copy()
    result['global']=saved_global
    result['full'],result['region']=prior('time','LightGBM',test)
    result['xgb'],_=prior('time','XGBoost',test)
    for policy in ('recent24','decay12'):
        result[policy],_=fit_policy('LightGBM','time',train,test,saved_global,groups,policy,'2025-01-01')
        print(f'固定测试 · {LABEL[policy]} 完成',flush=True)
    result.to_csv(path,index=False,encoding='utf-8-sig')
    return result


def quarter(cutoff,end,policy,output):
    path=output/f'滚动预测_{cutoff[:7]}_{policy}.csv'
    if path.exists(): return pd.read_csv(path)
    frame,test,global_price=v1.data(ROOT,'time','LightGBM')
    idx=test.dealDate.ge(cutoff)&test.dealDate.lt(end)
    train=frame.loc[frame.dealDate.lt(cutoff)]
    current=test.loc[idx]
    assert len(current)>0 and train.dealDate.max()<current.dealDate.min()
    base=global_price[idx.to_numpy()]
    groups=geography(train,current)
    result=current[IDENTITY].copy()
    result['rolling'],counts=fit_policy('LightGBM','time',train,current,base,groups,policy,cutoff)
    result['cutoff']=cutoff
    result['train_end']=train.dealDate.max()
    result['policy']=policy
    result['local_n']=sum(r['local_prediction_n'] for r in counts)
    result.to_csv(path,index=False,encoding='utf-8-sig')
    print(f'季度 {cutoff} · {policy} 完成，测试 {len(current):,} 条',flush=True)
    return result


def summarize(frame, methods, baseline, scheme):
    rows=[]
    for band,mask in [('全部',np.ones(len(frame),dtype=bool)),('≥400万元',frame.price_wan.ge(400).to_numpy()),('<400万元',frame.price_wan.lt(400).to_numpy())]:
        rows_i=frame.loc[mask]
        truth=rows_i.price_wan.to_numpy()
        base=rows_i[baseline].to_numpy()
        for method in methods:
            pred=rows_i[method].to_numpy()
            result={'scheme':scheme,'band':band,'method':method,**v1.measure(truth,pred)}
            if method!=baseline:
                result.update(v1.compare_bootstrap(truth,base,pred,rows_i.community_id))
            rows.append(result)
    return rows


def report(output, summary, choices, late):
    lines = ["# Temporal refinements", "",
             "Price errors are in CNY 10,000. Quarterly replay includes prior-quarter sales.", "",
             f"Validation-selected training policy: {choices['window_policy']}", "",
             "| Scenario | Method | N | MAE | RMSE | Mean signed error |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary:
        if row["band"] == "全部":
            lines.append(f"| {row['scheme']} | {row['method']} | {row['n']} | "
                         f"{row['mae_wan']:.4f} | {row['rmse_wan']:.4f} | {row['bias_wan']:.4f} |")
    lines += ["", "The fixed and quarterly evaluations have different information availability.",
              "Signed errors are predictions minus actual prices.",
              "See the saved validation choices, subgroup metrics, and record-level predictions."]
    (output / "TEMPORAL_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    assert not output.is_relative_to(ROOT) and not output.is_relative_to(PREVIOUS)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()) and not args.resume:
        raise RuntimeError('请指定空目录，或使用 --resume 继续本轮实验。')
    scratch=output/'中间结果'
    scratch.mkdir(exist_ok=True)
    for script in (Path(__file__),Path(v1.__file__)):
        target=output/script.name
        if script.resolve()!=target.resolve(): shutil.copy2(script,target)
    source=ROOT/v1.EXPERIMENT/'experiment.db'
    source_hash=v1.file_sha(source)
    previous=json.loads((PREVIOUS/'实验设计.json').read_text(encoding='utf-8'))
    assert source_hash==previous['database_sha256']
    with ProcessPoolExecutor(max_workers=3) as pool:
        a=pool.submit(time_validation,2023,scratch)
        b=pool.submit(time_validation,2024,scratch)
        community_job=pool.submit(community_trial,scratch)
        fixed_job=pool.submit(frozen_windows,scratch)
        old,new=a.result(),b.result()
        validation=pd.concat([old,new],ignore_index=True)
        scores={policy:absolute_error(validation,validation[policy]) for policy in POLICIES}
        winner=min(scores,key=scores.get)
        weight,algorithm_scores=choose_blend(validation,'full','xgb')
        calibration=price_calibration(old,new)
        print(f'验证选定训练策略 {winner}，开始季度更新回放。',flush=True)
        windows=list(zip(QUARTERS,QUARTERS[1:]))
        jobs=[pool.submit(quarter,start,end,winner,scratch) for start,end in windows]
        reference_jobs=[pool.submit(quarter,start,end,'full',scratch) for start,end in windows] if winner!='full' else []
        time_frame=fixed_job.result()
        community,community_choice=community_job.result()
        rolling=pd.concat([job.result() for job in jobs],ignore_index=True)
        assert not rolling.raw_id.duplicated().any() and set(rolling.raw_id)==set(time_frame.raw_id)
        time_frame=time_frame.merge(rolling[['raw_id','rolling','cutoff','train_end']],on='raw_id',validate='one_to_one',sort=False)
        assert (time_frame.train_end<time_frame.cutoff).all() and (time_frame.cutoff<=time_frame.dealDate).all()
        rolling_methods=['full','rolling']
        if reference_jobs:
            ref=pd.concat([job.result() for job in reference_jobs],ignore_index=True)
            assert set(ref.raw_id)==set(time_frame.raw_id) and not ref.raw_id.duplicated().any()
            time_frame=time_frame.merge(ref[['raw_id','rolling']].rename(columns={'rolling':'rolling_full'}),on='raw_id',validate='one_to_one',sort=False)
            rolling_methods.append('rolling_full')
    time_frame['calibrated']=calibrate(time_frame['full'].to_numpy(),calibration['threshold_wan'],calibration['adjustment'])
    time_frame['blend_algorithms']=weight*time_frame['full']+(1-weight)*time_frame['xgb']
    fixed_methods=['global','full','recent24','decay12','calibrated','xgb','blend_algorithms']
    summary=summarize(time_frame,fixed_methods,'full','time')
    summary+=summarize(community,['global','full','blend_spatial'],'full','community')
    summary+=summarize(time_frame,rolling_methods,'full','rolling')
    latest=time_frame.loc[time_frame.dealDate.ge('2026-01-01')]
    late={m:absolute_error(latest,latest[m]) for m in rolling_methods}
    choices={'database_sha256':source_hash,'window_policy':winner,'window_validation_mae':scores,
             'calibration':calibration,'community':community_choice,'algorithm_weight_lgbm':weight,'algorithm_validation':algorithm_scores}
    months=[]
    for month, rows in time_frame.groupby(time_frame.dealDate.str[:7]):
        for method in dict.fromkeys(fixed_methods+rolling_methods):
            months.append({'month':month,'method':method,**v1.measure(rows.price_wan.to_numpy(),rows[method].to_numpy())})
    assert v1.file_sha(source)==source_hash
    time_frame.to_csv(output/'后续成交逐笔对照.csv',index=False,encoding='utf-8-sig')
    community.to_csv(output/'小区测试预测.csv',index=False,encoding='utf-8-sig')
    v1.csv(output/'逐月误差.csv',months)
    v1.csv(output/'测试指标汇总.csv',summary)
    v1.dump(output/'验证选参.json',choices)
    report(output,summary,choices,late)
    print('四项实验已完成。',flush=True)


if __name__=='__main__':
    main()
