"""Compare spatial LightGBM/XGBoost experts on the frozen Suzhou holdouts."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '4'

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


FORMAL = __import__('project_config').DATA_ROOT
TARGET = __import__('project_config').SPATIAL_OUTPUT
EXPERIMENT = 'outputs/experiment_20261014_v3'
SCHEMES = ('time', 'community')
ALGORITHMS = ('LightGBM', 'XGBoost')
MIN_ROWS = 2000
MIN_GAIN = 0.01
SEED = 42
POWERS = (0.5, 1.0, 2.0)

warnings.filterwarnings('ignore', message='X does not have valid feature names, but LGBMRegressor was fitted with feature names')
warnings.filterwarnings('ignore', message='Found unknown categories in columns.*will be encoded as all zeros')


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def csv(path, records):
    pd.DataFrame(records).to_csv(path, index=False, encoding='utf-8-sig')


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def data(root, scheme, algorithm):
    db = root/EXPERIMENT/'experiment.db'
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)) as connection:
        frame = pd.read_sql_query('SELECT * FROM model_source_snapshot ORDER BY raw_id', connection)
        roles = pd.read_sql_query('SELECT raw_id,role FROM splits WHERE scheme=?', connection, params=(scheme,))
        baseline = pd.read_sql_query('SELECT raw_id,price_wan,prediction_wan FROM predictions '
                                     "WHERE scheme=? AND model=? AND level='full' AND variant='main'",
                                     connection, params=(scheme, algorithm))
    frame = frame.merge(roles, on='raw_id', how='left', validate='one_to_one', sort=False)
    assert len(frame)==249902 and frame.role.notna().all() and frame.price_wan.gt(0).all()
    test = frame.loc[frame.role.eq('test')].copy()
    reference = test[['raw_id','price_wan']].merge(baseline, on='raw_id', how='left', validate='one_to_one', sort=False)
    assert len(reference)==len(baseline)==len(test) and reference.prediction_wan.notna().all()
    assert np.array_equal(reference.raw_id, test.raw_id) and np.allclose(reference.price_wan_x, reference.price_wan_y)
    return frame, test, reference.prediction_wan.to_numpy()


def folds(frame, scheme):
    if scheme=='time':
        for year in (2023, 2024):
            train=frame.loc[frame.dealDate.lt(f'{year}-01-01')]
            valid=frame.loc[frame.dealDate.ge(f'{year}-01-01') & frame.dealDate.lt(f'{year+1}-01-01')]
            assert train.dealDate.max()<valid.dealDate.min() and valid.role.ne('test').all()
            yield str(year), train, valid
    else:
        train, valid = (frame.loc[frame.role.eq(role)] for role in ('train','validation'))
        assert set(train.community_id).isdisjoint(valid.community_id)
        yield '小区验证', train, valid


def price_model(module, algorithm, parameters, train):
    pipeline = module.make_pipeline(algorithm, parameters)
    target = np.log(train.price_wan.to_numpy())
    pipeline.fit(train, target)
    assert np.array_equal(pipeline['features'].fit_ids_, train.raw_id.to_numpy())
    smear = float(np.exp(target-pipeline.predict(train)).mean())
    assert np.isfinite(smear) and smear>0
    return pipeline, smear


def predict(bundle, frame):
    pipeline, smear = bundle
    output = np.exp(pipeline.predict(frame))*smear
    assert np.isfinite(output).all() and (output>0).all()
    return output


def locations(frame, lat0):
    coordinates = frame[['Lng','Lat']].to_numpy(dtype=float,copy=True)
    valid = np.isfinite(coordinates).all(axis=1) & (np.abs(coordinates[:,0])<=180) & (np.abs(coordinates[:,1])<=90)
    coordinates[:,0] *= np.cos(np.deg2rad(lat0))
    return coordinates, valid


def regional(module, algorithm, parameters, train, target, base, k):
    lat0 = float(train.Lat.median())
    loc, valid = locations(train, lat0)
    fit = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(loc[valid])
    # West-to-east display IDs are local to this fit and are not used as input features.
    centers = fit.cluster_centers_
    order = np.lexsort((centers[:,1],centers[:,0]))
    fit_positions = np.flatnonzero(valid)
    predloc, predvalid = locations(target, lat0)
    query = np.flatnonzero(predvalid)
    distances = np.linalg.norm(predloc[query,None,:]-centers[order][None,:,:], axis=2)
    neighbors = np.argsort(distances, axis=1, kind='stable')[:,:2]
    nearest_distance = np.take_along_axis(distances, neighbors, axis=1)
    expert_predictions = np.repeat(base[:,None],2,axis=1)
    used = np.zeros((len(target),2), dtype=bool)
    region_id = np.zeros(len(target),dtype=int)
    region_id[query] = neighbors[:,0]+1
    models, regions = {}, []
    for region, original in enumerate(order):
        indices = fit_positions[fit.labels_==original]
        region_train = train.iloc[indices]
        center = centers[original]
        radius = float(np.linalg.norm(loc[indices]-center,axis=1).max())
        regions.append({'region':region+1,'center_lng':float(center[0]/np.cos(np.deg2rad(lat0))),
                        'center_lat':float(center[1]),'train_n':len(indices),'max_train_distance':radius,
                        'has_expert':len(indices)>=MIN_ROWS})
        if len(indices)<MIN_ROWS:
            continue
        bundle = price_model(module, algorithm, parameters, region_train)
        models[region+1] = bundle
        for rank in (0,1):
            rows = query[(neighbors[:,rank]==region) & (nearest_distance[:,rank]<=radius+1e-10)]
            if len(rows):
                expert_predictions[rows,rank] = predict(bundle,target.iloc[rows])
                used[rows,rank] = True
    all_distance = np.zeros((len(target),2))
    all_distance[query] = nearest_distance
    return {'region':region_id,'prediction':expert_predictions,'distance':all_distance,'used':used,
            'centers':regions,'lat0':lat0,'models':models}


def soft(region, power):
    d0, d1 = region['distance'].T
    numerator = d1**power
    denominator = d0**power+numerator
    weight = np.divide(numerator, denominator, out=np.full(len(d0),.5), where=denominator>0)
    p0, p1 = region['prediction'].T
    return weight*p0+(1-weight)*p1, weight


def measure(actual, prediction):
    error = prediction-actual
    log_error = np.log(prediction)-np.log(actual)
    sst = np.square(actual-actual.mean()).sum()
    return dict(n=len(actual), mae_wan=float(np.abs(error).mean()), rmse_wan=float(np.sqrt(np.square(error).mean())),
                bias_wan=float(error.mean()), median_ape=float(np.median(np.abs(error)/actual)),
                p90_abs_error_wan=float(np.quantile(np.abs(error),.9)),
                rmse_log_of_reported_price=float(np.sqrt(np.square(log_error).mean())),
                r2_wan=float(1-np.square(error).sum()/sst) if sst>0 else None)


def compare_bootstrap(actual, baseline, candidate, community):
    group = pd.factorize(community, sort=True)[0]
    assert (group>=0).all()
    counts = np.bincount(group)
    totals = np.bincount(group, weights=np.abs(candidate-actual)-np.abs(baseline-actual))
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(20):
        sampled = rng.integers(len(counts),size=(50,len(counts)))
        draws.extend((totals[sampled].sum(axis=1)/counts[sampled].sum(axis=1)).tolist())
    lo, hi = np.quantile(draws,[.025,.975])
    return {'delta_mae_wan':float(totals.sum()/counts.sum()),'bootstrap_lo':float(lo),'bootstrap_hi':float(hi),'communities':len(counts)}


def run_case(root, output, scheme, algorithm):
    sys.path.insert(0,str(root/'scripts'))
    import experiment_v3 as module

    case = output/f'{scheme}_{algorithm}'
    case.mkdir(exist_ok=True)
    if (case/'结果.json').is_file():
        return json.loads((case/'结果.json').read_text(encoding='utf-8'))
    if any(case.iterdir()):
        raise RuntimeError(f'实验子目录有未完成产物，请先检查：{case}')
    started = time.monotonic()
    print(f'开始 {scheme} / {algorithm}',flush=True)
    parameters = json.loads((root/EXPERIMENT/'selected_models.json').read_text(encoding='utf-8'))[scheme][algorithm]['params']
    frame, test, reference = data(root,scheme,algorithm)
    val_folds, val_metrics, centers = [], [], []
    for label, train, valid in folds(frame,scheme):
        assert set(train.raw_id).isdisjoint(valid.raw_id) and set(train.raw_id).isdisjoint(test.raw_id)
        actual = valid.price_wan.to_numpy()
        baseline = predict(price_model(module,algorithm,parameters,train),valid)
        item = {'fold':label,'actual':actual,'baseline':baseline}
        val_metrics.append({'fold':label,'method':'global','k':0,**measure(actual,baseline)})
        for k in (4,5):
            region = regional(module,algorithm,parameters,train,valid,baseline,k)
            centers.extend({'fold':label,'k':k,**r} for r in region['centers'])
            item[k] = {key:region[key] for key in ('distance','prediction','used')}
            val_metrics.append({'fold':label,'method':'hard','k':k,**measure(actual,region['prediction'][:,0])})
            print(f'{scheme} / {algorithm} · {label} · K={k} 已完成',flush=True)
        val_folds.append(item)
    actual_val = np.concatenate([f['actual'] for f in val_folds])
    val_base = np.concatenate([f['baseline'] for f in val_folds])
    base_mae = measure(actual_val,val_base)['mae_wan']
    hard_scores = {k:measure(actual_val,np.concatenate([f[k]['prediction'][:,0] for f in val_folds]))['mae_wan'] for k in (4,5)}
    selected_k = min(hard_scores,key=hard_scores.get)
    hard_gain = (base_mae-hard_scores[selected_k])/base_mae

    train = frame.loc[frame.role.ne('test')]
    assert set(train.raw_id).isdisjoint(test.raw_id)
    if scheme=='time': assert train.dealDate.max()<test.dealDate.min()
    else: assert set(train.community_id).isdisjoint(test.community_id)
    full = regional(module,algorithm,parameters,train,test,reference,selected_k)
    test_actual = test.price_wan.to_numpy()
    baseline_test_mae = measure(test_actual,reference)['mae_wan']
    hard_test = full['prediction'][:,0]
    hard_test_gain = (baseline_test_mae-measure(test_actual,hard_test)['mae_wan'])/baseline_test_mae
    trigger = 'validation' if hard_gain<MIN_GAIN else ('retrospective_test' if hard_test_gain<MIN_GAIN else None)
    power = None
    weighted_score = None
    predictions = {'global':reference,'hard':hard_test}
    if trigger:
        soft_scores = {}
        for candidate in POWERS:
            val_price = []
            for fold in val_folds:
                pred,_ = soft(fold[selected_k],candidate)
                val_price.append(pred)
                val_metrics.append({'fold':fold['fold'],'method':'weighted','k':selected_k,'power':candidate,**measure(fold['actual'],pred)})
            soft_scores[candidate] = measure(actual_val,np.concatenate(val_price))['mae_wan']
        power = min(soft_scores,key=soft_scores.get)
        weighted_score = soft_scores[power]
        predictions['weighted'], weight = soft(full,power)
    contenders = {'global':base_mae,'hard':hard_scores[selected_k]}
    if trigger=='validation': contenders['weighted']=weighted_score
    selected_method = min(contenders,key=contenders.get)
    test_metrics, region_metrics, band_metrics = [], [], []
    for name, pred in predictions.items():
        stats = measure(test_actual,pred)
        if name!='global': stats.update(compare_bootstrap(test_actual,reference,pred,test.community_id))
        test_metrics.append({'scheme':scheme,'algorithm':algorithm,'method':name,**stats})
        for group in np.unique(full['region']):
            mask=full['region']==group
            region_metrics.append({'region':int(group),'method':name,**measure(test_actual[mask],pred[mask])})
        for band, mask in [('≥400万元',test_actual>=400),('<400万元',test_actual<400)]:
            if mask.any(): band_metrics.append({'band':band,'method':name,**measure(test_actual[mask],pred[mask])})
    records = test[['raw_id','community_id','dealDate','district','Lat','Lng','price_wan']].copy()
    records['region'] = full['region']
    records['nearest_uses_local'] = full['used'][:,0]
    records['second_uses_local'] = full['used'][:,1]
    if trigger: records['nearest_weight'] = weight
    for name,pred in predictions.items(): records['prediction_wan_'+name] = pred
    records.to_csv(case/'逐笔测试预测.csv',index=False,encoding='utf-8-sig')
    centers.extend({'fold':'最终拟合','k':selected_k,**r} for r in full['centers'])
    csv(case/'各折片区中心.csv',centers)
    csv(case/'验证指标.csv',val_metrics)
    csv(case/'分区测试指标.csv',region_metrics)
    csv(case/'价位测试指标.csv',band_metrics)
    joblib.dump({'algorithm':algorithm,'k':selected_k,'lat0':full['lat0'],'regions':full['centers'],
                 'models':full['models'],'power':power,'selection':selected_method,
                 'global_model':f'{scheme}_{algorithm}_full_main.joblib'},case/'片区模型.joblib',compress=3)
    summary = {'scheme':scheme,'algorithm':algorithm,'parameters':parameters,'k':selected_k,'validation_global_mae':base_mae,
               'validation_hard_mae_by_k':hard_scores,'validation_weighted_mae':weighted_score,'power':power,
               'weighted_trigger':trigger,'validation_selected_method':selected_method,'train_n':len(train),
               'test_n':len(test),'nearest_fallback_n':int((~full['used'][:,0]).sum()),'test':test_metrics,
               'elapsed_seconds':round(time.monotonic()-started,1)}
    dump(case/'结果.json',summary)
    print(f'{scheme} / {algorithm} 完成：'+str([(x['method'],round(x['mae_wan'],4)) for x in test_metrics]),flush=True)
    return summary


def report(output, summaries):
    rows = [row for summary in summaries for row in summary["test"]]
    csv(output / "测试指标汇总.csv", rows)
    dump(output / "实验汇总.json", summaries)
    lines = ["# Spatial model comparison", "",
             "Prices and errors are in CNY 10,000. Test cohorts are frozen.", "",
             "| Scenario | Algorithm | Method | N | MAE | RMSE |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['scheme']} | {row['algorithm']} | {row['method']} | "
                     f"{row['n']} | {row['mae_wan']:.4f} | {row['rmse_wan']:.4f} |")
    lines += ["", "Validation choices and neighborhood bootstrap intervals are saved in JSON and CSV.",
              "These comparisons reuse historical test cohorts and require future confirmation."]
    (output / "SPATIAL_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=FORMAL)
    parser.add_argument('--output',type=Path,default=TARGET)
    parser.add_argument('--resume',action='store_true',help='Resume a directory with the same experiment design')
    args=parser.parse_args()
    source,output=args.source.resolve(strict=True),args.output.resolve()
    assert not output.is_relative_to(source)
    output.mkdir(parents=True,exist_ok=True)
    db=source/EXPERIMENT/'experiment.db'
    db_sha=file_sha(db)
    settings=json.loads((source/'配置/bundle_settings.json').read_text(encoding='utf-8'))
    assert db_sha==settings['database_sha256']
    design={'source':str(source),'database_sha256':db_sha,'schemes':list(SCHEMES),'algorithms':list(ALGORITHMS),
         'k_candidates':[4,5],'expert_min_train':MIN_ROWS,'soft_trigger_relative_mae_gain':MIN_GAIN,'distance_powers':POWERS,
         'seed':SEED,'test_inference':'retrospective frozen test sets'}
    design['distance_powers']=list(POWERS)
    if any(output.iterdir()):
        if not args.resume or json.loads((output/'实验设计.json').read_text(encoding='utf-8'))!=design:
            raise RuntimeError('输出目录已有其他实验内容')
    script_copy=output/Path(__file__).name
    if script_copy.resolve()!=Path(__file__).resolve():
        shutil.copy2(__file__,script_copy)
    dump(output/'实验设计.json',design)
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(run_case,source,output,scheme,algo) for scheme in SCHEMES for algo in ALGORITHMS]
        summaries=[task.result() for task in tasks]
    assert file_sha(db)==db_sha
    report(output,summaries)
    print('实验结果已汇总。',flush=True)


if __name__=='__main__':
    main()
