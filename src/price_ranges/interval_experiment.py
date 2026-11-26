"""Conditional price-range LightGBM experiment; preserve original split membership."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'4')
import sys,json,sqlite3,argparse,time,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import experiment_v3 as exp

LIMITS = ['This is a conditional experiment restricted by realized price. Future realized prices are unavailable for automatic routing.', 'Compare the interval model and baseline on identical test records. Cross-interval MAE comparisons do not measure citywide improvements.', 'The algorithm is LightGBM using the 23 original semantic features.', 'Parameters are selected on validation log-RMSE. Repeated holdout reuse requires fresh confirmation.', 'Preprocessing and facility inference are fitted within each training split.', 'Gain importance describes training splits. Original dashboard SHAP belongs to the saved citywide baseline.']

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,value):
    exp.dump(path,value)
def replace_with_retry(source,target,optional=False):
    # Windows readers/antivirus can temporarily deny replacement of a JSON file.
    for attempt in range(40):
        try:source.replace(target);return True
        except PermissionError:
            if attempt==39:
                if optional:return False
                raise
            time.sleep(.05)
def run(root,out,q):
    began=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    def progress(text,fraction):
        try:
            temp=out/'progress.tmp';dump(temp,{'stage':text,'progress':fraction});replace_with_retry(temp,out/'progress.json',optional=True)
        except PermissionError:pass  # Progress is advisory; a shared reader must not abort fitting.
    progress('读取原实验快照和固定划分',.03)
    latest=json.loads((root/'latest_experiment.json').read_text(encoding='utf-8-sig'));db=Path(latest['database'])
    assert sha(db)==q['database_sha256'],'原实验数据库已变化，请重启界面'
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c:
        df=pd.read_sql_query('SELECT * FROM model_source_snapshot ORDER BY raw_id',c)
        roles=pd.read_sql_query('SELECT raw_id,role FROM splits WHERE scheme=?',c,params=[q['scheme']])
        baseline=pd.read_sql_query("SELECT raw_id,price_wan,prediction_log,prediction_wan FROM predictions WHERE scheme=? AND model='LightGBM' AND level='full' AND variant='main'",c,params=[q['scheme']])
        names=dict(c.execute('SELECT DISTINCT feature,feature_zh FROM shap_global'))
    assert df.raw_id.is_unique and roles.raw_id.is_unique
    df=df.merge(roles,on='raw_id',how='left',validate='one_to_one')
    assert df.role.notna().all()
    df=df[df.price_wan.ge(q['price_min']) & (True if q['price_max'] is None else df.price_wan.lt(q['price_max']))].reset_index(drop=True)
    counts={role:int(df.role.eq(role).sum()) for role in ('train','validation','test')}
    dump(out/'counts.json',counts)
    if counts['train']<500 or counts['validation']<100 or counts['test']<100:
        raise ValueError(f'区间样本不足：训练{counts["train"]}、验证{counts["validation"]}、测试{counts["test"]}。分别至少需500、100、100笔，请扩大总价区间。')
    constant=[role for role in counts if df.loc[df.role.eq(role),'price_wan'].nunique()<2]
    if constant:
        raise ValueError('区间过窄，'+','.join(constant)+'的成交价没有变化，无法进行有意义的回归评估；请扩大总价区间。')
    if q['scheme']=='time':
        assert df.loc[df.role.eq('train'),'dealDate'].max()<df.loc[df.role.eq('validation'),'dealDate'].min()
        assert df.loc[df.role.eq('validation'),'dealDate'].max()<df.loc[df.role.eq('test'),'dealDate'].min()
        folds=[]
        for cutoff,end in [('2023-01-01','2024-01-01'),('2024-01-01','2025-01-01')]:
            tr=np.flatnonzero(df.dealDate.lt(cutoff));va=np.flatnonzero(df.dealDate.ge(cutoff)&df.dealDate.lt(end))
            if len(tr)>=500 and len(va)>=100:folds.append((tr,va))
        assert folds,'时间验证样本不足'
    else:
        groups=[set(df.loc[df.role.eq(role),'community_id']) for role in counts]
        assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
        folds=[(np.flatnonzero(df.role.eq('train')),np.flatnonzero(df.role.eq('validation')))]
    tuning=[];candidates=exp.CANDIDATES['LightGBM'];scores=[]
    for index,params in enumerate(candidates):
        values=[]
        for fold,(tr,va) in enumerate(folds):
            progress(f'验证候选参数 {index+1}/3 · 第{fold+1}/{len(folds)}折',.08+.58*(index*len(folds)+fold)/(3*len(folds)))
            p=exp.make_pipeline('LightGBM',params);p.fit(df.iloc[tr],np.log(df.price_wan.iloc[tr]))
            assert set(p['features'].fit_ids_)==set(df.raw_id.iloc[tr])
            assert set(p['features'].fit_ids_).isdisjoint(df.raw_id.iloc[va])
            m=exp.metrics(df.price_wan.iloc[va],p.predict(df.iloc[va]));values.append(m['rmse_log'])
            tuning.append({'candidate':index,'fold':fold,'parameters':params,'train_n':len(tr),'validation_n':len(va),**m})
        scores.append(float(np.mean(values)))
    best=int(np.argmin(scores));params=candidates[best]
    progress('选定参数，合并训练与验证数据重新拟合',.7)
    tr=np.flatnonzero(df.role.ne('test'));te=np.flatnonzero(df.role.eq('test'))
    p=exp.make_pipeline('LightGBM',params);p.fit(df.iloc[tr],np.log(df.price_wan.iloc[tr]))
    assert set(p['features'].fit_ids_)==set(df.raw_id.iloc[tr])
    assert set(p['features'].fit_ids_).isdisjoint(df.raw_id.iloc[te])
    smear=float(np.exp(np.log(df.price_wan.iloc[tr])-p.predict(df.iloc[tr])).mean())
    lp=p.predict(df.iloc[te]);price=np.exp(lp)*smear
    metric=exp.metrics(df.price_wan.iloc[te],lp,smear)
    progress('核对同一测试记录，整理特征与模型文件',.88)
    pred=df.iloc[te][['raw_id','community_id','district','dealDate','price_wan']].copy()
    pred['interval_prediction_log']=lp;pred['interval_prediction_wan']=price
    pred=pred.merge(baseline.rename(columns={'price_wan':'baseline_actual','prediction_log':'baseline_prediction_log','prediction_wan':'baseline_prediction_wan'}),on='raw_id',how='left',validate='one_to_one')
    assert pred.baseline_prediction_wan.notna().all() and np.allclose(pred.price_wan,pred.baseline_actual)
    bprice=pred.baseline_prediction_wan.to_numpy();actual=pred.price_wan.to_numpy()
    base=exp.metrics(actual,pred.baseline_prediction_log)
    base.update(mae_wan=float(np.mean(np.abs(actual-bprice))),rmse_wan=float(np.sqrt(np.mean((actual-bprice)**2))),r2_wan=float(exp.r2_score(actual,bprice)),median_ape=float(np.median(np.abs(bprice/actual-1))))
    base.pop('smearing',None)
    num,cat=exp.feature_columns('full');encoded=p['preprocess'].get_feature_names_out().tolist()
    assert set(num+cat)==set(names) and len(num+cat)==23
    assert not any(any(term in col for term in ['price','houseCode','raw_id','community_id','unit_price']) for col in encoded)
    gains=p['model'].booster_.feature_importance(importance_type='gain');total=float(gains.sum())
    encoded_rows=[];aggregated={key:0. for key in num+cat}
    for column,gain in zip(encoded,gains):
        branch,bare=column.split('__',1)
        if branch=='num':semantic=bare.removeprefix('missingindicator_')
        else:semantic=next(key for key in sorted(cat,key=len,reverse=True) if bare.startswith(key+'_'))
        assert semantic in aggregated
        aggregated[semantic]+=float(gain)
        encoded_rows.append({'encoded_column':column,'semantic_feature':semantic,'gain':float(gain),'gain_share':float(gain/total) if total else 0.})
    features=[{'feature':key,'name':names[key],'type':'数值' if key in num else '类别','gain_share':aggregated[key]/total if total else 0.} for key in num+cat]
    features.sort(key=lambda x:x['gain_share'],reverse=True)
    bundle={'pipeline':p,'smearing':smear,'target':'ln(price_wan)','model':'LightGBM','query':q,'parameters':params,'train_ids':df.raw_id.iloc[tr].to_numpy(),'test_ids':df.raw_id.iloc[te].to_numpy(),'features':features,'encoded_columns':encoded}
    joblib.dump(bundle,out/'model.joblib',compress=3)
    with sqlite3.connect(out/'interval.db') as c:
        pred.to_sql('test_predictions',c,index=False,if_exists='replace')
        df[['raw_id','community_id','dealDate','price_wan','role']].to_sql('split_membership',c,index=False,if_exists='replace')
        pd.DataFrame(encoded_rows).to_sql('encoded_features',c,index=False,if_exists='replace')
        pd.DataFrame([{'model':'区间LightGBM',**metric},{'model':'原全量LightGBM（同测试样本）',**base}]).to_sql('metrics',c,index=False,if_exists='replace')
    pred.to_csv(out/'test_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(features).to_csv(out/'features.csv',index=False,encoding='utf-8-sig')
    dump(out/'tuning.json',tuning)
    result={'query':q,'model':'LightGBM','run_id':out.name,'created_at':datetime.now().astimezone().isoformat(),'counts':counts,'refit_train_n':len(tr),'n':len(te),'metrics':metric,'baseline_metrics':base,'mae_change_wan':metric['mae_wan']-base['mae_wan'],'mae_reduction_percent':100*(base['mae_wan']-metric['mae_wan'])/base['mae_wan'],'validation_rmse_log':scores[best],'selected_parameters':params,'validation_folds':len(folds),'features':features,'semantic_feature_n':23,'encoded_feature_n':len(encoded),'encoded_features':encoded_rows,'limits':LIMITS,'checks':{'fixed_original_split':True,'train_test_disjoint':True,'training_only_preprocessing':True,'same_test_rows_baseline':True,'no_target_or_ID_features':True},'artifacts':{'directory':str(out),'model':str(out/'model.joblib'),'database':str(out/'interval.db'),'report':str(out/'建模报告.md')},'seconds':time.perf_counter()-began}
    report = "# Conditional price-range experiment\n\nCompare the model and original baseline on the same saved cohort.\n\n| Model | MAE (CNY 10,000) | RMSE | Log R2 | Price R2 | Median relative error |\n| --- | ---: | ---: | ---: | ---: | ---: |\n"
    for label,m in [('区间LightGBM',metric),('原全量LightGBM（同测试样本）',base)]:report+=f'| {label} | {m["mae_wan"]:.4f} | {m["rmse_wan"]:.4f} | {m["r2_log"]:.4f} | {m["r2_wan"]:.4f} | {100*m["median_ape"]:.2f}% |\n'
    report+=f'\n区间重建模MAE变化：{result["mae_change_wan"]:.4f}万元（负数为改善）。\n\n## 实际特征\n\n固定使用23项语义特征，编码后{len(encoded)}列；不是以测试成绩筛出的23项。\n\n| 特征 | 字段 | 类型 | 训练增益占比 |\n|---|---|---|---:|\n'
    report+=''.join(f'| {f["name"]} | {f["feature"]} | {f["type"]} | {100*f["gain_share"]:.2f}% |\n' for f in features)
    report+='\n建筑面积取自然对数；套内面积比例=套内面积/建筑面积；楼层位置和总楼层分别输入。卫生间缺失标记与数量同时保留。类别独热编码，数值缺失用训练中位数并加缺失指示。小区ID仅用于划分/训练多数规则，未作为模型特征。月份趋势、正弦、余弦三项表达成交时间。\n\n## 适用限制\n\n'+'\n'.join('- '+x for x in LIMITS)
    report+='\n\n精确参数、数据/代码校验和与编码列见result.json；逐笔测试比较见interval.db。\n'
    (out/'建模报告.md').write_text(report,encoding='utf-8')
    result['artifact_sha256']={name:sha(out/name) for name in ('model.joblib','interval.db','features.csv','tuning.json','test_predictions.csv','建模报告.md')}
    temp=out/'result.tmp';dump(temp,result);replace_with_retry(temp,out/'result.json');progress('区间模型已保存',1.)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--query',type=Path,required=True)
    args=parser.parse_args()
    try:run(args.root,args.out,json.loads(args.query.read_text(encoding='utf-8')))
    except Exception as exc:
        args.out.mkdir(parents=True,exist_ok=True);dump(args.out/'error.json',{'error':str(exc)})
        raise
