"""Fixed-model diagnostics; paired community resampling, no model selection."""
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
import sqlite3
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import bootstrap

def build(root, out):
    latest=json.loads((root/'latest_experiment.json').read_text(encoding='utf-8-sig'))
    db=Path(latest['database'])
    with db.open('rb') as f: before=hashlib.file_digest(f,'sha256').hexdigest()
    report={'run_id':latest['run_id'],'database_sha256':before,'seed':20261014,'resamples':2000,
            'method':'paired community cluster bootstrap, BCa 95% interval', 'schemes':{},
            'limits':['固定已训练模型和测试集；不重训、不调参、不据此选择模型。',
                      '以小区为重采样单位，同一小区成交一起抽取；模型采用相同抽样索引。',
                      '统计量为成交记录加权MAE差异，不是各小区MAE的简单平均。',
                      '区间依赖小区可重采样假设；没有同时处理日历时间相关，也不包含训练过程不确定性。',
                      '区间只适用于完整原测试集；筛选子样本不会复用该区间。随机划分仅作诊断，不计算此区间。',
                      '三个预先指定模型对照的区间未做多重比较校正，不作为显著性检验。'],
            'reference':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html'}
    c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    for s in ('time','community'):
        df=pd.read_sql_query('SELECT raw_id,community_id,price_wan,model,prediction_wan FROM predictions WHERE scheme=? AND level=? AND variant=?',c,params=(s,'full','main'))
        assert df.community_id.notna().all() and not df.duplicated(['raw_id','model']).any()
        wide=df.pivot(index=['raw_id','community_id','price_wan'],columns='model',values='prediction_wan').reset_index()
        assert wide[['OLS','Ridge','XGBoost','LightGBM']].notna().all().all()
        actual=wide.price_wan.to_numpy();errors={m:np.abs(wide[m].to_numpy()-actual) for m in ('OLS','Ridge','XGBoost','LightGBM')}
        results=[]
        for model in ('OLS','Ridge','XGBoost'):
            paired=pd.DataFrame({'community':wide.community_id,'diff':errors['LightGBM']-errors[model]})
            clusters=paired.groupby('community',sort=True).agg(total=('diff','sum'),n=('diff','size'))
            sums=clusters.total.to_numpy(); counts=clusters.n.to_numpy(dtype=float)
            def weighted(sums, counts, axis=-1): return np.sum(sums,axis=axis)/np.sum(counts,axis=axis)
            estimate=float(weighted(sums,counts))
            assert abs(estimate-float(np.mean(errors['LightGBM'])-np.mean(errors[model])))<1e-10
            res=bootstrap((sums,counts),weighted,paired=True,vectorized=True,n_resamples=2000,batch=64,
                          method='BCa',confidence_level=.95,rng=np.random.default_rng(20261014))
            lo,hi=map(float,res.confidence_interval)
            assert np.isfinite([estimate,lo,hi]).all() and lo<hi
            results.append({'label':'LightGBM − '+model,'difference_mae_wan':estimate,'ci_low':lo,'ci_high':hi,
                            'n':len(wide),'communities':len(clusters),'status':'available'})
        report['schemes'][s]={'comparisons':results,'n':len(wide)}
    c.close()
    with db.open('rb') as f: assert before==hashlib.file_digest(f,'sha256').hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    (out/'paired_bootstrap.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 第一轮：固定模型的可靠性诊断','',f'实验：{latest["run_id"]}；数据库只读且SHA256未变。','',
           '新增按实际成交总价分档的误差、平均有符号误差（预测−实际）、高估比例。总价档固定为<100、100—200、200—400、≥400万元，左闭右开。它们用于事后误差诊断，不进入特征。','',
           '## 配对小区Bootstrap','', '同一小区的成交记录作为一个抽样块；2000次、固定种子20261014，BCa 95%区间。差异为LightGBM MAE减对照模型MAE，负数表示LightGBM误差较低。','',
           '| 划分 | 对照 | MAE差异·万元 | 95%区间 | 成交数 | 小区数 |','|---|---|---:|---|---:|---:|']
    for s,item in report['schemes'].items():
        for r in item['comparisons']:lines.append(f'| {s} | {r["label"]} | {r["difference_mae_wan"]:.3f} | [{r["ci_low"]:.3f}, {r["ci_high"]:.3f}] | {r["n"]} | {r["communities"]} |')
    lines+=['','## 边界与验收','']+['- '+s for s in report['limits']]+['','检查每条记录四模型齐全、无重复、同成交配对；验证块加权差异等于逐笔MAE差异；所有区间有限、数据库哈希未改。','',f'配对和BCa实现参考 [SciPy官方文档]({report["reference"]})。']
    (out/'round1_方法诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=build(a.root,a.out)
    print(json.dumps(result['schemes'],ensure_ascii=False,indent=2))
