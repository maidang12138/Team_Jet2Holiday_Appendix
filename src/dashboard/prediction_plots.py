"""Bounded, reproducible plotting data; full-cohort domains and counts."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import hashlib,math

def plotting_data(rows,cap=2000):
    valid=[]
    for row in rows:
        a,p=row['price_wan'],row['prediction_wan']
        if a is None or p is None or not math.isfinite(a) or not math.isfinite(p):continue
        valid.append({'raw_id':int(row['raw_id']),'district':row.get('district',''),'dealDate':row.get('dealDate',''),
                      'price_wan':float(a),'prediction_wan':float(p),'residual_wan':float(p-a),'absolute_error_wan':float(abs(p-a))})
    points=sorted(valid,key=lambda r:hashlib.sha256(f'20261014:plot:{r["raw_id"]}'.encode()).digest())[:cap]
    def quantile(values,p=.99):
        values=sorted(values)
        if not values:return 1.
        at=(len(values)-1)*p;low=int(at);high=min(low+1,len(values)-1)
        return values[low]+(values[high]-values[low])*(at-low)
    scatter_limit=max(.01,quantile([max(r['price_wan'],r['prediction_wan']) for r in valid]))
    actual_limit=max(.01,quantile([r['price_wan'] for r in valid]))
    residual_limit=max(.01,quantile([r['absolute_error_wan'] for r in valid]))
    focus={'scatter':{'price_max':scatter_limit,'outside_n':sum(max(r['price_wan'],r['prediction_wan'])>scatter_limit for r in valid)},
           'residual':{'price_max':actual_limit,'residual_max':residual_limit,'outside_n':sum(r['price_wan']>actual_limit or r['absolute_error_wan']>residual_limit for r in valid)}}
    prices=[x for r in valid for x in (r['price_wan'],r['prediction_wan'])]
    positive=[x for x in prices if x>0]
    return {'focus':focus,'points':points,'n':len(rows),'valid_n':len(valid),'plotted_n':len(points),'cap':cap,
            'price_max':max(prices,default=1),'price_min_positive':min(positive,default=1),
            'actual_max':max((r['price_wan'] for r in valid),default=1),'actual_min_positive':min((r['price_wan'] for r in valid if r['price_wan']>0),default=1),
            'max_abs_residual':max((r['absolute_error_wan'] for r in valid),default=1),
            'positive_n':sum(r['residual_wan']>0 for r in valid),'negative_n':sum(r['residual_wan']<0 for r in valid),
            'zero_n':sum(r['residual_wan']==0 for r in valid),'log_omitted_n':sum(r['price_wan']<=0 or r['prediction_wan']<=0 for r in valid),
            'residual_definition':'预测总价−真实总价（万元）；正值高估，负值低估。',
            'sample_method':'按固定SHA256(20261014:plot:raw_id)排序，无放回取前2000笔；不按误差选点。坐标界限来自全部有效测试记录。',
            'population_note':'只展示未参与最终拟合的测试记录；图中抽样点数不等于总体样本数。'}
