import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
from pathlib import Path
import sqlite3,json,hashlib,sys
import pandas as pd
ROOT=__import__('project_config').DATA_ROOT;out=ROOT/'outputs/property_estimator';out.mkdir(exist_ok=True)
db=ROOT/'outputs/experiment_20261014_v3/experiment.db'
with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as c:
    df=pd.read_sql_query("SELECT s.* FROM model_source_snapshot s JOIN splits p ON s.raw_id=p.raw_id WHERE p.scheme='time' AND p.role!='test'",c)
    dates=c.execute('SELECT min(dealDate),max(dealDate) FROM model_source_snapshot').fetchone()
with sqlite3.connect((ROOT/'database/housing.db').resolve().as_uri()+'?mode=ro',uri=True) as c:
    names=dict(c.execute('SELECT community_id,min(community_name) FROM clean_transactions GROUP BY community_id'))
model=ROOT/'outputs/experiment_20261014_v3/models/time_LightGBM_full_main.joblib'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
categories={k:sorted(df[k].fillna('缺失').astype(str).unique().tolist()) for k in ['district','floor_position','Building type','use','renovation','structure','Ownership']}
communities=[]
for (district,cid),g in df.groupby(['district','community_id']):
    if g.Lat.notna().any() and g.Lng.notna().any():communities.append({'key':district+'/'+str(cid),'id':str(cid),'district':district,'name':names.get(cid) or str(cid),'lat':float(g.Lat.median()),'lng':float(g.Lng.median()),'training_n':len(g)})
result={'model_sha256':sha(model),'database_sha256':sha(db),'training_n':len(df),'categories':categories,'communities':communities,'date_min':dates[0],'date_max':dates[1],'default_date':dates[1],'age_supported':False,'age_reason':'建成年份全部缺失；House age仅含未满两年或空值，不能视为建筑房龄。','location_source':'目录和坐标中位数只用最终训练记录（2025年前），小区名仅作显示。'}
(out/'catalog.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print('catalog',len(df),len(communities),dates)
