import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
from pathlib import Path
from openpyxl import load_workbook
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib, sqlite3, shutil, json, csv
ROOT=__import__('project_config').DATA_ROOT
SOURCE=ROOT/'数据'/'苏州市副本.xlsx'
STAMP=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
RUN=ROOT/'outputs'/STAMP
for p in (ROOT/'scripts',ROOT/'database',ROOT/'backups'/STAMP,RUN): p.mkdir(parents=True,exist_ok=True)
DB=ROOT/'database'/'housing.db'
if DB.exists(): raise RuntimeError('housing.db already exists; refusing to overwrite')
shutil.copy2(__file__,ROOT/'scripts'/'import_raw.py')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
h=sha(SOURCE)
backup=ROOT/'backups'/STAMP/SOURCE.name
shutil.copy2(SOURCE,backup)
assert sha(backup)==h
manifest={'run_id':STAMP,'source':str(SOURCE),'source_bytes':SOURCE.stat().st_size,'sha256':h,'backup':str(backup),'backup_sha256':h,'database':str(DB),'created_hkt':datetime.now(timezone(timedelta(hours=8))).isoformat(),'status':'importing'}
(RUN/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'latest_run.json').write_text(json.dumps({'run_id':STAMP,'output_dir':str(RUN)},ensure_ascii=False,indent=2),encoding='utf-8')
print('BACKUP_VERIFIED',backup,flush=True)
c=sqlite3.connect(DB)
c.execute('PRAGMA journal_mode=WAL');c.execute('PRAGMA foreign_keys=ON')
c.executescript('''CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE raw_records(raw_id INTEGER PRIMARY KEY,sheet TEXT NOT NULL,source_row INTEGER NOT NULL,row_kind TEXT NOT NULL,house_id TEXT,deal_date_raw TEXT,fingerprint TEXT NOT NULL,payload_json TEXT NOT NULL,UNIQUE(sheet,source_row));
CREATE TABLE source_sheets(sheet TEXT PRIMARY KEY,headers_json TEXT NOT NULL,labels_json TEXT,declared_rows INTEGER,declared_columns INTEGER);
''')
c.executemany('INSERT INTO metadata VALUES(?,?)',[(k,json.dumps(v,ensure_ascii=False)) for k,v in manifest.items()])
w=load_workbook(backup,read_only=True,data_only=False)
profile={};all_headers=None
sentinels={'','暂无','暂无数据','暂无信息','未知','无数据','--','-','None','null','NULL','N/A','nan','NaN'}
for s in w:
 it=s.iter_rows(values_only=True);headers=list(next(it))
 assert len(headers)==len(set(headers)) and all(isinstance(x,str) for x in headers)
 if all_headers is None:all_headers=headers
 assert headers==all_headers,'Different worksheet schemas'
 counts=Counter();missing=Counter();formulas=Counter();top=defaultdict(Counter);date_min=None;date_max=None;batch=[]; labels=None
 for rn,row in enumerate(it,2):
  data=dict(zip(headers,row));kind='data'
  if data.get('houseCode')=='房屋ID' and data.get('price')=='成交总价':kind='header';labels=list(row)
  elif all(v is None for v in row):kind='blank'
  payload=json.dumps(data,ensure_ascii=False,default=str,separators=(',',':'),allow_nan=False)
  fp=hashlib.sha256(payload.encode()).hexdigest()
  batch.append((s.title,rn,kind,str(data['houseCode']) if data['houseCode'] is not None else None,str(data['dealDate']) if data['dealDate'] is not None else None,fp,payload));counts[kind]+=1
  if kind=='data':
   for k,v in data.items():
    if v is None or (isinstance(v,str) and v.strip() in sentinels):missing[k]+=1
    if isinstance(v,str) and v.startswith('='):formulas[k]+=1
    if k in ('province','city','district','use','Ownership','has_lift','Building type','year','houseTypeName','floor_state','House age','Property ownership','structure','describe','Housing unit type'):top[k][str(v)]+=1
   d=str(data['dealDate']) if data['dealDate'] is not None else None
   if d and d[:4].isdigit():date_min=min(date_min or d,d);date_max=max(date_max or d,d)
  if len(batch)>=2000:
   c.executemany('INSERT INTO raw_records(sheet,source_row,row_kind,house_id,deal_date_raw,fingerprint,payload_json) VALUES(?,?,?,?,?,?,?)',batch);c.commit();batch=[]
   if sum(counts.values())%20000==0:print('IMPORT',s.title,sum(counts.values()),flush=True)
 if batch:c.executemany('INSERT INTO raw_records(sheet,source_row,row_kind,house_id,deal_date_raw,fingerprint,payload_json) VALUES(?,?,?,?,?,?,?)',batch);c.commit()
 c.execute('INSERT INTO source_sheets VALUES(?,?,?,?,?)',(s.title,json.dumps(headers),json.dumps(labels,ensure_ascii=False),s.max_row,s.max_column))
 profile[s.title]={'counts':dict(counts),'date_range':[date_min,date_max],'missing':dict(missing),'formulas':dict(formulas),'top':{k:v.most_common(15) for k,v in top.items()}}
 print('SHEET_DONE',s.title,dict(counts),flush=True)
w.close();c.commit()
c.executescript('CREATE INDEX idx_raw_fp ON raw_records(fingerprint);CREATE INDEX idx_raw_house ON raw_records(house_id);CREATE INDEX idx_raw_kind ON raw_records(row_kind);')
# JSON views expose original source columns while retaining original JSON cell types.
expr=','.join('json_extract(payload_json,\'$.'+'"'+k+'"'+'\') AS "'+k+'"' for k in all_headers)
c.execute('CREATE VIEW raw_data AS SELECT raw_id,sheet,source_row,'+expr+' FROM raw_records WHERE row_kind=\'data\'')
profile['overall']={'raw_rows':c.execute('SELECT COUNT(*) FROM raw_records').fetchone()[0],'data_rows':c.execute("SELECT COUNT(*) FROM raw_records WHERE row_kind='data'").fetchone()[0],'exact_unique_rows':c.execute("SELECT COUNT(DISTINCT fingerprint) FROM raw_records WHERE row_kind='data'").fetchone()[0],'house_ids':c.execute("SELECT COUNT(DISTINCT house_id) FROM raw_records WHERE row_kind='data'").fetchone()[0],'house_date_groups':c.execute("SELECT COUNT(*) FROM (SELECT house_id,deal_date_raw FROM raw_records WHERE row_kind='data' GROUP BY house_id,deal_date_raw)").fetchone()[0]}
(RUN/'raw_profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
assert sha(SOURCE)==h
manifest['status']='raw_import_complete';(RUN/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('status',json.dumps('raw_import_complete')));c.commit();c.execute('PRAGMA wal_checkpoint(TRUNCATE)')
c.close()
print('PROFILE_OVERALL',json.dumps(profile['overall'],ensure_ascii=False),flush=True)
print('OUTPUT',RUN,flush=True)
