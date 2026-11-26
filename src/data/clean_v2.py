import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import defaultdict,Counter
from bisect import bisect_left,bisect_right
import sqlite3,json,hashlib,shutil,csv,math,ast
ROOT=__import__('project_config').DATA_ROOT;DB=ROOT/'database'/'housing.db'
STAMP=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'_v2';RUN=ROOT/'outputs'/STAMP;BACKUP=ROOT/'backups'/STAMP
RUN.mkdir(parents=True,exist_ok=False);BACKUP.mkdir(parents=True,exist_ok=False)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
q=lambda x:'"'+x.replace('"','""')+'"'
c=sqlite3.connect(DB);c.row_factory=sqlite3.Row;c.execute('PRAGMA wal_checkpoint(TRUNCATE)');c.close()
PRE=BACKUP/'housing_before_v2.db';pre_hash=sha(DB);shutil.copy2(DB,PRE);assert pre_hash==sha(PRE)
source=ROOT/'数据'/'苏州市副本.xlsx';source_hash=sha(source)
script=ROOT/'scripts'/'clean_v2.py';shutil.copy2(__file__,script)
print('V1_BACKUP_VERIFIED',PRE,flush=True)
c=sqlite3.connect(DB);c.row_factory=sqlite3.Row;c.execute('PRAGMA foreign_keys=ON')
assert not c.execute("SELECT 1 FROM sqlite_master WHERE name='v2_deleted_records'").fetchone(),'V2 already applied'
input_count=c.execute('SELECT COUNT(*) FROM clean_transactions').fetchone()[0]
all_flags=[x[0] for x in c.execute('SELECT DISTINCT issue FROM quality_issues')]
oldcols=[dict(x) for x in c.execute('PRAGMA table_info(clean_transactions)')]
removed={'orientation','orientation_standard','floor_state','bedrooms_from_layout','halls_from_layout','district_standard'}
basecols=[x for x in oldcols if x['name'] not in removed]
newcols={'living_rooms':'INTEGER','bedrooms':'INTEGER','bathrooms_missing_assumed_zero':'INTEGER NOT NULL','district_original':'TEXT','district_type':'TEXT','elevator_original':'TEXT','elevator_imputed':'INTEGER NOT NULL','subway_original':'INTEGER','subway_propagated':'INTEGER NOT NULL'}
# Use the explicit v1 issues as removal rules. Missing optional fields have the user-specified handling.
criteria=[('D01_ALL_QUALITY_FLAGS',"quality_flags_json<>'[]'"),('D02_SAME_HOUSE_DATE_VERSIONS','house_date_conflict=1'),('D03_PRICE_CONFLICT','price_conflict=1'),('D04_MISSING_INVALID_KEY_PRICE_AREA','price IS NULL OR price<=0 OR area IS NULL OR area<=0'),('D05_INVALID_SUSPICIOUS_DATE',"dealDate IS NULL OR dealDate='2000-01-01' OR dealDate>'2026-10-14'"),('D06_ZERO_OR_INVALID_ORIGINAL_UNIT_PRICE','unit_price IS NULL OR unit_price<=0'),('D07_MISSING_USE','"use" IS NULL'),('D08_OTHER_CORE_FAILURE','core_eligible=0')]
rule_counts={k:c.execute('SELECT COUNT(*) FROM clean_transactions WHERE '+condition).fetchone()[0] for k,condition in criteria}
condition=' OR '.join('('+x[1]+')' for x in criteria)
keep_condition='NOT ('+condition+')'
admin={'昆山':'昆山市','昆山市':'昆山市','高新区':'虎丘区','苏州高新区':'虎丘区','苏州高新区（虎丘区）':'虎丘区','虎丘区':'虎丘区','工业园区':'苏州工业园区','苏州工业园区':'苏州工业园区','吴中区':'吴中区','姑苏区':'姑苏区','相城区':'相城区','吴江区':'吴江区','太仓市':'太仓市','张家港市':'张家港市','常熟市':'常熟市'}
assert all(x[0] in admin for x in c.execute('SELECT DISTINCT district FROM clean_transactions WHERE '+keep_condition))
valid_names=set(admin.values())
known_peers=defaultdict(list);subway_stats=defaultdict(lambda:[0,0]);house_keys=set()
for r in c.execute('SELECT raw_id,houseCode,dealDate,community_id,area,has_lift,subway_evidence FROM clean_transactions WHERE '+keep_condition):
 key=(r['houseCode'],r['dealDate']);assert key not in house_keys;house_keys.add(key)
 cid=r['community_id']
 if cid:
  subway_stats[cid][0]+=1;subway_stats[cid][1]+=int(r['subway_evidence']==1)
  if r['has_lift'] in ('有','无'):known_peers[cid].append((r['area'],int(r['has_lift']=='有')))
peers={}
for cid,seq in known_peers.items():
 seq.sort();areas=[x[0] for x in seq];prefix=[0]
 for _,yes in seq:prefix.append(prefix[-1]+yes)
 peers[cid]=(areas,prefix)
print('SURVIVING_CANDIDATES',len(house_keys),'COMMUNITIES',len(subway_stats),flush=True)
# All dataset replacement writes are in one transaction. Original data and previous backup remain intact.
c.execute('BEGIN IMMEDIATE')
schema=[]
for x in basecols:
 spec=q(x['name'])+' '+x['type']
 if x['name']=='raw_id':spec+=' PRIMARY KEY REFERENCES raw_records(raw_id)'
 elif x['notnull']:spec+=' NOT NULL'
 schema.append(spec)
schema += [q(k)+' '+typ for k,typ in newcols.items()]
c.execute('CREATE TABLE clean_transactions_v2_stage('+','.join(schema)+')')
c.executescript('''CREATE TABLE v2_deleted_records(raw_id INTEGER PRIMARY KEY REFERENCES raw_records(raw_id),rules_json TEXT NOT NULL,quality_flags_json TEXT NOT NULL);
CREATE TABLE v2_changes(change_id INTEGER PRIMARY KEY,raw_id INTEGER NOT NULL REFERENCES raw_records(raw_id),field TEXT NOT NULL,rule_id TEXT NOT NULL,old_value_json TEXT,new_value_json TEXT);
CREATE TABLE v2_inference_evidence(raw_id INTEGER PRIMARY KEY REFERENCES raw_records(raw_id),community_id TEXT,area_lower REAL,area_upper REAL,known_peer_count INTEGER,positive_peer_count INTEGER,positive_fraction REAL,applied INTEGER NOT NULL);
CREATE TABLE v2_community_subway_stats(community_id TEXT PRIMARY KEY,total_count INTEGER NOT NULL,original_positive_count INTEGER NOT NULL,original_positive_fraction REAL NOT NULL,propagate_positive INTEGER NOT NULL);
CREATE TABLE v2_column_actions(column_name TEXT PRIMARY KEY,action TEXT,reason TEXT);
''')
# executescript commits any pending transaction, restart the atomic replacement transaction.
c.execute('BEGIN IMMEDIATE')
select='SELECT '+','.join(f'CASE WHEN ({cond}) THEN 1 ELSE 0 END AS '+q(k) for k,cond in criteria)+',raw_id,quality_flags_json FROM clean_transactions WHERE '+condition
for r in c.execute(select):
 reasons=[k for k,_ in criteria if r[k]];c.execute('INSERT INTO v2_deleted_records VALUES(?,?,?)',(r['raw_id'],dump(reasons),r['quality_flags_json']))
c.executemany('INSERT INTO v2_community_subway_stats VALUES(?,?,?,?,?)',[(cid,total,yes,yes/total,int(yes*2>total)) for cid,(total,yes) in subway_stats.items()])
c.executemany('INSERT INTO v2_column_actions VALUES(?,?,?)',[(x,'removed','用户要求删除朝向；楼层拆分；用明确户型三列替代重复派生列；标准区县写回district') for x in sorted(removed)])
base_names=[x['name'] for x in basecols];names=base_names+list(newcols)
insert='INSERT INTO clean_transactions_v2_stage('+','.join(map(q,names))+') VALUES('+','.join('?' for _ in names)+')'
batch=[];changes=[];evidence=[];changes_count=Counter();elevator_added=0;subway_added=0;subway_propagated_rows=0;bath_zero=0;district_changed=Counter();processed=0;room_null=Counter()
def add_change(rid,field,rule,old,new):
 if old!=new:changes.append((rid,field,rule,dump(old),dump(new)));changes_count[rule]+=1
def flush():
 if batch:c.executemany(insert,batch);batch.clear()
 if changes:c.executemany('INSERT INTO v2_changes(raw_id,field,rule_id,old_value_json,new_value_json) VALUES(?,?,?,?,?)',changes);changes.clear()
 if evidence:c.executemany('INSERT INTO v2_inference_evidence VALUES(?,?,?,?,?,?,?,?)',evidence);evidence.clear()
for r in c.execute('SELECT * FROM clean_transactions WHERE '+keep_condition+' ORDER BY raw_id'):
 d={k:r[k] for k in base_names};rid=r['raw_id'];cid=r['community_id'];old_elev=r['has_lift'];elev_applied=0
 if old_elev is None:
  lower=r['area']*.9;upper=r['area']*1.1;area_seq,prefix=peers.get(cid,([], [0]));left=bisect_left(area_seq,lower-1e-10);right=bisect_right(area_seq,upper+1e-10);known=right-left;yes=prefix[right]-prefix[left];fraction=yes/known if known else None
  elev_applied=int(known>0 and yes*2>known)
  evidence.append((rid,cid,lower,upper,known,yes,fraction,elev_applied))
  if elev_applied:d['has_lift']='有';d['elevator_known']=1;elevator_added+=1;add_change(rid,'has_lift','I01_ELEVATOR_AREA10_KNOWN_MAJORITY',old_elev,'有');add_change(rid,'elevator_known','I01_ELEVATOR_AREA10_KNOWN_MAJORITY',r['elevator_known'],1)
 old_subway=r['subway_evidence'];sub_applied=0
 if cid in subway_stats:
  total,yes=subway_stats[cid]
  if yes*2>total:
   subway_propagated_rows+=1;sub_applied=int(old_subway!=1)
   d['subway_evidence']=1;d['describe']='近地铁'
   if sub_applied:subway_added+=1
   add_change(rid,'subway_evidence','I02_SUBWAY_ALL_COMMUNITY_MAJORITY',old_subway,1);add_change(rid,'describe','I02_SUBWAY_ALL_COMMUNITY_MAJORITY',r['describe'],'近地铁')
 # Room values come only from the explicit Housing unit type. Bathroom fallback is the user's convention.
 layout=r['Housing unit type'] or ''
 import re
 parse=lambda token:int(m[1]) if (m:=re.search(r'(\d+)\s*'+token,layout)) else None
 living,bedrooms,bathrooms=parse('厅'),parse('室'),parse('卫')
 missing_bath=int(bathrooms is None)
 if missing_bath:bathrooms=0;bath_zero+=1;add_change(rid,'bathrooms','F01_MISSING_BATHROOM_ZERO',r['bathrooms'],0)
 else:assert bathrooms==r['bathrooms']
 room_null['living_rooms']+=int(living is None);room_null['bedrooms']+=int(bedrooms is None)
 old_district=r['district'];new_district=admin[old_district];d['district']=new_district
 if new_district!=old_district:district_changed[(old_district,new_district)]+=1;add_change(rid,'district','A01_OFFICIAL_REGION_STANDARD',old_district,new_district)
 d['bathrooms']=bathrooms
 d.update({'living_rooms':living,'bedrooms':bedrooms,'bathrooms_missing_assumed_zero':missing_bath,'district_original':old_district,'district_type':'功能区' if new_district=='苏州工业园区' else '县级市' if new_district in ('昆山市','太仓市','常熟市','张家港市') else '市辖区','elevator_original':old_elev,'elevator_imputed':elev_applied,'subway_original':old_subway,'subway_propagated':sub_applied})
 original_fields=json.loads(c.execute('SELECT headers_json FROM source_sheets LIMIT 1').fetchone()[0]) if processed==0 else original_fields
 d['missing_fields_json']=dump([k for k in original_fields if k in d and d[k] is None]);d['quality_flags_json']='[]';d['core_eligible']=1
 batch.append([d[k] for k in names]);processed+=1
 if processed%2000==0:flush()
 if processed%50000==0:print('BUILD_V2',processed,flush=True)
flush()
# Replace the active cleaned dataset, removing the old dataset table from the active database.
for name in ['analysis_core','ordinary_residential','commercial_residential','nonordinary_assets','review_queue']:
 c.execute('DROP VIEW '+q(name))
c.execute('DROP TABLE clean_transactions');c.execute('ALTER TABLE clean_transactions_v2_stage RENAME TO clean_transactions')
c.execute("UPDATE row_dispositions SET disposition='deleted_v2',reason='V2_USER_RULES' WHERE raw_id IN (SELECT raw_id FROM v2_deleted_records)")
c.execute('ALTER TABLE quality_issues RENAME TO quality_issues_v1')
c.execute('CREATE TABLE quality_issues(issue_id INTEGER PRIMARY KEY,raw_id INTEGER NOT NULL REFERENCES raw_records(raw_id),issue TEXT NOT NULL)')
for x in removed:c.execute('DELETE FROM field_catalog WHERE field=?',(x,))
c.execute("UPDATE field_catalog SET label='套内面积（源文本）',unit='平方米文本',rule='用户确认Area inside含义为套内面积；保留源文本',model_role='candidate' WHERE field='Area inside'")
c.execute("UPDATE field_catalog SET label='套内面积数值',unit='平方米',rule='从Area inside的明确平方米文本解析；用户确认口径',model_role='candidate' WHERE field='inside_area_m2'")
c.execute("UPDATE field_catalog SET label='卫生间数量',unit='间',rule='Housing unit type中N卫；未写卫生间按用户要求记0，另存标记',model_role='candidate_user_zero_convention' WHERE field='bathrooms'")
c.execute("UPDATE field_catalog SET label='楼层位置',rule='由原floor_state拆分，例如高楼层/26层->高楼层' WHERE field='floor_position'")
c.execute("UPDATE field_catalog SET label='楼栋总层数',unit='层',rule='由原floor_state拆分，例如高楼层/26层->26，非房源具体楼层' WHERE field='total_floors'")
c.execute("UPDATE field_catalog SET rule='官方统计/管理区口径：高新区->虎丘区，昆山->昆山市，工业园区->苏州工业园区；district_type区分类别' WHERE field='district'")
c.execute("UPDATE field_catalog SET rule='原有或根据同小区已知状态、面积±10%严格多数补有；elevator_imputed区分',model_role='candidate_imputation_uses_full_dataset' WHERE field IN ('has_lift','elevator_known')")
c.execute("UPDATE field_catalog SET rule='同小区全部保留房源中原始有地铁证据比例>50%时整小区记有，否则原值不变；subway_propagated区分',model_role='candidate_imputation_uses_full_dataset' WHERE field IN ('describe','subway_evidence')")
new_labels={'living_rooms':('客厅数量','从Housing unit type中N厅提取，缺失保留NULL','candidate'),'bedrooms':('卧室数量','从Housing unit type中N室提取，缺失保留NULL','candidate'),'bathrooms_missing_assumed_zero':('未写卫生间而记0标记','缺失户型或没有N卫时1，其余0','audit_only'),'district_original':('原区县标签','行政名称修正前的来源值','audit_only'),'district_type':('区县/管理区类型','功能区、市辖区、县级市','audit_only'),'elevator_original':('原电梯状态','推断前状态，仅观测值','audit_only'),'elevator_imputed':('电梯推断标记','从缺失补为有记1，否则0','audit_only'),'subway_original':('原地铁证据','社区传播前地铁证据','audit_only'),'subway_propagated':('地铁传播新增标记','原非1且社区严格多数后变为1记1','audit_only')}
for k,typ in newcols.items():
 label,rule,role=new_labels[k];c.execute('INSERT INTO field_catalog VALUES(?,?,?,?,?,?,?)',(k,label,typ.split()[0],'间' if k in ('living_rooms','bedrooms') else '', 'v2用户规则/同记录/同小区原观测',rule,role))
for rid,condition in criteria:c.execute('INSERT INTO cleaning_rules VALUES(?,?,?,?)',(rid,'删（当前清洗表）',condition,'用户明确要求；重叠原因保留在v2_deleted_records'))
for vals in [('I01_ELEVATOR_AREA10_KNOWN_MAJORITY','改','同小区面积±10%电梯已知样本中有的比例>50%，仅补原电梯缺失','用户确认口径，严格多数、不迭代'),('I02_SUBWAY_ALL_COMMUNITY_MAJORITY','改','同小区全部保留房源中原始有地铁证据比例>50%，整小区记有，否则不变','用户要求，分母包括未知，不迭代'),('F01_MISSING_BATHROOM_ZERO','改','未写卫生间数量记0，同时保存missing_assumed_zero标记','用户指定缺失处理约定，不声称观测到零卫生间'),('A01_OFFICIAL_REGION_STANDARD','改','按官方统计/管理区口径规范区县名称','保留工业园区为功能管理区并标类型')]:c.execute('INSERT INTO cleaning_rules VALUES(?,?,?,?)',vals)
c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('status',dump('clean_v2_complete')));c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('rule_version',dump('20261014_v2')));c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('active_run_id',dump(STAMP)))
c.execute('CREATE INDEX idx_clean_house ON clean_transactions(houseCode)');c.execute('CREATE INDEX idx_clean_community ON clean_transactions(community_id)');c.execute('CREATE INDEX idx_clean_date ON clean_transactions(dealDate)');c.execute('CREATE INDEX idx_clean_scope ON clean_transactions(core_eligible,"use")')
c.execute('CREATE INDEX idx_v2_changes_raw ON v2_changes(raw_id)')
for statement in ["CREATE VIEW analysis_core AS SELECT * FROM clean_transactions WHERE core_eligible=1","CREATE VIEW ordinary_residential AS SELECT * FROM analysis_core WHERE \"use\"='普通住宅'","CREATE VIEW commercial_residential AS SELECT * FROM analysis_core WHERE \"use\"='商住两用'","CREATE VIEW nonordinary_assets AS SELECT * FROM analysis_core WHERE \"use\" IS NOT '普通住宅'","CREATE VIEW review_queue AS SELECT t.*,r.payload_json original_values_json FROM clean_transactions t JOIN raw_records r USING(raw_id) WHERE t.quality_flags_json<>'[]' OR t.core_eligible=0"]:c.execute(statement)
c.commit()
# Reclaim dropped first-version cleaned pages, then use an ordinary self-contained SQLite file.
print('RECLAIM_DATABASE',flush=True);c.execute('PRAGMA wal_checkpoint(TRUNCATE)');c.execute('PRAGMA journal_mode=DELETE');c.execute('VACUUM')
def scalar(sql):return c.execute(sql).fetchone()[0]
summary={'version':'20261014_v2','run_id':STAMP,'input_v1_rows':input_count,'deleted_union':scalar('SELECT COUNT(*) FROM v2_deleted_records'),'retained_rows':processed,'deletion_rule_counts_overlapping':rule_counts,'v1_quality_issue_counts_overlapping':{x[0]:x[1] for x in c.execute('SELECT issue,COUNT(*) FROM quality_issues_v1 GROUP BY issue')},'elevator_imputed_yes':elevator_added,'elevator_unknown_after':scalar('SELECT COUNT(*) FROM clean_transactions WHERE has_lift IS NULL'),'subway_new_positive_rows':subway_added,'subway_majority_community_count':scalar('SELECT COUNT(*) FROM v2_community_subway_stats WHERE propagate_positive=1'),'subway_positive_rows_in_majority_communities':subway_propagated_rows,'bathrooms_missing_set_zero':bath_zero,'room_missing_counts':dict(room_null),'district_changes':[{'old':old,'new':new,'rows':num} for (old,new),num in sorted(district_changed.items())],'district_counts':[dict(x) for x in c.execute('SELECT district,district_type,COUNT(*) rows FROM clean_transactions GROUP BY district,district_type ORDER BY rows DESC')],'uses':[dict(x) for x in c.execute('SELECT "use" asset_type,COUNT(*) rows FROM clean_transactions GROUP BY "use" ORDER BY rows DESC')],'date_range':list(c.execute('SELECT MIN(dealDate),MAX(dealDate) FROM clean_transactions').fetchone()),'changes_by_rule_cells':dict(changes_count),'removed_active_columns':sorted(removed)}
active_cols={x['name'] for x in c.execute('PRAGMA table_info(clean_transactions)')}
checks={
 'row_balance':input_count==processed+summary['deleted_union'],
 'clean_nonempty':processed>0,
 'all_quality_rows_deleted':scalar("SELECT COUNT(*) FROM clean_transactions WHERE quality_flags_json<>'[]'")==0,
 'no_same_house_date':scalar('SELECT COUNT(*) FROM (SELECT houseCode,dealDate FROM clean_transactions GROUP BY houseCode,dealDate HAVING COUNT(*)>1)')==0,
 'price_conflicts_deleted':scalar('SELECT COUNT(*) FROM clean_transactions WHERE price_conflict<>0 OR house_date_conflict<>0')==0,
 'positive_price_unit_price_area':scalar('SELECT COUNT(*) FROM clean_transactions WHERE price IS NULL OR price<=0 OR unit_price IS NULL OR unit_price<=0 OR area IS NULL OR area<=0')==0,
 'no_missing_use':scalar('SELECT COUNT(*) FROM clean_transactions WHERE "use" IS NULL')==0,
 'no_default_or_invalid_date':scalar("SELECT COUNT(*) FROM clean_transactions WHERE dealDate IS NULL OR dealDate='2000-01-01' OR dealDate>'2026-10-14'")==0,
 'orientation_columns_removed':not active_cols.intersection({'orientation','orientation_standard'}),
 'floor_split_old_removed':'floor_state' not in active_cols and {'floor_position','total_floors'}<=active_cols,
 'room_three_columns_present':{'living_rooms','bedrooms','bathrooms'}<=active_cols,
 'bathrooms_no_null':scalar('SELECT COUNT(*) FROM clean_transactions WHERE bathrooms IS NULL')==0,
 'bathroom_missing_flag_zero':scalar('SELECT COUNT(*) FROM clean_transactions WHERE bathrooms_missing_assumed_zero=1 AND bathrooms<>0')==0,
 'known_elevators_unchanged':scalar("SELECT COUNT(*) FROM clean_transactions WHERE elevator_original IS NOT NULL AND has_lift IS NOT elevator_original")==0,
 'elevator_inference_strict_majority':scalar('SELECT COUNT(*) FROM clean_transactions t JOIN v2_inference_evidence e USING(raw_id) WHERE t.elevator_imputed=1 AND (e.known_peer_count=0 OR e.positive_peer_count*2<=e.known_peer_count)')==0,
 'subway_majority_communities_all_positive':scalar('SELECT COUNT(*) FROM clean_transactions t JOIN v2_community_subway_stats s USING(community_id) WHERE s.propagate_positive=1 AND (t.subway_evidence IS NOT 1 OR t.describe IS NOT \'近地铁\')')==0,
 'subway_other_communities_unchanged':scalar('SELECT COUNT(*) FROM clean_transactions t JOIN v2_community_subway_stats s USING(community_id) WHERE s.propagate_positive=0 AND t.subway_evidence IS NOT t.subway_original')==0,
 'inside_area_semantics_updated':c.execute("SELECT model_role FROM field_catalog WHERE field='inside_area_m2'").fetchone()[0]=='candidate',
 'active_dispositions_match':scalar("SELECT COUNT(*) FROM row_dispositions WHERE disposition='kept'")==processed,
 'foreign_keys_ok':len(c.execute('PRAGMA foreign_key_check').fetchall())==0,
 'database_integrity':scalar('PRAGMA integrity_check')=='ok',
 'source_file_unchanged':sha(source)==source_hash,
 'pre_v2_backup_exists_and_unchanged':sha(PRE)==pre_hash}
assert all(checks.values()),checks
# Independently verify counts of elevator neighborhoods for boundary and representative inferred cases.
examples=[dict(x) for x in c.execute('SELECT * FROM v2_inference_evidence WHERE applied=1 ORDER BY raw_id LIMIT 20')]
for e in examples:
 n,yes=c.execute('SELECT COUNT(*),SUM(elevator_original=\'有\') FROM clean_transactions WHERE community_id=? AND area>=?-1e-10 AND area<=?+1e-10 AND elevator_original IN (\'有\',\'无\')',(e['community_id'],e['area_lower'],e['area_upper'])).fetchone();assert n==e['known_peer_count'] and yes==e['positive_peer_count']
checks['independent_elevator_sql_sample']=True
# Prices, areas and explicit room values have not been modified by any inference.
with sqlite3.connect('file:'+PRE.as_posix()+'?mode=ro&immutable=1',uri=True) as old:
 old.row_factory=sqlite3.Row
 samples=[dict(x) for x in c.execute('SELECT * FROM clean_transactions WHERE raw_id%5003=0 LIMIT 60')]
 for x in samples:
  previous=old.execute('SELECT * FROM clean_transactions WHERE raw_id=?',(x['raw_id'],)).fetchone()
  assert x['price']==previous['price'] and x['unit_price']==previous['unit_price'] and x['area']==previous['area']
checks['independent_price_area_sample']=True
exports=[('删除明细.csv','SELECT d.raw_id,r.sheet,r.source_row,r.house_id,r.deal_date_raw,d.rules_json,d.quality_flags_json FROM v2_deleted_records d JOIN raw_records r USING(raw_id) ORDER BY d.raw_id'),('修改明细.csv','SELECT * FROM v2_changes ORDER BY change_id'),('电梯推断依据.csv','SELECT * FROM v2_inference_evidence ORDER BY raw_id'),('小区地铁投票依据.csv','SELECT * FROM v2_community_subway_stats ORDER BY community_id'),('数据字典.csv','SELECT * FROM field_catalog'),('区县分布.csv','SELECT district,district_type,COUNT(*) rows FROM clean_transactions GROUP BY district,district_type')]
for file,sql in exports:
 with (RUN/file).open('w',encoding='utf-8-sig',newline='') as f:
  cur=c.execute(sql);out=csv.writer(f);out.writerow([x[0] for x in cur.description]);out.writerows(cur)
(RUN/'cleaning_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
rows_rule='\n'.join(f'| {k} | {v:,} |' for k,v in rule_counts.items())
rows_regions='\n'.join(f"| {x['district']} | {x['district_type']} | {x['rows']:,} |" for x in summary['district_counts'])
report = '# Experiment output\n\nSee the English submission documentation for the method and evaluation protocol. Numeric results, record-level predictions, audit tables, and validation choices are saved alongside this report. Read the CSV and JSON artifacts to inspect this run.\n'
(RUN/'清洗依据与结果.md').write_text(report,encoding='utf-8')
assert sha(source)==source_hash
c.close()
POST=BACKUP/'housing_v2.db';shutil.copy2(DB,POST);post_hash=sha(DB);assert sha(POST)==post_hash
checks['final_database_backup_hash_matches']=True
manifest={'version':'20261014_v2','run_id':STAMP,'source':str(source),'source_sha256':source_hash,'database':str(DB),'database_sha256':post_hash,'database_bytes':DB.stat().st_size,'pre_v2_backup':str(PRE),'pre_v2_backup_sha256':sha(PRE),'post_v2_backup':str(POST),'post_v2_backup_sha256':sha(POST),'script':str(script),'script_sha256':sha(script),'report':str(RUN/'清洗依据与结果.md'),'status':'clean_v2_complete','admin_sources':['https://www.suzhou.gov.cn/sztjj/tjnj/2022/zk/html/w01.pdf','https://www.suzhou.gov.cn/szsrmzf/shiww/202607/2a2e7f0e152f47c48f322f71dc793f51.shtml']}
(RUN/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');(RUN/'validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8');(ROOT/'latest_run.json').write_text(json.dumps({'run_id':STAMP,'output_dir':str(RUN),'version':'20261014_v2'},ensure_ascii=False,indent=2),encoding='utf-8')
(RUN/'CLEANING_STAGE.md').write_text('# Cleaning stage\n\nSee the JSON audit and English data documentation.\n', encoding='utf-8')
ast.parse(script.read_text(encoding='utf-8-sig'))
print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)
print('VALIDATION_PASSED',len(checks),flush=True)
print('REPORT',RUN/'清洗依据与结果.md',flush=True)
print('DB_BYTES',manifest['database_bytes'],flush=True)

