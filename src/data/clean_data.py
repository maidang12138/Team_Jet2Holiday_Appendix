import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
from pathlib import Path
from datetime import datetime, date, timezone, timedelta
from collections import Counter
import sqlite3, json, re, math, hashlib, csv, shutil
ROOT=__import__('project_config').DATA_ROOT
latest=json.loads((ROOT/'latest_run.json').read_text(encoding='utf-8'));RUN=Path(latest['output_dir']);DB=ROOT/'database'/'housing.db'
manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
c=sqlite3.connect(DB);c.row_factory=sqlite3.Row;c.execute('PRAGMA foreign_keys=ON');c.execute('PRAGMA journal_mode=WAL')
if c.execute("SELECT 1 FROM sqlite_master WHERE name='clean_transactions'").fetchone():raise RuntimeError('Cleaning already exists; refusing to overwrite')
shutil.copy2(__file__,ROOT/'scripts'/'clean_data.py')
headers=json.loads(c.execute('SELECT headers_json FROM source_sheets LIMIT 1').fetchone()[0]);labels=json.loads(c.execute('SELECT labels_json FROM source_sheets LIMIT 1').fetchone()[0])
SENT={'','暂无','暂无数据','暂无信息','未知','无数据','--','-','None','null','NULL','N/A','nan','NaN'}
NUM={'price','unit_price','area','Lat','Lng','expected price'}
INT={'blueprint_hall_num','blueprint_bedroom_num','Transaction Days','Price adjustment frequency','look','follow','browse'}
units={'price':'元','unit_price':'元/平方米','area':'平方米','Lat':'度（坐标系未知）','Lng':'度（坐标系未知）','expected price':'源字段，疑似万元，未作换算','Transaction Days':'天','blueprint_hall_num':'间','blueprint_bedroom_num':'间','Price adjustment frequency':'次','look':'次','follow':'次','browse':'次'}
DERIVED={
 'price_wan':('REAL','成交总价万元','price/10000，仅单位换算','label'),
 'unit_price_computed_yuan':('REAL','计算成交单价','price/area，核对原单价','label_derived_do_not_predict_price'),
 'unit_price_relative_error':('REAL','原单价相对差异','abs(unit_price-price/area)/(price/area)','audit_only'),
 'building_area_m2':('REAL','文本建筑面积数值','仅解析 Building area 明示数字和平方米单位','candidate'),
 'inside_area_m2':('REAL','文本套内面积数值','仅解析 Area inside 明示数字和平方米单位，按源英文名标识，中文说明行标注为建筑面积，口径待核实','scope_unverified'),
 'total_floors':('INTEGER','楼栋总层数','floor_state 中 /N层，含义为楼栋总层数','candidate'),
 'floor_position':('TEXT','楼层位置类别','保留低/中/高楼层、地下室等明确类别','candidate'),
 'bathrooms':('INTEGER','卫生间数量','仅从 Housing unit type 中 N卫提取','candidate'),
 'bedrooms_from_layout':('INTEGER','户型文本卧室数','仅从户型文本 N室提取','audit_only'),
 'halls_from_layout':('INTEGER','户型文本客厅数','仅从户型文本 N厅提取','audit_only'),
 'deal_year':('INTEGER','成交年份','由有效成交日期提取','split_or_time_feature'),
 'deal_month':('INTEGER','成交月份','由有效成交日期提取','split_or_time_feature'),
 'deal_year_month':('TEXT','成交年月','有效成交日期 YYYY-MM','split_or_time_feature'),
 'subway_evidence':('INTEGER','明确近地铁证据','describe=近地铁或 poidesc 明确地铁距离记1。仅明确无地铁记0，否则NULL','candidate'),
 'subway_distance_m':('REAL','文本地铁距离','poidesc 明确距线路站点N米，只提取距离，不额外定义近地铁阈值','candidate_time_unverified'),
 'elevator_known':('INTEGER','电梯已知状态','has_lift=有记1、无记0，其余NULL','candidate'),
 'district_standard':('TEXT','区县统一名称','仅昆山->昆山市，其余保留，高新区与虎丘区不合并','candidate'),
 'orientation_standard':('TEXT','朝向标签','仅空格拆分完整方向标签、去重，按固定方向顺序排列，不拆东南为东+南','candidate'),
 'group_house_id':('TEXT','房源分组标识','原房屋ID的文本形式，用于分组防止泄漏','split_only'),
 'group_community_id':('TEXT','小区分组标识','原小区ID的文本形式，用于小区分组评估','split_only'),
 'house_date_conflict':('INTEGER','同房源同日多版本标记','完全去重后相同房屋ID+日期仍有多个不同原记录记1','audit_only'),
 'price_conflict':('INTEGER','同房源同日价格冲突','同键原总价存在多个值记1','audit_only'),
 'missing_fields_json':('TEXT','缺失字段清单','清洗后原47字段的NULL名单','audit_only'),
 'quality_flags_json':('TEXT','质量问题清单','可疑日期、逻辑不一致、数值无效、待核实字段的逐行标记','audit_only'),
 'core_eligible':('INTEGER','基础分析可用标记','有效房屋ID、苏州、日期、正总价、正面积，且无同键多版本，价格面积无冲突','audit_only')}
q=lambda x:'"'+x.replace('"','""')+'"'
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
cols=['raw_id INTEGER PRIMARY KEY REFERENCES raw_records(raw_id)','source_sheet TEXT NOT NULL','source_row INTEGER NOT NULL']+[q(k)+' '+('REAL' if k in NUM else 'INTEGER' if k in INT else 'TEXT') for k in headers]+[q(k)+' '+v[0] for k,v in DERIVED.items()]
c.executescript('''CREATE TABLE row_dispositions(raw_id INTEGER PRIMARY KEY REFERENCES raw_records(raw_id),disposition TEXT NOT NULL,reason TEXT NOT NULL,canonical_raw_id INTEGER REFERENCES raw_records(raw_id));
CREATE TABLE cleaning_changes(change_id INTEGER PRIMARY KEY,raw_id INTEGER NOT NULL REFERENCES raw_records(raw_id),field TEXT NOT NULL,rule_id TEXT NOT NULL,old_value_json TEXT,new_value_json TEXT);
CREATE TABLE quality_issues(issue_id INTEGER PRIMARY KEY,raw_id INTEGER NOT NULL REFERENCES raw_records(raw_id),issue TEXT NOT NULL);
CREATE TABLE cleaning_rules(rule_id TEXT PRIMARY KEY,action TEXT NOT NULL,description TEXT NOT NULL,rationale TEXT NOT NULL);
CREATE TABLE field_catalog(field TEXT PRIMARY KEY,label TEXT,sql_type TEXT,unit TEXT,source TEXT,rule TEXT,model_role TEXT);
''')
c.execute('CREATE TABLE clean_transactions('+','.join(cols)+')')
c.execute("CREATE TEMP TABLE keep_ids AS SELECT MIN(raw_id) raw_id, fingerprint FROM raw_records WHERE row_kind='data' GROUP BY fingerprint")
c.execute('CREATE UNIQUE INDEX temp.idx_keep_ids ON keep_ids(raw_id)');c.execute('CREATE UNIQUE INDEX temp.idx_keep_fp ON keep_ids(fingerprint)')
c.execute("INSERT INTO row_dispositions SELECT raw_id,row_kind,'R01_NON_DATA',NULL FROM raw_records WHERE row_kind<>'data'")
c.execute("INSERT INTO row_dispositions SELECT r.raw_id,CASE WHEN r.raw_id=k.raw_id THEN 'kept' ELSE 'exact_duplicate' END,CASE WHEN r.raw_id=k.raw_id THEN 'KEPT' ELSE 'R02_EXACT_DUPLICATE' END,k.raw_id FROM raw_records r JOIN keep_ids k USING(fingerprint) WHERE r.row_kind='data'")
conflict={}
for x in c.execute('SELECT r.house_id,r.deal_date_raw,COUNT(*) n,COUNT(DISTINCT json_extract(r.payload_json,\'$.price\')) p FROM raw_records r JOIN keep_ids k ON r.raw_id=k.raw_id GROUP BY r.house_id,r.deal_date_raw HAVING n>1'):
 conflict[(x['house_id'],x['deal_date_raw'])]=(x['n'],x['p']>1)
rules=[
 ('R01_NON_DATA','删（清洗层）','剔除中文说明行和全空行，原始层保留','字段说明不是房屋观测'),
 ('R02_EXACT_DUPLICATE','删（清洗层）','47个原始字段完全一致的行只保留最小raw_id，保留全部来源映射','避免跨工作表和表内重复计权，未按房屋ID武断去重'),
 ('R03_MISSING','改','占位符和空白统一为SQL NULL','未知不等于无或0，保留真实无、其他、0'),
 ('R04_TEXT','改','去首尾空格，ID保留文本，其他文本不改名','统一文本格式并避免ID精度损失'),
 ('R05_NUMERIC','改','明确数字文本转换为数值，非法/非有限/不允许的负数置NULL并标记','防止数字被当作类别，保留原值可追溯'),
 ('R06_DATE','改','明确日期转YYYY-MM-DD，不猜测Excel序列日期或模糊日期','支持可靠时间划分'),
 ('R07_EXPLICIT_FALLBACK','改','仅缺失面积、卧室、客厅时从明示的同记录面积或户型补回','依据同房源直接信息，不作统计或邻居推断'),
 ('R08_DERIVED','加','添加单位、时间、楼层、户型、明示地铁/电梯、区县与朝向标准列','保留原字段含义，新增列与来源一一对应'),
 ('R09_FLAGS','加','保留同ID日期多版本、价格/面积/户型冲突及可疑日期，加入复核队列','无法判定哪个版本正确，避免虚构修正或重复训练'),
 ('R10_SCOPE','分层','住宅、商住、车库等分开视图，保留全部用途及产权','用途和权属不同不构成脏数据，由后续研究问题决定范围'),
 ('R11_TRAIN_ONLY','延后','不在全数据上插补、标准化、缩尾、编码或估计异常阈值','这些步骤须在划分后的训练数据拟合，避免泄漏')]
c.executemany('INSERT INTO cleaning_rules VALUES(?,?,?,?)',rules)
c.executemany('INSERT INTO field_catalog VALUES(?,?,?,?,?,?,?)',[(k,labels[i],('REAL' if k in NUM else 'INTEGER' if k in INT else 'TEXT'),units.get(k,''),'原始Excel列 '+k,'R03/R04/R05/R06；原值保留raw_records','label' if k=='price' else 'label_derived_do_not_predict_price' if k=='unit_price' else 'identifier_group_only' if k in ('houseCode','community_id') else 'split_or_time_feature' if k=='dealDate' else 'scope_unverified' if k=='Area inside' else 'excluded_all_missing' if k in ('year','high') else 'excluded_default' if k in ('Agent','huxingtu','title','desc','look','follow','browse','Transaction Days','Price adjustment frequency','House age','expected price','brand') else 'candidate_scope_check') for i,k in enumerate(headers)])
c.executemany('INSERT INTO field_catalog VALUES(?,?,?,?,?,?,?)',[(k,v[1],v[0],'', '同房源原始字段',v[2],v[3]) for k,v in DERIVED.items()]);c.commit()
events=[];issues=[];rows=[];flags_count=Counter();derived_count=Counter();n=0
all_names=['raw_id','source_sheet','source_row']+headers+list(DERIVED)
insert='INSERT INTO clean_transactions('+','.join(map(q,all_names))+') VALUES('+','.join('?' for _ in all_names)+')'
def event(rid,k,rule,old,new):events.append((rid,k,rule,dump(old),dump(new)))
def number(v):
 if isinstance(v,(int,float)) and not isinstance(v,bool):x=float(v)
 elif isinstance(v,str) and re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',v.strip().replace(',','')):x=float(v.strip().replace(',',''))
 else:return None
 return x if math.isfinite(x) else None
def area_text(v):
 if v is None:return None
 m=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(?:㎡|m²|m2|平方米)?\s*',str(v),flags=re.I)
 return float(m[1]) if m else None
def flush():
 if rows:c.executemany(insert,rows);rows.clear()
 if events:c.executemany('INSERT INTO cleaning_changes(raw_id,field,rule_id,old_value_json,new_value_json) VALUES(?,?,?,?,?)',events);events.clear()
 if issues:c.executemany('INSERT INTO quality_issues(raw_id,issue) VALUES(?,?)',issues);issues.clear()
 c.commit()
for r in c.execute('SELECT r.* FROM raw_records r JOIN keep_ids k ON r.raw_id=k.raw_id ORDER BY r.raw_id'):
 rid=r['raw_id'];orig=json.loads(r['payload_json']);d={};flags=set()
 for k,v in orig.items():
  if v is None:d[k]=None;continue
  t=v.strip() if isinstance(v,str) else v
  if isinstance(t,str) and t in SENT:d[k]=None;event(rid,k,'R03_MISSING',v,None);continue
  if k in NUM or k in INT:
   x=number(t)
   if x is None or (k in INT and (x<0 or not x.is_integer())) or (k in NUM and k not in ('Lat','Lng') and x<=0):
    d[k]=None;flags.add('invalid_numeric:'+k);event(rid,k,'R05_NUMERIC',v,None)
   else:
    d[k]=int(x) if k in INT else x
    if isinstance(v,str):event(rid,k,'R05_NUMERIC',v,d[k])
  elif k=='dealDate':
   try:
    dt=datetime.fromisoformat(str(t).replace('/','-')).date();d[k]=dt.isoformat()
    if dt>date(2026,10,14):flags.add('future_deal_date')
    if dt==date(2000,1,1):flags.add('date_2000_01_01_check_default')
   except ValueError:d[k]=None;flags.add('invalid_date')
   if d[k]!=v:event(rid,k,'R06_DATE',v,d[k])
  else:
   d[k]=str(t)
   if d[k]!=v:event(rid,k,'R04_TEXT',v,d[k])
 for coord,limit in [('Lat',90),('Lng',180)]:
  if d[coord] is not None and abs(d[coord])>limit:event(rid,coord,'R05_NUMERIC',d[coord],None);d[coord]=None;flags.add('invalid_coordinate:'+coord)
 if (d['Lat'] is None)!=(d['Lng'] is None):flags.add('incomplete_coordinate_pair')
 if d['Lat'] is not None and d['Lng'] is not None and not (30<=d['Lat']<=33 and 119<=d['Lng']<=123):flags.add('coordinate_outside_broad_suzhou_review_box')
 layout=d['Housing unit type'] or ''
 match=lambda unit:(int(m[1]) if (m:=re.search(r'(\d+)\s*'+unit,layout)) else None)
 bed,hall,bath=match('室'),match('厅'),match('卫')
 for k,value in [('blueprint_bedroom_num',bed),('blueprint_hall_num',hall)]:
  if d[k] is None and value is not None:d[k]=value;event(rid,k,'R07_EXPLICIT_FALLBACK',None,value)
  elif value is not None and d[k]!=value:flags.add('layout_mismatch:'+k)
 building=area_text(d['Building area']);inside=area_text(d['Area inside'])
 for k,val in [('Building area',building),('Area inside',inside)]:
  if d[k] is not None and val is None:flags.add('unparsed_area_text:'+k)
  if val is not None and val<=0:flags.add('invalid_area_text:'+k)
 if building is not None and building<=0:building=None
 if inside is not None and inside<=0:inside=None
 if d['area'] is None and building is not None:d['area']=building;event(rid,'area','R07_EXPLICIT_FALLBACK',None,building)
 area_conflict=building is not None and d['area'] is not None and abs(building-d['area'])>max(.1,.001*d['area'])
 if area_conflict:flags.add('area_mismatch')
 if inside is not None and d['area'] is not None and inside>d['area']+.1:flags.add('inside_area_gt_building_area_or_scope_mismatch')
 floor=d['floor_state'];total=None;position=None
 if floor:
  m=re.search(r'(?:/|共)\s*(\d+)\s*层',floor)
  if m:total=int(m[1]);total=total if total>0 else None
  if total is None:flags.add('unparsed_or_zero_total_floors')
  for pos in ['低楼层','中楼层','高楼层','地下室','地下','底层','顶层','未知楼层']:
   if pos in floor:position=pos;break
  if position is None:flags.add('unparsed_floor_position')
 price=d['price'];area=d['area'];computed=price/area if price is not None and area is not None else None
 error=abs(d['unit_price']-computed)/computed if computed is not None and d['unit_price'] is not None else None
 if computed is not None and d['unit_price'] is not None and abs(d['unit_price']-computed)>max(1,.01*computed):flags.add('unit_price_inconsistent_gt_1pct_and_1yuan')
 poidesc=d['poidesc'] or '';m=re.search(r'距[^\n]*?号线[^\n]*?站\s*(\d+(?:\.\d+)?)\s*米',poidesc);distance=float(m[1]) if m else None
 evidence=1 if d['describe']=='近地铁' or distance is not None else 0 if d['describe'] in ('无地铁','不近地铁') else None
 elev=1 if d['has_lift']=='有' else 0 if d['has_lift']=='无' else None
 if d['has_lift'] is not None and elev is None:flags.add('unmapped_elevator_value')
 ori=d['orientation'];order={'东':0,'东南':1,'南':2,'西南':3,'西':4,'西北':5,'北':6,'东北':7}
 ori_std=None
 if ori:
  tokens=re.split(r'\s+',ori)
  if all(x in order for x in tokens):ori_std=' '.join(sorted(set(tokens),key=order.get))
  else:ori_std=ori;flags.add('orientation_unparsed_kept')
 key=(r['house_id'],r['deal_date_raw']);con=conflict.get(key,(1,False))
 if con[0]>1:flags.add('house_date_multiple_versions')
 if con[1]:flags.add('house_date_price_conflict')
 valid_date=d['dealDate'] is not None and 'future_deal_date' not in flags and 'date_2000_01_01_check_default' not in flags
 eligible=bool(d['houseCode'] and d['city']=='苏州市' and valid_date and price is not None and area is not None and con[0]==1 and not area_conflict)
 missing=[k for k in headers if d[k] is None]
 extra={'price_wan':price/10000 if price is not None else None,'unit_price_computed_yuan':computed,'unit_price_relative_error':error,'building_area_m2':building,'inside_area_m2':inside,'total_floors':total,'floor_position':position,'bathrooms':bath,'bedrooms_from_layout':bed,'halls_from_layout':hall,'deal_year':int(d['dealDate'][:4]) if d['dealDate'] else None,'deal_month':int(d['dealDate'][5:7]) if d['dealDate'] else None,'deal_year_month':d['dealDate'][:7] if d['dealDate'] else None,'subway_evidence':evidence,'subway_distance_m':distance,'elevator_known':elev,'district_standard':'昆山市' if d['district']=='昆山' else d['district'],'orientation_standard':ori_std,'group_house_id':d['houseCode'],'group_community_id':d['community_id'],'house_date_conflict':int(con[0]>1),'price_conflict':int(con[1]),'missing_fields_json':dump(missing),'quality_flags_json':dump(sorted(flags)),'core_eligible':int(eligible)}
 derived_count.update(k for k,v in extra.items() if v is not None)
 for f in sorted(flags):issues.append((rid,f));flags_count[f]+=1
 rows.append([rid,r['sheet'],r['source_row']]+[d[k] for k in headers]+[extra[k] for k in DERIVED]);n+=1
 if n%2000==0:flush()
 if n%20000==0:print('CLEAN',n,flush=True)
flush()
c.executescript('''CREATE INDEX idx_clean_house ON clean_transactions(houseCode);
CREATE INDEX idx_clean_community ON clean_transactions(community_id);
CREATE INDEX idx_clean_date ON clean_transactions(dealDate);
CREATE INDEX idx_clean_scope ON clean_transactions(core_eligible,"use");
CREATE INDEX idx_changes_raw ON cleaning_changes(raw_id);
CREATE INDEX idx_changes_rule ON cleaning_changes(rule_id,field);
CREATE INDEX idx_issues_raw ON quality_issues(raw_id);
CREATE VIEW analysis_core AS SELECT * FROM clean_transactions WHERE core_eligible=1;
CREATE VIEW ordinary_residential AS SELECT * FROM analysis_core WHERE "use"='普通住宅';
CREATE VIEW commercial_residential AS SELECT * FROM analysis_core WHERE "use"='商住两用';
CREATE VIEW nonordinary_assets AS SELECT * FROM analysis_core WHERE "use" IS NOT '普通住宅';
CREATE VIEW review_queue AS SELECT t.*,r.payload_json AS original_values_json FROM clean_transactions t JOIN raw_records r USING(raw_id) WHERE t.quality_flags_json<>'[]' OR t.core_eligible=0;
CREATE VIEW duplicate_lineage AS SELECT r.raw_id,r.sheet,r.source_row,d.canonical_raw_id FROM raw_records r JOIN row_dispositions d USING(raw_id) WHERE d.disposition='exact_duplicate';
CREATE TRIGGER protect_raw_update BEFORE UPDATE ON raw_records BEGIN SELECT RAISE(ABORT,'raw_records is immutable'); END;
CREATE TRIGGER protect_raw_delete BEFORE DELETE ON raw_records BEGIN SELECT RAISE(ABORT,'raw_records is immutable'); END;
''')
def scalar(sql):return c.execute(sql).fetchone()[0]
summary={'run_id':latest['run_id'],'raw_rows':scalar('SELECT COUNT(*) FROM raw_records'),'raw_data_rows':scalar("SELECT COUNT(*) FROM raw_records WHERE row_kind='data'"),'non_data_rows':scalar("SELECT COUNT(*) FROM row_dispositions WHERE disposition IN ('header','blank')"),'exact_duplicates_removed':scalar("SELECT COUNT(*) FROM row_dispositions WHERE disposition='exact_duplicate'"),'clean_rows':n,'core_rows':scalar('SELECT COUNT(*) FROM analysis_core'),'ordinary_residential_rows':scalar('SELECT COUNT(*) FROM ordinary_residential'),'review_rows':scalar('SELECT COUNT(*) FROM review_queue'),'version_conflict_groups':len(conflict),'version_conflict_rows':scalar('SELECT COUNT(*) FROM clean_transactions WHERE house_date_conflict=1'),'price_conflict_rows':scalar('SELECT COUNT(*) FROM clean_transactions WHERE price_conflict=1'),'field_changes':scalar('SELECT COUNT(*) FROM cleaning_changes'),'date_range':list(c.execute('SELECT MIN(dealDate),MAX(dealDate) FROM clean_transactions').fetchone()),'flags':dict(flags_count),'derived_nonnull_counts':dict(derived_count),'uses':[dict(x) for x in c.execute('SELECT "use" asset_type,COUNT(*) rows,SUM(core_eligible) eligible FROM clean_transactions GROUP BY "use" ORDER BY rows DESC')],'changes_by_rule':[dict(x) for x in c.execute('SELECT rule_id,COUNT(*) cells,COUNT(DISTINCT raw_id) rows FROM cleaning_changes GROUP BY rule_id')],'numeric_ranges':{k:list(c.execute('SELECT MIN('+q(k)+'),MAX('+q(k)+') FROM clean_transactions').fetchone()) for k in NUM|INT},'all_missing_fields':[k for k in headers if scalar('SELECT COUNT('+q(k)+') FROM clean_transactions')==0]}
checks={'raw_row_balance':summary['raw_rows']==summary['non_data_rows']+summary['exact_duplicates_removed']+n,'every_raw_has_disposition':scalar('SELECT COUNT(*) FROM row_dispositions')==summary['raw_rows'],'clean_rows_have_raw':scalar('SELECT COUNT(*) FROM clean_transactions t LEFT JOIN raw_records r USING(raw_id) WHERE r.raw_id IS NULL')==0,'unique_raw_id':n==scalar('SELECT COUNT(DISTINCT raw_id) FROM clean_transactions'),'positive_core_price_area':scalar('SELECT COUNT(*) FROM analysis_core WHERE price<=0 OR area<=0 OR price IS NULL OR area IS NULL')==0,'no_ambiguous_core':scalar('SELECT COUNT(*) FROM analysis_core WHERE house_date_conflict<>0')==0,'price_wan_consistency':scalar('SELECT COUNT(*) FROM clean_transactions WHERE ABS(price_wan*10000-price)>0.000001')==0,'elevator_unknown_preserved':scalar('SELECT COUNT(*) FROM clean_transactions WHERE has_lift IS NULL AND elevator_known IS NOT NULL')==0,'subway_unknown_preserved':scalar('SELECT COUNT(*) FROM clean_transactions WHERE describe IS NULL AND subway_distance_m IS NULL AND subway_evidence IS NOT NULL')==0,'source_hash_unchanged':True,'backup_hash_matches':True,'foreign_keys_ok':len(c.execute('PRAGMA foreign_key_check').fetchall())==0,'sqlite_integrity':scalar('PRAGMA integrity_check')=='ok'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
checks['source_hash_unchanged']=sha(manifest['source'])==manifest['sha256'];checks['backup_hash_matches']=sha(manifest['backup'])==manifest['sha256']
assert all(checks.values()),checks
for name,sql in [('字段修改统计.csv','SELECT rule_id,field,COUNT(*) modified_cells,COUNT(DISTINCT raw_id) affected_rows FROM cleaning_changes GROUP BY rule_id,field ORDER BY rule_id,field'),('逐行处置清单.csv','SELECT r.raw_id,r.sheet,r.source_row,r.house_id,r.deal_date_raw,d.disposition,d.reason,d.canonical_raw_id FROM raw_records r JOIN row_dispositions d USING(raw_id) ORDER BY raw_id'),('数据字典.csv','SELECT * FROM field_catalog'),('质量问题统计.csv','SELECT issue,COUNT(*) affected_rows FROM quality_issues GROUP BY issue ORDER BY affected_rows DESC'),('资产范围统计.csv','SELECT "use" asset_type,COUNT(*) clean_rows,SUM(core_eligible) core_rows FROM clean_transactions GROUP BY "use"'),('字段缺失统计.csv',None)]:
 with (RUN/name).open('w',encoding='utf-8-sig',newline='') as f:
  out=csv.writer(f)
  if sql:
   cursor=c.execute(sql);out.writerow([x[0] for x in cursor.description]);out.writerows(cursor)
  else:
   out.writerow(['field','missing_rows','missing_rate'])
   for k in headers:
    m=scalar('SELECT COUNT(*) FROM clean_transactions WHERE '+q(k)+' IS NULL');out.writerow([k,m,m/n])
(RUN/'cleaning_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');(RUN/'validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
change_lines='\n'.join(f"| {x['rule_id']} | {x['cells']:,} | {x['rows']:,} |" for x in summary['changes_by_rule'])
use_lines='\n'.join(f"| {x['asset_type'] or '缺失'} | {x['rows']:,} | {x['eligible']:,} |" for x in summary['uses'])
flag_lines='\n'.join(f'| {k} | {v:,} |' for k,v in flags_count.most_common())
report = '# Experiment output\n\nSee the English submission documentation for the method and evaluation protocol. Numeric results, record-level predictions, audit tables, and validation choices are saved alongside this report. Read the CSV and JSON artifacts to inspect this run.\n'
(RUN/'清洗依据与结果.md').write_text(report,encoding='utf-8')
manifest['status']='clean_complete';manifest['summary_path']=str(RUN/'cleaning_summary.json');manifest['report_path']=str(RUN/'清洗依据与结果.md')
c.execute("UPDATE field_catalog SET model_role='label' WHERE field='price'");c.execute("UPDATE field_catalog SET model_role='label_derived_do_not_predict_price' WHERE field='unit_price'");c.execute("UPDATE field_catalog SET model_role='identifier_group_only' WHERE field IN ('houseCode','community_id')");c.execute("UPDATE field_catalog SET model_role='split_or_time_feature' WHERE field='dealDate'");c.execute("UPDATE field_catalog SET model_role='scope_unverified' WHERE field IN ('Area inside','inside_area_m2')");c.execute("UPDATE field_catalog SET model_role='excluded_all_missing' WHERE field IN ('year','high')");c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('status',dump('clean_complete')));c.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('rule_version',dump('20261014_v1')));c.commit();c.execute('PRAGMA wal_checkpoint(TRUNCATE)')
snapshot=ROOT/'backups'/latest['run_id']/'housing_cleaned.db'
c.close();shutil.copy2(DB,snapshot);manifest['database_sha256']=sha(DB);manifest['database_backup']=str(snapshot);manifest['database_backup_sha256']=sha(snapshot)
checks['database_snapshot_hash_matches']=manifest['database_sha256']==manifest['database_backup_sha256'];assert checks['database_snapshot_hash_matches']
(RUN/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');(RUN/'validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
(RUN/'CLEANING_STAGE.md').write_text('# Cleaning stage\n\nSee the JSON audit and English data documentation.\n', encoding='utf-8')
print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k not in ('flags','derived_nonnull_counts','numeric_ranges','uses')},ensure_ascii=False),flush=True)
print('VALIDATION',json.dumps(checks),flush=True)
print('REPORT',RUN/'清洗依据与结果.md',flush=True)

