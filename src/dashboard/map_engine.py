"""Local map aggregation and bounded deterministic point sampling. No data edits."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import hashlib
import math
import statistics
import sqlite3
from collections import defaultdict
from adapter import Cancelled, measures

POINT_CAP=1500
BOUNDS=[119.88,30.74,121.36,32.08]
CELL_SIZE=.01

def next_month(month):
    year,m=map(int,month.split('-'))
    return f'{year+1:04}-01-01' if m==12 else f'{year:04}-{m+1:02}-01'

def analyze_map(adapter,q,cancel,progress):
    if cancel.is_set():raise Cancelled()
    progress('查询对应月份的坐标与测试预测',.1)
    start=q['start']+'-01'; end=next_month(q['end'])
    if q.get('display_month'):
        start=q['display_month']+'-01';end=next_month(q['display_month'])
    args=[q['scheme'],q['model'],'main','full',start,end]
    where='p.scheme=? AND p.model=? AND p.variant=? AND p.level=? AND p.dealDate>=? AND p.dealDate<?'
    # Snapshot has no raw_id index. Avoid an O(predictions * snapshot) nested join.
    sql='SELECT p.raw_id,p.district,p.dealDate,p."use",p.price_wan,p.prediction_wan,p.prediction_log FROM predictions p WHERE '+where
    if q['district']:sql+=' AND p.district=?';args.append(q['district'])
    if q['use']:sql+=' AND p."use"=?';args.append(q['use'])
    rows=[]
    with adapter.connect() as c:
        c.set_progress_handler(lambda:1 if cancel.is_set() else 0,5000)
        try:
            cur=c.execute(sql,args)
            while batch:=cur.fetchmany(2048):
                if cancel.is_set():raise Cancelled()
                rows.extend(dict(x) for x in batch)
            source_n=c.execute('SELECT count(*) FROM predictions p WHERE '+where,args[:6]).fetchone()[0]
            by_id={r['raw_id']:r for r in rows}
            for r in rows:r.update(lat=None,lng=None)
            cur=c.execute('SELECT raw_id,Lat,Lng FROM model_source_snapshot')
            while batch:=cur.fetchmany(2048):
                if cancel.is_set():raise Cancelled()
                for raw_id,lat,lng in batch:
                    if raw_id in by_id:by_id[raw_id].update(lat=lat,lng=lng)
        except sqlite3.OperationalError:
            if cancel.is_set():raise Cancelled()
            raise
    valid=[];cells=defaultdict(list)
    for r in rows:
        lat,lng=r['lat'],r['lng']
        if lat is None or lng is None or not math.isfinite(lat) or not math.isfinite(lng):continue
        if not BOUNDS[0]<=lng<=BOUNDS[2] or not BOUNDS[1]<=lat<=BOUNDS[3]:continue
        valid.append(r);key=(math.floor((lng-BOUNDS[0])/CELL_SIZE),math.floor((lat-BOUNDS[1])/CELL_SIZE))
        cells[key].append(r)
    progress('聚合全量网格并选取固定房源样本',.6)
    aggregate=[]
    for (x,y),group in sorted(cells.items()):
        if cancel.is_set():raise Cancelled()
        stats=measures(group,q['min_n']);small=len(group)<q['min_n']
        aggregate.append({'cell':f'{x}_{y}','lng':BOUNDS[0]+(x+.5)*CELL_SIZE,'lat':BOUNDS[1]+(y+.5)*CELL_SIZE,
                          'n':len(group),'raw_id':min(r['raw_id'] for r in group),'status':stats['status'],
                          'median_price_wan':None if small else statistics.median(r['price_wan'] for r in group),
                          'mae_wan':stats['mae_wan'],'bias_wan':stats['bias_wan']})
    chosen=sorted(valid,key=lambda r:hashlib.sha256(f'20261014:{r["raw_id"]}'.encode()).digest())[:POINT_CAP]
    points=[{k:r[k] for k in ('raw_id','district','dealDate','use','lat','lng','price_wan','prediction_wan')} |
            {'absolute_error_wan':abs(r['prediction_wan']-r['price_wan'])} for r in chosen]
    return {'query':q,'fingerprint':adapter.fingerprint,'source_n':source_n,'n':len(rows),'valid_coord_n':len(valid),
            'excluded_coord_n':len(rows)-len(valid),'displayed_points_n':len(points),'point_cap':POINT_CAP,
            'sample_method':'固定种子SHA256排序取前1500笔；无放回，不按价格或误差选择。',
            'coordinate_note':'原始坐标系未注明。坐标直接叠加，位置近似；不用于精确定位、距离计算或区县归属纠正。',
            'boundary_source':adapter.boundary_source,'boundary_sha256':adapter.boundary_sha256,
            'bounds':BOUNDS,'cell_size_degrees':CELL_SIZE,'cells':aggregate,'points':points,'summary':measures(rows,q['min_n']),
            'status':'available' if rows else ('no_match' if source_n else 'source_absent')}
