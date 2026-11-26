"""Read-only, parameterized views of the saved housing experiment. No fitting."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import csv
import hashlib
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

class Cancelled(Exception):
    pass

MODELS = ['OLS', 'Ridge', 'XGBoost', 'LightGBM']
SCHEMES = {'time': '后续成交测试', 'community': '未见小区测试', 'random_reference': '随机划分·诊断对照'}
METRICS = {'mae_wan': 'MAE（万元）', 'rmse_wan': 'RMSE（万元）', 'r2_log': 'R²（对数总价）', 'rmse_log': 'RMSE（对数总价）'}
DEFINITIONS = [
    '地图仅使用已保存测试成交。底图为DataV苏州区县参考边界；原坐标系不明，直接叠加仅供近似分布探索。网格0.01度，计数涵盖全部有效坐标；点图最多1500笔固定样本，不能把显示点数当成总成交数。',
    '第一轮诊断：总价档按实际成交总价分组；偏差为预测减实际。配对小区Bootstrap为2000次BCa 95%区间，仅对完整正式测试集展示，不表示单笔预测区间。',
    '真实实验结果；样本单位为清洗后的一笔成交记录。所有展示均读取已保存的测试预测，不重新训练或选择模型。',
    '时间测试：2025-01-01至2026-02-14；未见小区测试：986个测试小区，训练与测试小区无交集。随机划分仅作诊断。',
    '万元预测使用训练残差的全局Duan校正。MAE和RMSE基于校正后的总价；对数指标基于原始对数预测。',
    '筛选成绩是原测试集子样本的描述性统计，不构成独立验证；未按筛选条件重新调参。',
    '2025年12月记录较少；2026年2月仅截至14日。有记录不代表采集完整；误差变化也可能由样本构成改变引起。',
    '地铁缺失表示未知，不能解释为无地铁；历史属性的观测时点未经验证；平台成交样本不代表全市交易。',
    'SHAP来自每种正式划分固定抽取的2000笔测试记录。解释对数预测、未经Duan校正；贡献和重要性不代表因果效应。',
    '普通住宅与别墅、商住、平房、车库在主模型中共同建模。苏州工业园区为功能区统计口径，非独立法定区县。',
    '低于最小样本量的组保留数量、隐藏指标；无源记录、筛选无记录与低样本量分别标记；缺口不补零。',
]

def months(a, b):
    y, m = map(int, a.split('-')); out = []
    while f'{y:04}-{m:02}' <= b:
        out.append(f'{y:04}-{m:02}'); m += 1
        if m == 13: y += 1; m = 1
    return out

def measures(rows, minimum):
    n = len(rows)
    out = {'n': n, 'status': 'available' if n >= minimum else ('insufficient' if n else 'no_match')}
    for metric in METRICS: out[metric] = None
    out.update(median_ape=None,bias_wan=None,overestimate_rate=None)
    if n < minimum: return out
    actual = [r['price_wan'] for r in rows]
    logy = [math.log(x) for x in actual]
    err = [r['prediction_wan'] - y for r, y in zip(rows, actual)]
    logerr = [r['prediction_log'] - y for r, y in zip(rows, logy)]
    avg = statistics.fmean(logy)
    sst = math.fsum((y - avg)**2 for y in logy)
    out.update(mae_wan=statistics.fmean(abs(x) for x in err), rmse_wan=math.sqrt(statistics.fmean(x*x for x in err)),
               rmse_log=math.sqrt(statistics.fmean(x*x for x in logerr)),
               r2_log=1-math.fsum(x*x for x in logerr)/sst if n >= 2 and sst > 0 else None,
               median_ape=statistics.median(abs(e)/y for e, y in zip(err, actual)),bias_wan=statistics.fmean(err),overestimate_rate=statistics.fmean(e>0 for e in err))
    return out

class HousingAdapter:
    def __init__(self, root, test_delay=0, fail_once=False):
        self.root = Path(root).resolve()
        latest = json.loads((self.root/'latest_experiment.json').read_text(encoding='utf-8-sig'))
        self.run = latest['run_id']; self.db = Path(latest['database']); self.out = self.db.parent
        with self.db.open('rb') as f: self.database_sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
        self.explanation_sha256 = {}
        for scheme in ('time','community'):
            with (self.out/'explanations'/f'{scheme}_shap_values.csv').open('rb') as f:
                self.explanation_sha256[scheme] = hashlib.file_digest(f,'sha256').hexdigest()
        self.fingerprint = hashlib.sha256(json.dumps([self.database_sha256,self.explanation_sha256],sort_keys=True).encode()).hexdigest()
        diagnostic_path = self.root/'outputs'/'dashboard_iterations_20261014'/'paired_bootstrap.json'
        self.diagnostics=json.loads(diagnostic_path.read_text(encoding='utf-8'))
        if self.diagnostics['database_sha256'] != self.database_sha256: raise ValueError('诊断结果与实验数据库不匹配')
        self.boundary_source='https://geo.datav.aliyun.com/areas_v3/bound/320500_full.json'
        boundary_path=self.root/'outputs'/'dashboard_iterations_20261014'/'suzhou_boundary.geojson'
        self.geometry=json.loads(boundary_path.read_text(encoding='utf-8'))
        with boundary_path.open('rb') as f:self.boundary_sha256=hashlib.file_digest(f,'sha256').hexdigest()
        self.test_delay = test_delay; self.fail_once = fail_once
        with self.connect() as c:
            self.total = c.execute('SELECT count(*) FROM model_source_snapshot').fetchone()[0]
            self.ranges = {s: dict(c.execute('SELECT min(dealDate) AS start,max(dealDate) AS end,count(*) AS n FROM predictions WHERE scheme=? AND model=? AND variant=? AND level=?', (s,'LightGBM','main','full')).fetchone()) for s in SCHEMES}
            self.districts = [r[0] for r in c.execute('SELECT DISTINCT district FROM model_source_snapshot ORDER BY district')]
            self.uses = [r[0] for r in c.execute('SELECT DISTINCT "use" FROM model_source_snapshot ORDER BY "use"')]
            self.names = {r['feature']:r['feature_zh'] for r in c.execute('SELECT feature,feature_zh FROM shap_global')}
        self.shap = {}
        for scheme in ('time', 'community'):
            with (self.out/'explanations'/f'{scheme}_shap_values.csv').open(encoding='utf-8-sig', newline='') as f:
                self.shap[scheme] = {int(r['raw_id']): {k:float(v) for k,v in r.items() if k != 'raw_id'} for r in csv.DictReader(f)}

    def connect(self):
        c = sqlite3.connect(self.db.resolve().as_uri()+'?mode=ro', uri=True)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA query_only=ON')
        return c

    def describe(self):
        return {'instance_id':hashlib.sha256(str(self.root).encode()).hexdigest(),'run_id':self.run,'fingerprint':self.fingerprint,'total':self.total,'database_sha256':self.database_sha256,'explanation_sha256':self.explanation_sha256,'schemes':SCHEMES,'models':MODELS,
                'geometry':self.geometry,'boundary_source':self.boundary_source,'boundary_sha256':self.boundary_sha256,'metrics':METRICS,'ranges':self.ranges,'districts':self.districts,'uses':self.uses,'definitions':DEFINITIONS}

    def normalize(self, raw):
        if not isinstance(raw, dict): raise ValueError('查询必须是对象')
        s = raw.get('scheme','time')
        if s not in SCHEMES: raise ValueError('无效测试划分')
        q = {'scheme':s,'model':raw.get('model','LightGBM'),'metric':raw.get('metric','mae_wan'),
             'start':raw.get('start',self.ranges[s]['start'][:7]),'end':raw.get('end',self.ranges[s]['end'][:7]),
             'district':raw.get('district',''),'use':raw.get('use',''),'min_n':int(raw.get('min_n',30)), 'fingerprint':self.fingerprint}
        for k in ('start','end'):
            try:
                if datetime.strptime(q[k],'%Y-%m').strftime('%Y-%m') != q[k]: raise ValueError()
            except (ValueError, TypeError): raise ValueError('月份格式应为YYYY-MM')
        if q['start'] > q['end'] or q['start'] < '2014-01' or q['end'] > '2026-12': raise ValueError('请检查起止月份（2014—2026）')
        if q['model'] not in MODELS or q['metric'] not in METRICS: raise ValueError('无效模型或指标')
        if q['district'] not in ['']+self.districts or q['use'] not in ['']+self.uses: raise ValueError('无效区县或用途')
        if not 2 <= q['min_n'] <= 10000: raise ValueError('最小样本量需为2—10000')
        operation=raw.get('operation','analysis')
        if operation not in ('analysis','map'):raise ValueError('无效操作')
        q['operation']=operation
        if operation=='map':
            display=raw.get('display_month') or None
            if display is not None:
                try:
                    if datetime.strptime(display,'%Y-%m').strftime('%Y-%m')!=display:raise ValueError()
                except (ValueError,TypeError):raise ValueError('地图月份无效')
                if not q['start']<=display<=q['end']:raise ValueError('地图月份超出已应用范围')
            q['display_month']=display
        return q

    def analyze(self, q, cancel, progress):
        if q.get('operation')=='map':
            from map_engine import analyze_map
            return analyze_map(self,q,cancel,progress)
        def checkpoint():
            if cancel.is_set(): raise Cancelled()
        if self.test_delay:
            if cancel.wait(self.test_delay): raise Cancelled()
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError('验收服务的一次性故障，请重试')
        progress('只读查询测试预测', .1)
        groups = defaultdict(list)
        sql = 'SELECT raw_id,model,district,dealDate,"use",price_wan,prediction_log,prediction_wan FROM predictions WHERE scheme=? AND variant=? AND level=? AND dealDate>=? AND dealDate<?'
        y,m = map(int,q['end'].split('-')); next_month=f'{y+1:04}-01-01' if m == 12 else f'{y:04}-{m+1:02}-01'
        args = [q['scheme'],'main','full',q['start']+'-01',next_month]
        if q['district']: sql += ' AND district=?'; args.append(q['district'])
        if q['use']: sql += ' AND "use"=?'; args.append(q['use'])
        with self.connect() as c:
            c.set_progress_handler(lambda: 1 if cancel.is_set() else 0, 5000)
            try:
                cur = c.execute(sql,args)
                while batch := cur.fetchmany(4096):
                    checkpoint()
                    for row in batch: groups[row['model']].append(dict(row))
            except sqlite3.OperationalError:
                checkpoint(); raise
            source_months = dict(c.execute('SELECT substr(dealDate,1,7),count(*) FROM predictions WHERE scheme=? AND model=? AND variant=? AND level=? GROUP BY substr(dealDate,1,7)',(q['scheme'],q['model'],'main','full')).fetchall())
        progress('重新计算筛选子样本的指标',.5)
        selected = groups[q['model']]
        comparison = [{'label':m,**measures(groups[m],q['min_n'])} for m in MODELS]
        bymonth, bydistrict = defaultdict(list), defaultdict(list)
        for r in selected:
            bymonth[r['dealDate'][:7]].append(r); bydistrict[r['district']].append(r)
        trend = []
        for month in months(q['start'],q['end']):
            checkpoint()
            stat = measures(bymonth[month],q['min_n'])
            if not source_months.get(month): stat['status']='source_absent'
            trend.append({'label':month,'source_n':source_months.get(month,0),**stat})
        monthly_comparison={}
        for month in months(q['start'],q['end']):
            checkpoint()
            monthly_comparison[month]=[{'label':model,**measures([r for r in groups[model] if r['dealDate'][:7]==month],q['min_n'])} for model in MODELS]
        districts = [{'label':d,**measures(bydistrict[d],q['min_n'])} for d in self.districts]
        checkpoint(); progress('整理解释样本与房源明细', .8)
        explanation = []; shap_n = 0
        values = self.shap.get(q['scheme'],{})
        shap_rows = [values[r['raw_id']] for r in selected if r['raw_id'] in values]
        shap_n = len(shap_rows)
        for k in self.names:
            explanation.append({'feature':k,'label':self.names[k],'n':shap_n,
                                'mean_abs_shap':statistics.fmean(abs(r[k]) for r in shap_rows) if shap_n >= max(50,q['min_n']) else None,
                                'status':'available' if shap_n >= max(50,q['min_n']) else ('insufficient' if shap_n else 'no_match')})
        explanation.sort(key=lambda x:x['mean_abs_shap'] or 0,reverse=True)
        worst = sorted(selected,key=lambda r:abs(r['prediction_wan']-r['price_wan']),reverse=True)[:50]
        records = [{k:r[k] for k in ('raw_id','district','dealDate','use','price_wan','prediction_wan')} | {'absolute_error_wan':abs(r['prediction_wan']-r['price_wan'])} for r in worst]
        bands = [(0,100,'<100万元'),(100,200,'100—200万元'),(200,400,'200—400万元'),(400,float('inf'),'≥400万元')]
        pricebands=[{'label':label,**measures([r for r in selected if lo<=r['price_wan']<hi],q['min_n'])} for lo,hi,label in bands]
        full_cohort=not q['district'] and not q['use'] and len(selected)==self.ranges[q['scheme']]['n']
        from prediction_plots import plotting_data
        plot=plotting_data(selected)
        bootstrap_rows=self.diagnostics['schemes'].get(q['scheme'],{}).get('comparisons',[]) if full_cohort else []
        return {'plot':plot,'monthly_comparison':monthly_comparison,'pricebands':pricebands,'bootstrap':bootstrap_rows,'bootstrap_limits':self.diagnostics['limits'],'query':q,'run_id':self.run,'fingerprint':self.fingerprint,'total':self.total,'database_sha256':self.database_sha256,'explanation_sha256':self.explanation_sha256,'sample':{'n':len(selected),'source_n':self.ranges[q['scheme']]['n'],'shap_n':shap_n},
                'comparison':comparison,'trend':trend,'districts':districts,'shap':explanation,'records':records,'summary':measures(selected,q['min_n']),
                'definitions':DEFINITIONS,'generated_at':datetime.now().astimezone().isoformat()}

    def record(self, raw_id, scheme):
        if scheme not in SCHEMES: raise ValueError('无效划分')
        with self.connect() as c:
            rows = [dict(r) for r in c.execute('SELECT model,price_wan,prediction_wan,prediction_log FROM predictions WHERE raw_id=? AND scheme=? AND level=? AND variant=?',(int(raw_id),scheme,'full','main'))]
            if not rows: raise ValueError('该原始行ID不属于此划分的主模型测试集')
            source = dict(c.execute('SELECT raw_id,houseCode,dealDate,district,"use",area,bedrooms,living_rooms,bathrooms,floor_position,total_floors,elevator_original,subway_original FROM model_source_snapshot WHERE raw_id=?',(int(raw_id),)).fetchone())
        contributions = self.shap.get(scheme,{}).get(int(raw_id))
        return {'source':source,'predictions':rows,'shap': [{'label':self.names[k],'value':v} for k,v in contributions.items()] if contributions else [],'scheme':scheme}
