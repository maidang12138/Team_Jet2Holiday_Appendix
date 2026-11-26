"""Isolate actual fitting in a cancellable Python worker; do not alter original DB."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import hashlib,json,math,subprocess,sys,time,threading,sqlite3,re
from pathlib import Path
from adapter import Cancelled

class RangeAdapter:
    def __init__(self,adapter):
        self.adapter=adapter;self.root=adapter.root;self.lock=threading.Lock()
        self.script=self.root/'scripts'/'interval_experiment.py'
        self.code_sha256=hashlib.sha256(self.script.read_bytes()+(self.root/'scripts'/'experiment_v3.py').read_bytes()).hexdigest()
    def load_result(self,path):
        result=json.loads(path.read_text(encoding='utf-8'))
        # Resolve artifact locations from this installation, including copied offline bundles.
        result['artifacts']={key:str(path.parent if key=='directory' else path.parent/Path(value).name) for key,value in result['artifacts'].items()}
        return result
    def normalize(self,raw):
        if not isinstance(raw,dict):raise ValueError('区间查询必须是对象')
        if set(raw)-{'scheme','price_min','price_max','database_sha256','code_sha256'}:raise ValueError('区间建模只接受划分和总价上下限；不使用左侧原模型筛选')
        scheme=raw.get('scheme','time')
        if scheme not in ('time','community'):raise ValueError('区间建模支持时间测试或未见小区测试')
        try:
            lower=float(raw.get('price_min',0));upper=None if raw.get('price_max') in (None,'') else float(raw['price_max'])
        except (TypeError,ValueError):raise ValueError('总价请输入万元数值')
        if not math.isfinite(lower) or lower<0 or lower>1e8:raise ValueError('最低总价应为0至1亿万元内的有限数值')
        if upper is not None and (not math.isfinite(upper) or upper<=lower or upper>1e8):raise ValueError('最高总价需大于最低总价；留空表示不限')
        return {'scheme':scheme,'price_min':lower,'price_max':upper,'database_sha256':self.adapter.database_sha256,'code_sha256':self.code_sha256}
    def analyze(self,q,cancel,progress):
        key=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()
        out=self.root/'outputs'/'price_range_models'/key
        progress('等待区间训练资源',.01)
        while not self.lock.acquire(timeout=.25):
            if cancel.is_set():raise Cancelled()
        process=None
        try:
            if cancel.is_set():raise Cancelled()
            if (out/'result.json').exists():
                result=self.load_result(out/'result.json')
                if result['query']==q:return result
            out.mkdir(parents=True,exist_ok=True)
            (out/'query.json').write_text(json.dumps(q,ensure_ascii=False),encoding='utf-8')
            # A previous cancelled attempt can leave progress/error files. They are not results.
            for name in ('error.json','progress.json'):
                if (out/name).exists():(out/name).unlink()
            with (out/'execution.log').open('w',encoding='utf-8') as log:
                process=subprocess.Popen([sys.executable,'-X','utf8','-B','-u',str(self.script),'--root',str(self.root),'--out',str(out),'--query',str(out/'query.json')],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                while process.poll() is None:
                    if cancel.wait(.3):
                        process.kill();process.wait();raise Cancelled()
                    try:
                        p=json.loads((out/'progress.json').read_text(encoding='utf-8'));progress(p['stage'],p['progress'])
                    except (FileNotFoundError,PermissionError,json.JSONDecodeError):pass
            if cancel.is_set():raise Cancelled()
            if process.returncode:
                error=out/'error.json'
                raise ValueError(json.loads(error.read_text(encoding='utf-8'))['error'] if error.exists() else '训练进程失败，详见区间输出目录execution.log')
            result=self.load_result(out/'result.json')
            assert result['query']==q
            return result
        finally:
            if process is not None and process.poll() is None:process.kill();process.wait()
            self.lock.release()
    def saved(self,raw):
        q=self.normalize(raw);key=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()
        path=self.root/'outputs'/'price_range_models'/key/'result.json'
        if not path.exists():return {'status':'missing','query':q}
        result=self.load_result(path)
        if result['query']!=q:raise ValueError('已保存结果版本不匹配')
        return {'status':'ready','result':result}
    def plot(self,run_id,kind='interval'):
        if not re.fullmatch(r'[0-9a-f]{64}',run_id) or kind not in ('interval','baseline'):raise ValueError('无效区间图查询')
        path=self.root/'outputs'/'price_range_models'/run_id
        result=self.load_result(path/'result.json')
        if result['query']!=self.normalize(result['query']):raise ValueError('区间模型版本已变化，请重新训练')
        column='interval_prediction_wan' if kind=='interval' else 'baseline_prediction_wan'
        with sqlite3.connect((path/'interval.db').resolve().as_uri()+'?mode=ro',uri=True) as c:
            c.row_factory=sqlite3.Row
            rows=[dict(r) for r in c.execute('SELECT raw_id,district,dealDate,price_wan,'+column+' AS prediction_wan FROM test_predictions')]
        from prediction_plots import plotting_data
        return {**plotting_data(rows),'query':result['query'],'run_id':run_id,'prediction_kind':kind,'database_sha256':self.adapter.database_sha256}
