"""Single-property historical scenario inference using the frozen full time model."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import hashlib,json,math,sys,threading,warnings
from datetime import date
from pathlib import Path

class PropertyEstimator:
    def __init__(self,adapter):
        self.adapter=adapter;self.root=adapter.root;self.lock=threading.Lock();self.bundle=None
        self.catalog=json.loads((self.root/'outputs/property_estimator/catalog.json').read_text(encoding='utf-8'))
        if self.catalog['database_sha256']!=adapter.database_sha256:raise ValueError('估价目录与数据库不匹配')
        self.communities={x['key']:x for x in self.catalog['communities']}
    def describe(self):
        return self.catalog
    def load(self):
        if self.bundle is None:
            sys.path.insert(0,str(self.root/'scripts'))
            import experiment_v3,joblib
            path=self.adapter.out/'models/time_LightGBM_full_main.joblib'
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=self.catalog['model_sha256']:raise ValueError('估价模型校验失败')
            self.bundle=joblib.load(path)
        return self.bundle
    def predict(self,q):
        if not isinstance(q,dict):raise ValueError('请提交房屋属性')
        allowed={'area','bedrooms','living_rooms','bathrooms','total_floors','inside_area_m2','district','community_id','Lat','Lng','dealDate','floor_position','Building type','use','renovation','structure','Ownership','elevator_original','subway_original'}
        if set(q)-allowed:raise ValueError('含不支持的属性；房龄未进入现有模型，不接受房龄输入')
        def num(k,low,high,integer=False,optional=False):
            v=q.get(k)
            if optional and v in (None,''):return None
            if isinstance(v,bool):raise ValueError(k+'须为数值')
            try:v=float(v)
            except (TypeError,ValueError):raise ValueError(k+'请输入有效数值')
            if not math.isfinite(v) or not low<=v<=high or (integer and not v.is_integer()):raise ValueError(k+f'须在{low}至{high}之间'+('，且为整数' if integer else ''))
            return int(v) if integer else v
        row={'raw_id':-1,'area':num('area',1,10000),'bedrooms':num('bedrooms',0,30,True),'living_rooms':num('living_rooms',0,30,True),'bathrooms':num('bathrooms',0,30,True),'total_floors':num('total_floors',1,200,True),'inside_area_m2':num('inside_area_m2',.01,10000,optional=True),'bathrooms_missing_assumed_zero':0}
        if row['inside_area_m2'] is not None and row['inside_area_m2']>row['area']:raise ValueError('套内面积不能大于建筑面积')
        for k,values in self.catalog['categories'].items():
            value=q.get(k)
            if value not in values:raise ValueError('请选择有效的'+k)
            row[k]=value if value!='缺失' else None
        try:dt=date.fromisoformat(str(q.get('dealDate','')))
        except ValueError:raise ValueError('参考日期无效')
        if not date.fromisoformat(self.catalog['date_min'])<=dt<=date.fromisoformat(self.catalog['date_max']):raise ValueError('参考日期需在已有成交样本日期范围内；当前模型不能验证此范围以外的市场价格')
        row['dealDate']=dt.isoformat();cid=str(q.get('community_id') or '')
        notes=[]
        if cid:
            if cid not in self.communities:raise ValueError('小区未在历史训练目录中；请选择目录小区或手动填写经纬度')
            c=self.communities[cid]
            if c['district']!=row['district']:raise ValueError('所选小区与地区不一致')
            row.update(community_id=c['id'],Lat=c['lat'],Lng=c['lng']);location=f"{c['name']} · 使用训练记录经纬度中位数"
            notes.append('小区位置取训练样本中位数；电梯和地铁仍遵循训练时学习的小区补值规则。')
        else:
            row.update(community_id=None,Lat=num('Lat',30,33),Lng=num('Lng',119,122));location='用户填写的经纬度；不采用已知小区投票'
            notes.append('手动坐标需与原数据坐标口径一致；原坐标系未注明，坐标不做转换。')
        e=q.get('elevator_original')
        if e not in ('有','无',None,''):raise ValueError('电梯状态无效')
        s=q.get('subway_original')
        if s not in ('有证据','未知'):raise ValueError('地铁状态无效')
        row.update(elevator_original=e or None,subway_original=1 if s=='有证据' else None)
        if row['inside_area_m2'] is None:notes.append('套内面积未填，其比例使用冻结模型的训练中位数补值。')
        notes+=['建成年份249,902笔全部缺失；“未满两年”不能作为建筑房龄。房龄未作为输入，不影响本次预测。','这是历史模型的情景估值，非当前市场评估价或成交承诺。模型最终拟合截至2024年末，未随日历更新。','全量时间测试MAE约29.52万元；这是总体平均误差，不是这套房的误差或置信区间。']
        with self.lock:
            b=self.load()
            import pandas as pd,numpy as np
            frame=pd.DataFrame([row]);frame['inside_area_m2']=pd.to_numeric(frame['inside_area_m2'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning);lp=float(b['pipeline'].predict(frame)[0])
            estimate=float(np.exp(lp)*b['smearing'])
            features=b['pipeline']['features'].transform(frame).iloc[0]
            features={k:(None if pd.isna(v) else v.item() if hasattr(v,'item') else v) for k,v in features.items()}
        if not math.isfinite(estimate) or estimate<=0:raise ValueError('输入导致无效估值，请检查属性')
        return {'prediction_wan':estimate,'unit_price_yuan':estimate*10000/row['area'],'prediction_log':lp,'smearing':b['smearing'],'inputs':row,'features':features,'semantic_feature_n':len(features),'location_note':location,'notes':notes,'model':'全量 LightGBM · 后续成交划分','model_sha256':self.catalog['model_sha256'],'training_end':'2024-12-31','reference_date':row['dealDate'],'scope':'独立房屋属性预测，不受左侧筛选或真实房价区间控制。'}
