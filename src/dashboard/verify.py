"""Focused checks for the dashboard adapter and task ownership."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import hashlib
import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from adapter import HousingAdapter, measures, Cancelled
from jobs import JobManager

def main():
    root=Path(__file__).resolve().parent.parent
    a=HousingAdapter(root)
    before=a.database_sha256; checks=[]
    # Small independently calculable example: currency errors 1, -2.
    toy=[{'price_wan':10.,'prediction_wan':11.,'prediction_log':math.log(10.)},
         {'price_wan':20.,'prediction_wan':18.,'prediction_log':math.log(20.)}]
    m=measures(toy,2)
    assert m['mae_wan']==1.5 and abs(m['rmse_wan']-math.sqrt(2.5))<1e-12 and m['r2_log']==1
    assert measures(toy,3)['mae_wan'] is None
    checks.append('manual_metrics_and_low_n')
    for scheme in a.ranges:
        q=a.normalize({'scheme':scheme})
        r=a.analyze(q,threading.Event(),lambda *args:None)
        with a.connect() as c:
            for row in r['comparison']:
                saved=c.execute('SELECT * FROM metrics WHERE scheme=? AND model=? AND variant=? AND level=?',(scheme,row['label'],'main','full')).fetchone()
                assert row['n']==saved['n']
                for metric in ('mae_wan','rmse_wan','r2_log','rmse_log'):
                    assert abs(row[metric]-saved[metric])<1e-9,(scheme,metric)
        if scheme!='random_reference':
            with a.connect() as c:
                for row in r['shap']:
                    saved=c.execute('SELECT mean_abs_shap FROM shap_global WHERE scheme=? AND feature=?',(scheme,row['feature'])).fetchone()[0]
                    assert abs(saved-row['mean_abs_shap'])<1e-10
        assert len(r['records'])==50
        assert len(a.record(r['records'][0]['raw_id'],scheme)['predictions'])==4
        checks.append(scheme+'_matches_persisted_metrics_and_SHAP')
    filtered=a.analyze(a.normalize({'district':'吴中区','use':'普通住宅','start':'2025-03','end':'2025-03'}),threading.Event(),lambda *args:None)
    with a.connect() as c:
        rows=c.execute('SELECT price_wan,prediction_wan FROM predictions WHERE scheme=? AND model=? AND variant=? AND level=? AND district=? AND "use"=? AND dealDate>=? AND dealDate<?',('time','LightGBM','main','full','吴中区','普通住宅','2025-03-01','2025-04-01')).fetchall()
    manual=sum(abs(y-p) for y,p in rows)/len(rows)
    assert abs(filtered['summary']['mae_wan']-manual)<1e-9
    empty=a.analyze(a.normalize({'start':'2014-01','end':'2014-02'}),threading.Event(),lambda *args:None)
    assert empty['sample']['n']==0 and all(r['status']=='source_absent' for r in empty['trend'])
    assert all(r['mae_wan'] is None for r in empty['comparison'])
    try:a.normalize({'district':"' OR 1=1 --"})
    except ValueError:pass
    else:raise AssertionError('invalid_filter_accepted')
    with a.connect() as c:
        try:c.execute('CREATE TABLE dashboard_should_not_write(x)')
        except sqlite3.OperationalError:pass
        else:raise AssertionError('readonly_not_enforced')
    checks.append('filtered_manual_SQL_empty_null_invalid_filter_readonly')
    class Fixture:
        def normalize(self,q):return q
        def analyze(self,q,cancel,progress):
            if cancel.wait(.2):raise Cancelled()
            if q.get('fail'):raise RuntimeError('fixture_failure')
            return q
    manager=JobManager(Fixture())
    try:
        first=manager.start({'id':1});second=manager.start({'id':1})
        manager.cancel(first['token']);time.sleep(.3)
        assert manager.poll(second['token'])['status']=='ready'
        third=manager.start({'id':2});manager.cancel(third['token']);time.sleep(.3)
        assert any(j['status']=='cancelled' for j in manager.jobs.values())
        error=manager.start({'id':3,'fail':True});time.sleep(.3);assert manager.poll(error['token'])['status']=='error'
        retry=manager.start({'id':3,'fail':True},True);assert retry['status']!='error'
    finally:manager.close()
    checks.append('shared_subscriber_cancel_last_cancel_error_retry')
    with a.db.open('rb') as f:after=hashlib.file_digest(f,'sha256').hexdigest()
    assert before==after
    return {'status':'passed','checks':checks,'database_sha256':after,'rows':a.total}
if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False,indent=2))
