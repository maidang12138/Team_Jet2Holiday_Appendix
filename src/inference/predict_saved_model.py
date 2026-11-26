"""Read-only predictions for retained rows using an already fitted model.

PowerShell example:
 python predict_saved_model.py --model .../time_LightGBM_full_main.joblib --raw-id 2 3
"""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import argparse,sqlite3,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import experiment_v3  # registers the fitted feature transform's class

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True,type=Path)
    parser.add_argument('--raw-id',required=True,nargs='+',type=int)
    args=parser.parse_args()
    bundle=joblib.load(args.model)
    db=experiment_v3.ROOT/'database'/'housing.db'
    with sqlite3.connect('file:'+db.as_posix()+'?mode=ro',uri=True) as c:
        x=pd.read_sql_query('SELECT * FROM clean_transactions WHERE raw_id IN ('+
                            ','.join('?' for _ in args.raw_id)+')',c,params=args.raw_id)
    if len(x)!=len(set(args.raw_id)):raise ValueError('Some requested raw_id values are absent')
    prediction=bundle['pipeline'].predict(x)
    result=pd.DataFrame({'raw_id':x.raw_id,'prediction_log':prediction,
                         'prediction_wan':np.exp(prediction)*bundle['smearing']})
    print(result.to_json(orient='records',force_ascii=False,indent=2))
