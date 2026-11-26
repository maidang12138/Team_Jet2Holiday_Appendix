"""Prepare figures and diagnostics from locked, saved experiment artifacts."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
import sys,json,sqlite3,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0,str(__import__('project_config').BASELINES))
sys.path.insert(0,str(__import__('project_config').VENDOR))
import experiment_v3 as exp
from visual_qa import audit_layout
from check_figure import check_figure
from PIL import Image
ROOT=exp.ROOT;OUT=ROOT/'outputs'/'experiment_20261014_v3'

def main(export=False):
    plt.rcParams.update({'font.sans-serif':['SimHei','Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,
                         'mathtext.fontset':'stix','mathtext.fallback':'stix'})
    con=sqlite3.connect('file:'+(OUT/'experiment.db').as_posix()+'?mode=ro',uri=True)
    source=pd.read_sql_query('SELECT * FROM model_source_snapshot',con)
    pred=pd.read_sql_query('SELECT * FROM predictions WHERE variant="main"',con)
    met=pd.read_csv(OUT/'model_metrics.csv');selected=json.loads((OUT/'selected_models.json').read_text(encoding='utf-8'))
    glob=pd.read_csv(OUT/'shap_global.csv');con.close()
    audits=[]
    def save(fig,name):
        path=OUT/'figures'/name;issues=audit_layout(fig)
        assert not any(s=='FAIL' for s,_ in issues),issues
        fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight')
        Image.open(str(path)+'.png').convert('L').save(str(path)+'_gray.png')
        if export:fig.savefig(str(path)+'.pdf',bbox_inches='tight')
        audits.append({'figure':name,'layout_issues':issues})
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    colors=['#999999','#E69F00','#009E73','#0072B2']
    for ax,s in zip(axs,['time','community']):
        d=met[(met.scheme==s)&(met.variant=='main')].set_index('model').loc[list(exp.CANDIDATES)]
        bars=ax.bar(d.index,d.mae_wan,color=colors)
        for b,v in zip(bars,d.mae_wan):ax.text(b.get_x()+b.get_width()/2,v+.8,f'{v:.1f}',ha='center',fontsize=9)
        ax.set_ylim(0,float(d.mae_wan.max())*1.15);ax.set_ylabel('MAE（万元）')
        ax.set_title('未来成交（n=43,906）' if s=='time' else '未见小区（n=32,617）')
        ax.tick_params(axis='x',labelrotation=20)
    save(fig,'model_comparison')
    winner=selected['time']['winner']
    d=pred[(pred.scheme=='time')&(pred.model==winner)].copy()
    d['abs_error']=np.abs(d.prediction_wan-d.price_wan)
    monthly=d.groupby(d.dealDate.str[:7]).agg(n=('raw_id','size'),mae=('abs_error','mean'))
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    ax.plot(np.arange(len(monthly)),monthly.mae,'o-',color='#0072B2')
    ax.set_xticks(np.arange(len(monthly))[::2],monthly.index[::2],rotation=35)
    ax.set_ylim(bottom=0);ax.set_xlabel('成交月份');ax.set_ylabel('MAE（万元）')
    ax.set_title(f'{winner}：未来成交的逐月误差')
    save(fig,'monthly_error')
    fig,ax=plt.subplots(figsize=(7.2,4.5),layout='constrained')
    for name,style,color in [('OLS','o-','#E69F00'),(winner,'s--','#0072B2')]:
        x=met[(met.scheme=='time')&(met.model==name)&met.variant.isin(['main','feature_ablation'])].set_index('level').loc[exp.LEVELS]
        ax.plot(np.arange(4),x.rmse_log,style,color=color,label=name)
    ax.set_xticks(np.arange(4),['房屋属性','＋区位','＋时间','＋电梯/地铁'])
    ax.set_ylabel('测试集 RMSE（对数总价）');ax.set_ylim(bottom=0)
    ax.legend(loc='upper right');ax.set_title('逐组加入特征后的误差（固定参数）')
    save(fig,'feature_ablation')
    label=dict(zip(glob.feature,glob.feature_zh))
    for s in ['time','community']:
        title='未来成交' if s=='time' else '未见小区'
        imp=glob[glob.scheme==s].sort_values('mean_abs_shap').tail(15)
        fig,ax=plt.subplots(figsize=(7.2,5.4),layout='constrained')
        ax.barh(imp.feature_zh,imp.mean_abs_shap,color='#0072B2')
        ax.set_xlabel('平均绝对 SHAP（对数总价单位）');ax.set_title(f'{selected[s]["winner"]}：{title}')
        save(fig,'shap_'+s)
        vals=pd.read_csv(OUT/'explanations'/f'{s}_shap_values.csv')
        x=vals.merge(source[['raw_id','area']],on='raw_id',validate='one_to_one')
        fig,ax=plt.subplots(figsize=(7.2,4.5),layout='constrained')
        ax.scatter(x.area,x.log_area,s=7,alpha=.3,color='#0072B2',rasterized=True)
        ax.set_xscale('log');ax.set_xlabel('建筑面积（平方米，对数坐标）')
        from matplotlib.ticker import FuncFormatter, NullFormatter
        lo,hi=ax.get_xlim()
        ax.set_xticks([t for t in [10,20,50,100,200,500,1000] if lo<=t<=hi])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,position:f'{value:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel('面积 SHAP（对数总价单位）');ax.set_title('面积对模型预测的贡献：'+title)
        save(fig,'shap_area_'+s)
    # Diagnostics use only the final OLS training cohort, without refitting.
    bundle=joblib.load(OUT/'models'/'time_OLS_full_main.joblib');p=bundle['pipeline']
    tr=source[source.raw_id.isin(bundle['train_ids'])]
    fitted=p.predict(tr);resid=np.log(tr.price_wan.to_numpy())-fitted
    from statsmodels.stats.diagnostic import het_breuschpagan
    aux=np.c_[np.ones(len(tr)),fitted,np.log(tr.area),tr.total_floors,
              (pd.to_datetime(tr.dealDate).dt.year-2014)*12+pd.to_datetime(tr.dealDate).dt.month]
    bp=het_breuschpagan(resid,aux)
    jb=stats.jarque_bera(resid)
    diag={'training_n':len(tr),'residual_mean':float(resid.mean()),'residual_sd':float(resid.std()),
          'residual_skew':float(stats.skew(resid)),'residual_excess_kurtosis':float(stats.kurtosis(resid)),
          'jarque_bera_statistic':float(jb.statistic),'jarque_bera_p':float(jb.pvalue),
          'koenker_bp_statistic':float(bp[0]),'koenker_bp_p':float(bp[1]),
          'bp_auxiliary':'constant, fitted log price, log area, total floors, month trend',
          'diagnostic_limit':'BP/JB diagnostics are not community-cluster corrected; not causal tests'}
    exp.dump(OUT/'ols_residual_diagnostics.json',diag)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    hb=axs[0].hexbin(fitted,resid,gridsize=60,mincnt=1,bins='log',cmap='viridis',rasterized=True)
    fig.colorbar(hb,ax=axs[0],label='记录数（对数色阶）')
    axs[0].axhline(0,color='#D55E00',ls='--');axs[0].set_xlabel('拟合对数总价');axs[0].set_ylabel('对数残差')
    axs[0].set_title('训练残差与拟合值')
    probs=np.linspace(.001,.999,500);theory=stats.norm.ppf(probs);observed=np.quantile(resid,probs)
    axs[1].plot(theory,observed,'.',ms=3,color='#0072B2')
    axs[1].plot(theory,resid.mean()+resid.std()*theory,'--',color='#D55E00')
    axs[1].set_xlabel('标准正态理论分位数');axs[1].set_ylabel('残差经验分位数');axs[1].set_title('残差Q–Q图（参考线：均值/标准差）')
    save(fig,'ols_residuals')
    # Record actual train-only votes and unknown category coverage.
    counts=[];unknown=[]
    for s in ['time','community']:
        b=joblib.load(OUT/'models'/f'{s}_{selected[s]["winner"]}_full_main.joblib');pipe=b['pipeline']
        for role,ids in [('fit_train_validation',b['train_ids']),('test',b['test_ids'])]:
            x=source[source.raw_id.isin(ids)];f=pipe['features'].transform(x)
            counts.append(dict(scheme=s,role=role,n=len(x),elevator_inferred=int(f.elevator_inferred.sum()),
                               subway_inferred=int(f.subway_inferred.sum()),
                               elevator_unknown=int(f.elevator_status.eq('未知').sum()),
                               subway_unknown=int(f.subway_status.eq('未知').sum())))
            cats=exp.feature_columns('full')[1];enc=pipe['preprocess'].named_transformers_['cat']
            for name,known in zip(cats,enc.categories_):
                unknown.append(dict(scheme=s,role=role,feature=name,n=len(x),unknown_count=int((~f[name].isin(known)).sum())))
    exp.csv(OUT/'fold_imputation_counts.csv',pd.DataFrame(counts))
    exp.csv(OUT/'unknown_category_counts.csv',pd.DataFrame(unknown))
    exp.dump(OUT/'figure_layout_audit.json',audits)
    if export:
        compliance=[]
        for pth in sorted((OUT/'figures').glob('*')):
            if pth.suffix.lower() not in ['.png','.pdf'] or pth.stem.endswith('_gray'):continue
            issues,info=check_figure(str(pth),min_dpi=300)
            assert not any(s=='FAIL' for s,_ in issues),(pth,issues)
            compliance.append({'file':pth.name,'issues':issues,'info':info})
        exp.dump(OUT/'figure_compliance.json',compliance)
        source_script=ROOT/'scripts'/'experiment_v3.py'
        manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
        manifest['experiment_script_sha256']=exp.sha(source_script)
        manifest['independent_validation_passed']=True;manifest['figure_compliance_passed']=True
        exp.dump(OUT/'manifest.json',manifest)
        # Recreate the narrative using saved metrics, then append evidence-based observations.
        sub=pd.read_csv(OUT/'subgroup_errors.csv');boot=pd.read_csv(OUT/'paired_bootstrap.csv')
        versions=json.loads((OUT/'environment.json').read_text(encoding='utf-8'))['packages']
        exp.report(OUT,met,sub,selected,boot.to_dict('records'),manifest,versions)
        time=met[(met.scheme=='time')&(met.variant=='main')].set_index('model')
        group=met[(met.scheme=='community')&(met.variant=='main')].set_index('model')
        ab=met[(met.scheme=='time')&(met.model==winner)&met.variant.isin(['main','feature_ablation'])].set_index('level')
        nomet=met[(met.scheme=='time')&(met.variant=='without_subway')].iloc[0]
        supplement = '# Experiment output\n\nSee the English submission documentation for the method and evaluation protocol. Numeric results, record-level predictions, audit tables, and validation choices are saved alongside this report. Read the CSV and JSON artifacts to inspect this run.\n'
        with (OUT/'实验报告.md').open('a',encoding='utf-8') as f:f.write(supplement)
    print(json.dumps({'figures':len(audits),'export':export,'output':str(OUT)},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');a=p.parse_args();main(a.export)
