/* v2: readable SVGs at their actual container width; statistics remain adapter-owned. */
(() => {
  const NS='http://www.w3.org/2000/svg',FONT='"Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif';
  const color={ink:'#203947',muted:'#53616b',grid:'#dbe4e9',axis:'#83959f',signal:'#076b62',blue:'#23699a',orange:'#b05d00',white:'#ffffff'};
  const models={OLS:'#647681',Ridge:'#5964a2',XGBoost:'#b05d00',LightGBM:'#076b62'};
  const sizes=new Map();let serial=0;
  const f=(x,d=2)=>x==null?'—':Number(x).toLocaleString('zh-CN',{maximumFractionDigits:d}).replace(/^-/,'−');
  const metricLabel=m=>({mae_wan:'平均绝对误差 MAE（万元）',rmse_wan:'均方根误差 RMSE（万元）',r2_log:'决定系数 R²（对数总价）',rmse_log:'均方根误差（对数总价）',mean_abs_shap:'平均绝对 SHAP（ln万元）',bias_wan:'平均偏差：预测−真实（万元）',overestimate_rate:'高估记录占比（%）'}[m]||m);
  function el(parent,tag,attrs={},text){const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;parent.append(n);return n;}
  function text(p,x,y,value,attrs={}){return el(p,'text',{x,y,fill:color.ink,'font-size':14,...attrs},value);}
  function base(w,h,label){const s=document.createElementNS(NS,'svg');s.setAttribute('viewBox',`0 0 ${w} ${h}`);s.setAttribute('width',w);s.setAttribute('height',h);s.setAttribute('role','img');s.setAttribute('aria-label',label);s.setAttribute('data-v2-chart','true');s.setAttribute('font-family',FONT);s.setAttribute('font-variant-numeric','tabular-nums');el(s,'title',{},label);el(s,'rect',{width:w,height:h,fill:color.white});return s;}
  function width(id='chartHost'){return Math.max(300,Math.min(1120,sizes.get(id)||880));}
  function ticks(lo,hi,count=4){if(!Number.isFinite(lo)||!Number.isFinite(hi))return [0,1];if(lo===hi)hi=lo+1;const step0=(hi-lo)/count,p=10**Math.floor(Math.log10(step0)),q=step0/p,step=(q>5?10:q>2.5?5:q>2?2.5:q>1?2:1)*p;const values=[];for(let v=Math.ceil(lo/step)*step;v<=hi+step*1e-7;v+=step)values.push(Math.abs(v)<step*1e-8?0:v);if(values.length<2)return lo<0&&hi>0?[lo,0,hi]:[lo,hi];return values;}
  function precision(metric){return ['mean_abs_shap','r2_log','rmse_log'].includes(metric)?3:2;}
  function wrapped(p,str,x,y,maxChars=22,attrs={}){const chars=[...String(str)];for(let i=0;i<chars.length;i+=maxChars)text(p,x,y+Math.floor(i/maxChars)*20,chars.slice(i,i+maxChars).join(''),attrs);return Math.ceil(chars.length/maxChars)*20;}
  function focusMark(mark,label){mark.setAttribute('tabindex','0');mark.setAttribute('aria-label',label);el(mark,'title',{},label);mark.addEventListener('focus',()=>mark.setAttribute('stroke',color.ink));mark.addEventListener('blur',()=>mark.removeAttribute('stroke'));}
  function bars(input,metric,domain,options={}){
    let rows=[...input];if(options.sort)rows.sort((a,b)=>metric==='r2_log'?(a[metric]??Infinity)-(b[metric]??Infinity):(b[metric]??-Infinity)-(a[metric]??-Infinity));
    const w=options.width||width(),n=rows.length,compact=w<580,rowH=compact?60:48,left=compact?108:184,right=compact?76:108,top=48,bottom=top+n*rowH,h=bottom+80;
    const s=base(w,h,options.label||metricLabel(metric));let values=rows.filter(r=>r[metric]!=null).map(r=>r[metric]);let lo=Math.min(0,...values),hi=Math.max(0,...values);if(domain)[lo,hi]=domain;if(lo===hi)hi=lo+1;const x=v=>left+(w-left-right)*(v-lo)/(hi-lo);
    text(s,12,24,options.rowLabel||'分组',{'font-size':13,fill:color.muted});text(s,w-12,24,'指标值 / 样本数',{'text-anchor':'end','font-size':13,fill:color.muted});
    for(const v of ticks(lo,hi,compact?3:5)){el(s,'line',{x1:x(v),x2:x(v),y1:36,y2:bottom,stroke:color.grid});text(s,x(v),bottom+24,f(v,precision(metric)),{'text-anchor':'middle','font-size':13,fill:color.muted});}
    el(s,'line',{x1:x(0),x2:x(0),y1:36,y2:bottom,stroke:color.axis});
    rows.forEach((r,i)=>{const y=top+i*rowH+14,label=String(r.label),value=r[metric];
      wrapped(s,label,12,y-(label.length>(compact?7:13)?7:0),compact?7:13,{'font-size':14});
      if(value!=null){const xx=x(value),bar=el(s,'rect',{x:Math.min(x(0),xx),y:y-11,width:Math.abs(xx-x(0)),height:21,rx:2,fill:models[label]||color.blue});focusMark(bar,`${label}，${metricLabel(metric)} ${f(value,precision(metric))}，样本${r.n}笔`);text(s,w-12,y+3,f(value,precision(metric)),{'text-anchor':'end','font-size':15,'font-weight':600});}
      else text(s,left+6,y+4,r.status==='source_absent'?'源数据无记录':'不足样本门槛',{'font-size':12,fill:color.muted});
      text(s,w-12,y+22,'n = '+f(r.n,0),{'text-anchor':'end','font-size':12,fill:color.muted});
    });
    text(s,(left+w-right)/2,bottom+55,metricLabel(metric),{'text-anchor':'middle','font-size':compact?12:14});return s;
  }
  function trend(rows,metric){
    const w=width(),small=w<600,left=small?66:82,right=28,top=30,plotH=small?200:270,bottom=top+plotH,h=bottom+150,s=base(w,h,metricLabel(metric)+'随成交月份变化，附同月样本数');
    const valid=rows.filter(r=>r[metric]!=null).map(r=>r[metric]);let lo=Math.min(0,...valid),hi=Math.max(0,...valid);if(lo===hi)hi=lo+1;
    const x=i=>left+(w-left-right)*i/Math.max(1,rows.length-1),y=v=>bottom-(v-lo)/(hi-lo)*plotH;
    for(const v of ticks(lo,hi,4)){el(s,'line',{x1:left,x2:w-right,y1:y(v),y2:y(v),stroke:color.grid});text(s,left-10,y(v)+5,f(v,precision(metric)),{'text-anchor':'end','font-size':13,fill:color.muted});}
    text(s,left,18,metricLabel(metric),{'font-size':small?12:14});
    let prev=null;const labelEvery=Math.max(1,Math.ceil(rows.length/(small?4:8)));
    rows.forEach((r,i)=>{if(r[metric]!=null){if(prev)el(s,'line',{x1:x(prev.i),y1:y(prev.v),x2:x(i),y2:y(r[metric]),stroke:color.signal,'stroke-width':2.3});const p=el(s,'circle',{cx:x(i),cy:y(r[metric]),r:4.3,fill:color.signal,stroke:color.white,'stroke-width':1.4});focusMark(p,`${r.label}，${metricLabel(metric)} ${f(r[metric],precision(metric))}，${r.n}笔`);prev={i,v:r[metric]};}else{prev=null;el(s,'line',{x1:x(i)-4,x2:x(i)+4,y1:bottom-4,y2:bottom+4,stroke:color.muted});el(s,'line',{x1:x(i)-4,x2:x(i)+4,y1:bottom+4,y2:bottom-4,stroke:color.muted});}
      if(i%labelEvery===0||i===rows.length-1)text(s,x(i),bottom+26,small?r.label.slice(2):r.label,{'font-size':13,'text-anchor':i===0?'start':i===rows.length-1?'end':'middle',fill:color.muted});});
    const maxN=Math.max(1,...rows.map(r=>r.n)),countTop=bottom+65;const bw=Math.min(26,(w-left-right)/Math.max(1,rows.length)*.62);
    text(s,12,countTop+12,'样本数 n',{'font-size':12,fill:color.muted});rows.forEach((r,i)=>{const bh=32*r.n/maxN;const bar=el(s,'rect',{x:x(i)-bw/2,y:countTop+32-bh,width:bw,height:bh,fill:'#9fbec8'});el(bar,'title',{},`${r.label}：${r.n}笔`);});
    text(s,12,h-15,'缺口不连线；样本条使用独立尺度。',{'font-size':12,fill:color.muted});return s;
  }
  function intervals(rows){
    const w=width(),small=w<650,left=small?24:205,right=small?24:250,top=small?78:60,rowH=small?106:76,bottom=top+rows.length*rowH,h=bottom+70,s=base(w,h,'LightGBM减对照模型的MAE差异及BCa95%区间');
    let lo=Math.min(0,...rows.map(r=>r.ci_low)),hi=Math.max(0,...rows.map(r=>r.ci_high));const pad=(hi-lo||1)*.06;lo-=pad;hi+=pad;const x=v=>left+(w-left-right)*(v-lo)/(hi-lo);
    text(s,small?24:left,24,'负值：LightGBM的平均绝对误差更低',{'font-size':small?12:14,fill:color.muted});
    for(const v of ticks(lo,hi,small?3:5)){el(s,'line',{x1:x(v),x2:x(v),y1:40,y2:bottom-14,stroke:color.grid});text(s,x(v),bottom+18,f(v),{'font-size':13,'text-anchor':'middle',fill:color.muted});}
    el(s,'line',{x1:x(0),x2:x(0),y1:40,y2:bottom-14,stroke:color.axis,'stroke-dasharray':'5 4','stroke-width':1.5});
    rows.forEach((r,i)=>{const y=top+i*rowH;const label=`${r.label}：差异 ${f(r.difference_mae_wan)}，95%区间[${f(r.ci_low)}, ${f(r.ci_high)}]万元`;text(s,small?24:12,small?y-22:y+5,r.label,{'font-size':14});const bar=el(s,'line',{x1:x(r.ci_low),x2:x(r.ci_high),y1:y,y2:y,stroke:color.signal,'stroke-width':2.5});el(bar,'title',{},label);for(const value of [r.ci_low,r.ci_high])el(s,'line',{x1:x(value),x2:x(value),y1:y-7,y2:y+7,stroke:color.signal,'stroke-width':2});const point=el(s,'circle',{cx:x(r.difference_mae_wan),cy:y,r:5,fill:color.signal});focusMark(point,label);text(s,small?24:w-right+16,small?y+30:y+5,`${f(r.difference_mae_wan)}  [${f(r.ci_low)}, ${f(r.ci_high)}]`,{'font-size':14});});
    text(s,w/2,h-17,'MAE差异及 BCa 95%区间（万元）',{'text-anchor':'middle','font-size':13});return s;
  }
  function pricebands(rows,metric){
    const foot='总价分档左闭右开；偏差为预测−真实，正值高估。三个面板各有独立单位和坐标。',w=width(),small=w<850,panelH=70+rows.length*48,innerW=small?w:(w-24)/3,footChars=Math.max(20,Math.floor((w-24)/12)),footLines=Math.ceil(foot.length/footChars),h=(small?panelH*3:panelH)+footLines*20+30,s=base(w,h,'按实际总价分档的预测指标、平均偏差和高估占比');
    const panels=[{key:metric,title:metricLabel(metric),percent:false},{key:'bias_wan',title:'平均偏差（万元）',percent:false},{key:'overestimate_rate',title:'高估占比（%）',percent:true}];
    panels.forEach((panel,j)=>{const ox=small?0:j*(innerW+12),oy=small?j*panelH:0;const g=el(s,'g',{transform:`translate(${ox} ${oy})`});text(g,12,23,panel.title,{'font-size':13,'font-weight':600});let vals=rows.filter(r=>r[panel.key]!=null).map(r=>r[panel.key]*(panel.percent?100:1)),lo=Math.min(0,...vals),hi=Math.max(0,...vals);if(panel.key==='bias_wan'){hi=Math.max(Math.abs(lo),Math.abs(hi),1);lo=-hi;}if(panel.percent){lo=0;hi=100;}if(lo===hi)hi=lo+1;
      const left=small?112:110,right=small?70:55,plotW=innerW-left-right,x=v=>left+plotW*(v-lo)/(hi-lo),bottom=42+rows.length*48;
      for(const v of ticks(lo,hi,3)){el(g,'line',{x1:x(v),x2:x(v),y1:32,y2:bottom,stroke:color.grid});text(g,x(v),bottom+22,f(v,1),{'font-size':12,'text-anchor':'middle',fill:color.muted});}
      el(g,'line',{x1:x(0),x2:x(0),y1:32,y2:bottom,stroke:color.axis,'stroke-width':1});
      rows.forEach((r,i)=>{const y=56+i*48,v=r[panel.key]==null?null:r[panel.key]*(panel.percent?100:1);text(g,8,y,r.label,{'font-size':small?13:12});text(g,8,y+17,'n='+f(r.n,0),{'font-size':12,fill:color.muted});if(v==null){text(g,left+3,y,'不足门槛',{'font-size':12,fill:color.muted});return;}
        const mark=el(g,'rect',{x:Math.min(x(0),x(v)),y:y-12,width:Math.abs(x(v)-x(0)),height:19,rx:2,fill:panel.key==='bias_wan'?(v>=0?color.orange:color.blue):color.signal});focusMark(mark,`${r.label}，${panel.title} ${f(v)}，${r.n}笔`);text(g,innerW-7,y+2,f(v,1)+(panel.percent?'%':''),{'font-size':13,'text-anchor':'end'});});});
    wrapped(s,foot,12,h-footLines*20-4,footChars,{'font-size':12,fill:color.muted});return s;
  }
  function summary(chart,result,metric){if(chart==='comparison'||chart==='timeline'){const rows=chart==='timeline'?result.rows:result.comparison;const valid=rows?.filter(r=>r[metric]!=null)||[];if(!valid.length)return '当前样本不足以计算该指标。';const best=[...valid].sort((a,b)=>metric==='r2_log'?b[metric]-a[metric]:a[metric]-b[metric])[0];return `${metric==='r2_log'?'当前最高':'当前最低'}：${best.label}，${f(best[metric],precision(metric))}${metric.endsWith('_wan')?'万元':''}。比较来自同一批测试记录。`;}
    return ({trend:'连线表示相邻月份的已保存测试指标；下方浅色条显示同月样本量。',districts:'按表现较弱的地区优先排列；样本不足的地区保留数量，不显示成绩。',shap:'条越长，固定测试样本中的平均绝对贡献越大；这不代表因果影响。',pricebands:'分别查看误差大小、有符号偏差和高估比例，避免把三个问题混在同一坐标轴。',bootstrap:'点是配对MAE差异，线段是BCa95%区间；虚线0表示两模型MAE相同。',scatter:'圆点表示高估，方点表示低估；越靠近预测＝真实参考线，偏差越小。',residual:'横轴为真实总价；残差＝预测−真实。零线上方高估，下方低估。',records:'这里只列出绝对误差最大的50笔，用于核对，不能代表整体误差。',map:'地图保持现有绘制与坐标口径。位置仅供探索。'}[chart]||'');}
  function install(){const observer=new ResizeObserver(entries=>{let changed=false;for(const entry of entries){const value=Math.round(entry.contentRect.width);if(value>=240&&Math.abs(value-(sizes.get(entry.target.id)||0))>4){sizes.set(entry.target.id,value);changed=true;}}if(changed)requestAnimationFrame(()=>document.dispatchEvent(new Event('v2-chart-resize')));});for(const id of ['chartHost','rangePlotHost']){const host=document.getElementById(id);if(host)observer.observe(host);}}
  window.V2Charts={el,text,base,width,ticks,f,metricLabel,color,models,wrapped,bars,trend,intervals,pricebands,summary};install();
})();
