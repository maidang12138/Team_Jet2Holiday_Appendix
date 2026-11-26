/* Range fitting has its own query, immutable result, task and exports. */
(() => {
  const plot={view:PlotViewport.normalize(),type:'scatter',scale:'linear',kind:'interval',data:null,key:null,pending:false,generation:0,controller:null};
  const $=id=>document.getElementById(id),s={result:null,pending:false,generation:0,token:null,controller:null};
  const fmt=(n,d=2)=>n==null?'—':Number(n).toLocaleString('zh-CN',{maximumFractionDigits:d,minimumFractionDigits:d});
  const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const query=()=>({scheme:$('rangeScheme').value,price_min:Number($('rangeMin').value),price_max:$('rangeMax').value===''?null:Number($('rangeMax').value)});
  const label=q=>`${q.price_min}万元 ≤ 成交总价${q.price_max==null?'（无上限）':' < '+q.price_max+'万元'} · ${q.scheme==='time'?'后续成交测试':'未见小区测试'}`;
  async function api(url,body,signal){const r=await fetch(url,{method:body?'POST':'GET',headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined,signal});const d=await r.json();if(!r.ok)throw Error(d.error||'请求失败');return d;}
  function release(token){if(token)fetch('/api/range/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token}),keepalive:true}).catch(()=>{});}
  function controls(){ $('rangeCancel').hidden=!s.pending;$('rangeStart').disabled=s.pending;$('rangeExport').disabled=s.pending||!s.result;document.querySelectorAll('[data-range-export]').forEach(b=>b.disabled=s.pending||plot.pending||!s.result||plot.key!==plotKey());const q=query(),a=s.result?.query;const dirty=!a||['scheme','price_min','price_max'].some(k=>q[k]!==a[k]);$('rangeDraft').textContent=dirty?'区间待建模':'已应用区间';}
  function draw(){
    controls();const r=s.result;if(!r)return;
    $('rangeApplied').textContent=label(r.query);$('rangeRun').textContent=`模型 LightGBM · 训练 ${r.counts.train.toLocaleString()} · 验证 ${r.counts.validation.toLocaleString()} · 测试 ${r.n.toLocaleString()} · 最终重拟合 ${r.refit_train_n.toLocaleString()} 笔`;
    const rows=[['区间重新训练',r.metrics],['原全量模型 · 同一批测试房源',r.baseline_metrics]];
    $('rangeMetrics').innerHTML='<table><thead><tr><th>LightGBM</th><th>MAE·万元</th><th>RMSE·万元</th><th>对数R²</th><th>总价R²</th><th>相对误差中位数</th></tr></thead><tbody>'+rows.map(([name,m])=>`<tr><td>${name}</td><td>${fmt(m.mae_wan)}</td><td>${fmt(m.rmse_wan)}</td><td>${fmt(m.r2_log,4)}</td><td>${fmt(m.r2_wan,4)}</td><td>${fmt(100*m.median_ape)}%</td></tr>`).join('')+'</tbody></table>';
    $('rangeChange').textContent=r.mae_change_wan<=0?`同样本MAE下降 ${fmt(-r.mae_change_wan)}万元（${fmt(r.mae_reduction_percent)}%）。`:`同样本MAE上升 ${fmt(r.mae_change_wan)}万元（${fmt(-r.mae_reduction_percent)}%）；这个区间重新建模未改善MAE。`;
    $('rangeFeatureCount').textContent=`实际使用23项语义特征，编码后${r.encoded_feature_n}列`;
    $('rangeFeatures').innerHTML='<table><thead><tr><th>特征</th><th>输入字段</th><th>类型</th><th>训练增益占比</th></tr></thead><tbody>'+r.features.map(f=>`<tr><td>${esc(f.name)}</td><td>${esc(f.feature)}</td><td>${esc(f.type)}</td><td><span class="gainbar" style="--gain:${100*f.gain_share}%"></span>${fmt(f.gain_share*100)}%</td></tr>`).join('')+'</tbody></table>';
    $('rangeEncoded').textContent=r.encoded_features.map(f=>f.encoded_column).join('\n');
    $('rangeLimits').replaceChildren(...r.limits.map(text=>{const li=document.createElement('li');li.textContent=text;return li;}));
    $('rangePath').textContent='已保存模型、逐笔预测、特征和报告：'+r.artifacts.directory;$('rangeResult').hidden=false;drawPlot();
  }
  async function start(retry=false){
    if(!$('rangeForm').reportValidity())return;
    const q=query();if(q.price_min<0||!Number.isFinite(q.price_min)||(q.price_max!=null&&(!Number.isFinite(q.price_max)||q.price_max<=q.price_min))){$('rangeStatus').textContent='请填写有效区间：最低总价≥0，最高总价需更大或留空。';return;}
    ++s.generation;const gen=s.generation;s.controller?.abort();release(s.token);s.token=null;s.pending=true;s.controller=new AbortController();controls();$('rangeRetry').hidden=true;$('rangeStatus').textContent='开始建模：'+label(q)+(s.result?' · 下方保留上次结果，导出已暂停':'');let token=null;
    try{let task=await api('/api/range/job',{query:q,retry},s.controller.signal);token=task.token;if(gen!==s.generation){release(token);return;}s.token=token;
      while(['queued','running'].includes(task.status)){$('rangeStatus').textContent=label(q)+' · '+task.stage+' · '+Math.round(task.progress*100)+'%'+(s.result?' · 下方为上次结果':'');await new Promise(resolve=>setTimeout(resolve,600));if(gen!==s.generation)return;task=await api('/api/range/job?token='+token,null,s.controller.signal);}
      if(gen!==s.generation)return;if(task.status!=='ready')throw Error(task.error||'训练已取消');s.result=task.result;s.pending=false;draw();$('rangeStatus').textContent='区间建模已完成 · 特征、成绩和导出均对应下方已应用区间';localStorage.setItem('suzhou-range-query',JSON.stringify(publicQuery()));document.dispatchEvent(new Event('range-view-change'));
    }catch(e){if(gen===s.generation&&e.name!=='AbortError'){$('rangeStatus').textContent=e.message;$('rangeRetry').hidden=false;}}
    finally{release(token);if(gen===s.generation){s.token=null;s.pending=false;controls();}}
  }
  function cancel(){++s.generation;s.controller?.abort();release(s.token);s.token=null;s.pending=false;controls();$('rangeStatus').textContent='已取消当前训练；已保存的原实验和上次区间结果保留。';$('rangeRetry').hidden=false;}
  function publicQuery(){const q=s.result?.query||query();return {scheme:q.scheme,price_min:q.price_min,price_max:q.price_max,plot:{type:plot.type,scale:plot.scale,kind:plot.kind,view:plot.view}};}
  async function restore(q){
    if(!q||!['time','community'].includes(q.scheme))return;
    if(q.plot){plot.view=PlotViewport.normalize(q.plot.view);plot.type=q.plot.type==='residual'?'residual':'scatter';plot.scale=q.plot.scale==='log'?'log':'linear';plot.kind=q.plot.kind==='baseline'?'baseline':'interval';}if(s.pending)cancel();const gen=++s.generation;
    $('rangeScheme').value=q.scheme;$('rangeMin').value=q.price_min??400;$('rangeMax').value=q.price_max??'';controls();
    try{const params=new URLSearchParams({scheme:q.scheme,price_min:String(q.price_min??400)});if(q.price_max!=null)params.set('price_max',q.price_max);const d=await api('/api/range/saved?'+params);if(gen!==s.generation)return;if(d.status==='ready'){s.result=d.result;draw();$('rangeStatus').textContent='已恢复该区间的已保存模型；未重新训练。';}else{$('rangeStatus').textContent='此区间尚无已保存模型，点击“训练区间模型”开始。';}}catch(e){if(gen===s.generation)$('rangeStatus').textContent=e.message;}
  }
  $('rangeForm').onsubmit=e=>{e.preventDefault();start();};$('rangeForm').oninput=controls;
  $('rangePresets').onclick=e=>{const b=e.target.closest('[data-range-min]');if(!b)return;$('rangeMin').value=b.dataset.rangeMin;$('rangeMax').value=b.dataset.rangeMax;controls();};
  $('rangeCancel').onclick=cancel;$('rangeRetry').onclick=()=>start(true);
  $('rangeExport').onclick=async()=>{
    if(!s.result||s.pending)return;const r=structuredClone(s.result);$('rangeExport').disabled=true;
    try{await DashboardExport.bundle('csv',{title:'区间LightGBM：实际输入特征',scope:label(r.query),rows:r.features,metadata:{interface_version:'v2',chart:'rangefit',mode:location.pathname==='/research'?'research':'presentation',query:r.query,sample:{n:r.n},definitions:r.limits,range_model:r,run_id:r.run_id,fingerprint:r.query.database_sha256,exported_at:new Date().toISOString()}});$('rangeStatus').textContent='已导出特征CSV、建模说明和完整结果元数据。';}catch(e){$('rangeStatus').textContent=e.message;}finally{controls();}
  };

  function plotKey(){return s.result?s.result.run_id+':'+plot.kind:null;}
  function drawPlot(){
    if(!s.result)return;
    rangeViewport.set(plot.view);$('rangePlotScale').value=plot.scale;$('rangePlotModel').value=plot.kind;
    document.querySelectorAll('[data-range-plot]').forEach(b=>b.classList.toggle('active',b.dataset.rangePlot===plot.type));
    if(plot.key!==plotKey()){$('rangePlotHost').textContent='正在读取该模型的测试预测…';if(!plot.pending||plot.requestKey!==plotKey())loadPlot();return;}
    $('rangePlotHost').replaceChildren(PredictionPlots.render(plot.data,plot.type,plot.scale,null,plot.view,'rangePlotHost'));
    $('rangePlotStatus').dataset.copyKind='method';
    $('rangePlotStatus').textContent=(plot.kind==='interval'?'区间模型':'原全量模型（同样本）')+' · '+label(s.result.query)+` · 测试${plot.data.n}笔，绘点${plot.data.plotted_n}笔。残差＝预测−真实；显示为${PlotViewport.bounds(plot.data,plot.type,plot.view).label}；坐标变化不改变完整测试指标。`;
    controls();
  }
  async function loadPlot(){
    const key=plotKey();if(!key)return;const gen=++plot.generation;plot.controller?.abort();const controller=new AbortController();plot.controller=controller;plot.pending=true;plot.requestKey=key;controls();$('rangePlotStatus').dataset.copyKind='status';$('rangePlotStatus').textContent=(plot.kind==='interval'?'区间模型':'原全量模型（同样本）')+' · 正在读取测试记录…';
    try{const d=await api('/api/range/plot?run_id='+s.result.run_id+'&kind='+plot.kind,null,controller.signal);if(gen!==plot.generation||key!==plotKey())return;plot.data=d;plot.key=key;plot.pending=false;drawPlot();}
    catch(e){if(gen===plot.generation&&e.name!=='AbortError'){$('rangePlotHost').textContent='图表读取失败：'+e.message;}}
    finally{if(gen===plot.generation){plot.pending=false;controls();}}
  }
  document.querySelectorAll('[data-range-plot]').forEach(b=>b.onclick=()=>{plot.type=b.dataset.rangePlot;drawPlot();document.dispatchEvent(new Event('range-view-change'));});
  const rangeViewport=PlotViewport.controls('rangePredictionViewport',v=>{plot.view=v;drawPlot();document.dispatchEvent(new Event('range-view-change'));});
  $('rangePlotScale').onchange=()=>{plot.scale=$('rangePlotScale').value;drawPlot();document.dispatchEvent(new Event('range-view-change'));};
  $('rangePlotModel').onchange=()=>{plot.kind=$('rangePlotModel').value;drawPlot();document.dispatchEvent(new Event('range-view-change'));};
  document.querySelectorAll('[data-range-export]').forEach(b=>b.onclick=async()=>{
    if(s.pending||plot.pending||plot.key!==plotKey())return;
    const r=structuredClone(s.result),d=structuredClone(plot.data),scale=plot.scale,type=plot.type,kind=plot.kind;
    const graphic=$('rangePlotHost').querySelector('svg').cloneNode(true);b.disabled=true;
    try{await DashboardExport.bundle(b.dataset.rangeExport,{title:(type==='scatter'?'真实值—预测值':'残差图')+' · '+(kind==='interval'?'区间模型':'原全量模型（同样本）'),scope:label(r.query),svg:graphic,rows:PlotViewport.rows(d,type,plot.view),metadata:{interface_version:'v2',chart:'range_'+type,mode:location.pathname==='/research'?'research':'presentation',query:r.query,sample:{n:r.n},definitions:r.limits,range_model:r,prediction_plot:{...d,points:undefined,scale,viewport:PlotViewport.metadata(d,type,plot.view)},run_id:r.run_id,fingerprint:r.query.database_sha256,exported_at:new Date().toISOString()}});}
    catch(e){$('rangePlotStatus').dataset.copyKind='status';$('rangePlotStatus').textContent=e.message;}finally{controls();}
  });

  window.addEventListener('pagehide',()=>{s.controller?.abort();release(s.token);});
  document.addEventListener('v2-chart-resize',()=>{if(s.result&&plot.data&&!plot.pending&&!$('rangePanel').hidden)drawPlot();});
  window.RangeModel={view:publicQuery,restore,show:()=>controls()};
  try{restore(JSON.parse(localStorage.getItem('suzhou-range-query'))||{scheme:'time',price_min:400,price_max:null});}catch{controls();}
})();
