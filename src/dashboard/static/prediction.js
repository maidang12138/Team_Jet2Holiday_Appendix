/* Adaptive v2 diagnostics. Statistics and deterministic samples remain adapter-owned. */
(() => {
  let sequence=0;
  function render(data,type,scale='linear',onSelect,view,hostId='chartHost'){
    const C=V2Charts,viewport=PlotViewport.bounds(data,type,view),w=C.width(hostId),wide=w>=850,scatter=type==='scatter',log=scale==='log',left=74,top=w<850?104:84,size=Math.min(wide?w-330:w-98,540),bottom=top+size;
    const h=bottom+(wide?145:205),s=C.base(w,h,scatter?'真实总价与预测总价：圆形高估，方形低估':'有符号残差：预测总价减真实总价');
    s.setAttribute('tabindex','0');s.setAttribute('aria-label',s.getAttribute('aria-label')+'；左右方向键浏览绘点'+(onSelect?'，回车核对房源':''));
    const add=(tag,attrs={},value,parent=s)=>C.el(parent,tag,attrs,value),text=(x,y,v,attrs={})=>C.text(s,x,y,v,attrs);
    if(wide)text(12,24,`${viewport.label} · 全体 ${C.f(data.n,0)}笔 · 固定样本 ${C.f(data.plotted_n,0)}笔`,{'font-size':14,fill:C.color.muted});else{text(12,23,viewport.label,{'font-size':13,fill:C.color.muted});text(12,45,`全体 ${C.f(data.n,0)}笔 / 固定样本 ${C.f(data.plotted_n,0)}笔`,{'font-size':12,fill:C.color.muted});}const legendY=wide?49:77;
    add('circle',{cx:19,cy:legendY,r:4,fill:C.color.orange});text(30,legendY+5,'高估（预测偏高）',{'font-size':13});add('rect',{x:w<500?175:227,y:legendY-4,width:8,height:8,fill:C.color.blue});text(w<500?190:242,legendY+5,'低估（预测偏低）',{'font-size':13});
    if(!data.points.length){text(24,140,'当前范围没有可绘制的测试记录。');return s;}
    let hi=Math.max(.01,viewport.price_max),lo=0;
    if(log){lo=Math.floor(Math.log10(scatter?data.price_min_positive:data.actual_min_positive));hi=Math.log10(hi);if(hi<=lo)lo=Math.floor(hi)-1;}
    const t=v=>log?Math.log10(v):v,x=v=>left+(t(v)-lo)/(hi-lo)*size,amplitude=viewport.residual_max;
    const y=v=>scatter?bottom-(t(v)-lo)/(hi-lo)*size:top+size/2-v/amplitude*size/2;
    let xticks=[];if(log){for(let i=Math.ceil(lo);i<=hi;i++)xticks.push(10**i);if(!xticks.length)xticks=[10**lo,10**hi];}else xticks=C.ticks(lo,hi,w<500?3:5);
    for(const v of xticks){add('line',{x1:x(v),x2:x(v),y1:top,y2:bottom,stroke:C.color.grid});text(x(v),bottom+25,C.f(v,log?2:1),{'font-size':13,fill:C.color.muted,'text-anchor':'middle'});}
    const yticks=scatter?xticks:C.ticks(-amplitude,amplitude,4);for(const v of yticks){add('line',{x1:left,x2:left+size,y1:y(v),y2:y(v),stroke:C.color.grid});text(left-11,y(v)+5,C.f(v,log&&scatter?2:1),{'font-size':13,fill:C.color.muted,'text-anchor':'end'});}
    add('rect',{x:left,y:top,width:size,height:size,fill:'none',stroke:C.color.axis});
    if(scatter)add('line',{x1:left,y1:bottom,x2:left+size,y2:top,stroke:C.color.ink,'stroke-dasharray':'6 4','stroke-width':1.8});else add('line',{x1:left,x2:left+size,y1:y(0),y2:y(0),stroke:C.color.ink,'stroke-width':1.8,'stroke-dasharray':'6 4'});
    const clipId='prediction-v2-'+(++sequence),defs=add('defs'),clip=add('clipPath',{id:clipId},null,defs);add('rect',{x:left,y:top,width:size,height:size},null,clip);const dots=add('g',{'clip-path':`url(#${clipId})`});
    text(left+size/2,bottom+53,'真实成交总价（万元）'+(log?' · 对数':''),{'text-anchor':'middle','font-size':w<500?13:15,'class':'axis-title','data-axis':'x'});
    text(20,top+size/2,scatter?'预测总价（万元）'+(log?' · 对数':''):'预测−真实（万元）',{transform:`rotate(-90 20 ${top+size/2})`,'text-anchor':'middle','font-size':w<500?13:15,'class':'axis-title','data-axis':'y'});
    const outside=viewport.outside_population_n==null?`样本范围外 ${C.f(viewport.outside_sample_n,0)}笔`:`全体范围外 ${C.f(viewport.outside_population_n,0)}笔`;
    const notes=[scatter?'虚线：预测＝真实':'虚线：残差＝0',outside,`当前可见 ${C.f(viewport.visible_sample_n,0)}个样本点`,'范围外记录仍参与完整指标','CSV保留全部固定样本'];
    if(log)notes.push(scatter?'横纵轴使用相同对数刻度':'横轴对数；残差轴仍为万元');
    if(wide)notes.forEach((v,i)=>text(left+size+30,top+22+i*31,v,{'font-size':13,fill:i===0?C.color.ink:C.color.muted}));
    else{const footY=bottom+83;text(12,footY,outside+'；完整指标不变。',{'font-size':12,fill:C.color.muted});text(12,footY+22,`视窗内 ${C.f(viewport.visible_sample_n,0)}点 / CSV保留全部固定样本`,{'font-size':12,fill:C.color.muted});}
    const readY=h-48,read1=text(12,readY,'悬停或轻触点可查看差值；左右方向键浏览。',{'font-size':12,fill:C.color.muted,'aria-live':'polite'}),read2=text(12,readY+20,onSelect?'圆形高估，方形低估；回车核对房源。':'圆形高估，方形低估；左右键浏览样本。',{'font-size':12,fill:C.color.muted});
    const visible=[],marks=[];let selected=-1;
    function inspect(r,index){selected=index;read1.textContent=`行${r.raw_id}  真实${C.f(r.price_wan)}万 / 预测${C.f(r.prediction_wan)}万`;read2.textContent=`${r.dealDate}  ${r.district}  差值${r.residual_wan>=0?'+':''}${C.f(r.residual_wan)}万元`;for(const n of marks)n.setAttribute('stroke','none');marks[index]?.setAttribute('stroke',C.color.ink);marks[index]?.setAttribute('stroke-width','1.5');}
    for(const r of data.points){if(!viewport.inside(r)||log&&(r.price_wan<=0||scatter&&r.prediction_wan<=0))continue;const xx=x(r.price_wan),yy=y(scatter?r.prediction_wan:r.residual_wan),positive=r.residual_wan>=0;
      const p=positive?add('circle',{cx:xx,cy:yy,r:2.8,fill:C.color.orange,'fill-opacity':.46},null,dots):add('rect',{x:xx-2.5,y:yy-2.5,width:5,height:5,fill:C.color.blue,'fill-opacity':.5},null,dots);
      const label=`行${r.raw_id}，${r.district}，${r.dealDate}；真实${C.f(r.price_wan)}万元，预测${C.f(r.prediction_wan)}万元，差值${C.f(r.residual_wan)}万元`;
      p.dataset.plotId=r.raw_id;p.setAttribute('aria-label',label);add('title',{},label,p);const index=visible.length;visible.push(r);marks.push(p);p.addEventListener('pointerenter',()=>inspect(r,index));p.addEventListener('click',()=>{inspect(r,index);if(onSelect)onSelect(r);});p.style.cursor=onSelect?'pointer':'crosshair';}
    s.addEventListener('keydown',e=>{if(!visible.length)return;if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();let i=e.key==='Home'?0:e.key==='End'?visible.length-1:Math.max(0,Math.min(visible.length-1,selected+(e.key==='ArrowLeft'?-1:1)));inspect(visible[i],i);}if(e.key==='Enter'&&selected>=0&&onSelect){e.preventDefault();onSelect(visible[selected]);}});return s;
  }
  window.PredictionPlots={render};
})();
