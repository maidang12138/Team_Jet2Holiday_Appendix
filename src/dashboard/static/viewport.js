/* Viewport choices change display only; full-cohort metrics stay untouched. */
(() => {
  const valid=v=>v&&['focus','full','custom'].includes(v.mode);
  function normalize(v){return {mode:valid(v)?v.mode:'focus',price_max:Number(v?.price_max)>0?Number(v.price_max):null,residual_max:Number(v?.residual_max)>0?Number(v.residual_max):null};}
  function bounds(data,type,value){
    const v=normalize(value),focus=data.focus?.[type],scatter=type==='scatter';
    const fullMax=scatter?data.price_max:data.actual_max;
    const price=v.mode==='full'?fullMax:v.mode==='custom'&&v.price_max?v.price_max:focus?.price_max||fullMax;
    const residual=v.mode==='full'?data.max_abs_residual:v.mode==='custom'&&v.residual_max?v.residual_max:focus?.residual_max||data.max_abs_residual;
    const inside=r=>r.price_wan>=0&&r.price_wan<=price&&(scatter?r.prediction_wan>=0&&r.prediction_wan<=price:Math.abs(r.residual_wan)<=residual);
    const visible=data.points.filter(inside).length;
    return {mode:v.mode,label:v.mode==='full'?'全部范围':v.mode==='custom'?'自定义范围':'主体范围（99%分位）',price_max:Math.max(.01,price),residual_max:Math.max(.01,residual),visible_sample_n:visible,outside_sample_n:data.points.length-visible,outside_population_n:v.mode==='full'?0:v.mode==='focus'?focus?.outside_n:null,inside};
  }
  function controls(id,onChange){
    const host=document.getElementById(id);host.classList.add('viewportControls');
    host.innerHTML=`<label>显示范围<select id="${id}Mode"><option value="focus">主体范围（99%分位）</option><option value="full">全部数据（包含极端值）</option><option value="custom">自定义范围</option></select></label><label>总价轴上限 · 万元<input id="${id}Price" type="number" min="0.01" step="any" placeholder="如500"></label><label>残差绝对值上限 · 万元<input id="${id}Residual" type="number" min="0.01" step="any" placeholder="如100"></label><button type="button" id="${id}Apply">应用自定义范围</button><span class="hint" role="status" id="${id}Hint">仅调整坐标显示，未删除数据。</span>`;
    const mode=document.getElementById(id+'Mode'),price=document.getElementById(id+'Price'),residual=document.getElementById(id+'Residual'),hint=document.getElementById(id+'Hint');let value=normalize();
    function sync(){mode.value=value.mode;price.disabled=residual.disabled=value.mode!=='custom';price.parentElement.hidden=residual.parentElement.hidden=document.getElementById(id+'Apply').hidden=value.mode!=='custom';}
    mode.onchange=()=>{if(mode.value==='custom'){value={...value,mode:'custom'};sync();hint.textContent='填写正数上限后点击应用。';return;}value={...value,mode:mode.value};sync();onChange(value);};
    document.getElementById(id+'Apply').onclick=()=>{const p=Number(price.value),r=Number(residual.value);if(!Number.isFinite(p)||p<=0||!Number.isFinite(r)||r<=0){hint.textContent='两个上限均需为大于0的有限数值。';return;}value={mode:'custom',price_max:p,residual_max:r};sync();hint.textContent='已应用；仅改变显示，完整成绩不变。';onChange(value);};
    sync();return {set(v){value=normalize(v);price.value=value.price_max||'';residual.value=value.residual_max||'';sync();},get:()=>normalize(value)};
  }
  window.PlotViewport={normalize,bounds,controls,rows:(data,type,v)=>{const b=bounds(data,type,v);return data.points.map(r=>({...r,visible_in_viewport:b.inside(r)}));},metadata:(data,type,v)=>{const b=bounds(data,type,v);delete b.inside;return b;}};
})();
