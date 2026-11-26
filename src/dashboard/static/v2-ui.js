(() => {
  const $=id=>document.getElementById(id),toggle=$('filterToggle');
  let collapsed=matchMedia('(max-width:820px)').matches;
  try{const saved=localStorage.getItem('suzhou-v2-filters');if(saved!=null)collapsed=saved==='closed';}catch{}
  function filters(){document.body.classList.toggle('filters-collapsed',collapsed);toggle.textContent=collapsed?'展开筛选':'收起筛选';toggle.setAttribute('aria-expanded',String(!collapsed));}
  toggle.onclick=()=>{collapsed=!collapsed;filters();try{localStorage.setItem('suzhou-v2-filters',collapsed?'closed':'open');}catch{}};filters();
  function clearErrors(){const summary=$('estimateErrors');summary.hidden=true;summary.replaceChildren();$('estimateForm').querySelectorAll('.fieldError').forEach(n=>n.remove());$('estimateForm').querySelectorAll('[aria-invalid]').forEach(n=>{n.removeAttribute('aria-invalid');n.removeAttribute('aria-describedby');});}
  function formError(message,id){
    clearErrors();$('estimateStatus').textContent=message;
    if(!id){const mappings=[[/套内|inside_area/,'estimateInside'],[/community|小区/,'estimateCommunity'],[/参考日期|日期|dealDate/,'estimateDate'],[/district|地区/,'estimateDistrict'],[/Lat|纬度/,'estimateLat'],[/Lng|经度/,'estimateLng'],[/bedrooms/,'estimateBeds'],[/living_rooms/,'estimateLiving'],[/bathrooms/,'estimateBaths'],[/total_floors/,'estimateFloors'],[/area|建筑面积/,'estimateArea']];id=mappings.find(([re])=>re.test(message))?.[1];}
    const summary=$('estimateErrors'),p=document.createElement('p');p.textContent='请检查以下属性：'+message;summary.append(p);
    if(id&&$(id)){const input=$(id),error=document.createElement('span');error.id=id+'Error';error.className='fieldError';error.textContent=message;input.parentElement.append(error);input.setAttribute('aria-invalid','true');input.setAttribute('aria-describedby',error.id);const link=document.createElement('a');link.href='#'+id;link.textContent='定位到需要修改的字段';link.onclick=e=>{e.preventDefault();input.focus();};summary.append(link);}
    summary.hidden=false;summary.focus();
  }
  $('estimateForm').addEventListener('input',()=>{if(!$('estimateErrors').hidden)clearErrors();});
  document.querySelectorAll('input[type=number]').forEach(n=>n.setAttribute('spellcheck','false'));
  window.V2UI={clearErrors,formError};
})();
