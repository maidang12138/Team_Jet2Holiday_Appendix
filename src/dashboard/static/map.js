/* Offline SVG cartography. Positions use original coordinates with explicit uncertainty. */
(() => {
  const NS='http://www.w3.org/2000/svg';
  const node=(name,attrs={},text)=>{const e=document.createElementNS(NS,name);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!=null)e.textContent=text;return e;};
  const fmt=v=>v==null?'样本不足':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:2});
  function palette(value,kind){if(value==null)return '#bac4cb';const cuts=kind==='count'?[10,30,100]:kind==='price'?[100,200,400]:[20,50,100];const colors=kind==='count'?['#afcfd3','#77aaa9','#387f7e','#155e57']:kind==='price'?['#440154','#31688e','#35b779','#fde725']:['#d6e6f4','#a0c9df','#539fc4','#17618a'];return colors[cuts.filter(x=>value>=x).length];}
  function render(data,geometry,view,onSelect,onViewport){
    const svg=node('svg',{viewBox:'0 0 900 620',role:'img',tabindex:'0','aria-label':'苏州市房源分布地图（原始坐标，位置近似；方向键平移）'});
    svg.append(node('rect',{width:900,height:620,fill:'#f9fbfc'}));
    const defs=node('defs'),clip=node('clipPath',{id:'housing-map-clip'});clip.append(node('rect',{x:18,y:20,width:712,height:568,rx:8}));defs.append(clip);svg.append(defs);
    const outer=node('g',{'clip-path':'url(#housing-map-clip)'}),g=node('g');outer.append(g);svg.append(outer);
    const coords=[];function collect(v){if(typeof v[0]==='number')coords.push(v);else v.forEach(collect);}geometry.features.forEach(f=>collect(f.geometry.coordinates));
    const merc=lat=>Math.log(Math.tan(Math.PI/4+lat*Math.PI/360));
    const minx=Math.min(...coords.map(c=>c[0])),maxx=Math.max(...coords.map(c=>c[0])),miny=Math.min(...coords.map(c=>merc(c[1]))),maxy=Math.max(...coords.map(c=>merc(c[1])));
    // Use the same angular units in both axes; the fit must preserve geographic shape.
    const minm=miny*180/Math.PI,maxm=maxy*180/Math.PI,fit=Math.min(650/(maxx-minx),530/(maxm-minm));
    const project=(lng,lat)=>[374+(lng-(minx+maxx)/2)*fit,305-(merc(lat)*180/Math.PI-(minm+maxm)/2)*fit];
    const transform=pan=>`translate(${374+pan[0]} ${305+pan[1]}) scale(${view.zoom}) translate(-374 -305)`;
    g.setAttribute('transform',transform(view.pan));
    function ringPath(ring){return ring.map((c,i)=>{const[x,y]=project(c[0],c[1]);return (i?'L':'M')+x.toFixed(2)+' '+y.toFixed(2);}).join(' ')+' Z';}
    geometry.features.forEach((f,i)=>{const polygons=f.geometry.type==='Polygon'?[f.geometry.coordinates]:f.geometry.coordinates;const path=node('path',{d:polygons.map(p=>p.map(ringPath).join(' ')).join(' '),fill:['#edf2f2','#e3edeb','#e9eef4'][i%3],stroke:'#96aeb2','stroke-width':1/view.zoom,'fill-rule':'evenodd'});g.append(path);});
    const rows=view.layer==='points'?data.points:data.cells;
    let dragging=false;
    for(const r of rows){const[x,y]=project(r.lng,r.lat);const value=view.color==='count'?(view.layer==='points'?1:r.n):view.color==='price'?(view.layer==='points'?r.price_wan:r.median_price_wan):(view.layer==='points'?r.absolute_error_wan:r.mae_wan);
      const title=view.layer==='points'?`原始行 ${r.raw_id} · ${r.district} · ${r.dealDate}\n实际 ${fmt(r.price_wan)}万元 · 预测 ${fmt(r.prediction_wan)}万元 · 误差 ${fmt(r.absolute_error_wan)}万元`:`网格 ${r.cell} · ${r.n}笔\n中位总价 ${fmt(r.median_price_wan)}万元 · MAE ${fmt(r.mae_wan)}万元\n点击核对网格内一笔示例成交`;
      let mark;if(view.layer==='points')mark=node('circle',{cx:x,cy:y,r:3.5/view.zoom,fill:palette(value,view.color),'fill-opacity':.82,stroke:'#ffffff','stroke-width':.35/view.zoom});else{const [left,top]=project(r.lng-data.cell_size_degrees/2,r.lat+data.cell_size_degrees/2),[right,bottom]=project(r.lng+data.cell_size_degrees/2,r.lat-data.cell_size_degrees/2);mark=node('rect',{x:left,y:top,width:right-left,height:bottom-top,fill:palette(value,view.color),'fill-opacity':.82,stroke:'#ffffff','stroke-width':.3/view.zoom});}
      mark.dataset.mapId=r.raw_id;mark.setAttribute('role','button');mark.setAttribute('tabindex','-1');mark.setAttribute('aria-label',title);mark.style.cursor='pointer';mark.append(node('title',{},title));mark.addEventListener('click',()=>{if(!dragging)onSelect(r,view.layer);});g.append(mark);
    }
    geometry.features.forEach(f=>{const c=f.properties.centroid||f.properties.center;if(!c)return;const[x,y]=project(...c);g.append(node('text',{x,y,'text-anchor':'middle','font-size':14/view.zoom,fill:'#536d75','paint-order':'stroke',stroke:'#ffffff','stroke-width':3/view.zoom,'pointer-events':'none'},f.properties.name));});
    // Functional district is labeled separately; do not invent an administrative polygon.
    const [parkx,parky]=project(120.735,31.31);g.append(node('text',{x:parkx+6/view.zoom,y:parky+15/view.zoom,'font-size':12/view.zoom,fill:'#647f84','paint-order':'stroke',stroke:'#ffffff','stroke-width':2/view.zoom,'pointer-events':'none'},'工业园区（功能区）'));
    svg.append(node('text',{x:772,y:40,'font-size':17,'font-weight':700,fill:'#172b46'},'苏州 · 分布探索'));
    svg.append(node('text',{x:778,y:76,'font-size':14,fill:'#697b91'},'N ↑'));
    const heading=view.color==='count'?(view.layer==='points'?'单笔成交点':'每网格成交数'):view.color==='price'?(view.layer==='points'?'成交总价 · 万元':'中位总价 · 万元'):(view.layer==='points'?'单笔误差 · 万元':'网格 MAE · 万元');
    svg.append(node('text',{x:744,y:125,'font-size':14,fill:'#172b46'},heading));
    const cuts=view.color==='count'?[0,10,30,100]:view.color==='price'?[0,100,200,400]:[0,20,50,100];
    if(view.layer==='points'&&view.color==='count'){svg.append(node('rect',{x:747,y:147,width:15,height:15,rx:2,fill:palette(1,'count')}));svg.append(node('text',{x:769,y:159,'font-size':11,fill:'#536d75'},'每点1笔（固定样本）'));}else cuts.forEach((v,i)=>{svg.append(node('rect',{x:747,y:147+i*28,width:15,height:15,rx:2,fill:palette(v,view.color)}));svg.append(node('text',{x:769,y:159+i*28,'font-size':14,fill:'#536d75'},i===3?`≥${v}`:`${v}—${cuts[i+1]}`));});
    if(view.layer==='cells'&&view.color!=='count'){svg.append(node('rect',{x:747,y:263,width:15,height:15,fill:'#bac4cb'}));svg.append(node('text',{x:769,y:275,'font-size':11,fill:'#697b91'},'不足门槛'))};
    ['原始坐标叠加','坐标系待核实','位置仅供探索','拖动/方向键平移'].forEach((t,i)=>svg.append(node('text',{x:744,y:342+i*24,'font-size':12,fill:'#697b91'},t)));
    svg.append(node('text',{x:24,y:606,'font-size':10,fill:'#697b91'},'区县参考边界：阿里云 DataV.GeoAtlas · 原始坐标未转换 · 非精确地址定位'));
    const position=e=>{const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;return p.matrixTransform(svg.getScreenCTM().inverse());};
    let start=null;svg.addEventListener('pointerdown',e=>{if(e.button!==0)return;start={id:e.pointerId,x:e.clientX,y:e.clientY,p:position(e),pan:[...view.pan]};dragging=false;});
    svg.addEventListener('pointermove',e=>{if(!start||e.pointerId!==start.id)return;if(Math.hypot(e.clientX-start.x,e.clientY-start.y)>5&&!dragging){dragging=true;svg.setPointerCapture(e.pointerId);}if(dragging){const p=position(e);g.setAttribute('transform',transform([start.pan[0]+p.x-start.p.x,start.pan[1]+p.y-start.p.y]));}});
    svg.addEventListener('pointerup',e=>{if(!start||e.pointerId!==start.id)return;const p=position(e),value=[start.pan[0]+p.x-start.p.x,start.pan[1]+p.y-start.p.y];if(svg.hasPointerCapture(e.pointerId))svg.releasePointerCapture(e.pointerId);start=null;if(dragging)onViewport(value);});
    svg.addEventListener('pointercancel',e=>{if(svg.hasPointerCapture(e.pointerId))svg.releasePointerCapture(e.pointerId);start=null;dragging=false;g.setAttribute('transform',transform(view.pan));});
    svg.addEventListener('keydown',e=>{const delta={ArrowLeft:[64,0],ArrowRight:[-64,0],ArrowUp:[0,64],ArrowDown:[0,-64]}[e.key];if(delta){e.preventDefault();onViewport([view.pan[0]+delta[0],view.pan[1]+delta[1]],true);}});
    return svg;
  }
  window.HousingMap={render};
})();
