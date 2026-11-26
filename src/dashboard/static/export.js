/* Local exports: immutable snapshot -> main file + methods + metadata in one ZIP. */
(() => {
  const utf8 = new TextEncoder();
  const crcTable = Array.from({length:256},(_,i)=>{let c=i;for(let k=0;k<8;k++)c=c&1?0xedb88320^(c>>>1):c>>>1;return c>>>0;});
  function crc32(bytes){let c=0xffffffff;for(const b of bytes)c=crcTable[(c^b)&255]^(c>>>8);return (c^0xffffffff)>>>0;}
  function zip(files){
    let offset=0;const locals=[],central=[];
    for(const file of files){
      const name=utf8.encode(file.name),data=file.bytes,crc=crc32(data);
      const header=new Uint8Array(30+name.length),v=new DataView(header.buffer);
      v.setUint32(0,0x04034b50,true);v.setUint16(4,20,true);v.setUint16(6,0x800,true);
      v.setUint32(14,crc,true);v.setUint32(18,data.length,true);v.setUint32(22,data.length,true);v.setUint16(26,name.length,true);header.set(name,30);
      const directory=new Uint8Array(46+name.length),d=new DataView(directory.buffer);
      d.setUint32(0,0x02014b50,true);d.setUint16(4,20,true);d.setUint16(6,20,true);d.setUint16(8,0x800,true);
      d.setUint32(16,crc,true);d.setUint32(20,data.length,true);d.setUint32(24,data.length,true);d.setUint16(28,name.length,true);d.setUint32(42,offset,true);directory.set(name,46);
      locals.push(header,data);central.push(directory);offset+=header.length+data.length;
    }
    const size=central.reduce((sum,x)=>sum+x.length,0),end=new Uint8Array(22),e=new DataView(end.buffer);
    e.setUint32(0,0x06054b50,true);e.setUint16(8,files.length,true);e.setUint16(10,files.length,true);e.setUint32(12,size,true);e.setUint32(16,offset,true);
    return new Blob([...locals,...central,end],{type:'application/zip'});
  }
  function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);}
  function csv(rows){
    if(!rows.length)return '\ufeffstatus\r\nno_rows\r\n';
    const keys=Object.keys(rows[0]);
    const quote=value=>{let text=value==null?'':String(value);if(/^[=+@-]/.test(text)&&typeof value==='string')text="'"+text;return '"'+text.replaceAll('"','""')+'"';};
    return '\ufeff'+[keys.map(quote).join(','),...rows.map(row=>keys.map(key=>quote(row[key])).join(','))].join('\r\n')+'\r\n';
  }
  function svg(snapshot){
    const ns='http://www.w3.org/2000/svg',outer=document.createElementNS(ns,'svg'),graph=snapshot.svg.cloneNode(true),parts=graph.getAttribute('viewBox').split(/\s+/).map(Number),width=parts[2],height=parts[3];
    const context=document.createElement('canvas').getContext('2d'),family='"Microsoft YaHei", "Segoe UI", sans-serif';
    function wrap(value,size,weight=400){context.font=weight+' '+size+'px '+family;const lines=[];let line='';for(const char of String(value||'')){if(context.measureText(line+char).width>width-40&&line){lines.push(line);line=char;}else line+=char;}if(line)lines.push(line);return lines;}
    const research=snapshot.metadata.mode==='research',titleLines=wrap(snapshot.title,19,600),scopeLines=research?wrap(snapshot.scope,12):[],top=30+titleLines.length*27+scopeLines.length*20+(research?32:12);
    outer.setAttribute('xmlns',ns);outer.setAttribute('viewBox',`0 0 ${width} ${height+top}`);outer.setAttribute('width',width);outer.setAttribute('height',height+top);outer.setAttribute('font-family',family);outer.setAttribute('font-variant-numeric','tabular-nums');
    const add=(name,attrs,text)=>{const n=document.createElementNS(ns,name);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;outer.append(n);return n;};
    add('rect',{width:'100%',height:'100%',fill:'#ffffff'});add('title',{},snapshot.title+' · v2');add('desc',{},JSON.stringify(snapshot.metadata));
    titleLines.forEach((line,index)=>add('text',{x:20,y:29+index*27,'font-size':19,'font-weight':600,fill:'#203947'},line));
    scopeLines.forEach((line,index)=>add('text',{x:20,y:34+titleLines.length*27+index*20,'font-size':12,fill:'#53616b'},line));
    if(research)add('text',{x:20,y:top-12,'font-size':12,fill:'#076b62'},(snapshot.metadata.mode==='research'?'科研版':'展示版')+' · v2 · 已应用结果快照');
    graph.setAttribute('x',0);graph.setAttribute('y',top);graph.setAttribute('width',width);graph.setAttribute('height',height);outer.append(graph);
    return {text:new XMLSerializer().serializeToString(outer),width,height:height+top};
  }
  async function png(vector){
    const url=URL.createObjectURL(new Blob([vector.text],{type:'image/svg+xml;charset=utf-8'}));
    try{const image=new Image();image.src=url;await image.decode();const canvas=document.createElement('canvas');canvas.width=vector.width*3;canvas.height=vector.height*3;const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0,canvas.width,canvas.height);return await new Promise((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(new Error('PNG生成失败')),'image/png'));}
    finally{URL.revokeObjectURL(url);}
  }
  function shortHash(value){let hash=2166136261;for(const char of value)hash=Math.imul(hash^char.charCodeAt(0),16777619);return (hash>>>0).toString(16);}
  async function bundle(kind,snapshot){
    const stem=`analysis_v2_${snapshot.metadata.chart}_${snapshot.metadata.mode}_${snapshot.metadata.display_month||'range'}_${shortHash(JSON.stringify({query:snapshot.metadata.query,map:snapshot.metadata.map_view}))}_${Date.now()}`;
    let body;
    if(kind==='csv')body=utf8.encode(csv(snapshot.rows));
    else {const vector=svg(snapshot);body=kind==='svg'?utf8.encode(vector.text):new Uint8Array(await (await png(vector)).arrayBuffer());}
    const note=snapshot.metadata.range_model?`# ${snapshot.title}\n\n${snapshot.scope}\n\n${snapshot.metadata.definitions.map(x=>'- '+x).join('\n')}\n\n训练/验证/测试计数、同样本比较、实际编码列、参数、校验值与产物路径见metadata.json中的range_model。CSV按当前导出类型列出语义特征或固定抽样测试点；图表抽样、坐标刻度与模型类别见prediction_plot。`:`# ${snapshot.title}\n\n${snapshot.scope}\n\n${snapshot.metadata.definitions.map(x=>'- '+x).join('\n')}\n\n- 当前成交样本：${snapshot.metadata.sample.n}笔\n- 当前时间对应的源测试记录：${snapshot.metadata.sample.source_n}笔\n- 符合筛选的固定SHAP样本：${snapshot.metadata.sample.shap_n}笔\n- 最小组样本量：${snapshot.metadata.query.min_n}（SHAP另需至少50）\n- 导出说明：${snapshot.metadata.method_note}\n- 指标缺失不补零；CSV保留低样本组的状态和数量\n- 记录表仅为最大绝对误差前50笔；不代表整个筛选样本\n- 实验编号：${snapshot.metadata.run_id}\n- 数据指纹SHA256：${snapshot.metadata.fingerprint}\n- 当前月份：${snapshot.metadata.display_month||'完整范围'}\n- 地图图层与范围：${snapshot.metadata.map_view?JSON.stringify(snapshot.metadata.map_view):'非地图'}\n- 地图抽样/坐标说明：${snapshot.metadata.map?JSON.stringify(snapshot.metadata.map):'非地图'}\n- 地图CSV包含当前图层全部已返回点/网格，缩放后可能在屏幕之外，不仅包含可见视窗。\n- UTC时间：${snapshot.metadata.exported_at}\n\n精确筛选与逐月覆盖见metadata.json。\n`;
    download(zip([{name:`${stem}.${kind}`,bytes:body},{name:'研究说明.md',bytes:utf8.encode(note)},{name:'metadata.json',bytes:utf8.encode(JSON.stringify(snapshot.metadata,null,2))}]),stem+'.zip');
    return stem+'.zip';
  }
  window.DashboardExport={bundle};
})();
