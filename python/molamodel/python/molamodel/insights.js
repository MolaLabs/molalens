function part(tag, cls, value) {
  const item=document.createElement(tag);
  if(cls)item.className=cls;
  if(value!==undefined)item.textContent=value;
  return item;
}

function readData(panel) {
  return JSON.parse(panel.querySelector('script').textContent);
}

function unpack(text) {
  const bytes=Uint8Array.from(atob(text),c=>c.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}

function showHeads(panel) {
  const data=readData(panel), [layers, heads, rows, cols]=data.shape;
  const values=unpack(data.values);
  const [layer,head,query]=panel.querySelectorAll('select');
  const grid=panel.querySelector('.heatgrid'), keys=panel.querySelector('.keys');
  const save=panel.querySelector('.save');
  const token=i=>String(data.tokens?.[i]??i).replace(/^[Ġ▁]/,'').replaceAll('Ċ','↵')||'␣';
  const position=i=>i+' · '+token(i);
  const percent=v=>(v*100).toFixed(2)+'%';
  const board=panel.closest('.mm'), graph=board.querySelector('.hierarchy');
  const pages=Array.from(board.querySelectorAll('.page'));
  const tab=target=>board.querySelectorAll('.tabs input')[pages.indexOf(target.closest('.page'))];
  const main=panel===document.querySelector('.mm .heads');
  function saveLocation(push=false){
    if(!main)return;
    const h=head.value==='-1'?'mean':Number(head.value)+data.head;
    const url='#layer='+(Number(layer.value)+data.layer)+'&head='+h+'&query='+query.value;
    try {
      if(push)history.pushState(null,'',url);
      else history.replaceState(null,'',url);
    } catch { /* Local files may restrict history. */ }
  }
  function options(select,count,offset,fn) {
    for(let i=0;i<count;i++)select.add(new Option(fn(i+offset),i));
  }
  options(layer,layers,data.layer,String);
  options(head,heads,data.head,String);
  if(heads>1)head.add(new Option('Mean','-1'));
  options(query,rows,0,position);
  function restore(){
    const hash=new URLSearchParams(main?location.hash.slice(1):'');
    if(hash.has('level'))return;
    if(hash.has('layer') && tab(panel))tab(panel).checked=true;
    const read=(key,offset,count,fallback)=>{
      const i=Number(hash.get(key))-offset;
      return hash.has(key)&&Number.isInteger(i)&&i>=0&&i<count?i:fallback;
    };
    layer.value=read('layer',data.layer,layers,0);
    head.value=heads>1 && hash.get('head')==='mean'?-1:read('head',data.head,heads,0);
    query.value=read('query',0,rows,rows-1);
  }
  query.value=rows-1;
  restore();
  const table=part('table'), header=table.insertRow();
  header.append(part('th'));
  for(let k=0;k<cols;k++) {
    const th=part('th');th.append(part('span',null,token(k)));
    th.title=position(k);
    header.append(th);
  }
  const lines=[];
  for(let i=0;i<rows;i++){
    const tr=table.insertRow(),title=part('th');
    const b=part('button',null,token(i));
    b.title=position(i);
    b.setAttribute('aria-label','Query '+position(i));
    title.append(b);tr.append(title);
    for(let j=0;j<cols;j++)tr.insertCell();
    tr.onclick=()=>{query.value=i;selectRow();saveLocation()};
    lines.push(tr);
  }
  table.style.minWidth=(cols*31+52)+'px';grid.append(table);
  let matrix;
  function selectRow(){
    const row=Number(query.value);
    lines.forEach((tr,i)=>tr.classList.toggle('chosen',i===row));
    keys.replaceChildren();
    const ranked=matrix[row].map((v,i)=>({i,v})).sort((a,b)=>b.v-a.v);
    for(const {i,v} of ranked) {
      const item=part('div','key'),name=part('span',null,position(i));
      item.title=position(i)+' · '+v;
      const track=part('span','bar'),fill=part('i');
      fill.style.width=Math.min(100,v*100)+'%';
      track.append(fill);item.append(name,track,part('span',null,percent(v)));
      item.onmouseenter=()=>lines[row].cells[i+1].classList.add('pointed');
      item.onmouseleave=()=>lines[row].cells[i+1].classList.remove('pointed');
      keys.append(item);
    }
  }
  function draw(){
    const l=Number(layer.value),h=Number(head.value);
    matrix=lines.map((tr,i)=>Array.from({length:cols},(_,j)=>{
      const at=k=>values[((l*heads+k)*rows+i)*cols+j];
      let v=0;
      if(h>=0)v=at(h);
      else for(let k=0;k<heads;k++)v+=at(k)/heads;
      const cell=tr.cells[j+1];
      cell.title=position(i)+' → '+position(j)+' · '+percent(v);
      cell.style.backgroundColor='rgba(96,165,250,'+(.055+.945*Math.sqrt(Math.max(0,v)))+')';
      return v;
    }));
    const csv=['query,'+matrix[0].map((_,i)=>'key_'+i).join(','),...matrix.map((row,i)=>i+','+row.join(','))];
    save.download='layer-'+(l+data.layer)+'-head-'+(h<0?'mean':h+data.head)+'.csv';
    save.href='data:text/csv;charset=utf-8,'+encodeURIComponent(csv.join('\n'));
    selectRow();
  }
  if(main && tab(panel))tab(panel).onchange=()=>saveLocation();
  if(main && graph?.attentionLayers && layers===graph.attentionLayers.size &&
     Array.from({length:layers},(_,i)=>graph.attentionLayers.has(i+data.layer)).every(Boolean)){
    const link=part('button','go-layer','View in graph');
    link.onclick=()=>{
      tab(graph).checked=true;
      graph.attentionLayers.get(Number(layer.value)+data.layer)();
    };
    panel.querySelector('.selectors').append(link);
    tab(graph).onchange=graph.saveLocation;
    graph.showHeads=i=>{
      tab(panel).checked=true;
      layer.value=i-data.layer;
      draw();
      saveLocation(true);
    };
    graph.refreshInspector();
  }
  head.onchange=layer.onchange=()=>{draw();saveLocation()};
  query.onchange=()=>{selectRow();saveLocation()};
  if(main)window.addEventListener('popstate',()=>{restore();draw()});
  draw();
}
document.querySelectorAll('.mm .heads').forEach(showHeads);


function pointView(panel, data, choose) {
  const xyz=unpack(data.xyz),ids=unpack(data.ids);
  const canvas=panel.querySelector('canvas'), ctx=canvas.getContext('2d');
  const controls=panel.querySelectorAll('.switch button');
  const points=Array.from(ids,(id,i)=>({id,x:xyz[i*3],y:xyz[i*3+1],z:xyz[i*3+2]}));
  const lower=[Infinity,Infinity,Infinity],upper=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<xyz.length;i++){
    const d=i%3;
    lower[d]=Math.min(lower[d],xyz[i]);upper[d]=Math.max(upper[d],xyz[i]);
  }
  const extent=Math.max(...upper.map((u,i)=>u-lower[i]))||1;
  for(const p of points){
    p.x=(p.x-(upper[0]+lower[0])/2)/extent;
    p.y=(p.y-(upper[1]+lower[1])/2)/extent;
    p.z=(p.z-(upper[2]+lower[2])/2)/extent;
  }
  const max=data.rows.reduce((m,r)=>Math.max(m,Math.abs(r.drop)),0)||1;
  const colors=data.rows.map(r=>{
    const tint=r.drop<0?[255,149,80]:[43,142,255], a=Math.pow(Math.abs(r.drop)/max,.33);
    return 'rgb('+[156,178,204].map((c,i)=>Math.round(c+(tint[i]-c)*a)).join(',')+')';
  });
  let yaw,pitch,zoom,selected,mode=1,drag,frame;
  function reset(){yaw=-.58;pitch=.33;zoom=1;redraw()}
  function redraw(){if(!frame)frame=requestAnimationFrame(draw)}
  function draw(){
    frame=0;
    const w=canvas.clientWidth,h=canvas.clientHeight,scale=Math.min(w,h)*.735*zoom;
    if(!w||!h)return;
    const ratio=Math.min(devicePixelRatio||1,2);
    canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio);
    const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    function project(p){
      const z=cy*p.z-sy*p.x;
      p.u=w/2+scale*(cy*p.x+sy*p.z);
      p.v=h/2+scale*(sp*z-cp*p.y);
      p.depth=cp*z+sp*p.y;
      return p;
    }
    const floor=(lower[1]-upper[1])/(extent*2);
    ctx.strokeStyle='#293038';ctx.lineWidth=.65;ctx.beginPath();
    for(let i=-6;i<=6;i++){
      for(const flip of [true,false]){
        for(const j of [-6,6]){
          const p=project({x:(flip?i:j)*.1,y:floor,z:(flip?j:i)*.1});
          if(j<0)ctx.moveTo(p.u,p.v);else ctx.lineTo(p.u,p.v);
        }
      }
    }
    ctx.stroke();
    points.forEach(project);points.sort((a,b)=>a.depth-b.depth);
    for(const p of points){
      const active=mode && p.id===selected;
      ctx.globalAlpha=active?1:Math.min(1,.72+p.depth*.58);
      ctx.fillStyle=mode?colors[p.id]:'#b9d1eb';
      ctx.beginPath();ctx.arc(p.u,p.v,Math.min(4,(active?2.45:1.45)*zoom),0,2*Math.PI);ctx.fill();
    }
    ctx.globalAlpha=1;
    if(mode){
      const region=points.filter(p=>p.id===selected);
      if(!region.length)return;
      const x=region.reduce((s,p)=>s+p.u,0)/region.length;
      const y=region.reduce((s,p)=>s+p.v,0)/region.length;
      const radius=region.reduce((r,p)=>Math.max(r,Math.hypot(p.u-x,p.v-y)),5);
      ctx.strokeStyle='#ffffffcf';ctx.lineWidth=1.2;
      ctx.beginPath();ctx.arc(x,y,radius+4,0,Math.PI*2);ctx.stroke();
    }
  }
  const clamp=()=>{pitch=Math.max(-1.5,Math.min(1.5,pitch));zoom=Math.min(3,Math.max(.5,zoom));redraw()};
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,yaw,pitch};
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    yaw=drag.yaw+(e.clientX-drag.x)*.012;pitch=drag.pitch+(e.clientY-drag.y)*.012;clamp();
  };
  canvas.onpointerup=e=>{
    if(drag && Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4){
      const p=points.findLast(p=>Math.hypot(e.offsetX-p.u,e.offsetY-p.v)<7);
      if(p)choose(p.id);
    }
    drag=null;
  };
  canvas.onlostpointercapture=()=>{drag=null};
  canvas.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*.002);clamp()};
  canvas.onkeydown=e=>{
    if(!e.key.startsWith('Arrow'))return;
    e.preventDefault();
    yaw+=(e.key==='ArrowRight')*.15-(e.key==='ArrowLeft')*.15;
    pitch+=(e.key==='ArrowDown')*.15-(e.key==='ArrowUp')*.15;
    clamp();
  };
  controls.forEach((b,i)=>b.onclick=()=>{
    mode=i;
    controls.forEach((v,j)=>v.classList.toggle('on',i===j));
    redraw();
  });
  panel.querySelector('.reset').onclick=reset;
  new ResizeObserver(redraw).observe(canvas);
  reset();
  return i=>{selected=i;redraw()};
}

function showMedia(panel) {
  const data=readData(panel), {rows,peak,unit}=data;
  const pick=selector=>panel.querySelector(selector);
  const ranked=rows.map((r,i)=>i).sort((a,b)=>Math.abs(rows[b].drop)-Math.abs(rows[a].drop));
  const max=Math.abs(rows[peak].drop)||1;
  const signed=x=>(x>=0?'+':'')+Number(x.toPrecision(4));
  const time=t=>t.toFixed(2)+' s';
  let current=0,draw=()=>{},stop=()=>{};
  const buttons=new Map(),bars=[];
  function choose(i,seek=true){
    if(i<0||i>=rows.length)return;
    current=i;
    const row=rows[i];
    pick('.choice').textContent=unit+' '+i;
    const change=part('b',row.drop<0?'neg':'pos',signed(row.drop));
    const note=unit==='Voxel'?row.points+' points':time(row.start_s)+' – '+time(row.end_s);
    pick('.current').replaceChildren(change,part('small',null,note));
    buttons.forEach((b,k)=>b.classList.toggle('chosen',k===i));
    bars.forEach((b,k)=>b.classList.toggle('chosen',k===i));
    draw(i,seek);
  }
  for(const i of ranked.slice(0,6)){
    const row=rows[i],button=part('button','key');
    button.append(part('span',null,unit+' '+i));
    const track=part('span','bar'),fill=part('i');
    fill.style.width=Math.abs(row.drop)/max*100+'%';
    if(row.drop<0)fill.style.background='#ffac7a';
    track.append(fill);button.append(track,part('span',null,signed(row.drop)));
    button.onclick=()=>{stop();choose(i)};
    buttons.set(i,button);
    pick('.rank').append(button);
  }
  if(unit==='Voxel'){
    draw=pointView(panel,data,choose);
  } else {
    const end=rows.at(-1).end_s;
    pick('.end').textContent=time(end);
    rows.forEach((row,i)=>{
      const b=part('button'),v=part('i');
      b.title=unit+' '+i+' · '+signed(row.drop);
      b.setAttribute('aria-label',b.title);
      b.style.flexGrow=(row.end_s-row.start_s)/end*100;
      v.style.height=Math.max(2,Math.abs(row.drop)/max*95)+'%';
      if(row.drop<0)v.style.background='#ffac7a';
      b.append(v);
      b.onclick=()=>{stop();choose(i)};
      bars.push(b);pick('.timeline').append(b);
    });
    if(unit==='Frame'){
      const player=pick('.movie'),control=pick('.transport input'),play=pick('.play');
      let animation;
      control.max=rows.length-1;
      stop=()=>{cancelAnimationFrame(animation);animation=null;play.textContent='Play'};
      play.onclick=()=>{
        if(animation){stop();return}
        const initial=current===rows.length-1?0:current;
        const start=performance.now();
        play.textContent='Pause';
        function tick(now){
          const index=initial+Math.floor((now-start)*data.rate/1000);
          if(index>=rows.length){choose(rows.length-1,false);stop();return}
          if(current!==index)choose(index,false);
          animation=requestAnimationFrame(tick);
        }
        animation=requestAnimationFrame(tick);
      };
      control.oninput=()=>{stop();choose(+control.value)};
      draw=i=>{
        player.src=data.images[i];control.value=i;
        pick('output').textContent=time(rows[i].start_s)+' / '+time(end);
      };
    } else {
      const audio=pick('audio'),plot=pick('.recording'),cursor=plot.querySelector('i');
      stop=()=>audio.pause();
      draw=(i,seek)=>{
        if(seek)audio.currentTime=rows[i].start_s;
        cursor.style.left=(seek?rows[i].start_s:audio.currentTime)/end*100+'%';
      };
      function update(){
        const i=rows.findIndex(r=>audio.currentTime<r.end_s);
        if(i!==-1 && i!==current)choose(i,false);
        cursor.style.left=audio.currentTime/end*100+'%';
        if(!audio.paused && !audio.ended)requestAnimationFrame(update);
      }
      audio.onplay=update;
      audio.onseeked=()=>{if(audio.paused)update()};
      plot.onclick=e=>{
        const r=plot.getBoundingClientRect();
        audio.currentTime=Math.max(0,Math.min(end,(e.clientX-r.left)/r.width*end));
      };
    }
    panel.closest('.mm').querySelector('.tabs')?.addEventListener('change',stop);
  }
  choose(unit==='Voxel'?peak:0);
}
document.querySelectorAll('.mm .media').forEach(showMedia);
