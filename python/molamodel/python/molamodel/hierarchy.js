// Only mount the current group. Original edges stay available across scopes.
for (const host of document.querySelectorAll('.mm .hierarchy')) {
  const {nodes, groups, charts} = JSON.parse(host.querySelector('script').textContent);
  const items = nodes.concat(groups), root = items.length - 1;
  const scroll = host.querySelector('.scroll'), plane = host.querySelector('.plane');
  const side = host.querySelector('.side'), nav = host.querySelector('nav');
  const siblings = host.querySelector('.siblings');
  const search = host.querySelector('input'), status = host.querySelector('.tools small');
  const [less, reset, more] = host.querySelectorAll('.tools button');
  const io = nodes.map(() => []);
  const holder = [];
  nodes.forEach((node,i) => {
    node.start=i;
    node.end=i+1;
    node.parents.forEach(p => io[p].push(i));
  });
  groups.forEach((g,i) => g.children.forEach(child => holder[child]=nodes.length+i));

  const decoder=nodes.some(n=>n.module==='lm_head');
  const names = {layers:'Layers', self_attn:'Self-attention', mlp:'Feed-forward',
    norm:'Final norm', rotary_emb:'Rotary embedding', lm_head:'Language model head',
    embed_tokens:'Token embedding', input_layernorm:'Input norm', post_attention_layernorm:'Post-attention norm',
    q_proj:'Query projection', k_proj:'Key projection', v_proj:'Value projection', o_proj:'Output projection',
    q_norm:'Query norm', k_norm:'Key norm', gate_proj:'Gate projection', up_proj:'Up projection',
    down_proj:'Down projection', input_ids:'Input tokens', output:'Output'};
  function el(tag, cls, text) {
    const e=document.createElement(tag);
    if(cls)e.className=cls;
    if(text!=null)e.textContent=text;
    return e;
  }
  function button(label, fn, cls) {
    const b=el('button',cls,label);
    b.type='button';
    b.onclick=fn;
    return b;
  }
  function svg(tag, attrs) {
    const e=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
    return e;
  }
  const number=v=>v.toLocaleString('en-US');
  const count=i=>items[i].end-items[i].start;
  const isLayer=i=>/^\d+$/.test(items[i].name) && items[i].children;
  const opName=n=>n.operator?.replace(/^aten\./,'').split('.')[0] || '';
  function label(i) {
    const n=items[i];
    if(isLayer(i))return 'Layer '+n.name;
    if(n.children && n.name==='norm' && n.path!=='model.norm')return 'Norm';
    if(n.children && n.name==='layers' && n.path==='model.layers' && decoder)return 'Decoder layers';
    if(n.children && !n.path && n.name.startsWith('Operations ')){
      if(items[holder[i]]?.name==='self_attn')return 'Attention ops';
      return n.name.replace('Operations ','Ops ');
    }
    const field=n.module?.split('.').pop();
    let parent=holder[i];
    while(parent!==undefined && parent!==root && !items[parent].path)parent=holder[parent];
    const key=n.children?n.name:field && n.module!==items[parent]?.path?field:n.name;
    if(Object.hasOwn(names,key))return names[key];
    if(n.children || field===key && field!=='model' && !/^\d+$/.test(field))return key;
    return (opName(n) || n.name).replace(/^_assert_tensor_metadata$/,'Check metadata');
  }
  function subtitle(i) {
    const n=items[i];
    if(n.children) {
      const blocks=n.children.every(isLayer);
      return (blocks?n.children.length+' layers · ':'')+number(count(i))+' nodes';
    }
    return n.shape ? n.shape.join(' × ') || 'Scalar' : n.name;
  }
  function icon(i) {
    const n=items[i];
    let color='#80b5ff', path='M3 3h12v12H3zM7 3v12M11 3v12M3 7h12M3 11h12';
    if(n.children){
      color='#b6a0fa';
      path='M2 5l7-3 7 3-7 3zM2 9l7 3 7-3M2 13l7 3 7-3';
    } else if(['Input','Output'].includes(n.operator)){
      color='#bdbdbd';path='M3 9h12m-5-5 5 5-5 5';
    } else if(opName(n)==='add'){
      color='#f4b77a';path='M9 3v12M3 9h12';
    } else if(!n.tensors){
      color='#67d2b0';path='M2 14h5L15 4';
    }
    const s=svg('svg',{viewBox:'0 0 18 18',width:17,height:17,'aria-hidden':true});
    s.append(svg('path',{d:path,stroke:color,fill:'none','stroke-width':1.35,'stroke-linecap':'round','stroke-linejoin':'round'}));
    return s;
  }

  let level=root, selected, zoom=1, hits=[], cursor=0;
  let boxes=new Map(), edges=[], owner=[];
  const primary=kids=>kids.reduce((best,i)=>count(i)>count(best)?i:best);
  const isMain=host===document.querySelector('.mm .hierarchy');
  const route=()=> '#level='+level+'&node='+selected;
  function save(push) {
    if(!isMain)return;
    try {
      if(push)history.pushState(null,'',route());
      else history.replaceState(null,'',route());
    } catch { /* Local files may restrict history. */ }
  }
  function visit(next,node,record=true) {
    if(!items[next]?.children)return;
    level=next;
    const kids=items[next].children;
    selected=kids.includes(node)?node:primary(kids);
    draw();
    inspect();
    if(record)save(true);
    scroll.scrollTop=0;
    scroll.scrollLeft=(scroll.scrollWidth-scroll.clientWidth)/2;
    if(node!==undefined)reveal();
  }
  function restore() {
    const params=new URLSearchParams(location.hash.slice(1));
    const next=isMain && params.has('level')?Number(params.get('level')):root;
    const node=isMain && params.has('node')?Number(params.get('node')):undefined;
    if(isMain && params.has('level')){
      const board=host.closest('.mm');
      const index=Array.from(board.querySelectorAll('.page')).indexOf(host.closest('.page'));
      const tab=board.querySelectorAll('.tabs input')[index];
      if(tab)tab.checked=true;
    }
    visit(items[next]?.children?next:root,node,false);
  }
  function reveal() {
    const a=scroll.getBoundingClientRect(), b=boxes.get(selected).getBoundingClientRect();
    scroll.scrollTop+=b.top-a.top+(b.height-a.height)/2;
    scroll.scrollLeft+=b.left-a.left+(b.width-a.width)/2;
  }
  function choose(i,center=false) {
    if(holder[i]!==level){ visit(holder[i],i);return; }
    selected=i;
    inspect();
    if(center)reveal();
    save(false);
  }
  function breadcrumbs() {
    nav.replaceChildren();
    siblings.replaceChildren();
    const chain=[];
    for(let i=level;i!==undefined;i=holder[i])chain.unshift(i);
    chain.forEach((i,j)=>{
      if(j)nav.append(el('small',null,'›'));
      const crumb=i===level?el('b',null,label(i)):button(label(i),()=>visit(i,chain[j+1]));
      crumb.title=items[i].path || items[i].name;
      nav.append(crumb);
    });
    nav.scrollLeft=nav.scrollWidth;
    const stack=chain.find(isLayer);
    if(stack!==undefined) {
      const layers=items[holder[stack]].children.filter(isLayer);
      const pos=layers.indexOf(stack);
      for(const delta of [-1,1]){
        const dest=layers[pos+delta];
        const b=button(delta<0?'‹':'›',()=>{
          let target=dest;
          for(const j of chain.slice(chain.indexOf(stack)+1)){
            // Numbered ranges shift between blocks. Match those by sibling position.
            const siblings=items[target].children;
            const offset=items[holder[j]].children.indexOf(j);
            const child=items[j].path
              ? siblings.find(k=>items[k].children && items[k].name===items[j].name)
              : siblings[offset];
            if(!items[child]?.children || (!items[j].path && items[child].path))break;
            target=child;
          }
          const old=items[level].children.indexOf(selected);
          const peer=items[target].children[old];
          const same=peer!==undefined && (items[peer].operator||items[peer].name)===(items[selected].operator||items[selected].name);
          visit(target,same?peer:undefined);
        });
        b.disabled=dest===undefined;
        b.title=delta<0?'Previous layer':'Next layer';
        b.setAttribute('aria-label',b.title);
        siblings.append(b);
      }
    }
  }

  function draw(){
    breadcrumbs();
    boxes=new Map();edges=[];owner=[];
    const kids=items[level].children;
    // Show an entering tensor when it feeds two or more children, e.g. a residual.
    const entering=new Map();
    for(const i of kids){
      for(let j=items[i].start;j<items[i].end;j++){
        for(const p of nodes[j].parents){
          if(p>=items[level].start)continue;
          if(!entering.has(p))entering.set(p,new Set());
          entering.get(p).add(i);
        }
      }
    }
    const shared=[...entering].filter(([,uses])=>uses.size>1);
    const port=shared.length===1 && shared[0][1].has(kids[0])?shared[0][0]:undefined;
    // Every visible edge is the projection of at least one original edge.
    const sources=new Map(), ranks=new Map(), rows=[];
    if(port!==undefined){
      ranks.set(port,0);
      sources.set(port,new Set());
      rows.push([port]);
    }
    for(const i of kids){
      const n=items[i], upstream=new Set();
      for(let k=n.start;k<n.end;k++){
        owner[k]=i;
        for(const p of nodes[k].parents){
          if(p===port)upstream.add(p);
          if(owner[p]!==undefined && owner[p]!==i)upstream.add(owner[p]);
        }
      }
      sources.set(i,upstream);
      const rank=Math.max(-1,...Array.from(upstream,p=>ranks.get(p)))+1;
      ranks.set(i,rank);
      (rows[rank]??=[]).push(i);
    }
    const maxCols=Math.max(...rows.map(row=>row.length));
    const step=maxCols>2?Math.max(150,Math.min(186,(scroll.clientWidth-24)/maxCols)):202;
    const w=step-12, pitch=73, h=48;
    const width=maxCols*step+24, height=rows.length*pitch+10;
    const coords=[];
    plane.replaceChildren();
    plane.style.width=width+'px';
    plane.style.height=height+'px';
    plane.dataset.fit=Math.min(1,Math.max(.7,(scroll.clientWidth||width)/width));
    applyZoom();
    const lines=svg('svg',{width,height,'class':'edges','aria-hidden':true});
    plane.append(lines);
    rows.forEach((row,r)=>row.forEach((i,j)=>{
      const x=width/2+(j-(row.length-1)/2)*step,y=17+r*pitch;
      coords[i]=[x,y];
      const n=items[i], card=el('div','node');
      card.style.cssText='left:'+(x-w/2)+'px;top:'+y+'px;width:'+w+'px;height:'+h+'px';
      const pick=button('',()=>choose(i),'pick');
      const text=el('span');
      text.append(el('b',null,i===port?'From '+(holder[i]===root?label(i):label(holder[i])):label(i)),el('small',null,subtitle(i)));
      if(i===port)card.classList.add('port');
      pick.title=[n.path||n.module,n.name,n.operator].filter(Boolean).join(' · ');
      pick.append(icon(i),text);
      card.append(pick);
      if(n.children){
        const open=button('›',()=>visit(i),'enter');
        open.title='Open '+label(i);
        open.setAttribute('aria-label',open.title);
        pick.ondblclick=()=>visit(i);
        card.append(open);
      }
      plane.append(card);
      boxes.set(i,card);
      for(const p of sources.get(i)){
        const [a,top]=coords[p], b=top+h;
        const skip=r-ranks.get(p)>1;
        const rail=a>=width/2?width-10:10;
        const end=x+(skip?12:0);
        const d=skip?'M'+a+' '+b+' V'+(b+10)+' H'+rail+' V'+(y-12)+' H'+end+' V'+(y-4):
          'M'+a+' '+b+' C'+a+' '+(b+13)+' '+x+' '+(y-13)+' '+x+' '+(y-4);
        const path=svg('path',{d,fill:'none','stroke-width':'1.3'});
        const tip=svg('path',{d:'M'+(end-3)+' '+(y-5)+'h6l-3 5z'});
        lines.append(path,tip);
        edges.push({p,i,path,tip});
      }
    }));
  }
  function inspect(){
    if(search.value && document.activeElement!==search){
      const match=hits.indexOf(selected);
      if(match<0){search.value='';status.textContent='';hits=[];}
      else {cursor=match;status.textContent=(cursor+1)+' / '+hits.length;}
    }
    for(const [i,box] of boxes){
      box.classList.toggle('active',i===selected);
      box.firstChild.setAttribute('aria-pressed',String(i===selected));
    }
    for(const {p,i,path,tip} of edges){
      const color=selected===i||selected===p?'#78adfc':'#737373';
      path.setAttribute('stroke',color);
      tip.setAttribute('fill',color);
    }
    const n=items[selected];
    const before=new Set(),after=new Set(),tensors=new Map();
    for(let i=n.start;i<n.end;i++){
      for(const p of nodes[i].parents)if(p<n.start)before.add(owner[p]??p);
      for(const c of io[i])if(c>=n.end)after.add(owner[c]??c);
      for(const [key,shape] of Object.entries(nodes[i].tensors||{}))tensors.set(key,shape);
    }
    side.replaceChildren(el('div','heading',label(selected)));
    side.scrollTop=0;
    side.append(el('div','muted',n.path||n.module||n.name));
    const facts=el('div','pairs');
    const fact=(key,value)=>facts.append(el('span',null,key),el('b',null,value));
    if(n.children) {
      fact('Nodes',number(count(selected)));
      if(tensors.size)fact('Tensors',number(tensors.size));
    } else {
      fact('Node',number(selected+1));
      fact('Name',n.name);
      fact('Operator',n.operator);
      if(n.shape)fact('Shape',subtitle(selected));
      if(n.dtype)fact('Data type',n.dtype);
      if(n.parameters!=null)fact('Parameters',number(n.parameters));
    }
    side.append(facts);
    if(host.showHeads){
      const match=(n.path||n.module||items[level].path||'').match(/(?:^|\.)layers\.(\d+)\.self_attn(?:\.|$)/);
      if(match && host.attentionLayers.has(+match[1])){
        side.append(button('View attention heads',()=>host.showHeads(+match[1]),'go-layer'));
      }
    }
    if(n.children){
      const indexed=n.children.every(isLayer);
      side.append(button('Open '+label(selected),()=>visit(selected),'open-group'));
      side.append(el('div','sub',indexed?'Jump to layer':'Inside'));
      const list=el('div',indexed?'layer-grid':'parts');
      for(const child of n.children){
        const entry=items[child];
        const b=button(indexed?entry.name:label(child),()=>entry.children?visit(child):visit(selected,child));
        b.title=entry.path||entry.module||entry.name;
        if(indexed)b.setAttribute('aria-label','Open '+label(child));
        else b.append(el('small',null,entry.children?number(count(child))+' ›':entry.name));
        list.append(b);
      }
      side.append(list);
    }
    if(tensors.size && (!n.children || tensors.size<=4)){
      side.append(el('div','sub','Tensors'));
      for(const [name,shape] of tensors){
        const t=el('div','tensor');
        const tensor=el('span',null,n.module && name.startsWith(n.module+'.')?name.slice(n.module.length+1):name);
        tensor.title=name;
        t.append(tensor,el('small',null,shape.join(' × ')||'Scalar'));
        side.append(t);
        if(Object.hasOwn(charts,name)){
          const hist=el('div');
          hist.innerHTML=charts[name];
          side.append(hist);
        }
      }
    }
    for(const [heading,ends] of [['Inputs',before],['Outputs',after]]){
      if(!ends.size)continue;
      side.append(el('div','sub',heading));
      const links=el('div','parts');
      for(const j of ends){
        const target=items[j];
        const b=button(label(j),()=>choose(j,true),'link');
        b.title=[target.path||target.module,target.name].filter(Boolean).join(' · ');
        b.append(el('small',null,target.children?number(count(j))+' nodes':target.name));
        links.append(b);
      }
      side.append(links);
    }
  }

  const index=items.map((n,i)=>[n.path,n.module,n.name,n.operator,opName(n),label(i),...Object.keys(n.tensors||{})]
    .filter(Boolean).map(s=>s.toLowerCase()));
  function find(delta){
    const query=search.value.trim().toLowerCase();
    if(!delta){
      const exact=[],partial=[];
      if(query)index.forEach((fields,i)=>{
        if(i===root)return;
        if(fields.includes(query))exact.push(i);
        else if(fields.some(s=>s.includes(query)))partial.push(i);
      });
      hits=exact.length?exact:partial;
      cursor=0;
    }else if(hits.length)cursor=(cursor+delta+hits.length)%hits.length;
    status.textContent=query?(hits.length?(cursor+1)+' / '+hits.length:'No match'):'';
    if(hits.length)choose(hits[cursor],true);
  }
  let timer;
  search.oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>{timer=null;find(0)},100)};
  search.onblur=()=>{clearTimeout(timer);timer=null};
  search.onkeydown=e=>{
    if(e.key==='Enter'){
      e.preventDefault();
      clearTimeout(timer);
      find(timer?0:(e.shiftKey?-1:1));
      timer=null;
    }
  };
  function applyZoom(){
    const match=Number(plane.dataset.fit || 1);
    plane.style.zoom=match*zoom;
    reset.textContent=Math.round(100*match*zoom)+'%';
    reset.title='Fit width';
  }
  function resize(value){
    zoom=Math.max(.35,Math.min(1.75,value));
    applyZoom();
    reveal();
  }
  less.onclick=()=>resize(zoom-.15);
  more.onclick=()=>resize(zoom+.15);
  reset.onclick=()=>resize(1);
  if(isMain)window.addEventListener('popstate',restore);
  host.attentionLayers=new Map();
  groups.forEach((g,i)=>{
    const match=g.path.match(/(?:^|\.)layers\.(\d+)\.self_attn$/);
    if(match)host.attentionLayers.set(+match[1],()=>visit(nodes.length+i));
  });
  host.refreshInspector=inspect;
  host.saveLocation=()=>save(false);
  restore();
}
