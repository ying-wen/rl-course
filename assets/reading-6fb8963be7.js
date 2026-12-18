(()=>{const root=document.documentElement,$=id=>document.getElementById(id),menus=[];
function menu(bid,mid,wide,open){const b=$(bid),m=$(mid);if(!b||!m)return;
 const x={b,m,set(o,back){if(o)for(const y of menus)if(y!==x)y.set(false);m.hidden=!o;b.setAttribute('aria-expanded',String(o));if(o&&open)open(m,b);if(!o&&back)b.focus()}};
 menus.push(x);b.addEventListener('click',e=>{e.stopPropagation();x.set(m.hidden)});
 m.addEventListener('click',e=>{if(e.target.closest('a'))x.set(false)});
 if(wide)matchMedia(wide).addEventListener('change',e=>{if(e.matches)x.set(false)})}
menu('yw-more','yw-menu','(min-width:768px)');
menu('nav-more','nav-menu','(min-width:921px)');
menu('ch-btn','ch-pop',null,(m,b)=>{
 const cur=root.dataset.chapter||m.dataset.current||'';
 for(const r of m.querySelectorAll('.ch-row')){const on=cur!==''&&r.dataset.ch===cur,a=r.querySelector('.ch-main');r.classList.toggle('cur',on);on?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current')}
 m.style.left='';if(!matchMedia('(max-width:767px)').matches){const r=m.getBoundingClientRect(),over=r.right-(document.documentElement.clientWidth-16);if(over>0)m.style.left=(-over)+'px'}
 const r=m.querySelector('.ch-row.cur');m.scrollTop=r?r.offsetTop-(m.clientHeight-r.offsetHeight)/2:0;
 const f=r?r.querySelector('.ch-main'):m.querySelector('a');if(f)f.focus({preventScroll:true})});
document.addEventListener('click',e=>{for(const x of menus)if(!x.m.hidden&&!x.m.contains(e.target)&&!x.b.contains(e.target))x.set(false)});
document.addEventListener('keydown',e=>{const open=menus.find(x=>!x.m.hidden);if(!open)return;
 if(e.key==='Escape'){open.set(false,true);e.stopPropagation();return}
 if(!open.m.contains(document.activeElement))return;
 if(['ArrowUp','ArrowDown'].includes(e.key)){const a=[...open.m.querySelectorAll('.ch-main,.yw-menu a,.nav-menu a')].filter(x=>x.offsetParent),i=a.indexOf(document.activeElement);
  if(a.length){e.preventDefault();a[Math.max(0,Math.min(a.length-1,i<0?0:i+(e.key==='ArrowDown'?1:-1)))].focus()}}
 if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','PageUp','PageDown','Home','End'].includes(e.key)||(e.key.length===1&&!e.metaKey&&!e.ctrlKey))e.stopPropagation()},true);
const h=document.querySelector('.site-header');if(h){let last=-1,raf=0;const upd=()=>{raf=0;const v=Math.max(0,Math.round(h.getBoundingClientRect().bottom));if(v!==last){last=v;root.style.setProperty('--chrome',v+'px')}};
 addEventListener('scroll',()=>{if(!raf)raf=requestAnimationFrame(upd)},{passive:true});addEventListener('resize',upd);
 if(window.ResizeObserver)new ResizeObserver(upd).observe(document.body);upd()}
// Pure-static client-side site search (lazy-loads assets/search-index.json on first open)
const sBtn=$('site-search-btn');
if(sBtn){
 const isMac=/Mac|iPhone|iPad|iPod/i.test(navigator.platform||navigator.userAgent||'');
 const kbd=sBtn.querySelector('.sb-kbd');if(kbd&&!isMac)kbd.textContent='Ctrl+K';
 const homeA=document.querySelector('a[data-nav="home"]');
 const siteBase=(()=>{const h0=(homeA&&homeA.getAttribute('href'))||'index.html';
  if(h0==='#top'||h0==='#')return './';
  return h0.replace(/#.*$/,'').replace(/index\.html$/,'')||'./'})();
 const TAGS={ch:'章节',thm:'定理',alg:'算法',sec:'小节',term:'术语'};
 const HINTS=['GRPO','CBF','CBP','GVF','Bellman','PPO','CQL','致命三元组'];
 let dlg=null,inp=null,list=null,stat=null,idxData=null,idxP=null,curItems=[],act=-1;
 function norm(s){return (s||'').toLowerCase().replace(/[（()）\[\]—–\-_·\s]+/g,' ')}
 function hi(el,text,toks){
  if(!toks.length){el.textContent=text;return}
  const esc=toks.map(t=>t.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).filter(Boolean);
  if(!esc.length){el.textContent=text;return}
  const rx=new RegExp('('+esc.join('|')+')','ig');let last=0,m;
  while((m=rx.exec(text))!==null){
   if(m.index>last)el.append(document.createTextNode(text.slice(last,m.index)));
   const mk=document.createElement('mark');mk.textContent=m[0];el.append(mk);last=rx.lastIndex;
   if(!m[0])break}
  if(last<text.length)el.append(document.createTextNode(text.slice(last)))}
 function setAct(i){
  if(!list)return;const rows=list.querySelectorAll('.ss-item');if(!rows.length){act=-1;return}
  act=(i+rows.length)%rows.length;
  rows.forEach((r,k)=>{const on=k===act;r.classList.toggle('act',on);r.setAttribute('aria-selected',String(on));
   if(on)r.scrollIntoView({block:'nearest'})})}
 function render(){
  if(!list)return;list.textContent='';
  const q=(inp?inp.value:'').trim();
  if(!idxData){const d=document.createElement('div');d.className='ss-empty';d.textContent='正在加载站内索引…';list.append(d);return}
  const rawToks=q.toLowerCase().split(/\s+/).filter(Boolean);
  const nToks=norm(q).split(/\s+/).filter(Boolean);
  let res=[];
  if(!rawToks.length){
   res=idxData.filter(x=>x[0]==='ch').slice(0,30);
   if(stat)stat.textContent='共索引 '+idxData.length+' 条（章节 / 小节 / 定理 / 算法 / 术语）';
  }else{
   for(const it of idxData){
    const t=it[1]||'',ch=it[3]||'',kw=it[4]||'';
    const hay=(t+' '+ch+' '+kw).toLowerCase(),nhay=norm(hay),nt=t.toLowerCase();
    let ok=true,sc=0;
    for(let i=0;i<rawToks.length;i++){
     const tk=rawToks[i],ntk=nToks[i]||tk;
     if(hay.includes(tk)||nhay.includes(ntk)){
      if(nt===tk)sc+=120;else if(nt.startsWith(tk))sc+=70;else if(nt.includes(tk))sc+=40;
      else if(kw.toLowerCase().includes(tk))sc+=24;else sc+=12;
     }else{ok=false;break}}
    if(ok){
     if(it[0]==='term')sc+=18;else if(it[0]==='ch')sc+=14;else if(it[0]==='thm'||it[0]==='alg')sc+=10;
     res.push([sc,it])}}
   res.sort((a,b)=>b[0]-a[0]);
   const total=res.length;res=res.slice(0,40).map(x=>x[1]);
   if(stat)stat.textContent='找到 '+total+' 条结果'+(total>40?'（显示前 40 条）':'');
  }
  curItems=res;act=-1;
  if(!res.length){const d=document.createElement('div');d.className='ss-empty';d.textContent='未找到与“'+q+'”匹配的章节、定理、算法或术语';list.append(d);return}
  const frag=document.createDocumentFragment();
  res.forEach((it,idx)=>{
   const a=document.createElement('a');a.className='ss-item';a.href=siteBase+it[2];a.setAttribute('role','option');
   const tag=document.createElement('span');tag.className='ss-tag t-'+it[0];tag.textContent=TAGS[it[0]]||it[0];
   const main=document.createElement('span');main.className='ss-main';
   const ti=document.createElement('span');ti.className='ss-title';hi(ti,it[1],rawToks);
   const sub=document.createElement('span');sub.className='ss-sub';sub.textContent=(it[3]?it[3]+(it[4]?' · '+it[4]:''):(it[4]||''));
   main.append(ti);if(sub.textContent)main.append(sub);
   a.append(tag,main);
   a.addEventListener('mouseenter',()=>setAct(idx));
   a.addEventListener('click',()=>{if(dlg&&dlg.open)dlg.close()});
   frag.append(a)});
  list.append(frag);setAct(0)}
 function loadIndex(){
  if(idxData||idxP)return idxP||Promise.resolve(idxData);
  idxP=fetch(siteBase+'assets/search-index.json').then(r=>{if(!r.ok)throw new Error('HTTP '+r.status);return r.json()}).then(d=>{
   idxData=Array.isArray(d.items)?d.items:[];render();return idxData}).catch(e=>{
   idxP=null;if(list){list.textContent='';const d=document.createElement('div');d.className='ss-empty';d.textContent='索引加载失败（'+e.message+'）';list.append(d)}});
  return idxP}
 function ensureDlg(){
  if(dlg)return dlg;
  dlg=document.createElement('dialog');dlg.className='site-search';dlg.id='site-search';dlg.setAttribute('aria-label','站内搜索');
  dlg.innerHTML='<div class="ss-head"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.8"/><path d="M10.7 10.7 14 14"/></svg>'
   +'<input class="ss-input" type="search" placeholder="搜索章节、定理、算法、术语（如 GRPO / CBF / Bellman / 可塑性）…" autocomplete="off" spellcheck="false">'
   +'<button class="ss-close" type="button">Esc</button></div>'
   +'<div class="ss-meta"><span class="ss-stat">按需加载站内索引…</span><div class="ss-chips"></div></div>'
   +'<div class="ss-list" role="listbox"></div>'
   +'<div class="ss-foot"><span><kbd>↑</kbd> <kbd>↓</kbd> 选择 · <kbd>Enter</kbd> 跳转 · <kbd>Esc</kbd> 关闭</span><span>纯静态离线检索</span></div>';
  document.body.append(dlg);
  inp=dlg.querySelector('.ss-input');list=dlg.querySelector('.ss-list');stat=dlg.querySelector('.ss-stat');
  const chips=dlg.querySelector('.ss-chips');
  HINTS.forEach(w=>{const b=document.createElement('button');b.type='button';b.className='ss-chip';b.textContent=w;
   b.addEventListener('click',()=>{inp.value=w;inp.focus();render()});chips.append(b)});
  dlg.querySelector('.ss-close').addEventListener('click',()=>dlg.close());
  dlg.addEventListener('click',e=>{if(e.target===dlg)dlg.close()});
  inp.addEventListener('input',render);
  inp.addEventListener('keydown',e=>{
   if(e.key==='ArrowDown'){e.preventDefault();setAct(act+1)}
   else if(e.key==='ArrowUp'){e.preventDefault();setAct(act-1)}
   else if(e.key==='Enter'){const cur=list.querySelector('.ss-item.act');if(cur){e.preventDefault();dlg.close();location.href=cur.href}}});
  return dlg}
 function openSearch(){
  for(const x of menus)x.set(false);
  const d=ensureDlg();if(!d.open)d.showModal();
  loadIndex();render();if(inp){inp.focus();inp.select()}}
 sBtn.addEventListener('click',openSearch);
 document.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&!e.altKey&&e.key.toLowerCase()==='k'){e.preventDefault();e.stopPropagation();if(dlg&&dlg.open)dlg.close();else openSearch();return}
  if(e.key==='/'&&!e.metaKey&&!e.ctrlKey&&!e.altKey&&!(dlg&&dlg.open)){
   const t=e.target,tag=t&&t.tagName;
   if(tag==='INPUT'||tag==='TEXTAREA'||tag==='SELECT'||(t&&t.isContentEditable))return;
   e.preventDefault();openSearch()}},true);
}})();
