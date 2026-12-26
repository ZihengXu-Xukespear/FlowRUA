'use strict';
const $=s=>document.querySelector(s);
const icon=name=>'<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
let state=null, busy=false, cycle=0, opened=-1, startAt=0, lastHistory='', toastTimer;
const cards=Array.from({length:3},(_,i)=>{
  const card=$('#camera').content.firstElementChild.cloneNode(true);
  card.querySelector('.number').textContent='0'+(i+1);
  const label=['全局视角','腕部视角','桌面侧视'][i];
  card.querySelector('h2').textContent=label;
  card.querySelector('img').alt=label;
  const tag=document.createElement('span');
  tag.className='tag'; tag.textContent=i===1?'仅预览':'录制通道';
  card.querySelector('.view').appendChild(tag);
  card.classList.add(i===1?'preview':'output');
  const btn=card.querySelector('.expand');
  btn.setAttribute('aria-label','放大'+label);
  btn.onclick=()=>{
    opened=i; $('#caption').textContent=label+(i===1?' · 仅预览':'');
    $('#large').hidden=false; $('#large').src=card.querySelector('img').src;
    $('#viewer').showModal();
  };
  $('.grid').appendChild(card);
  return card;
});
function clock(s){
  s=Math.floor(Math.max(0,s));
  return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':');
}
function toast(msg){
  clearTimeout(toastTimer); $('#toast').textContent=msg;$('#toast').hidden=false;
  toastTimer=setTimeout(()=>{$('#toast').hidden=true},3500);
}
function enabled(){
  const ready=state?.cameras?.filter(c=>c.recordable);
  $('#start').disabled=busy||state?.phase!=='idle'||ready?.length!==2||!ready.every(c=>c.live);
  $('#stop').disabled=busy||state?.phase!=='recording';
}
function update(s){
  state=s; const online=s.cameras.filter(c=>c.live).length;
  $('#online').textContent=online+' / 3 在线'; $('#online').classList.toggle('ready',online===3);
  $('#root').textContent=s.storage;
  $('#space').textContent='本地可用 '+s.free_gb.toFixed(1)+' GB';
  const running=s.phase==='recording';
  document.body.classList.toggle('recording',running);
  $('#phase').textContent=running?'录制中':s.phase==='saving'?'保存中':'待机';
  startAt=performance.now()-1000*s.elapsed;
  $('#timer').textContent=clock(s.elapsed);
  $('#notice').textContent=s.alert; $('#notice').hidden=!s.alert;
  s.cameras.forEach((c,i)=>{
    const card=cards[i];
    card.querySelector('.serial').textContent=c.serial;
    card.querySelector('.rate').textContent=c.live?c.fps.toFixed(1)+' fps':'离线';
    card.querySelector('.waiting').textContent=c.message||'正在加载';
    card.querySelector('.expand').disabled=!c.live;
    card.classList.toggle('live',c.live);
  });
  enabled();historyRows(s.sessions);
}
async function request(path,body){
  const opts={headers:{'X-Studio':'1'},cache:'no-store'};
  if(body!==undefined){
    opts.method='POST';opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(body);
  }
  const res=await fetch(path,opts);
  const data=await res.json();
  if(!res.ok)throw new Error(data.error||'操作失败');
  return data;
}
async function action(path,body={}){
  if(busy)return;
  ++cycle;busy=true;enabled();
  try{update(await request(path,body))}
  catch(e){toast(e.message)}
  finally{busy=false;enabled()}
}
async function poll(){
  const token=cycle;
  if(!busy){
    try{
      const s=await request('/state');
      if(token===cycle&&!busy)update(s);
    }catch{
      if(token===cycle){
        state=null;enabled();$('#online').textContent='服务连接中断';$('#online').classList.remove('ready');
        $('#phase').textContent='状态未知';document.body.classList.remove('recording');
        for(const c of cards){c.classList.remove('live');c.querySelector('.waiting').textContent='等待服务重连';c.querySelector('.rate').textContent='离线'}
      }
    }
  }
  setTimeout(poll,600);
}
async function stream(i){
  const img=cards[i].querySelector('img');let url='',seq=-1;
  while(true){
    if(document.hidden){await sleep(500);continue}
    const start=performance.now();
    try{
      const r=await fetch('/live/'+i+'?after='+seq,{headers:{'X-Studio':'1'},cache:'no-store'});
      if(r.status===200){
        seq=r.headers.get('X-Sequence');
        const next=URL.createObjectURL(await r.blob());
        img.src=next;
        if(opened===i)$('#large').src=next;
        if(url)URL.revokeObjectURL(url);
        url=next;
      }else{await sleep(100)}
    }catch{await sleep(800)}
    await sleep(Math.max(0,50-(performance.now()-start)));
  }
}
function add(parent,tag,cls='',txt=''){
  const el=document.createElement(tag);el.className=cls;el.textContent=txt;parent.appendChild(el);return el;
}
function buttonAt(el,title,symbol,cb,cls=''){
  const button=add(el,'button',cls);button.innerHTML=icon(symbol);button.append(title);button.onclick=cb;return button;
}
function historyRows(rows){
  const key=JSON.stringify(rows);
  if(key===lastHistory)return;lastHistory=key;
  $('#count').textContent=rows.length?'('+rows.length+')':'';
  $('#empty').hidden=rows.length>0;$('#history').replaceChildren();
  for(const item of rows){
    const tr=add($('#history'),'tr');
    const ts=add(tr,'td');add(ts,'span','date',item.started.slice(0,10));ts.append(item.started.slice(11,19));
    add(tr,'td','',clock(item.duration));add(tr,'td','',(item.bytes/1048576).toFixed(1)+' MB');
    const play=add(add(tr,'td'),'div','record');
    for(const c of item.cameras){
      if(!['cam1.mp4','cam3.mp4'].includes(c.file))continue;
      buttonAt(play,c.file==='cam1.mp4'?'全局':'侧视','play',()=>{
        $('#caption').textContent=c.name+' · '+item.started.slice(0,19).replace('T',' ');
        const player=$('#player');player.src='/clip/'+item.id+'/'+c.file;player.hidden=false;
        $('#viewer').showModal();player.play().catch(()=>{});
      });
    }
    const delivery=add(tr,'td');
    const msg=add(delivery,'div','status '+item.delivery);
    if(item.delivery==='verified'){
      msg.innerHTML=icon('done');msg.append('已上传并校验');msg.title=item.remote;
    }else if(item.delivery==='uploading'||item.delivery==='queued'){
      msg.innerHTML=icon('cloud');
      msg.append(item.delivery==='queued'?'等待上传':item.progress===100?'正在校验':'上传中 '+item.progress+'%');
    }else{
      msg.title=item.error||'本机已保存';
      buttonAt(msg,item.delivery==='failed'?'重新上传':'上传','cloud',()=>action('/retry',{id:item.id}));
    }
    if(item.warning)add(delivery,'div','warn',item.warning);
    buttonAt(add(tr,'td'),'打开目录','folder',()=>action('/folder',{id:item.id}),'folder');
  }
}
$('#start').onclick=()=>action('/start');
$('#stop').onclick=()=>action('/stop',{id:state.id});
$('#remote').onclick=async()=>{
  try{await navigator.clipboard.writeText('~/FlowRUA/recordings/');toast('已复制服务器目录')}
  catch{toast('~/FlowRUA/recordings/')}
};
$('#exit').onclick=()=>$('#viewer').close();
$('#viewer').onclose=()=>{
  opened=-1;$('#large').hidden=true;$('#large').removeAttribute('src');
  const player=$('#player');player.pause();player.removeAttribute('src');player.load();player.hidden=true;
};
setInterval(()=>{if(state?.phase==='recording')$('#timer').textContent=clock((performance.now()-startAt)/1000)},125);
poll();cards.forEach((_,i)=>stream(i));
