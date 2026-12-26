(()=>{
'use strict';
const $=s=>document.querySelector(s);
const wait=n=>new Promise(resolve=>setTimeout(resolve,n));
const headers={'X-Piper-Preview':'2'};
const byId=[];
let active=true,swapped=false;
let globalSerial=null,calSerial=null,calBusy=false;
const calPairs=[];
const visible=()=>active&&!document.hidden;
function updateStatus(){
  const n=byId.filter(d=>d.live).length, badge=$('#online');
  const ts=byId.map(d=>d.stamp);
  badge.classList.toggle('live',visible()&&n===2);
  badge.textContent=!active?'已暂停':!visible()?'后台暂停':n===2?'双路在线':n===1?'1 / 2 在线':'等待相机';
  $('#camstatus').textContent=n===2?'接收时间差 '+Math.abs(ts[0]-ts[1])+' ms · 2 台在线':active?n+' / 2 台正在出图':'预览已暂停';
}
function setRoles(){
  const order=swapped?[1,0]:[0,1];
  order.forEach((i,index)=>{
    const d=byId[i];
    d.get('h2').textContent=i?'腕部视角':'全局视角';
    d.get('.number').textContent=i?'02':'01';
    d.el.style.order=index;
  });
}
function showMessage(d,msg){
  d.get('.shade').textContent=msg;
  d.get('.shade').hidden=false;
  d.get('.fps').textContent=!active?'暂停':'无实时帧';
  d.el.classList.remove('live');
  d.get('.dist').textContent='—';
  d.get('.valid').textContent='—';
  d.get('.point').textContent='等待深度数据';
  d.live=false;
  d.selected=null;
  updateStatus();
}
function crosshair(ctx,x,y){
  ctx.save();
  ctx.translate(x+.5,y+.5);
  ctx.strokeStyle='#fff';ctx.lineWidth=1.5;
  ctx.shadowColor='#00151c';ctx.shadowBlur=3;
  ctx.beginPath();ctx.arc(0,0,6,0,Math.PI*2);ctx.stroke();
  for(let i=0;i<4;i++){ctx.rotate(Math.PI/2);ctx.beginPath();ctx.moveTo(0,8);ctx.lineTo(0,14);ctx.stroke();}
  ctx.fillStyle='#fff';ctx.fillRect(-1,-1,2,2);ctx.restore();
}
// Local RGB overlays only. These pixels never become arm commands.
function trackBlock(d,label,candidate=false){
  if(!d.tracker){
    const buffer=document.createElement('canvas');
    buffer.width=160;buffer.height=120;
    d.tracker=buffer.getContext('2d',{willReadFrequently:true});
  }
  const ctx=d.tracker;
  ctx.drawImage(d.canvas,0,0,160,120);
  const rgb=ctx.getImageData(0,0,160,120).data;
  const mask=new Uint8Array(160*120),blue=label==='PICK_BLUE';
  for(let i=0;i<mask.length;i++){
    const r=rgb[4*i],g=rgb[4*i+1],b=rgb[4*i+2];
    mask[i]=blue?b>65&&b>1.3*g+15&&b>1.5*r+15:
      r>85&&g>65&&r>1.35*b+25&&g>1.3*b+20&&g-b>45&&g-b>.48*r&&r>.9*g;
  }
  let best=0,box=null;
  for(let i=0;i<mask.length;i++){
    if(!mask[i])continue;
    const todo=[i];mask[i]=0;
    let x0=160,y0=120,x1=0,y1=0,n=0;
    while(todo.length){
      const k=todo.pop(),x=k%160,y=Math.floor(k/160);n++;
      x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1);
      for(const v of [k-160,k+160,x?k-1:-1,x<159?k+1:-1]){
        if(mask[v]){mask[v]=0;todo.push(v);}
      }
    }
    const w=x1-x0+1,h=y1-y0+1;
    if(n>best&&n>=15&&n<2880&&w/h>.45&&w/h<2.2&&n>.35*w*h){
      best=n;box=[x0*4,y0*4,w*4,h*4];
    }
  }
  if(!box)return;
  const [x,y,w,h]=box,c=d.ctx,tx=Math.min(500,Math.max(2,x-4)),ty=Math.max(0,y-31);
  c.save();c.lineWidth=3;c.strokeStyle=blue?'#64e7ff':'#ffda6a';
  c.strokeRect(x-4,y-4,w+8,h+8);
  c.fillStyle='#09232e';c.fillRect(tx,ty,126,26);
  c.fillStyle=c.strokeStyle;c.font='bold 15px sans-serif';
  c.fillText((blue?'蓝块':'黄块')+(candidate?' · 候选':' · 实时跟踪'),tx+8,ty+18);
  c.restore();
  d.canvas.dataset.tracked=label;
}
function present(d,img,info){
  d.ctx.drawImage(img,0,0,640,480);
  d.selected=d.custom&&info.xyz&&info.xyz.length===3&&info.xyz.every(Number.isFinite)
    ?{x:info.x,y:info.y,xyz:info.xyz.slice()}:null;
  delete d.canvas.dataset.tracked;
  if(window.realTracking&&d.mode==='rgb'&&window.showCandidates&&performance.now()<window.trackUntil){
    trackBlock(d,'PICK_BLUE',true);trackBlock(d,'PICK_YELLOW',true);
    delete d.canvas.dataset.tracked;
  }else if(window.realTracking&&d.mode==='rgb'&&window.trackLabel&&performance.now()<window.trackUntil){
    trackBlock(d,window.trackLabel);
  }
  if(d.custom)crosshair(d.ctx,info.x,info.y);
  d.stamp=info.time;d.live=true;d.last=performance.now();d.after=info.seq;
  d.el.classList.add('live');d.get('.shade').hidden=true;
  d.get('.scale').hidden=d.mode!=='depth';
  d.get('.fps').textContent=info.fps.toFixed(1)+' FPS';
  d.get('.dist').textContent=info.xyz?(info.xyz[2]/10).toFixed(1)+' cm':'无深度';
  d.get('.valid').textContent=info.valid.toFixed(1)+'%';
  d.get('.point').textContent=info.xyz?['X','Y','Z'].map((s,i)=>s+' '+Math.round(info.xyz[i])).join('   ')+' mm':'当前测点深度缺失或跨越物体边缘';
  d.get('.reset span').textContent=d.custom?info.x+', '+info.y:'中心';
  d.canvas.dataset.sequence=String(info.seq);d.canvas.dataset.imager=info.imager;
}
async function loop(d){
  while(true){
    if(!visible()){await wait(140);continue;}
    const version=d.version;
    try{
      const mode=d.mode;
      const url='/frame/'+d.id+'?after='+d.after+'&mode='+mode+'&x='+d.x+'&y='+d.y;
      const res=await fetch(url,{headers,cache:'no-store',signal:AbortSignal.timeout(3300)});
      if(res.status===204){
        if(!d.live||performance.now()-d.last>800)showMessage(d,res.headers.get('X-State')==='offline'?'未收到相机画面，正在重试…':'正在连接相机…');
        await wait(140);continue;
      }
      if(!res.ok)throw new Error('stream '+res.status);
      const info=JSON.parse(res.headers.get('X-Frame'));
      const image=await createImageBitmap(await res.blob());
      try{if(visible()&&version===d.version)present(d,image,info);}finally{image.close();}
    }catch{
      if(visible())showMessage(d,'本地服务未响应，正在重新连接…');
      await wait(950);
    }
  }
}
function create(id){
  const el=$('#panel').content.firstElementChild.cloneNode(true);
  const get=s=>el.querySelector(s),canvas=get('canvas');
  const d={id,el,get,canvas,ctx:canvas.getContext('2d',{alpha:false}),x:320,y:240,custom:false,
           after:-1,version:0,live:false,mode:'rgb',plane:'rgb',last:0,stamp:0};
  for(const b of el.querySelectorAll('[data-mode]'))b.onclick=()=>{
    d.mode=b.dataset.mode;d.version++;
    if(d.mode!=='depth'&&d.plane!==d.mode){d.plane=d.mode;d.x=320;d.y=240;d.custom=false;}
    for(const chip of el.querySelectorAll('[data-mode]'))chip.setAttribute('aria-pressed',String(chip===b));
  };
  const enlarge=async()=>{
    if(document.fullscreenElement)await document.exitFullscreen();
    else await el.requestFullscreen();
  };
  get('.expand').onclick=enlarge;
  canvas.ondblclick=enlarge;
  canvas.onclick=e=>{
    if(!d.live||e.detail>1)return;
    const r=canvas.getBoundingClientRect(),k=Math.min(r.width/640,r.height/480);
    const u=Math.floor((e.clientX-r.left-(r.width-k*640)/2)/k);
    const v=Math.floor((e.clientY-r.top-(r.height-k*480)/2)/k);
    if(u>=0&&u<640&&v>=0&&v<480){d.x=u;d.y=v;d.custom=true;d.version++;}
  };
  get('.reset').onclick=()=>{d.x=320;d.y=240;d.custom=false;d.version++;};
  $('#cameras').append(el);byId.push(d);
}
function showFeedback(report){
  const age=report&&Number.isFinite(report.checked_at)?Date.now()/1000-report.checked_at:Infinity;
  const fresh=Boolean(report&&report.live===true&&!report.error&&age>=0&&age<=2.5);
  const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
  const joints=fresh&&vector(report.joint_deg,6)?report.joint_deg:null;
  const pose=fresh&&vector(report.pose_mm_deg,6)?report.pose_mm_deg:null;
  const state=$('#feedback-state');
  state.textContent=fresh?(joints?'实时反馈':'反馈不完整'):(report?.live?'反馈已超时':'等待反馈');
  if(fresh&&joints){
    const mode=report.control_mode===2?(report.teach_status===1?'示教记录中':report.teach_status===2?'示教已结束 · 未切换 CAN':report.teach_status===3?'示教回放中':'示教模式'):report.control_mode===1?'CAN 模式':report.control_mode===0?'待机':'模式 '+String(report.control_mode??'待确认');
    state.textContent=mode+(Number.isInteger(report.enabled_count)?' · 使能 '+report.enabled_count+'/6':'');
    if(report.arm_status||report.fault_bits)state.textContent='状态异常 · '+state.textContent;
  }
  state.classList.toggle('live',Boolean(fresh&&joints&&!report.arm_status&&!report.fault_bits));
  $('#feedback-joints').textContent=Array.from({length:6},(_,i)=>'J'+(i+1)+' '+(joints?joints[i].toFixed(1)+'°':'—')).join(' · ');
  $('#feedback-pose').textContent=pose?pose.map((v,i)=>['X','Y','Z','RX','RY','RZ'][i]+' '+v.toFixed(1)+(i<3?' mm':'°')).join('  /  '):'—';
  $('#feedback-gripper').textContent=fresh&&Number.isFinite(report.gripper_mm)?report.gripper_mm.toFixed(1)+' mm':'—';
  $('#feedback-arm-status').textContent=fresh&&Number.isInteger(report.arm_status)?'0x'+report.arm_status.toString(16).toUpperCase().padStart(2,'0'):'—';
  $('#feedback-enabled').textContent=fresh&&Number.isInteger(report.enabled_count)&&report.enabled_count>=0&&report.enabled_count<=6?report.enabled_count+' / 6':'—';
  $('#feedback-time').textContent=fresh?new Date(report.checked_at*1000).toLocaleTimeString('zh-CN',{hour12:false}):'—';
}
async function inventory(){
  try{
    const r=await fetch('/inventory',{headers,cache:'no-store',signal:AbortSignal.timeout(3000)});
    if(!r.ok)throw new Error();
    const a=await r.json();
    globalSerial=Array.isArray(a.serials)&&/^\d+$/.test(a.serials[0])?String(a.serials[0]):null;
    byId.forEach((d,i)=>{d.get('.serial').textContent=a.serials[i];});
    if(!window.listening){
      const mic=$('#micstatus');
      mic.textContent=a.mic?(a.mic.selected.includes('英特尔')?'Intel 麦克风阵列':'输入设备已识别')+' · 未采集':('mic' in a?'未确认设备':'检测中');
    }
    const report=a.can_report;
    showFeedback(report);
    let canText=a.can?.length?'USB-CAN 通道 '+a.can.join('、')+' · 关节反馈未验证':('can' in a?'未检测到 USB-CAN':'检测中');
    if(report){
      const at=new Date(report.checked_at*1000).toLocaleTimeString('zh-CN',{hour12:false});
      const frames=Number.isFinite(report.feedback_hz)?Math.round(report.feedback_hz)+' Hz':(report.rx_frames===0?'0 帧':'收到 '+report.rx_frames+' 帧');
      canText=at+' 检测 · '+(report.error?'USB-CAN 读取失败':frames+' · '+(report.complete?'六轴反馈齐全':'六轴反馈未齐'));
    }
    $('#canstatus').textContent=canText;
  }catch{
    $('#canstatus').textContent='通信检测状态暂不可用';
    showFeedback(null);
  }
  finally{setTimeout(inventory,500);}
}
function calSelection(){
  const d=byId[0];
  if(!d||!d.live||performance.now()-d.last>1000||!d.custom||!d.selected
      ||d.selected.x!==d.x||d.selected.y!==d.y)return null;
  return d.selected.xyz;
}
function calBase(){
  const fields=['#cal-x','#cal-y','#cal-z'].map(id=>$(id).value.trim());
  if(fields.some(v=>v===''))return null;
  const values=fields.map(Number);
  return values.every(Number.isFinite)?values:null;
}
function updateCalibration(){
  if(!$('#camera-calibration').open)return;
  const xyz=calSelection();
  const same=Boolean(globalSerial&&(!calSerial||calSerial===globalSerial));
  $('#cal-camera').textContent=xyz?'相机 XYZ (mm)  '+xyz.map(v=>Number(v).toFixed(1)).join(' / '):
    '请在全局画面点击实体点，等待有效深度';
  $('#cal-add').disabled=calBusy||!xyz||!same||!calBase()||calPairs.length>=9;
  $('#cal-undo').disabled=calBusy||!calPairs.length;
  $('#cal-compute').disabled=calBusy||calPairs.length!==9||!same;
}
function renderPairs(){
  $('#cal-count').textContent=calPairs.length+' / 9';
  const list=$('#cal-pairs');
  list.replaceChildren();
  calPairs.forEach((p,i)=>{
    const li=document.createElement('li');
    li.textContent=(i<6?'拟合':'验证')+' · 相机 '+p.camera_mm.map(v=>Number(v).toFixed(1)).join(', ')+
      ' → 基座 '+p.base_mm.map(v=>Number(v).toFixed(1)).join(', ');
    list.append(li);
  });
  updateCalibration();
}
$('#camera-calibration').addEventListener('toggle',updateCalibration);
for(const id of ['#cal-x','#cal-y','#cal-z'])$(id).addEventListener('input',updateCalibration);
$('#cal-add').onclick=()=>{
  const xyz=calSelection(),base=calBase();
  if(calBusy||!xyz||!base||!globalSerial||calPairs.length>=9||(calSerial&&calSerial!==globalSerial))return;
  calSerial=globalSerial;
  calPairs.push({camera_mm:xyz.slice(),base_mm:base.slice()});
  for(const id of ['#cal-x','#cal-y','#cal-z'])$(id).value='';
  byId[0].get('.reset').click();
  $('#cal-message').textContent=calPairs.length===9?'点位已齐，可以计算标定。':'已采集，请选择下一个实体点。';
  renderPairs();
};
$('#cal-undo').onclick=()=>{
  if(calBusy||!calPairs.length)return;
  calPairs.pop();
  if(!calPairs.length)calSerial=null;
  $('#cal-message').textContent='已撤销上一点。';
  renderPairs();
};
$('#cal-compute').onclick=async()=>{
  if(calBusy||calPairs.length!==9||!calSerial||calSerial!==globalSerial)return;
  calBusy=true;updateCalibration();
  $('#cal-message').textContent='正在计算标定…';
  try{
    const r=await fetch('/calibration',{method:'POST',headers:{...headers,'Content-Type':'application/json'},
      body:JSON.stringify({serial:calSerial,pairs:calPairs}),signal:AbortSignal.timeout(12000)});
    const data=await r.json();
    if(!r.ok||data.ok!==true)throw new Error(typeof data.error==='string'?data.error:'标定失败');
    if(!Number.isFinite(data.check_rms_mm)||!Number.isFinite(data.check_max_mm))throw new Error('验证误差数据无效');
    $('#cal-message').textContent='标定计算完成 · 验证 RMS '+data.check_rms_mm.toFixed(2)+' mm · 最大 '+data.check_max_mm.toFixed(2)+' mm';
  }catch(e){$('#cal-message').textContent='标定失败 · '+e.message;}
  finally{calBusy=false;updateCalibration();}
};
setInterval(updateCalibration,250);
const waypointStages={reference:'参考位',above:'蓝块上方',grasp:'抓取位'};
const waypoints=new Map();
let waypointBusy=false;
function renderWaypoints(){
  $('#waypoint-count').textContent=waypoints.size+' / 3';
  const list=$('#waypoint-list');
  list.replaceChildren();
  for(const stage of Object.keys(waypointStages)){
    const p=waypoints.get(stage);
    if(!p)continue;
    const li=document.createElement('li');
    li.textContent=waypointStages[stage]+' · '+p.joint_deg.map((v,i)=>'J'+(i+1)+' '+v.toFixed(1)+'°').join(' / ')+
      ' · 夹爪 '+(Number.isFinite(p.gripper_mm)?p.gripper_mm.toFixed(1)+' mm':'未知')+
      (typeof p.filename==='string'?' · '+p.filename:'');
    list.append(li);
  }
  document.querySelectorAll('#waypoint-record [data-stage]').forEach(b=>b.disabled=waypointBusy);
}
document.querySelectorAll('#waypoint-record [data-stage]').forEach(b=>b.onclick=async()=>{
  const stage=b.dataset.stage;
  if(waypointBusy||!Object.hasOwn(waypointStages,stage))return;
  waypointBusy=true;renderWaypoints();
  $('#waypoint-message').textContent='正在采集'+waypointStages[stage]+'…';
  try{
    const r=await fetch('/waypoint',{method:'POST',headers:{...headers,'Content-Type':'application/json'},
      body:JSON.stringify({stage}),signal:AbortSignal.timeout(12000)});
    const p=await r.json();
    if(!r.ok||p.ok!==true)throw new Error(typeof p.error==='string'?p.error:'采集失败');
    if(p.stage!==stage||!Array.isArray(p.joint_deg)||p.joint_deg.length!==6||!p.joint_deg.every(Number.isFinite))
      throw new Error('位姿反馈数据无效');
    waypoints.set(stage,p);
    $('#waypoint-message').textContent=waypointStages[stage]+'已保存'+
      (Number.isFinite(p.samples)?' · '+p.samples+' 个样本':'');
  }catch(e){$('#waypoint-message').textContent='采集未完成 · '+e.message;}
  finally{waypointBusy=false;renderWaypoints();}
});
function visibility(){
  byId.forEach(d=>{
    d.version++;
    if(!visible()){
      d.ctx.clearRect(0,0,640,480);
      showMessage(d,active?'后台暂停':'预览已暂停');
    }else showMessage(d,'正在恢复实时画面…');
  });
  updateStatus();
}
create(0);create(1);setRoles();inventory();
$('#swapBtn').onclick=()=>{swapped=!swapped;setRoles();};
$('#toggle').onclick=()=>{
  active=!active;if(!active&&listening)voice('stop');
  $('#toggle span').textContent=active?'暂停预览':'继续预览';
  $('#toggle use').setAttribute('href',active?'#pause':'#play');visibility();
};
document.addEventListener('visibilitychange',visibility);
setInterval(()=>{
  for(const d of byId)if(d.live&&performance.now()-d.last>1000)showMessage(d,'画面超时，正在重连…');
  updateStatus();
},350);
byId.forEach(d=>void loop(d));
})();

;(()=>{
const $=q=>document.querySelector(q),headers={'X-Piper-Preview':'2'};
const phases={idle:'等待任务',recognizing:'识别指令',locating:'定位目标',planning:'规划轨迹',
  approach:'接近目标',grasp:'抓取',lift:'抬升',verify:'验证',succeeded:'任务完成',
  blocked:'执行受阻',failed:'任务失败',cancelled:'已取消',paused:'已暂停'};
const labels={PICK_BLUE:'蓝色方块',PICK_YELLOW:'黄色方块'};
let task=null,owner=false,voiceBusy=false,requestVersion=0,taskBusy=false,frameUrl=null,frameKey='',hiddenTaskId=null,voiceState=null;
const mode=()=>$('#task-mode').value==='sim'?'sim':'real';
function modeNote(){
  $('#mode-note').textContent=mode()==='sim'?'仿真使用保存的场景，方块位置不会实时跟随':'真机执行需加载实测标定、夹爪中心与现场轨迹';
}
async function request(path,body,post=false){
  const r=await fetch(path,{method:post||body!==undefined?'POST':'GET',cache:'no-store',
    headers:body===undefined?headers:{...headers,'Content-Type':'application/json'},
    body:body===undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(4000)});
  if(!r.ok)throw new Error('服务请求失败');
  return r;
}
function clearFrame(){
  frameKey='';
  if(frameUrl)URL.revokeObjectURL(frameUrl);
  frameUrl=null;$('#task-sim').hidden=true;
  $('#task-frame').removeAttribute('src');$('#task-large').removeAttribute('src');
  if($('#task-dialog').open)$('#task-dialog').close();
}
async function updateFrame(t){
  const simulated=Array.isArray(t.events)&&t.events.some(e=>e&&['approach','grasp','lift','verify'].includes(e.phase));
  if(mode()!=='sim'||t.mode!=='sim'||t.id===hiddenTaskId||!simulated||!Number.isInteger(t.id)||
    (!t.active&&!['succeeded','failed'].includes(t.phase))){
    clearFrame();return;
  }
  const key=String(t.id);
  if(frameKey&&frameKey!==key)clearFrame();
  frameKey=key;
  try{
    const r=await request('/task/frame?id='+encodeURIComponent(key));
    if(frameKey!==key)return;
    if(r.status===204){if(!frameUrl)clearFrame();return;}
    const blob=await r.blob();
    if(frameKey!==key||!blob.type.startsWith('image/'))return;
    const url=URL.createObjectURL(blob),old=frameUrl;
    frameUrl=url;$('#task-frame').src=url;$('#task-large').src=url;$('#task-sim').hidden=false;
    $('#task-sim figcaption').textContent=(t.active?'仿真画面':'仿真最后一帧')+' · #'+t.id;
    if(old)URL.revokeObjectURL(old);
  }catch{if(frameKey===key&&!frameUrl)clearFrame();}
}
function summary(t){
  const visible=t&&t.id!==hiddenTaskId&&t.mode===mode()&&t.id>0;
  const isVoice=visible&&t.source==='voice'&&voiceState?.running;
  const isText=visible&&t.source==='text';
  const seconds=t?.metrics?.inference_s??t?.inference_s;
  const result=visible&&t.label?(labels[t.label]||t.label):'';
  $('#text-command').hidden=!isText;
  $('#text-command').textContent=isText?'文字指令 · '+t.text:'';
  const outcome=visible&&['succeeded','failed','blocked','cancelled','paused'].includes(t.phase)?t.detail:'';
  $('#intent').textContent=(isText||isVoice)?[result,phases[t.phase],Number.isFinite(seconds)?'推理 '+seconds.toFixed(2)+' 秒':'',outcome].filter(Boolean).join(' · '):
    (voiceState?.running?'等待语音指令':'等待任务');
  if((isText||isVoice)&&['succeeded','failed','blocked','cancelled','paused'].includes(t.phase)){
    $('#intent').title=t.detail||'';
  }else $('#intent').removeAttribute('title');
}
function origin(t){
  const env=mode()==='real'?'真机 PiPER':'仿真';
  const source=t?.source==='voice'?'语音':t?.source==='text'?'文字':'未知来源';
  $('#task-origin').textContent='当前环境 · '+env+(t?.id>0?'  /  末次任务 · '+(t.mode==='real'?'真机':'仿真')+' · '+source+' · #'+t.id:'');
}
function emptyView(){
  $('#task-phase').textContent=phases.idle;$('#task-phase').dataset.phase='idle';
  $('#task-target').textContent='目标 · —';
  $('#task-motion').textContent=mode()==='real'?'未下发真机动作':'等待仿真动作';
  $('#task-detail').textContent='请选择指令以开始当前环境的任务。';
  $('#task-metrics').hidden=true;$('#task-metrics').textContent='';
  [...$('#task-steps').children].forEach(el=>el.classList.remove('done','current'));
  window.realTracking=mode()==='real';window.trackLabel=null;window.showCandidates=false;
}
function render(t){
  if(!t||!Object.hasOwn(phases,t.phase)||!['real','sim'].includes(t.mode))return;
  if(frameKey&&(frameKey!==String(t.id)||t.mode!=='sim'||['paused','cancelled'].includes(t.phase)))clearFrame();
  task=t;
  const running=t.active===true, locked=running||window.listening===true||taskBusy;
  if(running&&!taskBusy&&mode()!==t.mode){$('#task-mode').value=t.mode;modeNote();}
  $('#task-mode').disabled=locked||voiceBusy;
  origin(t);
  if(!running&&(t.id===hiddenTaskId||t.mode!==mode())){emptyView();summary(t);return;}
  window.realTracking=mode()==='real'&&t.mode==='real';
  $('#task-phase').textContent=phases[t.phase];
  $('#task-phase').dataset.phase=t.phase;
  $('#task-target').textContent='目标 · '+(labels[t.label]||'—');
  const simMotion=Array.isArray(t.events)&&t.events.some(e=>e&&['approach','grasp','lift','verify'].includes(e.phase));
  $('#task-motion').textContent=t.mode==='sim'?'仿真 · '+(simMotion?'已执行仿真动作':'等待仿真动作'):
    (t.delivery_unknown?'下发状态未知':t.motion_sent?'已下发真机动作':'未下发真机动作');
  $('#task-detail').textContent=typeof t.detail==='string'?t.detail:'';
  const step=Number.isInteger(t.step)?Math.min(6,Math.max(0,t.step)):-1;
  const progress={recognizing:0,locating:1,planning:2,approach:3,grasp:4,lift:5,verify:6,succeeded:7};
  const stage=Object.hasOwn(progress,t.phase)?progress[t.phase]:step;
  [...$('#task-steps').children].forEach((el,i)=>{
    el.classList.toggle('done',i<stage);
    el.classList.toggle('current',i===stage&&running);
  });
  const m=t.metrics&&typeof t.metrics==='object'?t.metrics:{};
  const names={width_mm:'夹爪开度',lift_mm:'抬升',depth_mm:t.mode==='sim'?'末端距离':'深度'};
  const values=Object.entries(names).filter(([k])=>Number.isFinite(m[k])).map(([k,n])=>n+' '+m[k].toFixed(1)+' mm');
  $('#task-metrics').textContent=values.join(' · ');$('#task-metrics').hidden=!values.length;
  window.trackLabel=window.realTracking&&labels[t.label]?t.label:null;
  window.trackUntil=performance.now()+1200;
  window.showCandidates=window.realTracking&&window.listening&&!window.trackLabel;
  summary(t);
}
function problem(message){$('#task-detail').textContent=message;}
async function send(path,body){
  const n=++requestVersion;taskBusy=true;
  try{
    const t=await (await request(path,body)).json();
    if(n===requestVersion)render(t);
  }catch{if(n===requestVersion)problem('任务服务暂不可用，请查看连接状态。');}
  finally{if(n===requestVersion){taskBusy=false;$('#task-mode').disabled=!!task?.active||!!window.listening;}}
}
function submit(text){
  if(!text.trim())return;
  return send('/task',{text:text.trim(),mode:mode()});
}
$('#command').onsubmit=e=>{e.preventDefault();void submit($('#typed').value);};
document.querySelectorAll('[data-cmd]').forEach(b=>b.onclick=()=>void submit(b.dataset.cmd));
$('#task-pause').onclick=()=>void send('/task/pause',{});
$('#task-cancel').onclick=()=>void send('/task/cancel',{});
$('#task-mode').onchange=()=>{
  ++requestVersion;taskBusy=false;hiddenTaskId=task?.id??null;clearFrame();
  modeNote();
  origin(task);emptyView();summary(task);
};
$('#task-expand').onclick=()=>{if(frameUrl)$('#task-dialog').showModal();};
$('#task-close').onclick=()=>$('#task-dialog').close();
async function voice(action){
  if(voiceBusy&&action==='keep')return;
  if(voiceBusy&&action)return;
  if(action==='start')owner=true;
  if(action==='stop')owner=false;
  voiceBusy=true;
  if(action==='start')$('#task-mode').disabled=true;
  try{
    const path=action===''?'/voice':'/voice/'+action+(action==='start'?'?mode='+mode():'');
    const r=await request(path,undefined,!!action);
    const v=await r.json();voiceState=v;window.listening=v.running===true;
    $('#talk span').textContent=v.running?'停止语音':'开始语音';
    $('#talk').setAttribute('aria-pressed',String(v.running));
    $('#message').textContent=v.running?(v.message||'正在收音'):'语音未开启';
    $('#transcript').textContent=v.running?(v.text||'—'):'';
    $('#transcript').hidden=!v.running;
    summary(task);
    $('#task-mode').disabled=!!task?.active||window.listening||taskBusy;
    if(!v.running&&!action)owner=false;
    if(v.running)$('#micstatus').textContent='正在收音 · 电平 '+v.level+'%';
    else if($('#micstatus').textContent.includes('收音'))$('#micstatus').textContent='Intel 麦克风阵列 · 未采集';
  }catch{$('#message').textContent='语音服务连接中…';}
  finally{voiceBusy=false;$('#task-mode').disabled=!!task?.active||!!window.listening||taskBusy;}
}
window.listening=false;window.voice=voice;
$('#talk').onclick=()=>void voice(window.listening?'stop':'start');
let polling=false;
async function poll(){
  if(polling||document.hidden)return;
  polling=true;
  const n=requestVersion;
  try{
    if(!taskBusy){
      const t=await (await request('/task')).json();
      if(n===requestVersion&&!taskBusy){render(t);await updateFrame(t);}
    }
    if(!voiceBusy)await voice(owner&&window.listening?'keep':'');
  }catch{if(n===requestVersion)problem('任务状态连接中断，当前执行状态未知。');}
  finally{polling=false;}
}
setInterval(()=>void poll(),350);void poll();
document.addEventListener('visibilitychange',()=>{if(document.hidden&&owner)void voice('stop');});
})();
