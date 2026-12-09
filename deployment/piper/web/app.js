let token='', current=null, pending=false, requestError='', checkpointDirty=false;
const $=id=>document.getElementById(id);
const SETTINGS_KEY='tate.piper.session-settings.v1';
const SETTING_FIELDS=['checkpoint','state-input','arm-mode','ik-mode','prompt','fps','steps','threshold','speed-percent','left-gripper-close-percent','head-only','record-video','gripper-wait','joint-filter'];
const CHECKBOX_FIELDS=new Set(['state-input','head-only','record-video','gripper-wait','joint-filter']);
function saveSettings(){
  const values={};for(const id of SETTING_FIELDS)values[id]=CHECKBOX_FIELDS.has(id)?$(id).checked:$(id).value;
  try{localStorage.setItem(SETTINGS_KEY,JSON.stringify(values));}catch(e){}
}
function restoreSettings(){
  let values;try{values=JSON.parse(localStorage.getItem(SETTINGS_KEY)||'null');}catch(e){return;}
  if(!values||typeof values!=='object'||Array.isArray(values))return;
  for(const id of SETTING_FIELDS){
    if(CHECKBOX_FIELDS.has(id)){if(typeof values[id]==='boolean')$(id).checked=values[id];}
    else if(typeof values[id]==='string'){
      if(id==='arm-mode'&&!['single','bimanual'].includes(values[id]))continue;
      if(id==='ik-mode'&&!['controller','local'].includes(values[id]))continue;
      $(id).value=values[id];
    }
  }
}
function applyPacingDefault(){
  try{if(localStorage.getItem('tate.piper.pacing-revision')==='20hz-boundary-v1')return;
    $('fps').value=20;localStorage.setItem('tate.piper.pacing-revision','20hz-boundary-v1');saveSettings();
  }catch(e){$('fps').value=20;}
}
function applyExecutionDefaults(){
  try{if(localStorage.getItem('tate.piper.execution-defaults')==='steps30-speed10-v1')return;
    $('steps').value=30;$('speed-percent').value=10;
    localStorage.setItem('tate.piper.execution-defaults','steps30-speed10-v1');saveSettings();
  }catch(e){$('steps').value=30;$('speed-percent').value=10;}
}
function fail(message){$('error').hidden=!message;$('error').textContent=message||'';}
async function api(route,body){const options=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Control-Token':token},body:JSON.stringify(body)};const response=await fetch(route,options);const value=await response.json();if(!response.ok)throw new Error(value.error||response.statusText);return value;}
function options(){
  const values={left_gripper_close_percent:Number($('left-gripper-close-percent').value),prompt:$('prompt').value.trim(),head_only:$('head-only').checked,fps:Number($('fps').value),steps:Number($('steps').value),threshold:Number($('threshold').value),speed_percent:Number($('speed-percent').value),gripper_wait:$('gripper-wait').checked,ik_mode:$('ik-mode').value,joint_filter:$('joint-filter').checked};
  const checks=[['left-gripper-close-percent',$('left-gripper-close-percent').value!==''&&Number.isFinite(values.left_gripper_close_percent)&&values.left_gripper_close_percent>=0&&values.left_gripper_close_percent<=100,'Left gripper closure must be between 0 and 100%'],['speed-percent',$('speed-percent').value!==''&&Number.isInteger(values.speed_percent)&&values.speed_percent>=1&&values.speed_percent<=100,'Motion speed must be an integer between 1 and 100%'],['prompt',values.prompt.length>=1&&values.prompt.length<=1000,'Prompt must contain 1–1000 non-blank characters'],
    ['fps',$('fps').value!==''&&Number.isFinite(values.fps)&&values.fps>=1&&values.fps<=50,'Action pacing must be between 1 and 50 Hz'],
    ['steps',$('steps').value!==''&&Number.isInteger(values.steps)&&values.steps>=1&&values.steps<=50,'Steps per inference must be an integer between 1 and 50'],
    ['threshold',$('threshold').value!==''&&Number.isFinite(values.threshold)&&values.threshold>=0&&values.threshold<=1,'Gripper close threshold must be between 0 and 1']];
  for(const [id,valid,message] of checks){$(id).setCustomValidity(valid?'':message);if(!valid){$(id).reportValidity();throw new Error(message+' (received: '+$(id).value+')');}}
  return values;
}
function buttons(){if(!current)return;const x=current,phase=x.phase,active=x.session_active,free=!active&&!x.model_busy;
  $('preview_start').disabled=pending||active||x.preview_active;
  $('preview_stop').disabled=pending||!x.preview_active;
  $('load').disabled=pending||!free||x.policy_ready||!$('checkpoint').value.trim();
  $('checkpoint').readOnly=pending||active||x.model_busy||x.policy_ready;
  $('state-input').disabled=pending||active||x.model_busy||x.policy_ready;
  if(x.policy_ready)$('state-input').checked=x.state_input==='on';
  $('unload').disabled=pending||!free||!x.policy_ready;
  $('smoke').disabled=pending||!free||!x.policy_ready;
  $('reset').disabled=pending||!free;
  $('reset').textContent=$('arm-mode').value==='bimanual'?'Reset Both Arms to Zero':'Reset Right Arm to Zero';
  $('prepare').disabled=pending||!free||!x.policy_ready;
  $('run').disabled=pending||!active||!['prepared','paused'].includes(phase);
  $('pause').disabled=pending||!active||!['running','restoring'].includes(phase);
  $('stop').disabled=pending||(!active&&!x.preview_active)||phase==='stopping';
  for(const key of ['prompt','fps','steps','threshold','head-only','record-video','arm-mode','speed-percent','left-gripper-close-percent','gripper-wait','ik-mode','joint-filter'])$(key).disabled=active;
}
async function confirmCameraOwners(){
  const info=await api('/api/camera_conflicts',{});
  if(!info.owners.length)return true;
  const list=info.owners.map(p=>`PID ${p.pid}: ${p.command}\nDevices: ${p.devices.join(', ')}`).join('\n\n');
  if(!info.owners.every(p=>p.killable))throw new Error('Camera owner cannot be stopped by this account. Close it manually.\n'+list);
  const agreed=window.confirm('Target cameras are occupied:\n\n'+list+'\n\nConfirm to terminate ONLY these processes (SIGTERM, then SIGKILL if they keep holding the camera). Their work may be interrupted. Cancel leaves them running. This will not start robot motion.');
  if(!agreed)return false;
  await api('/api/terminate_camera_owners',{confirmation:info.confirmation});
  return true;
}
async function action(name){
  pending=true;requestError='';fail('');buttons();
  try{
    const body=name==='prepare'?{...options(),arm_mode:$('arm-mode').value,record_video:$('record-video').checked}:name==='reset'?{arm_mode:$('arm-mode').value}:name==='load'?{checkpoint_path:$('checkpoint').value.trim(),state_input:$('state-input').checked?'on':'off'}:{};
    if(['prepare','preview_start'].includes(name)&&!await confirmCameraOwners())return;
    await api('/api/'+name,body);
  }catch(e){requestError=e.message;fail(requestError);}finally{pending=false;await refresh();}
}
async function refresh(){try{current=await api('/api/state');const x=current;$('phase').textContent=x.phase.toUpperCase();if(!checkpointDirty||x.policy_ready){$('checkpoint').value=x.checkpoint.checkpoint;if(x.policy_ready)checkpointDirty=false;}
  $('model-status').textContent=x.policy_ready?`Model loaded · 50 × 16 EEF action chunk · Proprioception ${x.state_input==='on'?'ON':'OFF'}`:x.model_busy?'Model operation in progress…':x.checkpoint.ready?'Checkpoint files ready. Model not loaded.':'Checkpoint not ready: '+(x.checkpoint.error||'weights, norm stats or tokenizer missing');
  $('preview-status').textContent=x.preview_active?'LIVE · camera-only preview · no CAN or robot control':x.preview_detail&&x.preview_detail.event==='preview_fault'?'Preview failed: '+x.preview_detail.message:x.session_active&&!x.reset_active?'POLICY INPUT · latest inference frames':'Preview stopped · last displayed frame may be stale';
  let d=x.detail;
  // Older running servers may still report cleanup failure as the last detail.
  if(d.event==='hold_failed'){
    for(let i=x.logs.length-1;i>=0;i--){
      try{const entry=JSON.parse(x.logs[i]);if(entry.event==='fault'){d={...entry,hold_error:d.message};break;}}catch(e){}
    }
  }
  if(d.event==='reset_started'||d.event==='reset_progress')$('reset-status').textContent=`Resetting ${d.side||'selected'} arm · joints (°): ${d.joint_deg.map(v=>v.toFixed(2)).join(' / ')}${d.speed_percent!==undefined?' · speed '+d.speed_percent+'%':''}`;
  if(d.event==='reset_done')$('reset-status').textContent=`Selected arms zero complete · maximum joint error ${d.max_error_deg.toFixed(3)}° · gripper unchanged`;
  if(d.event==='reset_stopped')$('reset-status').textContent=d.message;
  const governor=x.tracking_governor_status;if(governor&&governor.progress_scale!==undefined)$('governor-status').textContent=`Tracking-aware pacing · progress ${(governor.progress_scale*100).toFixed(0)}% · error ${(governor.lead_m*1000).toFixed(1)} mm / ${governor.lead_deg.toFixed(1)}°`;

  if(['fault','hold_failed','watchdog'].includes(d.event))fail(d.message+(d.hold_error?'\nHold also failed: '+d.hold_error:''));
  else fail(requestError);
  const recording=x.recording_status||{};
  $('recording-status').textContent=recording.recording?'RECORDING · '+recording.directory:recording.event==='recording_saved'?'Saved head video and log: '+recording.directory:recording.event==='recording_error'?'Recording error: '+(recording.error||recording.message):recording.directory?'Session logs: '+recording.directory+(recording.enabled?' · video starts on Run':' · video disabled'):'No recording yet.';
  $('download-video').hidden=recording.event!=='recording_saved';
  $('download-log').hidden=!recording.directory;
  const logs=$('logs'),atBottom=logs.scrollHeight-logs.scrollTop-logs.clientHeight<60;logs.textContent=x.logs.join('\n')||'No session started.';if(atBottom)logs.scrollTop=logs.scrollHeight;buttons();saveSettings();
}catch(e){fail('Console connection: '+e.message);}}
async function init(){try{const x=await api('/api/bootstrap');token=x.token;$('speed-percent').value=x.config.ui_defaults?.speed_percent??10;$('gripper-wait').checked=false;$('checkpoint').value=x.config.checkpoint;$('arm-mode').onchange=buttons;$('checkpoint').oninput=()=>{checkpointDirty=true;buttons();};$('record-video').checked=x.config.record_video_default!==false;$('prompt').value=x.config.prompt;$('state-input').checked=x.config.state_input!=='off';const defaults=x.config.ui_defaults||{fps:20,steps:30,threshold:0.8};for(const key of ['fps','steps','threshold'])$(key).value=defaults[key];restoreSettings();applyPacingDefault();applyExecutionDefaults();checkpointDirty=$('checkpoint').value!==x.config.checkpoint;for(const id of SETTING_FIELDS){$(id).addEventListener('input',saveSettings);$(id).addEventListener('change',saveSettings);}window.addEventListener('pagehide',saveSettings);for(const name of ['load','unload','smoke','prepare','run','pause','stop','reset','preview_start','preview_stop'])$(name).onclick=()=>action(name);await refresh();if(current&&!current.session_active&&!current.preview_active){try{await api('/api/preview_start',{});await refresh();}catch(e){requestError=e.message;fail(requestError);}}setInterval(refresh,800);setInterval(()=>{if(token)api('/api/heartbeat',{}).catch(()=>{});},1000);setInterval(()=>{if(current&&(current.preview_active||(current.session_active&&!current.reset_active))){for(const role of ['head','left','right'])$('camera-'+role).src='/camera/'+role+'?t='+Date.now();}},200);}catch(e){fail(e.message);}}
init();
