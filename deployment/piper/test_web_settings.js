// Browser-state regression checks without opening cameras or robot sessions.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(__dirname+'/web/app.js','utf8').replace(/init\(\);\s*$/,'');
const html=fs.readFileSync(__dirname+'/web/index.html','utf8');
async function page(storage,{loaded=false}={}){
  const nodes={};for(const match of html.matchAll(/id="([^"]+)"/g))nodes[match[1]]={value:'',checked:false,scrollHeight:0,scrollTop:0,clientHeight:0,listeners:{},addEventListener(kind,fn){this.listeners[kind]=fn;},setCustomValidity(){},reportValidity(){}};
  nodes['arm-mode'].value='single';
  const config={checkpoint:'/models/current',prompt:'default prompt',state_input:'on',limits:{speed_percent:20},ui_defaults:{fps:30,steps:50,threshold:.8}};
  const state={phase:'idle',policy_ready:loaded,state_input:'on',session_active:false,model_busy:false,preview_active:true,checkpoint:{checkpoint:config.checkpoint,ready:true},detail:{},logs:[]};
  const context={document:{getElementById:id=>nodes[id]},window:{addEventListener(){}},localStorage:storage,setInterval(){},fetch:async route=>({ok:true,json:async()=>route==='/api/bootstrap'?{token:'test',config}:state})};
  vm.createContext(context);vm.runInContext(source,context);await vm.runInContext('init()',context);
  return {nodes,context,refresh:()=>vm.runInContext('refresh()',context)};
}
(async()=>{
 const data=new Map(),storage={getItem:key=>data.get(key)||null,setItem:(key,value)=>data.set(key,value)};
 const first=await page(storage);assert.equal(first.nodes['speed-percent'].value,20);
 const values={'checkpoint':'/models/draft','arm-mode':'bimanual','prompt':'my bowl task','fps':'17','steps':'12','threshold':'0.65','speed-percent':'35'};
 const checks={'state-input':false,'head-only':true,'record-video':false,'gripper-wait':true};
 for(const [id,value] of Object.entries(values)){first.nodes[id].value=value;if(first.nodes[id].oninput)first.nodes[id].oninput();first.nodes[id].listeners.input();}
 for(const [id,value] of Object.entries(checks)){first.nodes[id].checked=value;first.nodes[id].listeners.change();}
 await first.refresh();assert.equal(first.nodes.checkpoint.value,'/models/draft');
 const second=await page(storage);
 for(const [id,value] of Object.entries(values))assert.equal(second.nodes[id].value,value,id);
 for(const [id,value] of Object.entries(checks))assert.equal(second.nodes[id].checked,value,id);
 const live=await page(storage,{loaded:true});assert.equal(live.nodes.checkpoint.value,'/models/current');assert.equal(live.nodes['state-input'].checked,true);assert.equal(live.nodes['speed-percent'].value,'35');
 const corrupt=await page({getItem:()=>'{broken',setItem(){}});assert.equal(corrupt.nodes['speed-percent'].value,20);
 const unavailable=await page({getItem(){throw Error('disabled');},setItem(){throw Error('disabled');}});assert.equal(unavailable.nodes['speed-percent'].value,20);
 console.log('PASS: defaults, all-field reload persistence, checkpoint drafts, loaded-model truth, corrupt/unavailable storage');
})().catch(error=>{console.error(error);process.exitCode=1;});
