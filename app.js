import {createViewer,colors,labels} from "./viewer.js";
import {labelFile} from "./nifti.js";
import {deviceForCompute} from "./inference.js";

const $=id=>document.getElementById(id);
const selected=id=>$(id).files[0];
const pair=()=>$("pair").checked;
const segmentPlan=()=>["plif","tlif","ield","teld","ube"].includes($("procedure").value);
const bilateral=()=>["laminectomy","plif"].includes($("procedure").value);
const levels=()=>pair()?[$("level").value,$("adjacent").value]:[$("level").value];
const visible=new Set();
let ready=false,busy=false,viewer,planner,result;
let scans=[null,null];
const complete=()=>scans[0]&&(!pair()||scans[1]);

function status(message,error=false){
  $("status").textContent=message;
  $("status").classList.toggle("error",error);
}

function update(){
  for(const id of ["level","adjacent","pair","primary","secondary","procedure","side"]) $(id).disabled=busy;
  $("neighbor").hidden=!pair();
  $("side").disabled=busy||bilateral();
  if(bilateral())$("side").value="";
  else if(!$("side").value)$("side").value="left";
  $("fileName").textContent=selected("primary")?.name||"选择单椎 CT";
  $("secondName").textContent=selected("secondary")?.name||"选择相邻椎 CT";
  $("requirement").textContent=segmentPlan()?"需要同一病例的两个相邻椎体。":"使用主椎 "+$("level").value+" 的分割结果。";
  $("run").disabled=busy||!ready||!selected("primary")||(pair()&&!selected("secondary"))||!!complete();
  $("clear").disabled=!selected("primary")&&!selected("secondary")&&!busy;
  $("clear").textContent=busy?"取消并清空":"清空";
  $("plan").disabled=busy||!ready||!scans[0]||(segmentPlan()&&(!pair()||!scans[1]));
  $("result").hidden=!result;
  $("overlayLabel").hidden=!result;
  $("progress").hidden=!busy;
}

function neighbors(){
  const n=Number($("level").value.slice(1));
  const options=[n-1,n+1].filter(i=>i>0&&i<=5).map(i=>new Option("L"+i,"L"+i));
  $("adjacent").replaceChildren(...options);
}

function save(blob,name){
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);
  a.download=name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}

function style(){
  viewer?.setStyle(Number($("opacity").value)/100,visible);
}

function clearPlan(){
  result=null;
  viewer?.showPlan(null);
  $("opacity").value=100;
  style();
  $("summary").textContent="";
  if(ready)status(scans[0]?"可核对分割、选择术式并生成规划。":"请选择已裁剪的腰椎灰度 CT。");
  update();
}

function display(){
  clearPlan();
  const data=scans.filter(Boolean);
  const active=!!data.length;
  $("poster").hidden=active;
  for(const id of ["canvas","camera","tools","legend"])$(id).hidden=!active;
  $("reset").disabled=!active;
  $("dimensions").textContent=data.map((ct,i)=>levels()[i]+" · "+ct.shape.join("×")).join("  ");
  viewer?.setBones(data);
  $("legend").replaceChildren();
  visible.clear();
  const found=new Set(data.flatMap(ct=>ct.parts.map(p=>p.id)));
  for(const id of [...found].sort()){
    visible.add(id);
    const button=document.createElement("button"),dot=document.createElement("i");
    dot.style.background=colors[id];
    button.append(dot,labels[id]);
    button.setAttribute("aria-pressed","true");
    button.onclick=()=>{
      if(visible.has(id))visible.delete(id);else visible.add(id);
      button.setAttribute("aria-pressed",String(visible.has(id)));
      style();
    };
    $("legend").append(button);
  }
  $("downloads").replaceChildren();
  data.forEach((ct,i)=>{
    const button=document.createElement("button"),level=levels()[i];
    button.textContent="下载 "+level+" 标签 .nii";
    button.onclick=()=>save(labelFile(ct),level+"_seg.nii");
    $("downloads").append(button);
  });
  style();
}

function invalidate(primary){
  planner?.terminate();
  planner=null;
  if(primary)scans[0]=null;
  scans[1]=null;
  display();
}

function request(worker,message,report){
  return new Promise((resolve,reject)=>{
    worker.onerror=e=>reject(Error(e.message||"计算组件加载失败，请检查网站文件。"));
    worker.onmessage=({data})=>{
      if(data.error)reject(Error(data.error));
      else if(data.result)resolve(data.result);
      else report(data.progress,data.fraction);
    };
    worker.postMessage(message);
  });
}

async function compute(fn){
  busy=true;
  clearPlan();
  $("progress").removeAttribute("value");
  try { await fn(); }
  catch(e){
    planner?.terminate();
    planner=null;
    status(e.message,true);
  } finally { busy=false;update(); }
}

$("run").onclick=()=>compute(async()=>{
  const files=pair()?[selected("primary"),selected("secondary")]:[selected("primary")];
  if(files.length===2&&files[0].name===files[1].name&&files[0].size===files[1].size&&
      files[0].lastModified===files[1].lastModified)throw Error("请为两个层级选择不同的单椎 CT。");
  const started=performance.now();
  for(const [i,file] of files.entries()){
    if(scans[i])continue;
    status("正在读取 "+levels()[i]+" 的灰度数据");
    const worker=new Worker("./segment-worker.js",{type:"module"});
    try {
      scans[i]=await request(worker,file,(message,fraction)=>{
        status(levels()[i]+" · "+message);
        $("progress").value=(i+fraction)/files.length;
      });
    } finally {worker.terminate();}
    display();
  }
  status("分割完成 · "+((performance.now()-started)/1000).toFixed(1)+" 秒。拖动旋转，滚轮缩放，点击结构名称切换显隐。");
  if(matchMedia("(max-width:740px)").matches)$("canvas").scrollIntoView({block:"center"});
});

$("plan").onclick=()=>compute(async()=>{
  const order=segmentPlan()?[0,1].sort((a,b)=>levels()[a].localeCompare(levels()[b])):[0];
  const task={procedure:$("procedure").value,side:$("side").value||null};
  task[segmentPlan()?"segment":"level"]=order.map(i=>levels()[i]).join("-");
  const volumes=order.map(i=>{
    const {shape,labels,affine}=scans[i];
    return {shape,labels,affine};
  });
  status(planner?"正在计算规划几何":"正在载入浏览器规划组件，首次下载约 31 MB");
  planner ||= new Worker("./planner-worker.js");
  const plan=await request(planner,{task,volumes},message=>status(message));
  viewer.showPlan(plan);
  $("overlay").checked=true;
  $("opacity").value=plan.channels.length?29:78;
  style();
  const lines=plan.planes.map(p=>p.label);
  for(const c of plan.channels){
    const name={inst_p:"器械通道",scp_p:"内镜通道"}[c.from]||"通道";
    lines.push(name+"直径 "+(2*c.radius).toFixed(2)+" mm · 长 "+c.length_mm.toFixed(1)+" mm");
  }
  if(plan.screw?.visualization_only) lines.push("仅几何预览，未达到研究规格最小直径。");
  $("summary").textContent=lines.join("\n");
  result=plan;
  status("自动规划完成 · "+(task.segment||task.level)+" · "+$("procedure").selectedOptions[0].text+" · "+(task.side?$("side").selectedOptions[0].text:"双侧"));
  if(matchMedia("(max-width:740px)").matches)$("canvas").scrollIntoView({block:"center"});
});

$("export").onclick=()=>save(new Blob([JSON.stringify(result,null,2)],{type:"application/json"}),
  [result.task.segment||result.task.level,result.procedure,result.task.side].filter(Boolean).join("_")+".json");
$("help").onclick=()=>$("instructions").showModal();
$("close").onclick=()=>$("instructions").close();
$("primary").onchange=()=>invalidate(true);
$("secondary").onchange=()=>invalidate(false);
$("level").onchange=()=>{neighbors();$("secondary").value="";invalidate(true);};
$("adjacent").onchange=()=>{$("secondary").value="";invalidate(false);};
$("pair").onchange=()=>{
  $("secondary").value="";
  if(!pair()&&segmentPlan())$("procedure").value="pedicle_screw";
  invalidate(false);
};
$("procedure").onchange=()=>{
  if(segmentPlan()&&!pair())$("pair").checked=true;
  clearPlan();
  if(segmentPlan()&&!scans[1]&&ready)status("请添加相邻椎 CT 并完成分割。");
};
$("side").onchange=clearPlan;
$("clear").onclick=()=>{
  if(busy){location.reload();return;}
  $("primary").value=$("secondary").value="";
  invalidate(true);
};
$("opacity").oninput=style;
$("overlay").onchange=()=>viewer.togglePlan($("overlay").checked);
$("reset").onclick=()=>viewer.reset();
for(const button of $("camera").children)button.onclick=()=>viewer.reset(button.dataset.view.split(",").map(Number));

neighbors();
update();
try {
  const device=await deviceForCompute();
  device.destroy();
  viewer=await createViewer($("canvas"));
  ready=true;
  $("device").textContent="WebGPU 就绪";
  $("device").classList.add("ready");
  if(!WebAssembly.Suspending) status("当前浏览器可分割。自动规划需要支持 JSPI 的新版 Chrome 或 Edge。");
} catch(e){
  $("device").textContent="WebGPU 不可用";
  $("device").classList.add("error");
  status(e.message,true);
}
update();
