import {parseCT,preprocess,restore} from "./nifti.js";
import {segment} from "./inference.js";
import {surfaces} from "./surfaces.js";

self.onmessage=async ({data:file})=>{
  try {
    const ct=await parseCT(file);
    const input=preprocess(ct);
    delete ct.values;
    const prediction=await segment(input,(progress,fraction)=>postMessage({progress,fraction}));
    ct.labels=restore(ct,prediction);
    if (!ct.labels.some(Boolean)) throw Error("未检测到椎骨，请确认输入是裁剪后的单椎灰度 CT。");
    postMessage({progress:"正在重建三维表面",fraction:0.99});
    ct.parts=surfaces(ct);
    postMessage({result:ct},[ct.labels.buffer,ct.header,...ct.parts.flatMap(p=>[p.positions.buffer,p.indices.buffer])]);
  } catch(e) {postMessage({error:e.message});}
};
