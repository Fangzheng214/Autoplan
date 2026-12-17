import * as T from "three";
import {OrbitControls} from "./vendor/orbit_controls.js";

export const labels=["","下关节突","椎板","椎弓根","上关节突","棘突","横突","椎体"];
export const colors=["","#f29fc2","#efa872","#edbd30","#76cde9","#6ec8a4","#528cde","#a49bba"];
const vec=a=>new T.Vector3(...a);

export async function createViewer(canvas){
  const renderer=new T.WebGPURenderer({canvas,alpha:true,antialias:true});
  await renderer.init();
  if (!renderer.backend.isWebGPUBackend) throw Error("浏览器无法启用 WebGPU 三维显示。");
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  const scene=new T.Scene(),bones=new T.Group(),overlay=new T.Group();
  scene.add(bones,overlay,new T.HemisphereLight(0xffffff,0xe2e8fa,1.45));
  const camera=new T.PerspectiveCamera(33,1,0.1,5000);
  camera.up.set(0,0,1);
  const light=new T.DirectionalLight(0xfffaf3,2.05);
  light.position.set(3,5,4);
  camera.add(light);
  scene.add(camera);
  const controls=new OrbitControls(camera,canvas);
  controls.rotateSpeed=0.58;
  controls.zoomSpeed=1.35;
  const size=()=>{
    const {clientWidth:w,clientHeight:h}=canvas;
    if(!w||!h)return;
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
    renderer.setSize(w,h,false);
  };
  new ResizeObserver(size).observe(canvas.parentElement);
  size();
  function reset(direction=[0.34,-1,0.38]){
    const box=new T.Box3().setFromObject(bones);
    if(box.isEmpty())return;
    box.getCenter(controls.target);
    const dist=box.getBoundingSphere(new T.Sphere()).radius*3.95/Math.min(1,camera.aspect);
    camera.position.copy(controls.target).addScaledVector(vec(direction).normalize(),dist);
    controls.update();
  }
  renderer.setAnimationLoop(()=>{
    if(!bones.children.length||document.hidden)return;
    controls.update();
    renderer.render(scene,camera);
  });
  function clear(group){
    for(const obj of group.children){
      obj.geometry.dispose();
      obj.material.dispose();
    }
    group.clear();
  }
  function setBones(volumes){
    size();
    clear(bones);
    clear(overlay);
    for(const volume of volumes) for(const part of volume.parts){
      const geometry=new T.BufferGeometry();
      geometry.setAttribute("position",new T.BufferAttribute(part.positions,3));
      geometry.setIndex(new T.BufferAttribute(part.indices,1));
      geometry.computeVertexNormals();
      const mat=new T.MeshStandardMaterial({color:colors[part.id],roughness:0.78,side:T.DoubleSide});
      const mesh=new T.Mesh(geometry,mat);
      mesh.userData.id=part.id;
      bones.add(mesh);
    }
    reset();
  }
  function setStyle(opacity,visible){
    for(const m of bones.children){
      m.visible=visible.has(m.userData.id);
      const material=m.material;
      material.transparent=opacity<1;
      material.opacity=opacity;
      material.depthWrite=opacity===1;
      material.needsUpdate=true;
    }
  }
  function showPlan(plan){
    clear(overlay);
    overlay.visible=true;
    if(!plan)return;
    function add(geometry,color,alpha,position){
      const mesh=new T.Mesh(geometry,new T.MeshBasicMaterial({
        side:T.DoubleSide,color,transparent:true,opacity:alpha,depthWrite:false,
      }));
      mesh.position.copy(position);
      mesh.renderOrder=1;
      overlay.add(mesh);
      return mesh;
    }
    for(const p of plan.planes){
      const s=plan.plane_size;
      const plane=add(new T.PlaneGeometry(s,s),p.color,0.24,vec(p.origin));
      plane.quaternion.setFromUnitVectors(vec([0,0,1]),vec(p.normal).normalize());
      const border=new T.LineSegments(new T.EdgesGeometry(plane.geometry),new T.LineBasicMaterial({color:p.color}));
      border.position.copy(plane.position);
      border.quaternion.copy(plane.quaternion);
      overlay.add(border);
    }
    const points=new Map();
    for(const p of [...plan.points,...plan.surface_markers]){
      points.set(p.id,vec(p.xyz));
      add(new T.SphereGeometry(1.12,20,14),p.color,1,points.get(p.id)).renderOrder=2;
    }
    for(const ch of plan.channels){
      const end=points.get(ch.to),outer=points.get(ch.outer_id);
      const start=ch.contained_entry?vec(ch.contained_entry):points.get(ch.from).clone();
      if(outer)start.copy(outer);
      else start.addScaledVector(end.clone().sub(start).normalize(),-(ch.extend_mm||0));
      const delta=end.clone().sub(start);
      const tube=add(new T.CylinderGeometry(ch.radius,ch.radius,delta.length(),40),
        ch.color,ch.opacity||0.78,start.clone().lerp(end,0.5));
      tube.quaternion.setFromUnitVectors(vec([0,1,0]),delta.normalize());
    }
  }
  return {setBones,setStyle,showPlan,reset,togglePlan:visible=>overlay.visible=visible};
}
