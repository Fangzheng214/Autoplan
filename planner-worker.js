let runtime;
async function load() {
  if (!WebAssembly.Suspending) throw Error("自动规划需要 WebAssembly JSPI，请更新至新版 Chrome 或 Edge。");
  const {asset,deviceForCompute,upload,dispatch,read} = await import("./inference.js");
  const {loadPyodide} = await import("./runtime/pyodide.mjs");
  const [py,device,code,archive,bridge] = await Promise.all([
    loadPyodide({indexURL:new URL("./runtime/",self.location).href}),deviceForCompute(),
    asset("planning.wgsl").then(r=>r.text()), asset("planner.zip").then(r=>r.arrayBuffer()),
    asset("planner.py").then(r=>r.text()),
  ]);
  const module = device.createShaderModule({code});
  const pipelines = {};
  for (const entryPoint of ["foreground","sample_bone","cylinder","halfspaces"]) {
    pipelines[entryPoint]=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint}});
  }
  self.gpuUpload = data => upload(device,data);
  self.gpuRun = async (name,source,params,count,points)=>{
    const out=device.createBuffer({size:count*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const p=upload(device,params);
    device.pushErrorScope("validation");
    try {
      dispatch(device,pipelines[name],[source,p,out,points],Math.ceil(count/64));
      return new Uint32Array(await read(device,out));
    } finally {
      p.destroy();
      out.destroy();
      const error=await device.popErrorScope();
      if(error) throw Error(error.message);
    }
  };
  await py.loadPackage(["numpy","scipy","pyyaml"]);
  py.unpackArchive(archive,"zip",{extractDir:"/app"});
  py.runPython(bridge);
  return {py,plan:py.globals.get("plan")};
}

self.onmessage=async ({data:{volumes,task}})=>{
  try {
    runtime ||= load();
    const {py,plan}=await runtime;
    postMessage({progress:"正在计算规划几何"});
    try {
      const meta=volumes.map(({shape,affine,labels},i)=>{
        py.FS.writeFile("/tmp/"+i+".raw",labels);
        return {shape,affine};
      });
      const result=await plan.callPromising(JSON.stringify({volumes:meta,task}));
      postMessage({result:JSON.parse(result)});
    } finally {
      volumes.forEach((_,i)=>py.FS.unlink("/tmp/"+i+".raw"));
    }
  } catch (e) {
    console.error(e.message);
    postMessage({error:e.message.trim().split("\n").at(-1)});
  }
};
