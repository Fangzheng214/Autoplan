export async function asset(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw Error("资源加载失败：" + path);
  return response;
}

export async function deviceForCompute() {
  if (!navigator.gpu) throw Error("请使用支持 WebGPU 的浏览器，通过 HTTPS 或 localhost 打开。");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw Error("浏览器没有提供可用的 WebGPU 设备。请检查硬件加速设置。");
  return adapter.requestDevice();
}

export function upload(device, data, extra = 0) {
  const buffer = device.createBuffer({size: data.byteLength, usage: GPUBufferUsage.STORAGE | extra, mappedAtCreation: true});
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  buffer.unmap();
  return buffer;
}

export async function read(device, buffer) {
  const staging = device.createBuffer({size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return staging.getMappedRange().slice(0);
  } finally { staging.destroy(); }
}

export function dispatch(device, pipeline, resources, x, y = 1) {
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: resources.flatMap((buffer, binding) => buffer ? [{binding, resource: {buffer}}] : []),
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(x, y);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

const bits = f => new Uint32Array(new Float32Array([f]).buffer)[0];
export async function segment(input, report) {
  report("正在载入分割模型", 0);
  const device = await deviceForCompute();
  let failure;
  device.onuncapturederror = e => { failure = e.error.message; };
  device.lost.then(info => { failure = info.message || "WebGPU 设备连接中断"; });
  try {
    const [model, weights, source] = await Promise.all([
      asset("model/student.json").then(r => r.json()), asset("model/student.bin").then(r => r.arrayBuffer()),
      asset("compute.wgsl").then(r => r.text()),
    ]);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", weights));
    if (Array.from(digest, x => x.toString(16).padStart(2, "0")).join("") !== model.sha256)
      throw Error("模型校验失败，请重新加载页面。");
    if (input.length !== model.size**3) throw Error("输入尺寸与网络不匹配。");
    const module = device.createShaderModule({code:source});
    const pipelines = new Map();
    for (const entryPoint of ["convolution","moments","statistics","activate","combine","classify"]) {
      pipelines.set(entryPoint, await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint}}));
    }
    const params = new Set();
    function run(kernel, a, b, out, config, x, y) {
      const p = config ? upload(device, new Uint32Array(config)) : null;
      if (p) params.add(p);
      dispatch(device, pipelines.get(kernel), [a,b,out,p], x, y);
    }
    async function finish() {
      await device.queue.onSubmittedWorkDone();
      for (const p of params) p.destroy();
      params.clear();
      if (failure) throw Error(failure);
    }
    const allocate = size => device.createBuffer({size,usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
    const kernel = upload(device, new Uint8Array(weights));
    const layers = model.layers;
    const remaining = layers.map(() => 0);
    for (const layer of layers) for (const id of layer.inputs) remaining[id]++;
    const tensors = [{buffer:upload(device,input), size:model.size, channels:1}];
    for (const [id, layer] of layers.entries()) {
      if (!id) continue;
      const [a,b] = layer.inputs.map(i => tensors[i]);
      const up = layer.op === "up";
      const size = up ? a.size*layer.stride : a.size/(layer.stride || 1);
      const channels = layer.oc || (layer.op === "cat" ? a.channels+b.channels : a.channels);
      const count = size**3 * channels / 4;
      const out = allocate(count*16);
      const groups = Math.ceil(count/128);
      if (layer.op === "conv" || up) {
        // Limit the work per submission on integrated GPUs and avoid long watchdog stalls.
        const tile = 128 * Math.min(32768, Math.max(128, Math.floor(120000000/(128*layer.ic*layer.k**3))));
        for (let start=0; start<count; start+=tile) {
          run("convolution",a.buffer,kernel,out,
            [a.size,size,layer.ic,channels/4,layer.k,layer.stride,layer.offset,start,Number(up)],
            Math.ceil(Math.min(tile,count-start)/128));
          if (params.size >= 8) await finish();
        }
      } else if (layer.op === "norm") {
        const blocks = Math.min(1024,Math.ceil(size**3/128));
        const config = [channels/4,size**3,blocks,bits(layer.eps),bits(layer.slope)];
        const partial = allocate(blocks*channels/4*48);
        const stats = allocate(channels/4*32);
        run("moments",a.buffer,null,partial,config,blocks,channels/4);
        run("statistics",partial,null,stats,config,Math.ceil(channels/256));
        run("activate",a.buffer,stats,out,config,groups);
        partial.destroy();
        stats.destroy();
      } else if (layer.op === "cat" || layer.op === "add") {
        run("combine",a.buffer,b.buffer,out,[a.channels/4,b.channels/4,Number(layer.op==="cat")],groups);
      } else throw Error("未知网络层 " + layer.op);
      await finish();
      for (const i of layer.inputs) if (--remaining[i] === 0) tensors[i].buffer.destroy();
      tensors.push({buffer:out, size, channels});
      report("WebGPU 正在分割 · " + id + " / " + (layers.length-1), id/layers.length);
    }
    const result = allocate(input.length*4);
    run("classify",tensors.at(-1).buffer,null,result,null,Math.ceil(input.length/512));
    const labels = new Float32Array(await read(device,result));
    await finish();
    return new Uint8Array(labels);
  } finally { device.destroy(); }
}
