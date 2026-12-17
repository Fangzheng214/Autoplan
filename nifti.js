// NIfTI-1 stores X fastest. The network and planning arrays use Z fastest.
const axes = [0,1,2];
const volumeSize = shape => shape.reduce((a,b) => a*b,1);
const roundEven = x => x%1 === 0.5 ? 2*Math.round((x-0.5)/2) : Math.round(x);
const maxBytes = 128*1024*1024;

async function unpack(file) {
  if (file.size > maxBytes) throw Error("文件过大，请选择裁剪后的单椎 CT。");
  const magic = new Uint8Array(await file.slice(0,2).arrayBuffer());
  if (magic[0] !== 31 || magic[1] !== 139) return file.arrayBuffer();
  const reader = file.stream().pipeThrough(new DecompressionStream("gzip")).getReader();
  const chunks = [];
  let size = 0;
  while (true) {
    const {value,done} = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > maxBytes) {
      await reader.cancel();
      throw Error("解压数据超过 128 MiB，请先裁剪单椎。");
    }
    chunks.push(value);
  }
  return new Blob(chunks).arrayBuffer();
}

function qform(f, spacing) {
  let b = f(256), c = f(260), d = f(264);
  const norm = Math.hypot(b,c,d);
  if (norm > 1) { b/=norm; c/=norm; d/=norm; }
  const a = Math.sqrt(Math.max(0,1-b*b-c*c-d*d));
  const rotation = [
    [1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)],
    [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)],
    [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)],
  ];
  return rotation.map((row,i) => [...row.map((v,j) => v*spacing[j]*(j===2 && f(76)<0 ? -1:1)), f(268+i*4)]);
}

export async function parseCT(file) {
  const raw = await unpack(file);
  if (raw.byteLength < 352) throw Error("文件不完整，请选择 .nii 或 .nii.gz 单椎 CT。");
  const view = new DataView(raw);
  const le = view.getInt32(0,true) === 348;
  const int = i => view.getInt16(i,le), f = i => view.getFloat32(i,le);
  if (view.getInt32(0,le)!==348 || view.getUint32(344,false)!==0x6e2b3100 || int(40)!==3)
    throw Error("仅支持三维 NIfTI-1 单文件 CT（.nii 或 .nii.gz）。");
  const shape = axes.map(i => int(42+2*i)), count = volumeSize(shape);
  if (shape.some(n=>n<2) || count>16000000) throw Error("尺寸无效或超出单椎范围，请先裁剪。");
  const formats = {2:"Uint8",4:"Int16",8:"Int32",16:"Float32",64:"Float64",256:"Int8",512:"Uint16",768:"Uint32"};
  const fmt = formats[int(70)], offset = f(108), bytes = int(72)/8;
  if (!fmt || parseInt(fmt.match(/\d+/)[0])!==bytes*8 || !Number.isInteger(offset) || offset<352 || offset+bytes*count>raw.byteLength)
    throw Error("NIfTI 数据类型不支持或文件已截断。");
  const unit = view.getUint8(123)&7;
  if (unit && unit!==2) throw Error("请使用毫米作为空间单位。");
  let affine;
  if (int(254)>0) affine=axes.map(i => [0,1,2,3].map(j=>f(280+16*i+4*j)));
  else if (int(252)>0) affine=qform(f, axes.map(i=>f(80+4*i)));
  else throw Error("文件缺少 sform 或 qform 空间坐标，无法确定左右方向。");
  affine.push([0,0,0,1]);
  const spacing = axes.map(j=>Math.hypot(...axes.map(i=>affine[i][j])));
  if (!affine.flat().every(Number.isFinite) || spacing.some(v=>v<=0)) throw Error("CT 空间坐标无效。");
  const perm = axes.map(i => axes.reduce((a,b)=>Math.abs(affine[i][a]/spacing[a])>Math.abs(affine[i][b]/spacing[b])?a:b));
  for (const i of axes) for (const j of axes) {
    if (j>i && Math.abs(axes.reduce((sum,k)=>sum+affine[k][i]*affine[k][j],0))>1e-4*spacing[i]*spacing[j])
      throw Error("该 CT 含剪切变换，请先重采样到正交网格。");
  }
  if (new Set(perm).size !== 3) throw Error("无法确定 CT 方向，请先转为 RAS。");
  const slope = Number.isFinite(f(112)) && f(112)!==0 ? f(112) : 1;
  const intercept = f(112) && Number.isFinite(f(116)) ? f(116):0;
  const values = new Float32Array(count);
  const get = view["get"+fmt].bind(view);
  let max=-Infinity, min=Infinity;
  for (let i=0; i<count; i++) {
    const value=get(offset+i*bytes,le)*slope+intercept;
    if (!Number.isFinite(value)) throw Error("灰度数据包含无效数值。");
    values[i]=value;
    min=Math.min(value,min); max=Math.max(value,max);
  }
  if (max===min || (min>=0 && max<=7)) throw Error("请选择原始灰度 CT，当前文件可能是标签或空体积。");
  const flip = perm.map((j,i)=>affine[i][j]<0);
  const size = perm.map(j=>roundEven((shape[j]-1)*spacing[j]+1));
  const crop = perm.map(j=>roundEven(shape[j]*spacing[j]));
  if ([...size,...crop].some(n=>n<1 || n>160)) throw Error("重采样尺寸超出 160³，请使用裁剪后的单椎 CT。");
  return {shape,spacing,affine,header:raw.slice(0,348),le,perm,flip,size,crop,values};
}

export function preprocess(ct) {
  const {shape,spacing,perm,flip,size,values}=ct;
  const strides=[1,shape[0],shape[0]*shape[1]];
  const tables=perm.map((axis,i)=>Array.from({length:size[i]},(_,q)=>{
    const last=shape[axis]-1;
    let pos=Math.min(last,q/spacing[axis]);
    if (flip[i]) pos=last-pos;
    const lo=Math.floor(pos);
    return [lo*strides[axis],Math.min(last,lo+1)*strides[axis],pos-lo];
  }));
  const pad=size.map(n=>Math.floor((160-n)/2));
  const input=new Float32Array(160**3);
  const mix=(a,b,w)=>a+(b-a)*w;
  for (let x=0;x<size[0];x++) for(let y=0;y<size[1];y++) {
    const [x0,x1,fx]=tables[0][x], [y0,y1,fy]=tables[1][y];
    const at=z=>mix(mix(values[x0+y0+z],values[x1+y0+z],fx),mix(values[x0+y1+z],values[x1+y1+z],fx),fy);
    const base=((x+pad[0])*160+y+pad[1])*160+pad[2];
    for(let z=0;z<size[2];z++) {
      const [z0,z1,fz]=tables[2][z];
      input[base+z]=Math.max(0,Math.min(1,(mix(at(z0),at(z1),fz)+500)/2000));
    }
  }
  return input;
}

export function restore(ct, prediction) {
  const {shape,perm,flip,crop}=ct;
  const tables=shape.map((n,j)=>{
    const i=perm.indexOf(j), start=Math.floor((160-crop[i])/2);
    return Array.from({length:n},(_,q)=>{
      const k=flip[i]?n-1-q:q;
      return (start+Math.floor(k*crop[i]/n))*[25600,160,1][i];
    });
  });
  const labels=new Uint8Array(volumeSize(shape));
  let i=0;
  for(const x of tables[0]) for(const y of tables[1]) for(const z of tables[2]) labels[i++]=prediction[x+y+z];
  return labels;
}

export function labelFile(ct) {
  const {shape:[nx,ny,nz],labels,le}=ct;
  const out=new Uint8Array(352+labels.length);
  out.set(new Uint8Array(ct.header));
  const v=new DataView(out.buffer);
  v.setInt16(68,1002,le);
  v.setInt16(70,2,le);
  v.setInt16(72,8,le);
  v.setFloat32(108,352,le);
  v.setFloat32(112,1,le);
  v.setFloat32(116,0,le);
  v.setFloat32(124,7,le);
  v.setFloat32(128,0,le);
  out.fill(0,148,252);
  out.fill(0,328,344);
  let index=352;
  for(let z=0;z<nz;z++) for(let y=0;y<ny;y++) for(let x=0;x<nx;x++)
    out[index++]=labels[(x*ny+y)*nz+z];
  return new Blob([out],{type:"application/octet-stream"});
}
