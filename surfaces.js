// Surface nets. Each mixed cell has one vertex at the mean of its edge crossings.
// The one-voxel halo closes surfaces on the original grid boundary.
const axes=[0,1,2];
const edges=[];
for (let i=0;i<8;i++) for (const bit of [1,2,4]) if (!(i&bit)) edges.push([i,i|bit]);
const corner=i=>[i&1,(i>>1)&1,(i>>2)&1];
const patterns=Array.from({length:256},(_,mask)=>{
  const sum=[0,0,0];
  let count=0;
  for (const [a,b] of edges) if (((mask>>a)^(mask>>b))&1) {
    const u=corner(a),v=corner(b);
    for (const k of axes) sum[k]+=(u[k]+v[k])/2;
    count++;
  }
  return sum.map(x=>x/count);
});

export function surfaces({shape,affine,labels}) {
  const [nx,ny,nz]=shape;
  const lo=Array.from({length:8},()=>shape.slice());
  const hi=lo.map(()=>[-1,-1,-1]);
  let index=0;
  for(let x=0;x<nx;x++) for(let y=0;y<ny;y++) for(let z=0;z<nz;z++){
    const id=labels[index++];
    if(!id)continue;
    const v=[x,y,z];
    for(const k of axes){lo[id][k]=Math.min(lo[id][k],v[k]);hi[id][k]=Math.max(hi[id][k],v[k]);}
  }
  const parts=[];
  for(let id=1;id<=7;id++){
    if(hi[id][0]<0)continue;
    const [a,b,c]=lo[id], [u,v,w]=hi[id];
    const strides=[(v-b+2)*(w-c+2),w-c+2,1];
    const slice=strides[0], map=new Uint32Array(2*slice);
    const verts=[],faces=[];
    const at=(x,y,z)=>x>=0&&y>=0&&z>=0&&x<nx&&y<ny&&z<nz&&labels[(x*ny+y)*nz+z]===id?1:0;
    for(let x=a-1;x<=u;x++) for(let y=b-1;y<=v;y++) for(let z=c-1;z<=w;z++){
      const mask=at(x,y,z)|at(x+1,y,z)<<1|at(x,y+1,z)<<2|at(x+1,y+1,z)<<3|
        at(x,y,z+1)<<4|at(x+1,y,z+1)<<5|at(x,y+1,z+1)<<6|at(x+1,y+1,z+1)<<7;
      if(!mask||mask===255)continue;
      const [dx,dy,dz]=patterns[mask], vi=verts.length/3;
      if(vi>1500000) throw Error("分割表面过于复杂，请检查输入范围。");
      for(const k of axes){
        const row=affine[k];
        verts.push(row[0]*(x+dx)+row[1]*(y+dy)+row[2]*(z+dz)+row[3]);
      }
      const p=((x-a+1)%2)*slice+(y-b+1)*strides[1]+z-c+1;
      map[p]=vi;
      for(const k of axes) if ((mask^(mask>>(1<<k)))&1){
        const i=strides[(k+1)%3],j=strides[(k+2)%3];
        const l=map[(p-i+2*slice)%(2*slice)],m=map[(p-i-j+2*slice)%(2*slice)],n=map[(p-j+2*slice)%(2*slice)];
        if(mask&1) faces.push(vi,l,m,vi,m,n);
        else faces.push(vi,n,m,vi,m,l);
      }
    }
    parts.push({id,positions:new Float32Array(verts),indices:new Uint32Array(faces)});
  }
  return parts;
}
