'use strict';
// Minimum cost one-to-one assignment via shortest augmenting paths.
function assign(cost){
  const n=cost.length, u=Array(n+1).fill(0), v=u.slice(), p=u.slice(), prev=u.slice();
  for(let i=1;i<=n;i++){
    p[0]=i;
    let j=0, min=Array(n+1).fill(Infinity), used=[];
    do {
      used[j]=true;
      let a=p[j], delta=Infinity, next;
      for(let k=1;k<=n;k++) if(!used[k]){
        let d=cost[a-1][k-1]-u[a]-v[k];
        if(d<min[k]){ min[k]=d; prev[k]=j }
        if(min[k]<delta){delta=min[k]; next=k}
      }
      for(let k=0;k<=n;k++) if(used[k]){u[p[k]]+=delta;v[k]-=delta}
      else min[k]-=delta;
      j=next;
    } while(p[j]);
    do {let k=prev[j];p[j]=p[k];j=k} while(j)
  }
  const out=[];
  for(let k=1;k<=n;k++)out[p[k]-1]=k-1;
  return out;
}
const names=['Epipolar','Reprojection','3D distance','Noise weighted'];
function scene(n,noise,bias,seed,gate=0){
  const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)+.5)/4294967296;
  const normal=()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand());
  const A=[], B=[], f=1000, base=1.2;
  for(let id=0;id<n;id++){
    const Z=3+rand()*7, X=(rand()-.5)*(.96*Z-base), Y=.65+.11*normal();
    for(const side of [-1,1]){
      const c=side*base/2, z=Z*Math.max(.1,1+noise*normal());
      const u=f*(X-c)/Z+normal(), w=f*Y/Z+normal()+(side>0?bias:0);
      (side<0?A:B).push({id,u,w,z,x:c+u*z/f,y:w*z/f,X,Y,Z});
    }
  }
  for(let i=n-1;i>0;i--){let j=Math.floor(rand()*(i+1));[B[i],B[j]]=[B[j],B[i]]}
  const sq=x=>x*x;
  const costs=[
    (a,b)=>sq(a.w-b.w),
    (a,b)=>sq(a.u-f*base/a.z-b.u)+sq(a.w-b.w),
    (a,b)=>sq(a.x-b.x)+sq(a.y-b.y)+sq(a.z-b.z),
    (a,b)=>{
      const d=f*base*(1/a.z+1/b.z)/2;
      return sq(a.u-b.u-d)/(2+sq(noise*d)/2)+sq(a.w-b.w)/2+
        sq(Math.log(a.z/b.z))/(2*sq(noise)+1e-8);
    }
  ];
  const matches=costs.map(fn=>assign(A.map(a=>B.map(b=>fn(a,b)))));
  // Reject after assignment, using pixel thresholds only for pixel methods.
  if(gate)for(let k=0;k<2;k++)matches[k].forEach((j,i)=>{
    if(costs[k](A[i],B[j])>gate*gate)matches[k][i]=-1;
  });
  const scores=matches.map(m=>m.filter((j,i)=>B[j]?.id===i).length*2/(n+m.filter(j=>j>=0).length));
  return {A,B,matches,scores};
}
function run(n,noise,bias,seed=42,count=100,gate=0){
  const rows=Array.from({length:count},(_,i)=>scene(n,noise,bias,seed+i*7919,gate).scores);
  return names.map((_,j)=>rows.reduce((s,r)=>s+r[j],0)/count);
}
if(typeof module!=='undefined')module.exports={scene,run,assign,names};
