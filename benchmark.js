const {scene,run,assign,names}=require('./engine');
const assert=require('node:assert/strict');
assert.deepEqual(assign([[4,1,3],[2,0,5],[3,2,2]]),[1,0,2]);
for(let i=1;i<=50;i++){
  const s=scene(24,.05,8,i);
  for(const m of s.matches)assert.equal(new Set(m).size,24);
  assert.deepEqual(s.matches[1],scene(24,.05,0,i).matches[1]);
}
console.log(['heads','depth_noise','vertical_bias_px',...names].join(','));
for(const n of [12,24,48])for(const noise of [.02,.05,.1])for(const bias of [0,8,24])
  console.log([n,noise,bias,...run(n,noise,bias).map(x=>x.toFixed(5))].join(','));
for(const [bias,expected] of [[0,.797873],[8,.585947]]){
  assert.ok(Math.abs(run(24,.05,bias,42,100,10)[1]-expected)<1e-6);
}
