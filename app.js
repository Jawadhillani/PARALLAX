'use strict';
const $=id=>document.getElementById(id), ctx=$('view').getContext('2d');
let seed=42;
names.forEach((name,i)=>$('method').add(new Option(name,i)));
$('method').value=1;
function render(){
  const n=+$('heads').value, noise=+$('noise').value/100, bias=+$('bias').value, gate=+$('gate').value;
  const k=+$('method').value;
  $('nh').value=n;$('nn').value=Math.round(noise*100)+'%';$('nb').value=bias+' px';$('ng').value=gate?gate+' px':'Off';
  $('seedLabel').textContent='SCENE / '+seed;
  const {A,B,matches,scores}=scene(n,noise,bias,seed,gate), m=matches[k];
  const c=ctx, pos=(a,s)=>[720+1.32*a.u,38+390*s+a.w*1.1];
  c.clearRect(0,0,1440,800);
  function line(x,y,x2,y2,color,width=1){
    c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.strokeStyle=color;c.lineWidth=width;c.stroke();
  }
  for(let s=0;s<2;s++){
    const y=s*390;
    for(let i=0;i<16;i++)line(i*96,y+58,i*96,y+374,'#1c2b38');
    for(let i=0;i<8;i++)line(0,y+60+i*44,1440,y+60+i*44,'#1c2b38');
    c.font='23px monospace';c.fillStyle='#b8cddd';c.fillText('CAM '+(s?'B   /   +'+bias+' PX':'A   /   REFERENCE'),24,y+38);
  }
  const colors=['#68edd1','#ff827d','#85919e'];
  function point(a,s,state){
    const [x,y]=pos(a,s),r=106/a.Z;
    c.beginPath();c.ellipse(x,y,r,1.19*r,0,0,Math.PI*2);c.fillStyle='#142838';c.fill();
    c.strokeStyle=colors[state];c.lineWidth=3;c.stroke();
    c.fillStyle=colors[state];c.beginPath();c.arc(x,y,4,0,7);c.fill();
  }
  let correct=0,rejected=0;
  m.forEach((j,i)=>{
    if(j<0){rejected++;return}
    const ok=B[j].id===i;
    if(ok)correct++;
    line(...pos(A[i],0),...pos(B[j],1),ok?'#68edd15a':'#ff827dce',ok?2:4);
  });
  A.forEach((a,i)=>point(a,0,m[i]<0?2:B[m[i]].id===i?0:1));
  B.forEach((a,j)=>point(a,1,!m.includes(j)?2:m[a.id]===j?0:1));
  $('score').textContent=correct+' / '+n+' correct · '+rejected+' rejected · F1 '+scores[k].toFixed(3);
  $('bars').innerHTML=run(n,noise,bias,42,100,gate).map((v,i)=>
    '<label>'+names[i]+'<b>'+v.toFixed(4)+'</b></label><div class="bar"><div style="width:'+100*v+'%;background:'+(i===k?'#68edd1':'#709cef')+'"></div></div>').join('');
}
document.querySelectorAll('#sim input,select').forEach(el=>el.oninput=render);
$('next').onclick=()=>{seed+=7919;render()};
$('reset').onclick=()=>{seed=42;document.querySelectorAll('#sim input').forEach(el=>el.value=el.defaultValue);$('method').value=1;render()};
render();
const video=document.querySelector('video'), feed=$('feed'), g=feed.getContext('2d'), raw=document.createElement('canvas');
let epoch=0,width=0,scale=0,errors=[];
function stop(){
  epoch++;video.srcObject?.getTracks().forEach(t=>t.stop());video.srcObject=null;
  $('start').disabled=false;$('status').textContent='OFFLINE';width=scale=0;
  $('scale').textContent='';g.clearRect(0,0,feed.width,feed.height);
}
for(const id of ['lab','cam'])$(id).onclick=()=>{
  const live=id==='cam';$('sim').hidden=live;$('live').hidden=!live;
  $('lab').classList.toggle('active',!live);$('cam').classList.toggle('active',live);
  if(!live)stop();
};
$('stop').onclick=stop;window.addEventListener('pagehide',stop);
$('start').onclick=async()=>{
  const token=++epoch;$('start').disabled=true;$('info').textContent='';
  try{
    const stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    if(token!==epoch){stream.getTracks().forEach(t=>t.stop());return}
    video.srcObject=stream;await video.play();
    if(token!==epoch)return;
    raw.width=feed.width=800;raw.height=feed.height=Math.round(800*video.videoHeight/video.videoWidth);
    while(token===epoch){
      const t=performance.now();
      raw.getContext('2d').drawImage(video,0,0,800,raw.height);
      const blob=await new Promise(resolve=>raw.toBlob(resolve,'image/jpeg',.85));
      const boxes=await (await fetch('/detect',{method:'POST',body:blob})).json();
      if(token!==epoch)return;
      g.drawImage(raw,0,0);g.strokeStyle=g.fillStyle='#64ffdb';g.lineWidth=2;g.font='bold 20px monospace';
      width=boxes.length===1?boxes[0][2]:0;
      for(const [x,y,w,h] of boxes){
        g.strokeRect(x,y,w,h);g.fillText(scale?(scale/w).toFixed(2)+' m':w+' px',x,Math.max(22,y-6));
      }
      $('status').textContent=boxes.length+' faces · '+Math.round(performance.now()-t)+' ms / frame';
      await new Promise(requestAnimationFrame);
    }
  }catch(e){if(token===epoch){stop();$('info').textContent=e.message}}
};
for(const id of ['cal','record'])$(id).onclick=()=>{
  const z=+$('meters').value;
  if(!width||z<.1||!Number.isFinite(z))return $('info').textContent='Need one detected face and a positive reference depth.';
  $('info').textContent='';
  if(id==='cal'){
    scale=z*width;errors=[];$('memo').textContent='';
    $('scale').textContent='Scale = '+scale.toFixed(1)+' m·px';
  }else if(scale){
    const pred=scale/width;errors.push(Math.abs(pred-z)*100);
    $('memo').textContent+=z+' m → '+pred.toFixed(2)+' m\n';
    $('info').textContent='Mean absolute error: '+(errors.reduce((a,b)=>a+b)/errors.length).toFixed(1)+' cm';
  }else $('info').textContent='Capture scale first.';
};
