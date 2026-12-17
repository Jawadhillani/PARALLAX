// Fixed working resolution keeps CPU cost independent of webcam resolution.
const work=document.createElement('canvas');
const wc=work.getContext('2d',{willReadFrequently:true});
function faces(source){
  const w=384,h=Math.round(w*source.height/source.width), ratio=source.width/w;
  if(work.width!==w||work.height!==h){work.width=w;work.height=h}
  wc.drawImage(source,0,0,w,h);
  const gray=new jsfeat.matrix_t(w,h,jsfeat.U8_t|jsfeat.C1_t);
  jsfeat.imgproc.grayscale(wc.getImageData(0,0,w,h).data,w,h,gray);
  const sum=new Int32Array((w+1)*(h+1)), squares=new Float64Array(sum.length);
  jsfeat.imgproc.compute_integral_image(gray,sum,squares,null);
  const haar=jsfeat.haar;
  const hits=haar.detect_multi_scale(sum,squares,null,null,w,h,haar.frontalface,1.1,1);
  return haar.group_rectangles(hits,4).map(r=>[r.x,r.y,r.width,r.height].map(v=>Math.round(v*ratio)));
}
function sweep(source,box){
  const frame=document.createElement('canvas');
  frame.width=source.width;frame.height=source.height;
  const c=frame.getContext('2d'),[x,y,w,h]=box;
  return [1,.9,.8,.7,.6,.5,.4,.3].map(s=>{
    c.fillStyle='#777';c.fillRect(0,0,frame.width,frame.height);
    const dx=frame.width*(1-s)/2,dy=frame.height*(1-s)/2;
    c.drawImage(source,dx,dy,frame.width*s,frame.height*s);
    const hit=faces(frame).find(([a,b,u,v])=>
      Math.hypot(a+u/2-dx-s*(x+w/2),b+v/2-dy-s*(y+h/2))<s*w*.4);
    return [s,1/s,hit?w/hit[2]:null,hit?100*(w*s/hit[2]-1):null];
  });
}
