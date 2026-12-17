"""Fixed operating point and person-level matching across synchronized views."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from prepare import DATA, DATES
from train import load, model


def decode(pred,threshold):
    prob=pred[0].sigmoid()
    peaks=torch.nn.functional.max_pool2d(prob[None],3,1,1)[0]
    boxes=[]
    for b,a in torch.nonzero((prob==peaks)&(prob>=threshold)).tolist():
        dx,dy,d=pred[1:,b,a].numpy()
        boxes.append([(a+.5+dx)*8,(b+.5+dy)*8,3*np.exp(d)])
    return np.array(boxes).reshape(-1,3)


def pair(cost,limit):
    # Penalize infeasible edges before solving so a bad pair cannot steal a good one.
    a,b=linear_sum_assignment(np.where(cost<=limit,cost,1e6))
    return [(i,j) for i,j in zip(a,b) if cost[i,j]<=limit]


def project(points,cam):
    R,t,K,d=[np.asarray(cam[k],float) for k in ('R','t','K','distCoef')]
    origin=-R.T@t.ravel()/100
    if not len(points):
        return origin,np.empty((0,3))
    xy=cv2.undistortPoints(np.ascontiguousarray(points[:,:2]*5,dtype=float),K,d).reshape(-1,2)
    return origin,origin+(np.c_[xy,np.ones(len(xy))]*points[:,2:])@R


def summary(tp,n,gt):
    return dict(correct=int(tp),predicted=int(n),reference=int(gt),
                precision=round(tp/max(1,n),4),recall=round(tp/max(1,gt),4),
                f1=round(2*tp/max(1,n+gt),4))


@torch.inference_mode()
def evaluate(date,checkpoint,threshold):
    net=model()
    net.load_state_dict(torch.load(DATA/checkpoint,map_location='cpu',weights_only=True))
    net.eval()
    baseline=np.median(np.concatenate([y[:,:,2][y[:,:,2]>0] for _,y in map(load,DATES[:2])]))
    frames,labels=load(date)
    preds=[decode(p,threshold) for batch in frames.split(16) for p in net(batch.float()/127.5-1)]
    cameras=json.loads(next(DATA.glob(date+'*json')).read_text())['cameras']
    views=[next(c for c in cameras if c['name']==name) for name in ['00_00','00_06']]
    errors,matched,gtids,world=[],[],[],[]
    half=len(preds)//2
    for i,(pred,gt) in enumerate(zip(preds,labels)):
        gt=gt[gt[:,2]>0]
        gtids.append(set(gt[:,3]))
        cost=np.linalg.norm(pred[:,None,:2]-gt[None,:,:2],axis=2)
        links=pair(cost,12)
        matched.append({a:gt[b,3] for a,b in links})
        for a,b in links:
            z=gt[b,2]
            errors.append([abs(pred[a,2]-z),abs(baseline-z),cost[a,b]])
        world.append(project(pred,views[i//half]))
    counts={k:[0,0,0] for k in ['epipolar','depth_3d']}
    for i in range(half):
        j=i+half
        o,a=world[i]
        q,b=world[j]
        normals=np.cross(a-o,q-o)
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
        rays=b-q
        rays/=np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-8)
        for key,cost in [('epipolar',abs(normals@rays.T)),
                         ('depth_3d',np.linalg.norm(a[:,None]-b[None,:],axis=2))]:
            links=pair(cost,np.inf)
            counts[key][0]+=sum(x in matched[i] and matched[i][x]==matched[j].get(y) for x,y in links)
            counts[key][1]+=len(links)
            counts[key][2]+=len(gtids[i]&gtids[j])
    mae,constant,px=np.mean(errors,axis=0)
    report=dict(date=date,checkpoint=checkpoint,threshold=threshold,parameters=sum(p.numel() for p in net.parameters()),frames=len(preds),
                detection=summary(len(errors),sum(map(len,preds)),sum(map(len,gtids))),
                depth_mae_m=round(float(mae),4),constant_mae_m=round(float(constant),4),
                train_median_m=round(float(baseline),4),mean_pixel_error=round(float(px),3),
                **{k:summary(*v) for k,v in counts.items()})
    print(json.dumps(report,indent=2))
    (DATA/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    return frames,preds,world,matched,labels


if __name__=='__main__':
    import sys
    evaluate(sys.argv[1],sys.argv[2],float(sys.argv[3]))
