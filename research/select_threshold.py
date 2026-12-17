import torch
import numpy as np
from train import load, model
from prepare import DATA, DATES
from evaluate import decode, pair, summary

with torch.inference_mode():
    x,y=load(DATES[2])
    net=model().eval()
    for ckpt in ['first.pt','head.pt']:
        net.load_state_dict(torch.load(DATA/ckpt,weights_only=True))
        outputs=torch.cat([net(batch.float()/127.5-1) for batch in x.split(16)])
        for threshold in [.1,.15,.2,.25,.3,.35,.4,.45,.5]:
            tp=total=0
            for pred,gt in zip(outputs,y):
                a=decode(pred,threshold)
                b=gt[gt[:,2]>0]
                tp+=len(pair(np.linalg.norm(a[:,None,:2]-b[None,:,:2],axis=2),12))
                total+=len(a)
            print(ckpt,threshold,summary(tp,total,int((y[:,:,2]>0).sum())))
