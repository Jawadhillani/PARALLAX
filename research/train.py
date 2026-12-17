"""Small fully convolutional detector. No pretrained weights."""
import torch
from torch import nn
import numpy as np
from prepare import DATA, DATES, H, W


def model():
    layers = []
    channels = 3
    for out, stride in [(12,2),(16,2),(24,2),(32,1),(32,1),(32,1)]:
        layers.extend([nn.Conv2d(channels,out,3,stride,1,bias=False),
                       nn.BatchNorm2d(out),nn.ReLU()])
        channels = out
    return nn.Sequential(*layers,nn.Conv2d(channels,4,1))


def load(date):
    with np.load(DATA/f'{date}.npz') as data:
        return torch.from_numpy(data['frames']).permute(0,3,1,2),data['labels']


def targets(labels):
    out = np.zeros((len(labels),4,H//8,W//8),np.float32)
    for i,people in enumerate(labels):
        for x,y,z,_ in people:
            if z:
                a,b=int(x//8),int(y//8)
                out[i,:,b,a]=[1,x/8-a-.5,y/8-b-.5,np.log(z/3)]
    return torch.from_numpy(out)


def train(augment=False):
    torch.manual_seed(42)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    net=model().to(device)
    print(device,sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    data=[load(d) for d in DATES[:2]]
    frames=torch.cat([x for x,y in data]).to(device)
    truth=torch.cat([targets(y) for x,y in data]).to(device)
    rng=np.random.default_rng(42)
    if augment:
        padded=np.zeros((len(frames),max(y.shape[1] for _,y in data),4),np.float32)
        start=0
        for _,labels in data:
            padded[start:start+len(labels),:labels.shape[1]]=labels
            start+=len(labels)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
    for epoch in range(24):
        net.train()
        for ids in torch.randperm(len(frames)).split(24):
            x=frames[ids].float()/127.5-1
            y=truth[ids]
            if augment:
                dy,dx=map(int,rng.integers(-24,25,2))
                x=x.roll((dy,dx),(2,3))
                labels=padded[ids.numpy()].copy()
                labels[:,:,0]=(labels[:,:,0]+dx)%W
                labels[:,:,1]=(labels[:,:,1]+dy)%H
                y=targets(labels).to(device)
                x=x*torch.empty(len(x),3,1,1,device=device).uniform_(.65,1.35)
            if torch.rand(())<.5:
                x=x.flip(3)
                y=y.flip(3)
                y[:,1]*=-1
            pred=net(x+torch.randn(len(x),1,1,1,device=device)*.06)
            mask=y[:,0]
            p=pred[:,0].sigmoid()
            focal=nn.functional.binary_cross_entropy_with_logits(pred[:,0],mask,reduction='none')*(p-mask)**2
            reg=(pred[:,1:]-y[:,1:]).abs().sum(1)
            loss=(focal.sum()+(reg*mask).sum())/mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if epoch%4==3:
            print(epoch+1,float(loss.detach()),flush=True)
    torch.save(net.cpu().state_dict(),DATA/'head.pt')


if __name__=='__main__':
    import sys
    train("--augment" in sys.argv)
