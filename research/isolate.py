"""Restrict each pair to the same correctly detected people in both views."""
import json
from itertools import product
import numpy as np
from evaluate import evaluate, project, pair, DATA

_,pred,_,links,labels=evaluate('160906','first.pt',.30)
cams=json.loads(next(DATA.glob('160906*json')).read_text())['cameras']
views=[next(c for c in cams if c['name']==name) for name in ['00_00','00_06']]
out={}
for true_xy,true_z in product((False,True),repeat=2):
    hits=total=0
    for i in range(len(pred)//2):
        j=i+len(pred)//2
        common=set(links[i].values())&set(links[j].values())
        if len(common)<2:
            continue
        points=[]
        for idx,cam in zip([i,j],views):
            xyz=[]
            ids=[]
            for n,pid in links[idx].items():
                if pid not in common:
                    continue
                actual=next(p for p in labels[idx] if p[2]>0 and p[3]==pid)
                xy=actual[:2] if true_xy else pred[idx][n,:2]
                z=actual[2] if true_z else pred[idx][n,2]
                xyz.append([*xy,z])
                ids.append(pid)
            points.append((project(np.array(xyz),cam)[1],ids))
        (a,u),(b,v)=points
        hits+=sum(u[x]==v[y] for x,y in pair(np.linalg.norm(a[:,None]-b[None,:],axis=2),np.inf))
        total+=len(common)
    out[f'xy_ref_{true_xy}_z_ref_{true_z}']=[int(hits),total]
print(out)
(DATA/'ablation.json').write_text(json.dumps(out,indent=2)+'\n')
