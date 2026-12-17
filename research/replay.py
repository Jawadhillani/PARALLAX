"""Generate a private, standalone two-view replay. Never commit the output."""
import base64
import json
import cv2
import numpy as np
from evaluate import DATA, evaluate, pair

frames,pred,world,links,labels=evaluate('160906','first.pt',.30)
rows=[]
half=len(pred)//2
for i in range(half):
    j=i+half
    a,b=world[i][1],world[j][1]
    matches=pair(np.linalg.norm(a[:,None]-b[None,:],axis=2),np.inf)
    views=[]
    for idx in (i,j):
        img=frames[idx].permute(1,2,0).numpy().copy()
        for x,y,z,_ in labels[idx]:
            if z:
                cv2.circle(img,(int(x),int(y)),5,(255,255,255),1)
        for k,(x,y,z) in enumerate(pred[idx]):
            color=(180,245,80) if k in links[idx] else (90,100,255)
            cv2.drawMarker(img,(int(x),int(y)),color,cv2.MARKER_CROSS,10,2)
            cv2.putText(img,f'{k+1} {z:.1f}m',(int(x),max(10,int(y)-8)),0,.32,color,1,cv2.LINE_AA)
        views.append(base64.b64encode(cv2.imencode('.jpg',img,[1,92])[1]).decode())
    rows.append([views,a.tolist(),b.tolist(),[[int(x),int(y),bool(x in links[i] and links[i][x]==links[j].get(y))] for x,y in matches]])
template=(DATA.parent/'replay.template').read_text()
(DATA/'replay.html').write_text(template.replace('REPLAY_DATA',json.dumps(rows)))
