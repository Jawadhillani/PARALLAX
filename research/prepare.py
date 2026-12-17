"""Decode the same frame indices in both cameras and project the 3D nose."""
import json
import tarfile
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).parent / 'data'
DATES = ['160224', '160226', '160422', '160906']
CAMS = ['00', '06']
W, H = 384, 216


def prepare(date):
    cameras = json.loads(next(DATA.glob(date+'*json')).read_text())['cameras']
    poses = {}
    with tarfile.open(next(DATA.glob(date+'*tar'))) as archive:
        for member in archive:
            if not member.isfile():
                continue
            idx = int(member.name[-13:-5])
            if 300 <= idx < 900 and idx % 5 == 0:
                people = json.load(archive.extractfile(member))['bodies']
                poses[idx] = [(b['id'], b['joints19'][4:7]) for b in people if b['joints19'][7] > .1]
    frames, labels = [], []
    for cam in CAMS:
        cal = next(c for c in cameras if c['name'] == '00_'+cam)
        R, t, K, d = [np.asarray(cal[k], float) for k in ('R','t','K','distCoef')]
        cap = cv2.VideoCapture(str(DATA/f'{date}_{cam}.mp4'))
        for idx in range(900):
            if not cap.grab():
                raise RuntimeError(f'{date}/{cam} truncated at {idx}')
            if idx not in poses:
                continue
            ok, frame = cap.retrieve()
            assert ok and frame.shape[:2] == (1080,1920)
            frames.append(cv2.resize(frame, (W,H), interpolation=cv2.INTER_AREA))
            row = []
            for person, point in poses[idx]:
                point = np.array(point, float)
                z = (R @ point + t.ravel())[2]/100
                if z <= 0:
                    continue
                x,y = cv2.projectPoints(point,R,t,K,d)[0].ravel()/5
                if 0 <= x < W and 0 <= y < H:
                    row.append([x,y,z,person])
            labels.append(row)
        cap.release()
    y = np.zeros((len(labels),max(map(len,labels)),4),np.float32)
    for i,row in enumerate(labels):
        if row:
            y[i,:len(row)] = row
    print(date,len(frames),int((y[:,:,2]>0).sum()),flush=True)
    np.savez(DATA/f'{date}.npz',frames=frames,labels=y)


if __name__ == '__main__':
    for date in DATES:
        prepare(date)
