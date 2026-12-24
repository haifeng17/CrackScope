"""数据准备。保留原测试目录，训练目录内按文件名前缀分组。"""
from pathlib import Path
import csv, hashlib, random
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p,flag=1):
    im=cv.imdecode(np.fromfile(p,np.uint8),flag)
    if im is None:raise ValueError('图像无法解码')
    return im

def features(gray):
    f=gray.astype(np.float32)
    bg=cv.GaussianBlur(f,(0,0),7)
    return np.stack([(f-128)/64,(bg-f)/32])

def files():
    return list(csv.DictReader((ROOT/'split.csv').open(encoding='utf-8-sig')))

def load(row):
    sub='test' if row['set']=='test' else 'train'
    img=read(ROOT/(sub+'_img')/(row['id']+'.jpg'))
    lab=read(ROOT/(sub+'_lab')/(row['id']+'.png'),0)
    assert lab.shape==img.shape[:2]
    return img,lab>127

if __name__=='__main__':
    groups=sorted({p.stem.split('-')[0] for p in (ROOT/'train_img').glob('*.jpg')})
    random.Random(2026).shuffle(groups)
    val=set()
    for g in groups:
        val.add(g)
        if sum(p.stem.split('-')[0] in val for p in (ROOT/'train_img').glob('*.jpg'))>=42:break
    rows=[]
    seen=set()
    for sub in ['train','test']:
        for p in sorted((ROOT/(sub+'_img')).glob('*.jpg')):
            group=p.stem.split('-')[0]
            part='val' if sub=='train' and group in val else sub
            im,m=load({'id':p.stem,'set':part})
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            if digest in seen:print('重复图像',p)
            seen.add(digest)
            rows.append([p.stem,part,group,m.shape[1],m.shape[0],m.sum(),digest])
    with (ROOT/'split.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','set','group','width','height','positive','sha256'])
        w.writerows(rows)
    for part in ['train','val','test']:
        s=[r for r in rows if r[1]==part]
        print(part,len(s),len(set(r[2] for r in s)),sum(r[5] for r in s)/(len(s)*544*384),min(r[5] for r in s))

