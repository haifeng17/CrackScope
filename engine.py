"""模型推理、传统基线、几何分析、结果导出。"""
from dataset import ROOT,cv,np,Path,csv,features,read
import json
from time import perf_counter
NET=None
def orient(a):
    return np.ascontiguousarray(a.transpose(1,0,2)) if a.shape[0]>a.shape[1] else a

def predict(img):
    global NET
    if NET is None:
        NET=cv.dnn.readNetFromONNX(np.fromfile(ROOT/'crack.onnx',np.uint8))
    x=orient(img)
    h,w=x.shape[:2]
    gray=cv.cvtColor(x,cv.COLOR_BGR2GRAY)
    gray=cv.resize(gray,(544,384),interpolation=cv.INTER_AREA)
    NET.setInput(features(gray)[None])
    y=NET.forward()[0,0]
    prob=1/(1+np.exp(-np.clip(y,-40,40)))
    prob=cv.resize(prob,(w,h))
    return np.ascontiguousarray(prob.T if img.shape[0]>img.shape[1] else prob)
def blackhat(img):
    g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    return cv.morphologyEx(cv.GaussianBlur(g,(3,3),0),cv.MORPH_BLACKHAT,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE,(21,21)))
def clean(mask,area):
    n,l,s,_=cv.connectedComponentsWithStats(mask.astype('uint8'))
    good=s[:,4]>=area
    good[0]=False
    return good[l]
def score(m,y):
    tp=int((m&y).sum())
    fp=int((m&~y).sum())
    fn=int((~m&y).sum())
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
                f1=2*tp/max(2*tp+fp+fn,1),iou=tp/max(tp+fp+fn,1))
def skeleton(mask):
    # Zhang-Suen 双子迭代，以邻域编码表减少重复运算
    a=np.pad(mask.astype('uint8'),1)
    kernel=np.array([[128,1,2],[64,0,4],[32,16,8]],np.float32)
    b=np.array([(np.arange(256)>>i)&1 for i in range(8)])
    eligible=(b.sum(0)>=2)&(b.sum(0)<=6)&(((b==0)&(np.roll(b,-1,0)==1)).sum(0)==1)
    n,e,s,w=b[::2]
    lut=[(eligible&(n*e*s==0)&(e*s*w==0)).astype('uint8'),
         (eligible&(n*e*w==0)&(n*s*w==0)).astype('uint8')]
    while True:
        before=cv.countNonZero(a)
        for table in lut:
            a&=1-cv.LUT(cv.filter2D(a,-1,kernel,borderType=cv.BORDER_CONSTANT),table)
        if cv.countNonZero(a)==before:break
    return a[1:-1,1:-1].astype(bool)
def geometry(m):
    line=skeleton(m)
    # 正交相邻像素计 1，对角相邻计根号 2，避免直角处重复计算
    p,q,r,s=line[:-1,:-1],line[:-1,1:],line[1:,:-1],line[1:,1:]
    straight=(line[:,1:]&line[:,:-1]).sum()+(line[1:]&line[:-1]).sum()
    diag=(p&s&~q&~r).sum()+(q&r&~p&~s).sum()
    length=float(straight+np.sqrt(2)*diag)
    dist=cv.distanceTransform(np.pad(m.astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]
    widths=2*dist[line]
    return line,dict(area_px=int(m.sum()),coverage_pct=round(float(m.mean()*100),4),
        length_px=round(length,2),width50_px=round(float(np.median(widths)),2) if widths.size else 0,
        width95_px=round(float(np.percentile(widths,95)),2) if widths.size else 0,
        components=int(cv.connectedComponents(m.astype('uint8'))[0]-1))
def results(img,method,threshold,area,truth=None,raw=None,scale=0):
    start=perf_counter()
    if raw is None:raw=predict(img) if method=='unet' else blackhat(img)
    m=clean(raw>threshold,area)
    line,info=geometry(m)
    info.update(method=method,threshold=threshold,min_area=area)
    if scale>0:
        info.update(mm_per_px=scale,length_mm=round(scale*info['length_px'],3),
                    width50_mm=round(scale*info['width50_px'],3),area_mm2=round(scale**2*info['area_px'],3))
    overlay=img.copy()
    overlay[m]=(img[m]*.36+np.array([45,115,255])*.64).astype('uint8')
    center=overlay.copy()
    center[line]=(250,245,20)
    heat=cv.applyColorMap(np.clip(raw*(255. if method=='unet' else 1.),0,255).astype('uint8'),cv.COLORMAP_TURBO)
    views=dict(input=img,overlay=overlay,response=heat,mask=m.astype('uint8')*255,skeleton=center)
    if truth is not None:
        if truth.shape!=m.shape:raise ValueError('标注与输入尺寸不一致')
        diff=(img*.27).astype('uint8')
        diff[m&truth]=(135,214,50)
        diff[m&~truth]=(40,84,250)
        diff[~m&truth]=(255,165,45)
        views.update(error=diff,truth=truth.astype('uint8')*255)
        info.update(score(m,truth))
    info['elapsed_ms']=round((perf_counter()-start)*1000,2)
    return views,info
def export(path,views,info):
    path=Path(path)
    path.mkdir(parents=True,exist_ok=True)
    for k,v in views.items():cv.imencode('.png',v)[1].tofile(path/(k+'.png'))
    (path/'metrics.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')

