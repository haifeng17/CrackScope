"""在验证集调参，随后按固定规则评估全部原测试图。"""
from engine import *
from dataset import files,load
from collections import defaultdict
DIR=ROOT/'reports'
def save(name,rows):
    with (DIR/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def summary(records):
    a,b,c=[sum(r[k] for r in records) for k in ('tp','fp','fn')]
    return dict(N=len(records),tp=a,fp=b,fn=c,precision=a/max(a+b,1),recall=a/max(a+c,1),
                f1=2*a/max(2*a+b+c,1),iou=a/max(a+b+c,1),
                macro=float(np.mean([r['f1'] for r in records])))
def go():
    cv.setNumThreads(4)
    DIR.mkdir(exist_ok=True)
    rows=files()
    val=defaultdict(list)
    for r in rows:
        if r['set']!='val':continue
        im,y=load(r)
        for method,raw,thresholds in [('unet',predict(im),[i/10 for i in range(1,10)]),
                                      ('blackhat',blackhat(im),range(10,101,10))]:
            for threshold in thresholds:
                for area in (1,32,128):
                    val[method,threshold,area].append(score(clean(raw>threshold,area),y))
    sweep=[dict(method=m,threshold=t,area=a,**summary(v)) for (m,t,a),v in val.items()]
    save('validation.csv',sweep)
    cfg={}
    for method in ['unet','blackhat']:
        win=max((v for v in sweep if v['method']==method),key=lambda v:v['f1'])
        cfg[method]=[win['threshold'],win['area']]
    print(cfg,flush=True)
    (ROOT/'settings.json').write_text(json.dumps(cfg))
    test=[]
    groups=set(r['group'] for r in rows if r['set']!='test')
    for r in rows:
        if r['set']!='test':continue
        im,y=load(r)
        start=perf_counter()
        pred=predict(im)
        ms=(perf_counter()-start)*1000
        bh=blackhat(im)
        t,a=cfg['unet']
        u,b=cfg['blackhat']
        for method,mask in [('blackhat',clean(bh>u,b)),('unet_raw',pred>.5),('unet',clean(pred>t,a))]:
            test.append(dict(id=r['id'],method=method,new_group=int(r['group'] not in groups),
                             forward_ms=round(ms,3) if method=='unet' else '',**score(mask,y)))
    save('test.csv',test)
    totals=[dict(method=m,**summary([v for v in test if v['method']==m])) for m in ['blackhat','unet_raw','unet']]
    totals.append(dict(method='unet_no_shared_prefix',**summary([v for v in test if v['method']=='unet' and v['new_group']])))
    save('summary.csv',totals)
    print(totals,flush=True)
    ranked=sorted([v for v in test if v['method']=='unet'],key=lambda v:v['f1'])
    demos=ROOT/'samples'
    demos.mkdir(exist_ok=True)
    import shutil
    names=[]
    for idx in (180,118,0,236,25,60,150,207):
        k=ranked[idx]['id']
        names.append(k)
        for sub,ext in [('test_img','.jpg'),('test_lab','.png')]:
            shutil.copy2(ROOT/sub/(k+ext),demos/(k+ext))
        im=read(demos/(k+'.jpg'))
        y=read(demos/(k+'.png'),0)>127
        export(DIR/k,*results(im,'unet',*cfg['unet'],y))
    (demos/'list.json').write_text(json.dumps(names))
if __name__=='__main__':go()

