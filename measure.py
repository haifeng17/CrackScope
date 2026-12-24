"""单独检验面积、骨架长度及宽度代理量。参考值同样从标注掩膜计算。"""
from evaluate import *
def measure():
    cv.setNumThreads(4)
    config=json.loads((ROOT/'settings.json').read_text())
    entries=[]
    for r in files():
        if r['set']!='test':continue
        x,y=load(r)
        t,a=config['unet']
        m=clean(predict(x)>t,a)
        ref=geometry(y)[1]
        val=geometry(m)[1]
        item={'id':r['id'],'f1':score(m,y)['f1']}
        for key in ['length_px','width50_px','area_px']:
            item['ref_'+key]=ref[key]
            item['pred_'+key]=val[key]
            item['ae_'+key]=abs(val[key]-ref[key])
        entries.append(item)
    save('geometry.csv',entries)
    for key in ['length_px','width50_px','area_px']:
        v=[r['ae_'+key] for r in entries]
        print(key,np.mean(v),np.median(v),np.percentile(v,90))
    for lo,hi in [(0,4),(4,8),(8,1000)]:
        v=[r['f1'] for r in entries if lo<=r['ref_width50_px']<hi]
        print(lo,len(v),np.mean(v))
if __name__=='__main__':measure()

