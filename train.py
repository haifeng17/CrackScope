"""轻量 U-Net。从零训练并仅按验证集选模。"""
import torch
from torch import nn
import torch.nn.functional as F
from dataset import *
import time
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a,self.b,self.c,self.d=block(2,8),block(8,16),block(16,32),block(32,48)
        self.u,self.v,self.w=block(80,32),block(48,16),block(24,8)
        self.head=nn.Conv2d(8,1,1)
    def forward(self,x):
        a=self.a(x)
        b=self.b(F.max_pool2d(a,2))
        c=self.c(F.max_pool2d(b,2))
        d=self.d(F.max_pool2d(c,2))
        def merge(lo,hi):
            return torch.cat([F.interpolate(lo,scale_factor=2,mode='nearest'),hi],1)
        u=self.u(merge(d,c))
        v=self.v(merge(u,b))
        return self.head(self.w(merge(v,a)))

def sample(row):
    img,lab=load(row)
    x=features(cv.cvtColor(img,cv.COLOR_BGR2GRAY))
    return np.concatenate([x,lab[None].astype('f')]),np.nonzero(lab)
def crop(item,rng):
    a,(ys,xs)=item
    S=128
    if rng.random()<.65:
        j=rng.integers(len(ys))
        y,x=np.clip([ys[j]-rng.integers(20,108),xs[j]-rng.integers(20,108)],0,[384-S,544-S])
    else:
        y,x=rng.integers(385-S),rng.integers(545-S)
    tile=np.rot90(a[:,y:y+S,x:x+S],int(rng.integers(4)),axes=(1,2))
    if rng.random()<.5:tile=tile[:,:,::-1]
    tile=tile.copy()
    tile[:2]*=rng.uniform(.78,1.22)
    tile[0]+=rng.uniform(-.45,.45)
    return tile
def fit():
    torch.manual_seed(2026)
    torch.set_num_threads(5)
    rng=np.random.default_rng(2026)
    model=Net().to(memory_format=torch.channels_last)
    print('Parameters',sum(p.numel() for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    tr=[sample(r) for r in files() if r['set']=='train']
    va=[sample(r)[0] for r in files() if r['set']=='val']
    best=-1
    with (ROOT/'history.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['epoch','loss','val_f1','time_s'])
        for ep in range(1,21):
            start=time.time()
            if ep in (13,18):opt.param_groups[0]['lr']*=.35
            model.train()
            losses=[]
            for _ in range(40):
                batch=torch.from_numpy(np.stack([crop(tr[i],rng) for i in rng.integers(len(tr),size=8)]))
                x,y=batch[:,:2].contiguous(memory_format=torch.channels_last),batch[:,2:]
                z=model(x)
                pred=z.sigmoid()
                dice=1-(2*(pred*y).sum()+1)/(pred.sum()+y.sum()+1)
                loss=dice+F.binary_cross_entropy_with_logits(z,y,pos_weight=torch.tensor(2.0))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            model.eval()
            tp=den=0
            with torch.no_grad():
                for j in range(0,len(va),3):
                    a=torch.from_numpy(np.stack(va[j:j+3]))
                    yhat=model(a[:,:2].contiguous(memory_format=torch.channels_last))>0
                    tp+=int((yhat*a[:,2:]).sum())
                    den+=int(yhat.sum()+a[:,2:].sum())
            score=2*tp/den
            if score>best:
                best=score
                torch.save(model.state_dict(),ROOT/'best.pt')
            row=[ep,round(float(np.mean(losses)),5),round(score,6),round(time.time()-start,2)]
            print(row,flush=True)
            w.writerow(row)
            f.flush()
    convert()
def convert():
    model=Net()
    model.load_state_dict(torch.load(ROOT/'best.pt',weights_only=True))
    model.eval()
    x=torch.randn(1,2,384,544)
    torch.onnx.export(model,x,str(ROOT/'crack.onnx'),opset_version=13,input_names=['input'],output_names=['logit'])
    net=cv.dnn.readNetFromONNX(np.fromfile(ROOT/'crack.onnx',np.uint8))
    net.setInput(x.numpy())
    diff=np.max(np.abs(net.forward()-model(x).detach().numpy()))
    print('ONNX max difference',diff)
    assert diff<.005
if __name__=='__main__':fit()

