"""IPMet pilot. Gaussian conditionals and CD-1 adapted from jppbsi/opf-grbm/code/run_grbm_pilot.py."""
import json, os, time
import argparse, csv, hashlib, zipfile, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch as t

rev='18d257304f0a15f322c0c99fcccf6a1009486629'
p=argparse.ArgumentParser()
p.add_argument('--archive',type=Path,default=Path('ipmet.zip'))
p.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu')
p.add_argument('--epochs',type=int,default=100)
p.add_argument('--seeds',type=int,nargs='+',default=[43,44,45])
p.add_argument('--full',action='store_true')
p.add_argument('--out',default=None)
p.add_argument('--blocks',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--baselines-only',action='store_true')
methods=['dense','static','rigl','masked','spatial_static','spatial_rigl','sg_dst']
p.add_argument('--methods',nargs='+',choices=methods+['spatial_masked'],default=methods)
p.add_argument('--sigma',type=float,default=3.)
p.add_argument('--alpha',type=float,default=.2)
p.add_argument('--sparsity',type=int,choices=[80,90,95,99],default=90)
p.add_argument('--residual',action='store_true')
a=p.parse_args()
if a.out is None: a.out=('C_' if a.residual else 'B_')+str(a.sparsity)+'.csv'
links=round(1024*256*(100-a.sparsity)/100)
from baseline import interpolate,propagate
if not (0<=a.alpha<=1 and .5<=a.sigma<=100 and a.epochs>0):
    p.error('Check alpha [0,1], sigma [0.5,100], epochs > 0')
if len(set(a.seeds))!=len(a.seeds) or len(set(a.methods))!=len(a.methods):
    p.error('Duplicate seeds or methods')
if a.device=='mps' and not t.backends.mps.is_available(): p.error('MPS unavailable. Use --device cpu')
print('Preparing IPMet data...',flush=True)
t.set_num_threads(2)
if not a.archive.exists():
    tmp=a.archive.with_suffix('.part')
    urllib.request.urlretrieve('https://codeload.github.com/rafaepires/IPMet-Radar-Dataset/zip/'+rev,tmp)
    tmp.replace(a.archive)
z=zipfile.ZipFile(a.archive)
names={Path(n).name:n for n in z.namelist()}
rows=list(csv.DictReader(open(Path(__file__).with_name('audit.csv'))))
counts=Counter(r['date'] for r in rows)
def data(lo,hi,n):
    rng=np.random.default_rng(2027)
    sub=[r for r in rows if lo<=r['date'][:8]<=hi and counts[r['date']]==1]
    chunks=[]
    for i in np.linspace(0,len(sub)-1,len(sub) if a.full else n,dtype=int):
        r=sub[i]
        im=np.asarray(Image.open(z.open(names[r['file']])).convert('RGBA'))
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['digest']
        # Disjoint tiles sampled uniformly without using target opacity.
        tiles=im.reshape(40,16,40,16,4).transpose(0,2,1,3,4)
        ids=rng.choice(1600,32,replace=False)
        chunks.append(tiles[ids//40,ids%40])
    x=t.tensor(np.concatenate(chunks),dtype=t.float32).reshape(-1,256,4)/255
    x[:,:,:3]*=x[:,:,3:]
    return x.flatten(1)
train=data('20231231','20240119',128)
val=data('20240121','20240124',64)
center=train.mean(0)
scale=train.std().clamp_min(.01)
raw=train
train=(train-center)/scale
def mask(n,g):
    if a.blocks:
        start=t.randint(9,(n,2,1),generator=g)
        q=t.arange(256)
        i=q//16-start[:,0]
        j=q%16-start[:,1]
        return ((i>=0)&(i<8)&(j>=0)&(j<8)).repeat_interleave(4,1)
    m=t.zeros(n,256,dtype=t.bool)
    m.scatter_(1,t.rand(n,256,generator=g).topk(64).indices,True)
    return m.repeat_interleave(4,1)
vm=mask(len(val),t.Generator().manual_seed(7))
def errors(y):
    d=(y-val).square()
    vis=(val[:,3::4]>0).repeat_interleave(4,1)
    return [float(d[m].mean().sqrt()) for m in (vm,vm&vis,vm&~vis)]
def predict(x,m,w,b,c):
    v=x.masked_fill(m,0)
    for _ in range(3):
        v=t.where(m,b+t.sigmoid(v@w+c)@w.T,v)
    return v
# One center per hidden unit. Tensor layout: pixel-major, RGBA consecutive.
q=t.arange(256)
dist2=((q[:,None]//16-q[None,:]//16)**2+(q[:,None]%16-q[None,:]%16)**2).repeat_interleave(4,0)
prior=t.exp(-dist2.float()/(2*a.sigma**2))
factor=(a.alpha+(1-a.alpha)*prior).to(a.device)
# Interpolation is computed in image space before centering.
def correct(base,m,w,c,r):
    features=t.sigmoid(base@w+c)-t.sigmoid(c)
    return t.where(m,base+features@r.T,base)
if a.residual:
    base_val=(propagate(val,vm)-center)/scale
    assert t.equal(propagate(val.masked_fill(vm,0),vm),propagate(val,vm))
def fit(kind,seed):
    t.manual_seed(seed)
    gen=t.Generator().manual_seed(seed)
    dev=a.device
    W=t.randn(1024,256)*.01
    S=t.zeros_like(W,dtype=t.bool)
    S.view(-1)[t.randperm(W.numel())[:links]]=True
    if kind=='dense': S.fill_(True)
    if kind.startswith('spatial_') or kind=='sg_dst':
        # Separate generator preserves the CD stream across paired runs.
        ids=t.multinomial(prior.flatten(),links,replacement=False,generator=t.Generator().manual_seed(seed))
        S.zero_().view(-1)[ids]=True
    W,S=(W*S).to(dev),S.to(dev)
    b,c=t.zeros(1024,device=dev),t.zeros(256,device=dev)
    R=t.zeros_like(W) if a.residual else None
    budget=int(S.sum())
    for epoch in range(a.epochs):
        for j,ids in enumerate(t.randperm(len(train),generator=gen).split(128)):
            x=train[ids].to(dev)
            cpu_mask=mask(len(x),gen)
            m=cpu_mask.to(dev)
            if a.residual:
                base=((propagate(raw[ids],cpu_mask)-center)/scale).to(dev)
            h=t.sigmoid(x@W+c)
            v=b+t.bernoulli(h)@W.T+t.randn_like(x)
            h1=t.sigmoid(v@W+c)
            cd=((x.T@h-v.T@h1)/len(x),(x-v).mean(0),(h-h1).mean(0))
            # Differentiate at the effective sparse matrix, including zero entries.
            params=[u.detach().requires_grad_() for u in (W,b,c)]
            if a.residual:
                params.append(R.detach().requires_grad_())
                y=correct(base,m,params[0],params[2],params[3])
            else:
                y=predict(x,m,*params)
            loss=((y-x).square()*m).sum()/len(x)/2
            aux=t.autograd.grad(loss,params,allow_unused=True)
            if a.residual:
                aux=(aux[0],t.zeros_like(b),aux[2],aux[3])
                R.add_(-.001*aux[3]*S)
            updates=[u-g for u,g in zip(cd,aux)]
            W.add_(.001*updates[0]*S)
            b.add_(.001*updates[1]); c.add_(.001*updates[2])
            if kind in ('rigl','masked','spatial_rigl','sg_dst','spatial_masked') and (j+1)%16==0 and epoch<a.epochs-1:
                score=updates[0] if kind in ('rigl','spatial_rigl') else aux[0]
                magnitude=W.abs()
                if a.residual:
                    score=(score.square()+aux[3].square()).sqrt()
                    magnitude=(W.square()+R.square()).sqrt()
                if kind=='sg_dst': score=score*factor
                k=round(.01*budget)
                grow=score.abs().masked_fill(S,-1).flatten().topk(k).indices
                drop=magnitude.masked_fill(~S,float('inf')).flatten().topk(k,largest=False).indices
                S.view(-1)[drop]=False
                S.view(-1)[grow]=True
                W.mul_(S)
                if a.residual: R.mul_(S)
                assert int(S.sum())==budget
        assert t.isfinite(W).all()
        out=[]
        if a.residual:
            assert t.isfinite(R).all()
            for u,m in zip(base_val.split(128),vm.split(128)):
                out.append(correct(u.to(dev),m.to(dev),W,c,R).cpu())
        else:
            for x,m in zip(val.split(128),vm.split(128)):
                out.append(predict(((x-center)/scale).to(dev),m.to(dev),W,b,c).cpu())
        metrics=errors((t.cat(out)*scale+center).clamp(0,1))
        distance=float((S.float()*dists).sum()/budget)
        record=[kind,seed,epoch+1,budget,*metrics,distance,budget*(1+int(a.residual))]
        writer.writerow(record); f.flush()
        if epoch==0 or (epoch+1)%10==0 or epoch==a.epochs-1:
            print(kind,seed,epoch+1,'/',a.epochs,'RMSE',round(metrics[0],6),flush=True)

dists=dist2.float().sqrt().to(a.device)
outpath=Path(a.out)
folder=outpath.with_suffix('.runs')
folder.mkdir(exist_ok=True,parents=True)
header=['method','seed','epoch','active','rmse','visible','transparent','distance_px','edge_weights']
cfg={**vars(a),'archive':rev,'torch':str(t.__version__),'script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
cfgpath=folder/'config.json'
if cfgpath.exists():
    if json.loads(cfgpath.read_text())!=cfg: raise SystemExit('Configuration changed. Choose a new --out file.')
elif outpath.exists(): raise SystemExit('Choose a new --out file.')
else: cfgpath.write_text(json.dumps(cfg,indent=2))
with outpath.open('w',newline='') as dest:
    combined=csv.writer(dest)
    combined.writerow(header)
    for name,pred in [('zero',t.zeros_like(val)),('local',interpolate(val,vm)),('propagate',propagate(val,vm))]:
        combined.writerow([name,0,0,0,*errors(pred),'',0])
    dest.flush()
    for seed in ([] if a.baselines_only else a.seeds):
        for kind in a.methods:
            path=folder/f'{kind}_{seed}.csv'
            if not path.exists():
                tmp=path.with_suffix('.part')
                with tmp.open('w',newline='') as f:
                    writer=csv.writer(f)
                    fit(kind,seed)
                tmp.replace(path)
            with path.open() as src: records=list(csv.reader(src))
            assert len(records)==a.epochs
            combined.writerows(records)
            dest.flush()
import subprocess,sys
subprocess.run([sys.executable,str(Path(__file__).with_name('summarize.py')),str(outpath)],check=True)
print('Completed',outpath)
