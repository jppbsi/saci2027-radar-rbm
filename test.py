"""IPMet pilot. Gaussian conditionals and CD-1 adapted from jppbsi/opf-grbm/code/run_grbm_pilot.py."""
import sys,json, os, time
import argparse, csv, hashlib, zipfile, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch as t

rev='18d257304f0a15f322c0c99fcccf6a1009486629'
p=argparse.ArgumentParser()
p.add_argument('--archive',type=Path,default=Path('ipmet.zip'))
p.add_argument('--jobs',type=int,default=1)
a=p.parse_args()
from baseline import interpolate,propagate
import multiprocessing as mp
t.set_num_threads(1)
a.sigma=3.
a.alpha=.2
a.epochs=100
a.full=False
a.blocks=True
a.device='cpu'
a.residual=False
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
def fit(args):
    pct,kind,seed=args
    name=f'{pct}_{kind}_{seed}'
    path=Path('weights')/(name+'.npz')
    if path.exists(): return name
    links=round(1024*256*(100-pct)/100)
    start=time.time()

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
            h=t.sigmoid(x@W+c)
            v=b+t.bernoulli(h)@W.T+t.randn_like(x)
            h1=t.sigmoid(v@W+c)
            cd=((x.T@h-v.T@h1)/len(x),(x-v).mean(0),(h-h1).mean(0))
            # Differentiate at the effective sparse matrix, including zero entries.
            params=[u.detach().requires_grad_() for u in (W,b,c)]
            y=predict(x,m,*params)
            loss=((y-x).square()*m).sum()/len(x)/2
            aux=t.autograd.grad(loss,params,allow_unused=True)
            updates=[u-g for u,g in zip(cd,aux)]
            W.add_(.001*updates[0]*S)
            b.add_(.001*updates[1]); c.add_(.001*updates[2])
            if kind in ('rigl','masked','spatial_rigl','sg_dst','spatial_masked') and (j+1)%16==0 and epoch<a.epochs-1:
                score=updates[0] if kind in ('rigl','spatial_rigl') else aux[0]
                magnitude=W.abs()
                if kind=='sg_dst': score=score*factor
                k=round(.01*budget)
                grow=score.abs().masked_fill(S,-1).flatten().topk(k).indices
                drop=magnitude.masked_fill(~S,float('inf')).flatten().topk(k,largest=False).indices
                S.view(-1)[drop]=False
                S.view(-1)[grow]=True
                W.mul_(S)
                assert int(S.sum())==budget
        assert t.isfinite(W).all()

        if epoch in (0,9,49,99): print(name,epoch+1,round(time.time()-start,1),flush=True)
    assert int(S.sum())==links and (W[~S]==0).all()
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,W=W.numpy(),S=S.numpy(),b=b.numpy(),c=c.numpy())
    tmp.replace(path)
    return name

tasks=[(pct,kind,seed) for pct in (95,99) for kind in ('sg_dst','spatial_masked','spatial_static') for seed in (43,44,45)]
if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    if a.jobs>1:
        with mp.get_context('fork' if sys.platform=='linux' else 'spawn').Pool(a.jobs) as pool:
            names_saved=pool.map(fit,tasks,chunksize=1)
    else:
        names_saved=list(map(fit,tasks))
    # Only access held-out pixels after every fit is frozen.
    from evaluate import evaluate
    evaluate(data,mask,predict,center,scale,names_saved,rows,counts)
