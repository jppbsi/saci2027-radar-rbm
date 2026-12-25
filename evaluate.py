import torch as t
import numpy as np
from pathlib import Path
import csv,statistics
from baseline import interpolate,propagate

def evaluate(data,mask,predict,center,scale,names,rows,counts):
    unique=[r for r in rows if counts[r['date']]==1]
    assert len(set(r['digest'] for r in unique))==len(unique)
    dates=[r['date'] for r in unique if '20240126'<=r['date'][:8]<='20240131']
    assert len(dates)==622 and len(names)==18
    x=data('20240126','20240131',len(dates))
    m=mask(len(x),t.Generator().manual_seed(17))
    assert m.sum(1).eq(256).all() and len(x)==32*len(dates)
    # Conceal the targets before passing data to any reconstruction algorithm.
    obs=x.masked_fill(m,0.)
    visible=(x[:,3::4]>0).repeat_interleave(4,dim=1)
    groups=[m,m&visible,m&~visible]
    def perframe(u):return u.reshape(len(dates),-1).sum(1,dtype=t.float64).numpy()
    ns=np.array([perframe(g) for g in groups])
    results=[]
    by_day=[]
    frame=[]
    for name in ['zero','local','propagate']+names:
        if name in names:
            pct,kind=name.split('_',1)
            kind,seed=kind.rsplit('_',1)
            with np.load(Path('weights')/(name+'.npz')) as ck:
                w,b,c,S=[t.from_numpy(ck[k]) for k in ['W','b','c','S']]
            assert int(S.sum())==round(w.numel()*(100-int(pct))/100) and (w[~S]==0).all()
        else:
            pct,kind,seed='',name,''
        blocks=[]
        for u,h in zip(obs.split(256),m.split(256)):
            if name=='zero':y=u
            elif name=='local':y=interpolate(u,h)
            elif name=='propagate':y=propagate(u,h)
            else:y=(predict((u-center)/scale,h,w,b,c)*scale+center).clamp(0,1)
            blocks.append(y)
        sq=(t.cat(blocks)-x).square()
        assert t.isfinite(sq).all()
        ss=np.array([perframe(sq*g) for g in groups])
        assert np.allclose(ss[0],ss[1]+ss[2])
        for i,stamp in enumerate(dates):
            frame.append([kind,pct,seed,stamp,int(ns[1,i]/4),ss[1,i],ss[2,i]])
        for day in ['all']+sorted({d[:8] for d in dates}):
            ix=[i for i,d in enumerate(dates) if day=='all' or d.startswith(day)]
            denom=ns[:,ix].sum(1)
            assert denom.min()>0
            error=np.sqrt(ss[:,ix].sum(1)/denom)
            by_day.append([kind,pct,seed,day,len(ix),int(denom[1]/4),*error])
            if day=='all':results.append([kind,pct,seed,*error])
    def save(filename,h,items):
        with open(filename,'w',newline='') as f:
            writer=csv.writer(f);writer.writerow(h.split());writer.writerows(items)
    save('test_by_frame.csv','method sparsity seed volume_time visible_pixels visible_sse transparent_sse',frame)
    save('test_by_day.csv','method sparsity seed day images visible_pixels global visible transparent',by_day)
    save('test_runs.csv','method sparsity seed global visible transparent',results)
    summary=[]
    for kind,pct in dict.fromkeys((r[0],r[1]) for r in results):
        sel=[r for r in results if r[:2]==[kind,pct]]
        line=[kind,pct,len(sel)]
        for col in range(3,6):
            vals=[r[col] for r in sel]
            line.extend([statistics.mean(vals),statistics.stdev(vals) if len(vals)>1 else ''])
        summary.append(line)
    save('test_summary.csv','method sparsity runs global_mean global_sd visible_mean visible_sd transparent_mean transparent_sd',summary)
    print('Visible pixels:',ns[1].sum()/4,'of',ns[0].sum()/4)
