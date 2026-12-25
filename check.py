"""Recompute the aggregate statistics from per-frame sums of squared errors."""
import pandas as pd,numpy as np
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
f=pd.read_csv('test_by_frame.csv').fillna(0)
s=pd.read_csv('test_summary.csv').fillna(0)
d=pd.read_csv('test_by_day.csv',dtype={'day':str}).fillna(0)
r=pd.read_csv('test_runs.csv').fillna(0)
assert len(f)==622*21 and len(s)==9 and len(d)==147 and len(r)==21
keys=['method','sparsity','seed']
assert not f.duplicated(keys+['volume_time']).any()
assert f.groupby('volume_time').visible_pixels.nunique().max()==1
assert f.groupby(keys).size().eq(622).all()
f['day']=f.volume_time.astype(str).str[:8]
def aggregate(q):
    v=q.visible_pixels.sum()
    t=len(q)*2048
    sv=q.visible_sse.sum()
    sb=q.transparent_sse.sum()
    return np.sqrt([(sv+sb)/(4*t),sv/(4*v),sb/(4*(t-v))])
metrics=['global','visible','transparent']
for name,tbl in f.groupby(keys):
    expected=aggregate(tbl)
    row=r.set_index(keys).loc[name,metrics]
    assert np.allclose(expected,row,atol=1e-10,rtol=0)
    for day,grp in tbl.groupby('day'):
        assert np.allclose(aggregate(grp),d.set_index(keys+['day']).loc[(*name,day),metrics],rtol=0,atol=1e-10)
for name,tbl in r.groupby(keys[:2]):
    for k in metrics:
        row=s.set_index(keys[:2]).loc[name]
        assert abs(row[k+'_mean']-tbl[k].mean())<1e-10
        if len(tbl)>1:assert abs(row[k+'_sd']-tbl[k].std())<1e-10
print('Frame, day, run and summary checks passed.')
print(s.to_string(index=False))
u=d[d['method']=='sg_dst'].query('seed==43 and sparsity==95')
print(u[['day','images','visible_pixels']].to_string(index=False))
print('Fraction',u[u.day=='all'].visible_pixels.item()/(622*2048))
records=[]
for n in (95,99):
    for method in ('spatial_static','spatial_masked'):
        for metric in metrics:
            g=d[d.sparsity==n].pivot(index=['day','seed'],columns='method',values=metric)
            for day,block in g.groupby(level=0):
                rel=100*(1-block.sg_dst.mean()/block[method].mean())
                records.append([n,method,metric,day,rel,int((block.sg_dst<block[method]).sum())])
out=pd.DataFrame(records,columns=['sparsity','comparator','metric','day','reduction_pct','wins_of_3'])
out.to_csv('paired.csv',index=False)
print(out[out.day=='all'].to_string(index=False))
print(out[out.metric=='visible'].pivot(index='day',columns=['sparsity','comparator'],values='reduction_pct').round(3))
