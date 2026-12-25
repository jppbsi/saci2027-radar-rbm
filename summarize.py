from pathlib import Path
import csv,statistics,sys
rows=list(csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'results_v2.csv')))
epoch=max(int(r['epoch']) for r in rows)
with open(Path(sys.argv[1] if len(sys.argv)>1 else 'results_v2.csv').with_suffix('.summary.csv'),'w') as f:
 w=csv.writer(f)
 w.writerow(['method','runs','global_mean','global_sd','visible_mean','visible_sd','transparent_mean','transparent_sd'])
 for name in dict.fromkeys(r['method'] for r in rows):
    sel=[r for r in rows if r['method']==name and int(r['epoch']) in (0,epoch)]
    result=[name,len(sel)]
    for k in ('rmse','visible','transparent'):
        values=[float(r[k]) for r in sel]
        result.extend([statistics.mean(values),statistics.stdev(values) if len(values)>1 else ''])
    w.writerow(result)
