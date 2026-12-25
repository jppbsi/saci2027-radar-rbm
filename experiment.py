"""Orchestrate the two independent validation experiments."""
import argparse, csv, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('stage', choices=['B','C','BC'])
p.add_argument('--device',default='cpu',choices=['cpu','mps','cuda'])
p.add_argument('--archive',default='ipmet.zip')
p.add_argument('--quick',action='store_true')
args=p.parse_args()
prefix='quick_' if args.quick else ''
for stage in args.stage:
    levels=[80,90,95,99] if stage=='B' else [90]
    methods=['static','rigl','spatial_static','spatial_rigl','spatial_masked','sg_dst'] if stage=='B' else ['dense','rigl','spatial_static','spatial_masked','sg_dst']
    combined=[]
    for level in levels:
        path=Path(f'{prefix}{stage}_{level}.csv')
        cmd=[sys.executable,str(Path(__file__).with_name('run.py')),'--archive',args.archive,'--device',args.device,'--sparsity',str(level),'--methods',*methods,'--out',str(path)]
        if stage=='C': cmd+=['--residual']
        if args.quick: cmd+=['--epochs','2','--seeds','43']
        print('Running',path,flush=True)
        subprocess.run(cmd,check=True)
        with path.with_suffix('.summary.csv').open() as f:
            for row in csv.DictReader(f):
                model=row['method']
                if model in ['zero','local','propagate'] and level!=levels[0]: continue
                actual=0 if model=='dense' else (level if model in methods else '')
                combined.append(dict(stage=stage,sparsity_pct=actual,**row))
    with open(prefix+stage+'_summary.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=combined[0].keys())
        writer.writeheader()
        writer.writerows(combined)
