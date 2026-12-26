import itertools
import json
import math
import statistics
from pathlib import Path

root = Path.cwd()
datasets = {"chord": "Harmonic", "ecg": "Synthetic ECG", "cwru": "CWRU", "mitdb": "MIT-BIH"}
backbones = ["CNN","RNN","LSTM","TCN"]
methods = "P M D PM PD MD PMD epsilon labels temperature smooth".split()
rows = []
all_seeds = []
for dataset, name in datasets.items():
    for backbone in backbones:
        group = []
        for seed in range(40,50):
            path = root / "results" / dataset / backbone / f"{seed}.json"
            run = json.loads(path.read_text())
            assert (run['dataset'],run['backbone'],run['seed']) == (dataset,backbone,seed)
            assert run['torch'].startswith('2.5.1') and run['numpy']=='1.26.4'
            metrics=run['metrics']
            assert set(metrics)==set(methods)
            for m in methods:
                score=metrics[m]
                assert all(math.isfinite(score[k]) for k in ['nll','f1','sensitivity','precision','fdps'])
                tp,fp,fn = (score[k] for k in ('tp','fp','fn'))
                assert abs(score['f1']-2*tp/max(1,2*tp+fp+fn))<1e-12
            assert metrics['P']['f1']==metrics['temperature']['f1']
            assert abs(sum(metrics['PMD']['weights'])-1)<1e-6
            group.append(metrics)
        a=[r['P']['f1'] for r in group]
        b=[r['PMD']['f1'] for r in group]
        delta=[y-x for x,y in zip(a,b)]
        threshold=abs(sum(delta))-1e-12
        p=sum(abs(sum(s*d for s,d in zip(signs,delta)))>=threshold for signs in itertools.product((-1,1),repeat=10))/1024
        rows.append(dict(name=name,model=backbone,a=a,b=b,delta=statistics.mean(delta),p=p))
        all_seeds.extend(group)
last=0
for index,row in enumerate(sorted(rows,key=lambda x:x['p'])):
    last=max(last,min(1,(16-index)*row['p']))
    row['adj']=last
def display(seq):
    return f"${100*statistics.mean(seq):.1f} \\pm {100*statistics.stdev(seq):.1f}$"
for row in rows:
    print(' & '.join([row['name'],row['model'],display(row['a']),display(row['b']),f"{100*row['delta']:+.1f}",f"{row['p']:.4f}",f"{row['adj']:.4f}"])+r' \\')
assert len(all_seeds)*len(methods) == 1760
