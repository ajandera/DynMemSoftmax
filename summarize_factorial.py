"""Verify all four arms and emit LaTeX table bodies, pairing by seed."""
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

root = Path.cwd()
arm_names = ("current-1", "current-3", "historical-1", "historical-3")
signs = list(itertools.product((-1, 1), repeat=10))


def sign_test(values):
    cutoff = abs(sum(values)) - 1e-10
    return sum(abs(sum(s*v for s,v in zip(sign, values))) >= cutoff for sign in signs) / len(signs)


rows = []
for dataset, name in (("chord", "Harmonic"), ("ecg", "Synthetic ECG")):
    for kind in ("CNN", "RNN", "LSTM", "TCN"):
        scores = []
        for seed in range(40, 50):
            file = Path(dataset, kind, f"{seed}.json")
            old = json.loads((root / "memory-results" / file).read_text())["metrics"]["mean"]
            run = json.loads((root / "factorial-results" / file).read_text())
            assert (run["seed"],run["dataset"],run["backbone"]) == (seed,dataset,kind)
            arms = run["metrics"]
            assert set(arms) == set(arm_names)
            assert all(old[k] == v for k,v in arms["current-1"].items())
            for arm in arms.values():
                tp, fp, fn = (arm[k] for k in ("tp","fp","fn"))
                assert arm["f1"] == 2*tp / max(1,2*tp+fp+fn)
            scores.append([100*arms[a]["f1"] for a in arm_names])
        effects = list(zip(*[(b-a, c-a, d-a, d-c-b+a) for a,b,c,d in scores]))
        rows.append(dict(name=name,kind=kind,scores=list(zip(*scores)),effects=effects,
                         raw=[sign_test(x) for x in effects],holm=[None]*4))

# Each contrast is one family of eight dataset/backbone comparisons.
for j in range(4):
    last = 0.
    for rank,row in enumerate(sorted(rows,key=lambda r:r["raw"][j])):
        last = max(last,min(1.,(8-rank)*row["raw"][j]))
        row["holm"][j] = last

for row in rows:
    fields = ["$" + rf"{mean(x):.1f} \pm {stdev(x):.1f}" + "$" for x in row["scores"]]
    print(" & ".join([row["name"],row["kind"],*fields]) + r" \\")
print("% contrasts")
for row in rows:
    fields = [f"{mean(x):+.1f} ({p:.4f})" for x,p in zip(row["effects"],row["holm"])]
    print(" & ".join([row["name"],row["kind"],*fields]) + r" \\")
