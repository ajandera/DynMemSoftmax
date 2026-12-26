"""Verify matched reruns and report paired secondary endpoints by dataset/backbone."""
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

root = Path.cwd()
datasets = {"chord": "Harmonic", "ecg": "Synthetic ECG", "cwru": "CWRU", "mitdb": "MIT-BIH"}
signs = list(itertools.product((-1, 1), repeat=10))
for metric, scale in (("fdps", 1), ("sensitivity", 100)):
    rows = []
    for dataset, name in datasets.items():
        for model in ("CNN", "RNN", "LSTM", "TCN"):
            standard, fusion = [], []
            for seed in range(40, 50):
                file = Path(dataset, model, f"{seed}.json")
                old = json.loads((root / "detection-results" / file).read_text())
                new = json.loads((root / "threshold-results" / file).read_text())
                assert (new["dataset"], new["backbone"], new["seed"]) == (dataset, model, seed)
                arms = new["metrics"]
                assert arms["P"]["validation"]["sensitivity"] == arms["PMD-mean"]["validation"]["sensitivity"] >= .9
                for key, values in (("P", standard), ("PMD-mean", fusion)):
                    m = arms[key]["test"]
                    assert all(old["metrics"][key][k] == v for k,v in arms[key]["argmax"].items()), file
                    assert m["sequences"] == (40 if dataset == "cwru" else 20)
                    assert 0 <= m["false_events"] <= m["fp"]
                    assert m["fdps"] == m["false_events"]/m["sequences"]
                    assert m["sensitivity"] == m["tp"]/(m["tp"]+m["fn"])
                    values.append(scale*m[metric])
            delta = [b-a for a,b in zip(standard,fusion)]
            cutoff = abs(sum(delta))-1e-10
            count = sum(abs(sum(s*d for s,d in zip(sign,delta))) >= cutoff for sign in signs)
            rows.append(dict(name=name, model=model, standard=standard, fusion=fusion,
                             delta=mean(delta), raw=count/len(signs)))
    last = 0.
    for i,r in enumerate(sorted(rows,key=lambda x:x["raw"])):
        last = max(last,min(1.,(len(rows)-i)*r["raw"]))
        r["holm"] = last
    print("%", metric)
    for r in rows:
        fields = ["$" + rf"{mean(r[k]):.2f} \pm {stdev(r[k]):.2f}" + "$" for k in ("standard","fusion")]
        print(" & ".join([r["name"],r["model"],*fields,f"{r['delta']:+.3f}",f"{r['raw']:.4f}",f"{r['holm']:.4f}"])+r" \\")
