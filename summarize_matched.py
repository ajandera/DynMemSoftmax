"""Verify paired outputs against job 214662 and emit the held-out F1 table."""
import argparse
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

root = Path.cwd()
rows = []
parser = argparse.ArgumentParser()
parser.add_argument("--measured", action="store_true")
args = parser.parse_args()
datasets = (("cwru", "CWRU"), ("mitdb", "MIT-BIH")) if args.measured else (("chord", "Harmonic"), ("ecg", "Synthetic ECG"))
for dataset, name in datasets:
    for kind in ("CNN", "RNN", "LSTM", "TCN"):
        standard, fusion = [], []
        for seed in range(40, 50):
            file = Path(dataset, kind, f"{seed}.json")
            new = json.loads((root / "matched-results" / file).read_text())
            assert (new["dataset"], new["backbone"], new["seed"]) == (dataset, kind, seed)
            arms = new["metrics"]
            assert set(arms) == {"P", "PMD-mean"}
            if args.measured:
                old = json.loads((root / "results" / file).read_text())["metrics"]["P"]
                for m in arms.values():
                    assert m["tp"] + m["fn"] == old["tp"] + old["fn"], file
            else:
                old = json.loads((root / "factorial-results" / file).read_text())
                assert arms["PMD-mean"] == old["metrics"]["historical-3"], file
            for key, values in (("P", standard), ("PMD-mean", fusion)):
                m = arms[key]
                assert m["f1"] == 2*m["tp"]/max(1,2*m["tp"]+m["fp"]+m["fn"])
                values.append(100*m["f1"])
        delta = [b-a for a,b in zip(standard,fusion)]
        threshold = abs(sum(delta))-1e-10
        extreme = sum(abs(sum(s*d for s,d in zip(signs,delta))) >= threshold
                      for signs in itertools.product((-1,1), repeat=len(delta)))
        rows.append(dict(name=name,kind=kind,standard=standard,fusion=fusion,
                         delta=mean(delta),p=extreme/2**len(delta)))

last = 0.
for i,row in enumerate(sorted(rows,key=lambda r:r["p"])):
    last = max(last,min(1.,(len(rows)-i)*row["p"]))
    row["holm"] = last
for r in rows:
    fields = ["$" + rf"{mean(r[k]):.1f} \pm {stdev(r[k]):.1f}" + "$" for k in ("standard","fusion")]
    print(" & ".join([r["name"],r["kind"],*fields,f"{r['delta']:+.2f}",f"{r['p']:.4f}",f"{r['holm']:.4f}"])+r" \\")
