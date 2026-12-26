"""Write the LaTeX table for job 214646 and verify its paired sum controls."""
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

root = Path.cwd()
datasets = {"chord": "Harmonic", "ecg": "Synthetic ECG", "cwru": "CWRU", "mitdb": "MIT-BIH"}
rows = []
for dataset, name in datasets.items():
    for model in ("CNN", "RNN", "LSTM", "TCN"):
        sums, means = [], []
        for seed in range(40, 50):
            file = Path(dataset, model, f"{seed}.json")
            old = json.loads((root / "results" / file).read_text())
            new = json.loads((root / "memory-results" / file).read_text())
            for run in (old, new):
                assert (run["dataset"], run["backbone"], run["seed"]) == (dataset, model, seed)
            arms = new["metrics"]
            assert arms["sum"] == old["metrics"]["PMD"], f"Sum control mismatch in {file}"
            sums.append(100 * arms["sum"]["f1"])
            means.append(100 * arms["mean"]["f1"])
        differences = [b-a for a,b in zip(sums,means)]
        threshold = abs(sum(differences))-1e-10
        extreme = sum(abs(sum(s*d for s,d in zip(signs,differences))) >= threshold
                      for signs in itertools.product((-1,1), repeat=len(differences)))
        rows.append(dict(name=name, model=model, sums=sums, means=means,
                         delta=mean(differences), p=extreme/2**len(differences)))

adjusted = 0.
for i, row in enumerate(sorted(rows, key=lambda row: row["p"])):
    adjusted = max(adjusted, min(1., (len(rows)-i)*row["p"]))
    row["holm"] = adjusted

def estimate(values):
    return rf"${mean(values):.1f} \pm {stdev(values):.1f}$"

for i, row in enumerate(rows):
    if i and i % 4 == 0:
        print(r"\midrule")
    print(" & ".join((row["name"], row["model"], estimate(row["sums"]), estimate(row["means"]),
                      f"{row['delta']:.1f}", f"{row['p']:.4f}", f"{row['holm']:.4f}")) + r" \\")
