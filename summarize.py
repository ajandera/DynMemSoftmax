"""Emit LaTeX tables only after all paired runs have been collected."""
import itertools
import json
from pathlib import Path
import numpy as np
from design import DATA, BACKBONES, SEEDS, METHODS

cells = list(itertools.product(DATA, BACKBONES))
signs = np.array(list(itertools.product((-1,1), repeat=len(SEEDS))))
tables = []
tests = []
for data, model in cells:
    rows = []
    for seed in SEEDS:
        row = json.loads(Path(f"results/{data}/{model}/{seed}.json").read_text())
        assert (row["dataset"],row["backbone"],row["seed"]) == (data,model,seed)
        rows.append(row["metrics"])
    delta = np.array([r["PMD"]["f1"]-r["P"]["f1"] for r in rows])
    p = (np.abs((signs*delta).sum(1)) >= abs(delta.sum())-1e-12).mean()
    tests.append(p)
    table = [r"\paragraph{"+data+" / "+model+r"}", r"\begin{tabular}{lrrrr}",r"Method & F1 & Se & Pr & FDpS \\"]
    for method in METHODS:
        values=[]
        for key in ("f1","sensitivity","precision","fdps"):
            v=np.array([r[method][key] for r in rows])
            values.append(f"${v.mean():.3f} \\pm {v.std(ddof=1):.3f}$")
        table.append(method+" & "+" & ".join(values)+r" \\")
    tables.append("\n".join(table+[r"\end{tabular}"]))
order=np.argsort(tests)
adjusted=np.empty(len(order))
adjusted[order]=np.minimum(1,np.maximum.accumulate(np.array(tests)[order]*np.arange(len(order),0,-1)))
for table,p,q in zip(tables,tests,adjusted):
    print(table,rf"\par Paired PMD versus P: $p={p:.4f}$, Holm-adjusted $p={q:.4f}$.",sep="\n")
