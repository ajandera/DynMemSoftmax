"""Summarize Perun weight-tuning results (Job 238764) with exact paired sign-flip & Holm tests."""
import itertools
import json
from pathlib import Path
import numpy as np

DATA = ("chord", "ecg", "cwru", "mitdb")
LABELS = {"chord": "Harmonic", "ecg": "Synthetic ECG", "cwru": "CWRU", "mitdb": "MIT-BIH"}
BACKBONES = ("CNN", "RNN", "LSTM", "TCN")
SEEDS = range(40, 50)


def sign_flip_p(diffs):
    diffs = np.asarray(diffs, dtype=float)
    obs = abs(diffs.mean())
    if obs == 0.0:
        return 1.0
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(diffs))))
    null = np.abs((signs * diffs).mean(axis=1))
    return float((null >= obs - 1e-12).mean())


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = max(prev, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def summarize_family(root: Path, datasets, selector):
    rows, pvals, fdps_pvals = [], [], []
    for ds in datasets:
        for bb in BACKBONES:
            files = [json.loads((root / ds / bb / f"{s}.json").read_text()) for s in SEEDS]
            p_res = [f["arms"]["P"]["test"] for f in files]
            a_res, ws = selector(files)
            p_f1 = np.array([r["f1"] * 100.0 for r in p_res])
            a_f1 = np.array([r["f1"] * 100.0 for r in a_res])
            a_se = np.array([r["sensitivity"] * 100.0 for r in a_res])
            a_pr = np.array([r["precision"] * 100.0 for r in a_res])
            p_fd = np.array([r["fdps"] for r in p_res])
            a_fd = np.array([r["fdps"] for r in a_res])
            diff = a_f1 - p_f1
            pv = sign_flip_p(diff)
            pvals.append(pv)
            fdps_pvals.append(sign_flip_p(a_fd - p_fd))
            rows.append((ds, bb, p_f1, a_f1, a_se, a_pr, p_fd, a_fd, diff, pv, np.array(ws)))
    adj = holm(pvals)
    fd_adj = holm(fdps_pvals)
    return list(zip(rows, adj, fd_adj))


def sel_perseed_grid(files):
    picks = [max(f["grid"], key=lambda g: g["val"]["f1"]) for f in files]
    return [p["test"] for p in picks], [p["w"] for p in picks]


def sel_cell_grid(files):
    n = len(files[0]["grid"])
    means = [float(np.mean([f["grid"][i]["val"]["f1"] for f in files])) for i in range(n)]
    best = int(np.argmax(means))
    return [f["grid"][best]["test"] for f in files], [f["grid"][best]["w"] for f in files]


def sel_proj(files):
    return [f["arms"]["PMD-proj-0.1"]["test"] for f in files], [f["arms"]["PMD-proj-0.1"]["weights"] for f in files]


if __name__ == "__main__":
    root = Path("tune-results")
    for title, sel in [
        ("PER-SEED VALIDATION-SELECTED SIMPLEX GRID (66 points, step 0.1)", sel_perseed_grid),
        ("CELL-LEVEL VALIDATION-SELECTED SIMPLEX GRID (single w per cell)", sel_cell_grid),
        ("SIMPLEX-PROJECTED GRADIENT UPDATES (lr_w = 0.1)", sel_proj),
    ]:
        print(f"\n=== {title} ===")
        for fam, dsets in [("Synthetic", ("chord", "ecg")), ("Measured", ("cwru", "mitdb"))]:
            print(f"-- {fam} --")
            for (ds, bb, pf1, af1, ase, apr, pfd, afd, diff, pv, ws), hp, fdhp in summarize_family(root, dsets, sel):
                w_str = f"{ws[:,0].mean():.2f},{ws[:,1].mean():.2f},{ws[:,2].mean():.2f}"
                print(
                    f"{LABELS[ds]:13s} & {bb:4s} & "
                    f"${pf1.mean():.1f} \\pm {pf1.std(ddof=1):.1f}$ & "
                    f"${af1.mean():.1f} \\pm {af1.std(ddof=1):.1f}$ & "
                    f"{diff.mean():+.2f} & {pv:.4f} & {hp:.4f} & "
                    f"${pfd.mean():.2f} \\to {afd.mean():.2f}$ (fd_pH={fdhp:.4f}) & "
                    f"Se={ase.mean():.1f}±{ase.std(ddof=1):.1f} Pr={apr.mean():.1f}±{apr.std(ddof=1):.1f} w=({w_str}) \\\\"
                )
