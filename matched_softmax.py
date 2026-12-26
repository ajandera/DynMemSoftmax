"""Compare standard softmax and running-mean PMD on the fixed synthetic replication splits."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from experiment import BACKBONES, SEEDS, Backbone, DynMemSoftmax, data


def fit(kind, splits, seed, method, *, return_model=False):
    torch.manual_seed(seed)
    model = nn.Sequential(Backbone(kind), DynMemSoftmax(method))
    (x, y), _, (tx, ty) = splits
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    weights = x.new_tensor([1., 3.])
    for _ in range(120):
        optimizer.zero_grad()
        logits = model(x).transpose(1, 2)
        loss = F.cross_entropy(logits, y, weight=weights, reduction="sum") / y.numel()
        loss.backward()
        optimizer.step()
    if return_model:
        return model.eval()
    with torch.no_grad():
        scores = model(tx)
        pred = scores.argmax(-1)
        tp = ((pred == 1) & (ty == 1)).sum().item()
        fp = ((pred == 1) & (ty == 0)).sum().item()
        fn = ((pred == 0) & (ty == 1)).sum().item()
        false_mask = (pred == 1) & (ty == 0)
        events = (false_mask[:, 0].sum() + (false_mask[:, 1:] & ~false_mask[:, :-1]).sum()).item()
        return dict(false_events=events, sequences=len(ty), fdps=events/len(ty), sensitivity=tp/(tp+fn),
                    f1=2*tp/max(1, 2*tp+fp+fn), tp=tp, fp=fp, fn=fn,
                    weights=model[1].theta.softmax(0).tolist() if method == "PMD-mean" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell", type=int, choices=range(8))
    p.add_argument("--measured", action="store_true", help="Use CWRU and MIT-BIH records")
    p.add_argument("--detection", action="store_true", help="Save false-positive run counts as well")
    args = p.parse_args()
    datasets = ("cwru", "mitdb") if args.measured else ("chord", "ecg")
    dataset, kind = list(itertools.product(datasets, BACKBONES))[args.cell]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = data(dataset, Path("mitdb"))
    dest = Path("detection-results" if args.detection else "matched-results") / dataset / kind
    dest.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        arms = {method: fit(kind, splits, seed, method) for method in ("P", "PMD-mean")}
        if not args.detection:
            arms = {key: {k: v for k, v in metrics.items() if k in ("f1", "tp", "fp", "fn", "weights")}
                    for key, metrics in arms.items()}
        out = dict(seed=seed, dataset=dataset, backbone=kind, torch=torch.__version__, metrics=arms)
        temp = dest / f"{seed}.tmp"
        temp.write_text(json.dumps(out))
        temp.replace(dest / f"{seed}.json")
