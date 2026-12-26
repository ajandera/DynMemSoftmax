"""Train four running-mean PMD arms on the fixed synthetic replication splits."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from experiment import BACKBONES, SEEDS, Backbone, DynMemSoftmax, data


def fit(kind, splits, seed, weight, historical):
    torch.manual_seed(seed)
    model = nn.Sequential(Backbone(kind), DynMemSoftmax("PMD-mean"))
    (x, y), _, (tx, ty) = splits
    optimizer = torch.optim.Adam(model.parameters(), lr=.01 if historical else .001)
    order = torch.Generator().manual_seed(seed)
    weights = None if weight == 1 else x.new_tensor([1., float(weight)])
    for _ in range(120 if historical else 10):
        batches = [slice(None)] if historical else torch.randperm(len(x), generator=order).split(5)
        for batch in batches:
            optimizer.zero_grad()
            logits = model(x[batch]).transpose(1, 2)
            if weights is None:
                loss = F.cross_entropy(logits, y[batch])
            else:
                loss = F.cross_entropy(logits, y[batch], weight=weights, reduction="sum") / y[batch].numel()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        scores = model(tx)
        pred = scores.argmax(-1)
        tp = ((pred == 1) & (ty == 1)).sum().item()
        fp = ((pred == 1) & (ty == 0)).sum().item()
        fn = ((pred == 0) & (ty == 1)).sum().item()
        return dict(f1=2*tp/max(1, 2*tp+fp+fn), tp=tp, fp=fp, fn=fn,
                    weights=model[1].theta.softmax(0).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell", type=int, choices=range(8))
    args = p.parse_args()
    dataset, kind = list(itertools.product(("chord", "ecg"), BACKBONES))[args.cell]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = data(dataset, Path("mitdb"))
    dest = Path("factorial-results") / dataset / kind
    dest.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        arms = {f"{regime}-{weight}": fit(kind, splits, seed, weight, regime == "historical")
                for regime in ("current", "historical") for weight in (1, 3)}
        out = dict(seed=seed, dataset=dataset, backbone=kind, torch=torch.__version__, metrics=arms)
        temp = dest / f"{seed}.tmp"
        temp.write_text(json.dumps(out))
        temp.replace(dest / f"{seed}.json")
