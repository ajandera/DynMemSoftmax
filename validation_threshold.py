"""Evaluate validation-only thresholds at the same attainable positive-sample recall."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from experiment import DATA, BACKBONES, SEEDS, data
from matched_softmax import fit


def margin(model, x):
    logits = model(x)
    return logits[..., 1] - logits[..., 0]


def thresholds(scores, y):
    levels, counts = scores[y == 1].unique(sorted=True, return_counts=True)
    total = counts.flip([0]).cumsum(0)
    return dict(zip(total.tolist(), levels.flip([0]).tolist()))


def evaluate(pred, y):
    fp = pred & (y == 0)
    events = fp[:, 0].sum() + (fp[:, 1:] & ~fp[:, :-1]).sum()
    positives = (y == 1).sum().item()
    tp = (pred & (y == 1)).sum().item()
    return dict(tp=tp, fp=fp.sum().item(), fn=positives-tp, sequences=len(y),
                false_events=events.item(), fdps=events.item()/len(y), sensitivity=tp/positives)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell", type=int, choices=range(16))
    dataset, kind = list(itertools.product(DATA, BACKBONES))[p.parse_args().cell]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = data(dataset, Path("mitdb"))
    _, (vx, vy), (tx, ty) = splits
    positives = int(vy.sum())
    if not positives:
        raise ValueError("Validation split has no positive samples")
    dest = Path("threshold-results") / dataset / kind
    dest.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        models = {key:fit(kind, splits, seed, key, return_model=True) for key in ("P","PMD-mean")}
        with torch.no_grad():
            validation = {key:margin(model, vx) for key,model in models.items()}
            choices = {key:thresholds(v, vy) for key,v in validation.items()}
            common = choices["P"].keys() & choices["PMD-mean"].keys()
            target = min(k for k in common if 10*k >= 9*positives)
            arms = {}
            for key,model in models.items():
                threshold = choices[key][target]
                val = evaluate(validation[key] >= threshold, vy)
                assert val["tp"] == target
                test = margin(model, tx)
                arms[key] = dict(threshold=threshold, validation=val, test=evaluate(test >= threshold, ty),
                                 argmax=evaluate(test > 0, ty))
        temp = dest / f"{seed}.tmp"
        temp.write_text(json.dumps(dict(dataset=dataset, backbone=kind, seed=seed, metrics=arms)))
        temp.replace(dest / f"{seed}.json")
