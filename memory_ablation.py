"""Both PMD arms share the same split, initial parameters and batch order."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from experiment import BACKBONES, DATA, SEEDS, data, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", type=int, choices=range(16))
    args = parser.parse_args()
    dataset, kind = list(itertools.product(DATA, BACKBONES))[args.cell]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = data(dataset, Path("mitdb"))
    dest = Path("memory-results") / dataset / kind
    dest.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        arms = {arm: run(kind, method, seed, splits)
                for arm, method in (("sum", "PMD"), ("mean", "PMD-mean"))}
        result = dict(dataset=dataset, backbone=kind, seed=seed, metrics=arms)
        temp = dest / f"{seed}.tmp"
        temp.write_text(json.dumps(result))
        temp.replace(dest / f"{seed}.json")
