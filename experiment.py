"""Run one predeclared dataset/backbone cell. Writes one atomic result per seed."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from signals import generate_major_third_batch, generate_real_ecg_batch

from design import DATA, BACKBONES, SEEDS, METHODS


def data(name, record_dir):
    if name == "cwru":
        from cwru_data import RECORDS, record_windows
        records = []
        for rec in RECORDS:
            x, y = record_windows(rec, 40, 150, record_dir.parent / "cwru")
            records.append((torch.tensor(x, dtype=torch.float32), torch.tensor(y.argmax(-1))))
        return [tuple(map(torch.cat, zip(*records[:2]))), records[2], records[3]]
    blocks = []
    records = ["100", "101", "103", "105", "106", "115", "119", "200", "203", "215"]
    for group in range(10):
        np.random.seed(1000 + group)
        if name == "mitdb":
            import wfdb
            path = str(record_dir / records[group])
            record = wfdb.rdrecord(path, sampto=7200)
            ann = wfdb.rdann(path, "atr", sampto=7200)
            signal = record.p_signal[:1500, record.sig_name.index("MLII")]
            target = np.zeros(1500, dtype=int)
            for pos, symbol in zip(ann.sample, ann.symbol):
                if symbol in set("NLRBAaJSVrFejnE/"):
                    target[max(0, pos-10):min(1500, pos+11)] = 1
            x = signal.reshape(10, 150, 1)
            x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
            y = target.reshape(10, 150)
        else:
            generator = {"chord": generate_major_third_batch, "ecg": generate_real_ecg_batch}[name]
            x, labels = generator(num_obs=10)
            y = labels.argmax(-1)
        blocks.append((torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)))
    return [tuple(map(torch.cat, zip(*group))) for group in (blocks[:6], blocks[6:8], blocks[8:])]


class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, ((self.kernel_size[0]-1)*self.dilation[0], 0)))


class Backbone(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.recurrent = kind in ("LSTM", "RNN")
        if self.recurrent:
            self.net = getattr(nn, kind)(1, 16, batch_first=True)
        else:
            layers = [CausalConv(1, 16, 5), nn.ReLU()]
            if kind == "TCN":
                layers.extend([CausalConv(16, 16, 3, dilation=2), nn.ReLU(),
                               CausalConv(16, 16, 3, dilation=4), nn.ReLU()])
            self.net = nn.Sequential(*layers)
        self.out = nn.Linear(16, 2)

    def forward(self, x):
        h = self.net(x)[0] if self.recurrent else self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.out(h)


class DynMemSoftmax(nn.Module):
    """Emit fused logits for stable cross-entropy; probabilities are softmax(logits)."""
    def __init__(self, method):
        super().__init__()
        self.running_mean = method == "PMD-mean"
        if self.running_mean:
            method = "PMD"
        self.method = method
        if method == "PMD":
            self.theta = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        prev = torch.cat((x[:, :1], x[:, :-1]), dim=1)
        if self.method == "epsilon":
            return torch.logaddexp(x, x.new_tensor(math.log(.01)))
        if self.method == "smooth":
            return (prev + x) / 2
        if self.method in ("P", "temperature", "labels"):
            return x
        terms = dict(P=x, M=x.cumsum(1), D=x-prev)
        if self.running_mean:
            lengths = torch.arange(1, x.size(1) + 1, device=x.device, dtype=x.dtype)
            terms["M"] = terms["M"] / lengths.view(1, -1, 1)
        selected = torch.stack([terms[key] for key in self.method])
        if self.method == "PMD":
            fused = (self.theta.softmax(0)[:, None, None, None] * selected).sum(0)
        else:
            fused = selected.mean(0)
        return torch.cat((x[:, :1], fused[:, 1:]), dim=1)


def run(kind, method, seed, splits):
    torch.manual_seed(seed)
    model = nn.Sequential(Backbone(kind), DynMemSoftmax(method))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    order = torch.Generator().manual_seed(seed)
    (x, y), (vx, vy), (tx, ty) = splits
    for _ in range(10):
        for batch in torch.randperm(len(x), generator=order).split(5):
            optimizer.zero_grad()
            logits = model(x[batch])
            F.cross_entropy(logits.transpose(1, 2), y[batch],
                            label_smoothing=.1 if method == "labels" else 0.).backward()
            optimizer.step()
    with torch.no_grad():
        temperature = 1.
        if method == "temperature":
            v = model(vx)
            temperature = min((.5, 1., 1.5, 2., 4.), key=lambda t: F.cross_entropy(v.transpose(1, 2)/t, vy).item())
        scores = model(tx)/temperature
        pred = scores.argmax(-1)
        tp = ((pred == 1) & (ty == 1)).sum().item()
        fp = ((pred == 1) & (ty == 0)).sum().item()
        fn = ((pred == 0) & (ty == 1)).sum().item()
        false_mask = (pred == 1) & (ty == 0)
        starts = false_mask & ~F.pad(false_mask[:, :-1], (1, 0), value=False)
        if model[1].running_mean:
            method = "PMD"  # Store the learned coefficients for both PMD variants.
        return dict(fdps=starts.sum().item()/len(tx), f1=2*tp/max(1,2*tp+fp+fn), precision=tp/max(1,tp+fp),
                    sensitivity=tp/max(1,tp+fn), fp_per_sequence=fp/len(tx),
                    nll=F.cross_entropy(scores.transpose(1,2),ty).item(), temperature=temperature,
                    tp=tp, fp=fp, fn=fn, weights=model[1].theta.softmax(0).tolist() if method=="PMD" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell", type=int, choices=range(16))
    p.add_argument("--records", type=Path, default=Path("mitdb"))
    args = p.parse_args()
    dataset, kind = list(itertools.product(DATA, BACKBONES))[args.cell]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = data(dataset, args.records)
    dest = Path("results") / dataset / kind
    dest.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        result = {m: run(kind, m, seed, splits) for m in METHODS}
        temp = dest / f".{seed}.{os.getpid()}.tmp"
        temp.write_text(json.dumps(dict(seed=seed, dataset=dataset, backbone=kind,
                                        torch=torch.__version__, numpy=np.__version__, metrics=result)))
        os.replace(temp, dest / f"{seed}.json")
