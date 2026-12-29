"""Leak-free tuning of DynMemSoftmax (w_p, w_m, w_d) on Perun across 16 cells and seeds 40-49.

Evaluates on identical splits & paired initializations as matched_softmax.py:
  1. P: standard softmax baseline (control, must match archived detection-results).
  2. PMD-lr: decoupled Adam learning rate for softmax logits theta in {0.01, 0.05, 0.1, 0.25, 0.5}.
  3. PMD-proj: direct simplex-projected updates (floor 0.001, renormalize) with lr_w in {0.01, 0.05, 0.1}.
  4. PMD-numpy: fixed (w_p, w_m, w_d) transferred directly from NumPy Tables 4 & 6.
  5. PMD-grid: full 2-simplex grid (step 0.1, 66 points) with validation-only selection (zero test leakage).
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from experiment import BACKBONES, DATA, SEEDS, Backbone, data

NUMPY_WEIGHTS = {
    ("chord", "CNN"): (0.51, 0.39, 0.10),
    ("chord", "TCN"): (0.51, 0.39, 0.10),
    ("chord", "RNN"): (0.52, 0.00, 0.48),
    ("chord", "LSTM"): (0.52, 0.00, 0.48),
    ("ecg", "CNN"): (0.73, 0.21, 0.06),
    ("ecg", "TCN"): (0.73, 0.21, 0.06),
    ("ecg", "RNN"): (0.50, 0.05, 0.45),
    ("ecg", "LSTM"): (0.50, 0.05, 0.45),
    ("cwru", "CNN"): (0.67, 0.30, 0.03),
    ("cwru", "TCN"): (0.67, 0.30, 0.03),
    ("cwru", "RNN"): (0.85, 0.02, 0.13),
    ("cwru", "LSTM"): (0.85, 0.02, 0.13),
    ("mitdb", "CNN"): (0.70, 0.25, 0.05),
    ("mitdb", "TCN"): (0.70, 0.25, 0.05),
    ("mitdb", "RNN"): (0.63, 0.02, 0.35),
    ("mitdb", "LSTM"): (0.63, 0.02, 0.35),
}


class RunningMeanPMD(nn.Module):
    def __init__(self, mode="softmax", fixed_w=None):
        super().__init__()
        self.mode = mode
        if mode == "softmax":
            self.theta = nn.Parameter(torch.zeros(3))
        elif mode == "simplex":
            self.w = nn.Parameter(torch.full((3,), 1.0 / 3.0))
        elif mode == "fixed":
            self.register_buffer("fixed_w", torch.tensor(fixed_w, dtype=torch.float32))
        elif mode == "P":
            pass
        else:
            raise ValueError(mode)

    def current_weights(self):
        if self.mode == "P":
            return None
        if self.mode == "softmax":
            return self.theta.softmax(0)
        if self.mode == "simplex":
            return self.w
        return self.fixed_w

    def forward(self, x):
        if self.mode == "P":
            return x
        prev = torch.cat((x[:, :1], x[:, :-1]), dim=1)
        lengths = torch.arange(1, x.size(1) + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        m = x.cumsum(1) / lengths
        d = x - prev
        w = self.current_weights()
        fused = w[0] * x + w[1] * m + w[2] * d
        return torch.cat((x[:, :1], fused[:, 1:]), dim=1)


def score_split(model, x, y):
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(-1)
        tp = ((pred == 1) & (y == 1)).sum().item()
        fp = ((pred == 1) & (y == 0)).sum().item()
        fn = ((pred == 0) & (y == 1)).sum().item()
        false_mask = (pred == 1) & (y == 0)
        events = (false_mask[:, 0].sum() + (false_mask[:, 1:] & ~false_mask[:, :-1]).sum()).item()
        se = tp / max(1, tp + fn)
        pr = tp / max(1, tp + fp)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        return dict(
            f1=f1, sensitivity=se, precision=pr,
            fdps=events / len(y), false_events=events,
            tp=tp, fp=fp, fn=fn,
        )


def fit_arm(kind, splits, seed, mode, *, lr_theta=0.01, fixed_w=None, steps=120):
    torch.manual_seed(seed)
    backbone = Backbone(kind)
    head = RunningMeanPMD(mode=mode, fixed_w=fixed_w)
    model = nn.Sequential(backbone, head)
    (x, y), (vx, vy), (tx, ty) = splits
    class_weights = x.new_tensor([1.0, 3.0])

    if mode == "softmax":
        optimizer = torch.optim.Adam([
            {"params": backbone.parameters(), "lr": 0.01},
            {"params": [head.theta], "lr": lr_theta},
        ])
    elif mode == "simplex":
        optimizer = torch.optim.Adam(backbone.parameters(), lr=0.01)
    else:
        optimizer = torch.optim.Adam(backbone.parameters(), lr=0.01)

    for _ in range(steps):
        optimizer.zero_grad()
        if mode == "simplex" and head.w.grad is not None:
            head.w.grad.zero_()
        logits = model(x).transpose(1, 2)
        loss = F.cross_entropy(logits, y, weight=class_weights, reduction="sum") / y.numel()
        loss.backward()
        optimizer.step()
        if mode == "simplex":
            with torch.no_grad():
                g = head.w.grad.clamp(-0.5, 0.5)
                head.w.sub_(lr_theta * g)
                head.w.clamp_(min=0.001)
                head.w.div_(head.w.sum())

    model.eval()
    w = head.current_weights()
    return dict(
        val=score_split(model, vx, vy),
        test=score_split(model, tx, ty),
        weights=w.detach().tolist() if w is not None else None,
    )


def simplex_grid(step=10):
    pts = []
    for i in range(step + 1):
        for j in range(step + 1 - i):
            k = step - i - j
            pts.append((round(i / step, 4), round(j / step, 4), round(k / step, 4)))
    return pts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell", type=int, choices=range(16))
    args = p.parse_args()
    dataset, kind = list(itertools.product(DATA, BACKBONES))[args.cell]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = data(dataset, Path("mitdb"))
    dest = Path("tune-results") / dataset / kind
    dest.mkdir(parents=True, exist_ok=True)

    grid_pts = simplex_grid(10)  # 66 points on the 2-simplex
    np_w = NUMPY_WEIGHTS[(dataset, kind)]

    for seed in SEEDS:
        arms = {}
        arms["P"] = fit_arm(kind, splits, seed, "P")
        for lr_t in (0.01, 0.05, 0.1, 0.25, 0.5):
            arms[f"PMD-lr-{lr_t}"] = fit_arm(kind, splits, seed, "softmax", lr_theta=lr_t)
        for lr_w in (0.01, 0.05, 0.1):
            arms[f"PMD-proj-{lr_w}"] = fit_arm(kind, splits, seed, "simplex", lr_theta=lr_w)
        arms["PMD-numpy"] = fit_arm(kind, splits, seed, "fixed", fixed_w=np_w)

        grid_res = []
        for w_pt in grid_pts:
            r = fit_arm(kind, splits, seed, "fixed", fixed_w=w_pt)
            grid_res.append(dict(w=list(w_pt), val=r["val"], test=r["test"]))

        out = dict(
            seed=seed, dataset=dataset, backbone=kind, torch=torch.__version__,
            numpy_w=list(np_w), arms=arms, grid=grid_res,
        )
        tmp = dest / f".{seed}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(out))
        os.replace(tmp, dest / f"{seed}.json")
