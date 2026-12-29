"""Train and export an exponential moving average checkpoint on CPU."""

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from network import SurfaceNet


def load(group):
    files = sorted((Path("tensors") / group).glob("*.npy"))
    if not files:
        raise FileNotFoundError(group)
    vals = [np.load(str(p), mmap_mode="r") for p in files]
    count = sum(len(q) for q in vals)
    x = torch.empty(count, 64, 64, 33, dtype=torch.float32)
    start = 0
    for a in vals:
        x[start : start + len(a)].copy_(torch.tensor(a))
        start += len(a)
    return x, [p.stem for p in files]


def perturb(v):
    m = torch.randint(16, ()).item()
    if m & 1:
        v = v.flip(1)
    if m & 2:
        v = v.flip(2)
    if m & 4:
        v = v.transpose(1, 2)
    if m & 8:
        v[..., :25] = v[..., :25].flip(3)
        v[..., 29:33].neg_()
    v[..., :26].mul_(torch.empty(len(v), 1, 1, 1).uniform_(0.8, 1.2))
    return v


def evaluate(net, val):
    x = val[..., :32].permute(0, 3, 1, 2)
    m = x[:, 27]
    y = val[..., 32]
    z = torch.cat([net(q) for q in x.split(12)], dim=0)
    error = abs(z[:, 0] - y)
    out = []
    for j in [1, 0, 2]:
        vv = m[j::3] > 0
        d = error[j::3][vv]
        out.extend(
            [float(d.mean()), float(torch.quantile(d, 0.95)), float((d >= 3).float().mean())]
        )
    return out


def train(opt):
    torch.set_num_threads(opt.threads)
    torch.manual_seed(opt.seed)
    start = time.monotonic()
    path = Path("runs") / opt.name
    path.mkdir(parents=True, exist_ok=False)
    tr, keys = load("fit")
    va, dev = load("pilot")
    assert len(dev) == 40
    assert not {s.split("-")[0] for s in dev} & {s.split("-")[0] for s in keys}
    (path / "training.json").write_text(
        json.dumps({"args": vars(opt), "train": keys, "development": dev}, indent=2)
    )
    print(len(tr), "train masks", len(va), "dev", len(keys), "traces", flush=True)
    model = SurfaceNet(opt.width).to(memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    if opt.init:
        weights = np.load(opt.init, allow_pickle=False)
        for k in [ema, model]:
            k.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()})
    optim = torch.optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=0.007, betas=(0.9, 0.98))
    params = list(model.parameters())
    for step in range(opt.steps + 1):
        if step == opt.steps or step in (0, 50, 100) or step % 250 == 0:
            with torch.no_grad():
                result = evaluate(ema, va)
                print(
                    step,
                    round(time.monotonic() - start, 2),
                    *(f"{v:.5f}" for v in result),
                    flush=True,
                )
                np.savez(
                    path / f"step{step}.npz",
                    **{k: p.cpu().numpy() for k, p in ema.state_dict().items()},
                )
        if step == opt.steps:
            break
        ix = torch.randint(len(tr), (opt.batch,))
        d = perturb(tr[ix])
        x = d[..., :32].permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        mask = x[:, 27]
        target = d[..., 32]
        z = model(x)
        err = z[:, 0] - target
        sig = z[:, 1].clamp_min(0.05)
        denom = mask.sum((1, 2)).clamp_min(1.0)

        def loss(a, denom=denom):
            return (a.sum((1, 2)) / denom).mean()

        dev = torch.sqrt(err.square() + 0.0144)
        main = loss(dev * mask)
        # A proper heteroscedastic absolute-error likelihood for estimating
        # local risk. A detached residual keeps the fitted surface from
        # trading off geometric errors against its reported scale.
        nll = loss((err.detach().abs() / sig + sig.log()) * mask)
        slope = sum(loss((torch.diff(err, dim=i).square() + 0.0025).sqrt() - 0.05) for i in (1, 2))
        total = main + 0.20 * slope + 0.10 * nll
        optim.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        frac = step / opt.steps
        optim.param_groups[0]["lr"] = opt.lr * min(
            (step + 12) / 110.0, 0.06 + 0.94 * (1.0 + math.cos(frac * math.pi)) * 0.5
        )
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), params, max(0.012, 6.0 / (step + 7)))
    print("done", opt.name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--seed", type=int, default=5119)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1750)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--init", default="")
    train(ap.parse_args())
