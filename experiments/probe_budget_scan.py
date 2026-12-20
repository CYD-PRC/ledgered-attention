"""Extra optimization-budget scan for the decoupled per-register one-hot probe.

Runs only configurations/seeds that previously failed at 600 steps (T=8 acc=exact=0.483/0.551),
using the same model and training setup as `l2b_onehot_probe.py`:
  --mode per_register --force_onehot --read_st --cand_bounds sigmoid --addr_mode decoupled
Plans:
  long: 2000 steps, lr=3e-3, previously-failing seeds across all four configs
  lr  : 1200 steps, lr in {1e-3, 1e-2}, previously-failing seeds for the two onehot-read configs
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from l2b_onehot_probe import OneHotProbe, make_batch, evaluate  # noqa: E402


LONG_FAILED = [
    ("linear", "onehot", [0, 1, 2, 3, 4]),
    ("linear", "dense", [0, 1, 3]),
    ("mlp", "dense", [0, 1]),
    ("mlp", "onehot", [0, 1, 2]),
]

LR_JOBS = [
    ("linear", "onehot", seed, lr) for seed in (0, 1, 2) for lr in (1e-3, 1e-2)
] + [
    ("mlp", "onehot", seed, lr) for seed in (0, 1, 2) for lr in (1e-3, 1e-2)
]


def run_job(controller, read, seed, steps, lr):
    torch.manual_seed(seed)
    model = OneHotProbe(controller=controller, mode="per_register", read=read,
                        force_onehot=True, read_st=True, cand_bounds="sigmoid",
                        addr_mode="decoupled")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 1)
    last_loss = float("nan")
    for step in range(1, steps + 1):
        model.train()
        x, y = make_batch(64, 8, gen=gen)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = loss.item()
    res = {T: evaluate(model, T) for T in (8, 16, 32, 64)}
    return res, last_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=["long", "lr"], required=True)
    ap.add_argument("--steps_long", type=int, default=2000)
    ap.add_argument("--steps_lr", type=int, default=1200)
    args = ap.parse_args()
    t0 = time.time()
    print(f"[budget-scan] plan={args.plan} pid_note=budget", flush=True)
    if args.plan == "long":
        print(f"  settings: steps={args.steps_long} lr=0.003 per_register decoupled sigmoid force_onehot read_st", flush=True)
        solved = {}
        for controller, read, seeds in LONG_FAILED:
            key = f"{controller}+{read}"
            solved[key] = 0
            for seed in seeds:
                st = time.time()
                res, loss = run_job(controller, read, seed, args.steps_long, 3e-3)
                ok = res[8]["acc"] >= 0.999 and res[8]["exact"] >= 0.999
                solved[key] += int(ok)
                print(f"  {key} seed={seed}: T=8 acc={res[8]['acc']:.3f} exact={res[8]['exact']:.3f} "
                      f"T=64 acc={res[64]['acc']:.3f} exact={res[64]['exact']:.3f} "
                      f"loss={loss:.4f} solved={ok} elapsed={time.time()-st:.1f}s", flush=True)
            print(f"  summary {key}: rescued {solved[key]}/{len(seeds)} (previously failed seeds)", flush=True)
    else:
        print(f"  settings: steps={args.steps_lr} per_register decoupled sigmoid force_onehot read_st", flush=True)
        for controller, read, seed, lr in LR_JOBS:
            st = time.time()
            res, loss = run_job(controller, read, seed, args.steps_lr, lr)
            ok = res[8]["acc"] >= 0.999 and res[8]["exact"] >= 0.999
            print(f"  {controller}+{read} seed={seed} lr={lr:g}: T=8 acc={res[8]['acc']:.3f} "
                  f"exact={res[8]['exact']:.3f} T=64 acc={res[64]['acc']:.3f} "
                  f"exact={res[64]['exact']:.3f} loss={loss:.4f} solved={ok} "
                  f"elapsed={time.time()-st:.1f}s", flush=True)
    print(f"[budget-scan] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()