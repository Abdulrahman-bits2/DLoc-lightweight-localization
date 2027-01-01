"""
train_paper_teacher.py -- train the DLoc teacher for one fold, chosen on validation.

  python code/training/train_paper_teacher.py --name L1_teacher_july --fold july

Original DLoc recipe (50 epochs, Adam 1e-5, step schedule), batch 16 so that it fits 16 GB.
Starting the same command again continues from the last epoch.
"""
import os as _os, sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("core", "models", "configs", "training"):
    _sys.path.insert(0, _os.path.join(_CODE_ROOT, _sub))

import argparse
import os
import sys
import time

import numpy as np
import torch

import paper_data as pd
from paper_common import PAUSED, Run, add_common_args, save_torch
from paper_models import DLocTeacher


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--dropout", default="original", choices=["original", "all"],
                   help="original = dropout only in epoch 1, which is what the released DLoc code does "
                        "(its trainer never leaves eval mode again); all = dropout in every epoch")
    args = p.parse_args()
    run = Run(args)
    if run.done:
        print(f"[skip] {args.name} is already finished")
        return
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    teacher = DLocTeacher(run.dir, args.batch_size, args.epochs)
    best, start = dict(mean=float("inf"), epoch=-1), 1
    if os.path.exists(run.resume_path):
        ck = torch.load(run.resume_path, map_location=device, weights_only=False)
        teacher.load(ck["nets"]); teacher.load_optim(ck["optim"])
        best, start = ck["best"], ck["epoch"] + 1
        print(f"[{args.name}] continuing from epoch {start} (best {best['mean']:.3f} m @ {best['epoch']})")

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        run.seed_epoch(epoch)
        if epoch == 1 or args.dropout == "all":
            teacher.train()
        else:
            teacher.eval()        # gradients still flow; only dropout is off
        loc, off, n = 0.0, 0.0, 0
        rows = run.order(epoch)
        for b in pd.batches(run.sets["train"], rows, args.batch_size, ["w", "lbl", "wo"], device,
                            workers=args.workers):
            a, c = teacher.train_step(b["w"], b["lbl"], b["wo"])
            loc, off, n = loc + a, off + c, n + 1
            if n % 200 == 0:
                print(f"[{args.name}] epoch {epoch} batch {n}/{-(-len(rows)//args.batch_size)} "
                      f"{(time.time()-t0)/n:.2f} s/batch", flush=True)
        teacher.step_lr()
        if not np.isfinite(loc + off):
            sys.exit(f"[{args.name}] loss is not finite at epoch {epoch}")
        train_sec = time.time() - t0
        teacher.eval()
        m = pd.metrics(pd.predict_errors(teacher, run.sets["val"], device))
        is_best = m["mean"] < best["mean"]
        if is_best:
            best = dict(epoch=epoch, **m)
            save_torch(run.best_path, teacher.state())
        save_torch(run.resume_path, dict(epoch=epoch, nets=teacher.state(), optim=teacher.optim_state(), best=best))
        sec = time.time() - t0
        run.log(dict(epoch=epoch, loss_location=loc / n, loss_offset=off / n, val_mean=m["mean"],
                     val_median=m["median"], val_p90=m["p90"], val_p99=m["p99"], seconds=sec,
                     train_seconds=train_sec))
        print(f"[{args.name}] epoch {epoch}/{args.epochs} {sec:.0f}s ({sec/n:.2f} s/batch) val mean {m['mean']:.3f} "
              f"median {m['median']:.3f} P90 {m['p90']:.3f}{'  *best' if is_best else ''}", flush=True)
        if epoch < args.epochs and run.must_pause(sec):
            sys.exit(PAUSED)

    teacher.load(torch.load(run.best_path, map_location=device, weights_only=True))
    teacher.eval()
    run.finish(teacher, device, best, dict(kind="teacher", model="dloc", kd="none", params=teacher.n_params()))


if __name__ == "__main__":
    main()
