"""
train_paper.py -- train ONE student for the journal paper.

  python code/training/train_paper.py --name K2_unet_gt_s42 --model unet --seed 42
  python code/training/train_paper.py --name L3_unet_fitnet_s42 --model unet --kd fitnet --seed 42
  python code/training/train_paper.py --name K3_unet_noise0.1_s42 --model unet --noise 0.1

Normally started by run_paper.py. The best epoch is chosen on VALIDATION mean error; the test
set is used once, at the end. Starting the same command again continues from the last epoch.
"""
import os as _os, sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("core", "models", "configs", "training"):
    _sys.path.insert(0, _os.path.join(_CODE_ROOT, _sub))

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import paper_data as pd
from kd_losses import FitNetRegressor, attention_transfer_loss, fitnet_loss
from paper_common import PAUSED, Run, add_common_args, save_torch
from paper_models import MODELS, build_model, hook_features

SIGNALS = {"none": (), "output": ("t_out",), "fitnet": ("t_bot",), "attention": ("t_bot", "t_out")}


def parse_args():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--kd", default="none", choices=list(SIGNALS))
    p.add_argument("--signals_dir", default="./signals_paper")
    p.add_argument("--gt_weight", type=float, default=0.7, help="used only with --kd")
    p.add_argument("--kd_ratio", type=float, default=0.3, help="size of the teacher term at the start")
    p.add_argument("--noise", type=float, default=0.0,
                   help="Gaussian noise on the input of a random half of every batch")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    return p.parse_args()


def open_signals(args, run):
    """Memory-mapped teacher signals, refused if they belong to another split."""
    need = SIGNALS[args.kd]
    if not need:
        return {}, None
    d = os.path.join(args.signals_dir, args.fold)
    meta_path = os.path.join(d, "meta.json")
    if not os.path.exists(meta_path):
        sys.exit(f"{meta_path} is missing. Run save_teacher_signals.py --fold {args.fold} first.")
    with open(meta_path) as f:
        meta = json.load(f)
    if meta["split_id"] != run.split_id:
        sys.exit(f"Teacher signals were made for split {meta['split_id']}, this run uses {run.split_id}.")
    arrs = {k: np.load(os.path.join(d, k + ".npy"), mmap_mode="r") for k in need}
    assert all(len(a) == run.counts["train"] for a in arrs.values())
    return arrs, meta["teacher"]


def main():
    args = parse_args()
    run = Run(args)
    if run.done:
        print(f"[skip] {args.name} is already finished")
        return
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.model == "mamba" and not args.max_samples:
        from mamba_model import HAS_MAMBA_SSM
        if not HAS_MAMBA_SSM:
            sys.exit("mamba-ssm is not installed; the pure PyTorch version is far too slow.")

    signals, teacher_name = open_signals(args, run)
    model = build_model(args.model).to(device)
    params = list(model.parameters())
    feats = hook_features(model) if args.kd in ("fitnet", "attention") else None
    regressor = None
    if args.kd == "fitnet":
        regressor = FitNetRegressor(320, signals["t_bot"].shape[1]).to(device)
        params += list(regressor.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n_params = sum(p.numel() for p in model.parameters())
    gt_w = 1.0 if args.kd == "none" else args.gt_weight
    beta, best, start = None, dict(mean=float("inf"), epoch=-1), 1

    if os.path.exists(run.resume_path):
        ck = torch.load(run.resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if regressor is not None:
            regressor.load_state_dict(ck["regressor"])
        beta, best, start = ck["beta"], ck["best"], ck["epoch"] + 1
        print(f"[{args.name}] continuing from epoch {start} (best {best['mean']:.3f} m @ {best['epoch']})")

    def kd_loss(out, b):
        if args.kd == "output":
            return F.mse_loss(out, b["t_out"])
        if args.kd == "fitnet":
            return fitnet_loss(feats["deep"], b["t_bot"], regressor)
        return attention_transfer_loss([feats["deep"], feats["mid"]], [b["t_bot"], b["t_out"]])

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        run.seed_epoch(epoch)
        model.train()                       # must be here: validation switches to eval mode
        total, seen = 0.0, 0
        for b in pd.batches(run.sets["train"], run.order(epoch), args.batch_size, ["w", "lbl"],
                            device, signals, args.workers):
            x = b["w"]
            if args.noise > 0:
                half = (torch.rand(len(x), 1, 1, 1, device=device) < 0.5).float()
                x = x + half * args.noise * torch.randn_like(x)
            out = model(x)
            loss_gt = F.mse_loss(out, b["lbl"])
            loss = gt_w * loss_gt
            if args.kd != "none":
                aux = kd_loss(out, b)
                if beta is None:            # both terms start at the ratio gt : kd = 1 : kd_ratio
                    beta = float(args.kd_ratio * gt_w * loss_gt.detach() / (aux.detach() + 1e-12))
                loss = loss + beta * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(x); seen += len(x)
        lr = opt.param_groups[0]["lr"]
        sched.step()
        if not np.isfinite(total):
            sys.exit(f"[{args.name}] loss is not finite at epoch {epoch}")

        train_sec = time.time() - t0
        model.eval()
        m = pd.metrics(pd.predict_errors(model, run.sets["val"], device))
        is_best = m["mean"] < best["mean"]
        if is_best:
            best = dict(epoch=epoch, **m)
            save_torch(run.best_path, model.state_dict())
        save_torch(run.resume_path, dict(
            epoch=epoch, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
            regressor=regressor.state_dict() if regressor is not None else None, beta=beta, best=best))
        sec = time.time() - t0
        run.log(dict(epoch=epoch, lr=lr, train_loss=total / seen, val_mean=m["mean"], val_median=m["median"],
                     val_p90=m["p90"], val_p99=m["p99"], seconds=sec, train_seconds=train_sec))
        print(f"[{args.name}] epoch {epoch}/{args.epochs} {sec:.0f}s loss {total/seen:.5f} "
              f"val mean {m['mean']:.3f} median {m['median']:.3f} P90 {m['p90']:.3f}{'  *best' if is_best else ''}",
              flush=True)
        if epoch < args.epochs and run.must_pause(sec):
            sys.exit(PAUSED)

    model.load_state_dict(torch.load(run.best_path, map_location=device, weights_only=True))
    model.eval()
    run.finish(model, device, best, dict(kind="student", model=args.model, kd=args.kd, noise=args.noise,
                                          params=n_params, beta=beta, teacher=teacher_name))


if __name__ == "__main__":
    main()
