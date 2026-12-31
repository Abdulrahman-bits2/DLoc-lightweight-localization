"""
save_teacher_signals.py -- save the teacher's bottleneck and output for every TRAINING sample
of a fold, so that distillation runs do not need the teacher on the GPU.

  python code/training/save_teacher_signals.py --fold july --teacher L1_teacher_july

About 30 GB for July and 55-65 GB for an August fold.
"""
import os as _os, sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("core", "models", "configs", "training"):
    _sys.path.insert(0, _os.path.join(_CODE_ROOT, _sub))

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

import paper_data as pd
from paper_common import save_json, split_name
from paper_models import DLocTeacher


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", required=True, choices=list(pd.FOLDS))
    p.add_argument("--teacher", required=True, help="name of the finished teacher run")
    p.add_argument("--cache_dir", default="./cache_paper")
    p.add_argument("--runs_dir", default="./runs_paper")
    p.add_argument("--results_dir", default="./results_paper")
    p.add_argument("--signals_dir", default="./signals_paper")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_samples", type=int, default=0, help="quick tests only")
    args = p.parse_args()

    out = os.path.join(args.signals_dir, args.fold)
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path):
        print(f"[skip] {out} is already saved")
        return
    summary = os.path.join(args.results_dir, args.teacher, "summary.json")
    if not os.path.exists(summary):
        sys.exit(f"{args.teacher} is not finished yet")
    with open(summary) as f:
        info = json.load(f)
    split = pd.build_split(args.fold, pd.load_layout(args.cache_dir))
    if (info["fold"], info["split_id"]) != (args.fold, split_name(split, args.max_samples)):
        sys.exit("This teacher was trained on another fold or split.")
    ds = pd.PaperSet(args.cache_dir, split["train"]).thin(args.max_samples)

    device = torch.device("cuda:0")
    weights = os.path.join(args.runs_dir, args.teacher, "best.pth")
    teacher = DLocTeacher(os.path.join(args.runs_dir, args.teacher), args.batch_size)
    teacher.load(torch.load(weights, map_location=device, weights_only=True))
    teacher.eval()

    os.makedirs(out, exist_ok=True)
    first = next(iter(pd.batches(ds, np.arange(2), 2, ["w"], device)))
    shapes = [tuple(t.shape[1:]) for t in teacher.signals(first["w"])]
    need = sum(len(ds) * int(np.prod(s)) * 2 for s in shapes)
    free = shutil.disk_usage(out).free
    print(f"{args.fold}: {len(ds)} samples, {need/1e9:.1f} GB needed, {free/1e9:.0f} GB free")
    if need * 1.03 > free:
        sys.exit("Not enough free disk space.")
    maps = [np.lib.format.open_memmap(os.path.join(out, k + ".npy"), mode="w+", dtype=np.float16,
                                      shape=(len(ds),) + s) for k, s in zip(("t_bot", "t_out"), shapes)]
    t0 = time.time()
    for i, b in enumerate(pd.batches(ds, np.arange(len(ds)), args.batch_size, ["w"], device)):
        for mm, t in zip(maps, teacher.signals(b["w"])):
            half = t.half().cpu().numpy()
            if not np.isfinite(half).all():
                sys.exit("Teacher signal does not fit half precision.")
            mm[b["rows"]] = half
        if (i + 1) % 100 == 0:
            for mm in maps:
                mm.flush()
            print(f"  {b['rows'][-1]+1}/{len(ds)} ({time.time()-t0:.0f}s)", flush=True)
    for mm in maps:
        mm.flush()

    # Check: a fresh pass on random rows must give what is on disk.
    rows = np.sort(np.random.default_rng(0).choice(len(ds), min(32, len(ds)), replace=False))
    for b in pd.batches(ds, rows, args.batch_size, ["w"], device):
        for mm, t in zip(maps, teacher.signals(b["w"])):
            live, disk = t.cpu().numpy(), np.asarray(mm[b["rows"]], dtype=np.float32)
            worst = float(np.abs(live - disk).max())
            assert worst <= 5e-3 * max(1.0, float(np.abs(live).max())), f"saved signals differ by {worst}"
    with open(weights, "rb") as f:
        sha = hashlib.sha1(f.read()).hexdigest()[:12]
    save_json(meta_path, dict(fold=args.fold, teacher=args.teacher, teacher_sha=sha,
                              split_id=split_name(split, args.max_samples), n=len(ds), shapes=shapes))
    print(f"SIGNALS READY in {time.time()-t0:.0f}s, and they match the live teacher")


if __name__ == "__main__":
    main()
