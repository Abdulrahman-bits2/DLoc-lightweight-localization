"""paper_common.py -- small helpers shared by the paper training scripts."""
import csv
import json
import os
import subprocess
import time

import numpy as np
import torch

import paper_data as pd
from studyC_configs import CORRUPTIONS

PAUSED = 3   # exit code: "time limit reached, start me again to continue"


def add_common_args(p):
    p.add_argument("--name", required=True, help="run name, e.g. K2_unet_gt_s42")
    p.add_argument("--fold", default="july", choices=list(pd.FOLDS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache_dir", default="./cache_paper")
    p.add_argument("--runs_dir", default="./runs_paper", help="weights and resume files")
    p.add_argument("--results_dir", default="./results_paper", help="small files for git")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stop_at", type=float, default=0, help="unix time after which we pause")
    p.add_argument("--max_samples", type=int, default=0, help="quick tests only: thin every set to this size")


def code_version():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                                      stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "."], cwd=os.path.dirname(here),
                                        stderr=subprocess.DEVNULL, text=True).strip()
        return rev + ("+local-changes" if dirty else "")
    except Exception:
        return "unknown"


def split_name(split, max_samples=0):
    return pd.split_hash(split) + (f"-quick{max_samples}" if max_samples else "")


def save_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(path + ".tmp", path)


def save_torch(path, obj):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


class Run:
    """Folders, log, pause and final evaluation of one run."""

    def __init__(self, args):
        self.args = args
        self.dir = os.path.join(args.runs_dir, args.name)
        self.res = os.path.join(args.results_dir, args.name)
        self.summary_path = os.path.join(self.res, "summary.json")
        self.best_path = os.path.join(self.dir, "best.pth")
        self.resume_path = os.path.join(self.dir, "resume.pt")
        self.done = os.path.exists(self.summary_path)
        if self.done:
            return
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(self.res, exist_ok=True)
        layout = pd.load_layout(args.cache_dir)
        split = pd.build_split(args.fold, layout)
        pd.check_split(split, layout)
        self.sets = {p: pd.PaperSet(args.cache_dir, split[p]).thin(args.max_samples) for p in split}
        self.counts = {p: len(s) for p, s in self.sets.items()}
        self.split_id = split_name(split, args.max_samples)
        print(f"[{args.name}] fold {args.fold} {self.counts} split {self.split_id}")

    def order(self, epoch):
        """Shuffled training rows. Depends only on seed and epoch, so a resumed run is the same."""
        rows = np.random.default_rng([self.args.seed, epoch]).permutation(self.counts["train"])
        return rows[:-1] if len(rows) % self.args.batch_size == 1 else rows   # BatchNorm needs 2+

    def seed_epoch(self, epoch):
        torch.manual_seed(self.args.seed * 100003 + epoch)

    def log(self, row):
        path = os.path.join(self.res, "log.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})

    def must_pause(self, epoch_seconds):
        a = self.args
        if a.stop_at and time.time() + 1.3 * epoch_seconds > a.stop_at:
            print(f"[{a.name}] PAUSED: time limit. Start the same command again to continue.")
            return True
        return False

    def finish(self, forward, device, best, extra):
        """Test set and corruptions, once, with the best-on-validation weights."""
        a, res, t0 = self.args, {}, time.time()
        for c in CORRUPTIONS if a.fold == "july" else CORRUPTIONS[:1]:
            err = pd.predict_errors(forward, self.sets["test"], device, c)
            np.save(os.path.join(self.res, f"test_{c['name']}.npy"), err.astype(np.float32))
            res[c["name"]] = pd.metrics(err)
        val = {c["name"]: pd.metrics(pd.predict_errors(forward, self.sets["val"], device, c))
               for c in CORRUPTIONS[:3]}                      # clean, noise 0.1, noise 0.2
        save_json(self.summary_path, dict(
            name=a.name, fold=a.fold, seed=a.seed, best_epoch=best["epoch"], best_val_mean=best["mean"],
            test=res, val=val, counts=self.counts, split_id=self.split_id, code=code_version(),
            test_seconds=time.time() - t0,
            gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            args={k: v for k, v in vars(a).items() if k != "stop_at"}, **extra))
        if os.path.exists(self.resume_path):
            os.remove(self.resume_path)
        t = res["clean"]
        print(f"[{a.name}] DONE best epoch {best['epoch']} | val {best['mean']:.3f} m | "
              f"test mean {t['mean']:.3f} median {t['median']:.3f} P90 {t['p90']:.3f} P99 {t['p99']:.3f}")
