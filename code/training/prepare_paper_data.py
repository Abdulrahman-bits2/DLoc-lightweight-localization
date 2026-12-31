"""
prepare_paper_data.py -- run ONCE per machine before any training run.

  python code/training/prepare_paper_data.py --data_dir ./data --cache_dir ./cache_paper
  python code/training/prepare_paper_data.py --july_only        # Kaggle: no August files

Converts the .mat files, builds the train / validation / test split, and checks that no
sample is in two sets. Safe to run again: finished files are skipped.
"""
import os as _os, sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("core", "models", "configs"):
    _sys.path.insert(0, _os.path.join(_CODE_ROOT, _sub))

import argparse
import concurrent.futures
import json
import os
import shutil
import time

import numpy as np

import paper_data as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--cache_dir", default="./cache_paper")
    ap.add_argument("--july_only", action="store_true")
    ap.add_argument("--jobs", type=int, default=3, help="files converted at once (about 3 GB RAM each)")
    ap.add_argument("--layout", default=None, help="only for the synthetic test")
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    layout = pd.LAYOUT
    if args.layout:
        with open(args.layout) as f:
            layout = json.load(f)
    with open(os.path.join(args.cache_dir, "layout.json"), "w") as f:
        json.dump(layout, f, indent=2)

    files = pd.JULY_TRAIN + pd.JULY_TEST + ([] if args.july_only else list(pd.AUGUST.values()))
    jobs, missing, need = [], [], 0
    for name in files:
        dst = os.path.join(args.cache_dir, name)
        n = len(pd.file_times(layout, name))
        if not os.path.exists(os.path.join(dst, "meta.json")):
            src = pd.find_mat(args.data_dir, name)
            if src is None:
                missing.append(name + ".mat")
                continue
            need += n * 9 * pd.H * pd.W * 2
            jobs.append((src, dst, n))
    if missing:
        raise SystemExit("MISSING in " + args.data_dir + ":\n  " + "\n  ".join(missing)
                         + "\n(use --july_only if this machine does not need August)")
    free = shutil.disk_usage(args.cache_dir).free
    print(f"To convert: {len(jobs)} files, {need/1e9:.1f} GB needed, {free/1e9:.0f} GB free")
    if need * 1.05 > free:
        raise SystemExit("Not enough free disk space.")

    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(pd.convert_file, *j) for j in jobs]):
            print(f"  {fut.result()}  ({time.time()-t0:.0f}s)", flush=True)

    print("\nfold    train    val   test   split id")
    for fold in (["july"] if args.july_only else list(pd.FOLDS)):
        split = pd.build_split(fold, layout)
        n = pd.check_split(split, layout)
        print(f"{fold:<6}{n['train']:>7}{n['val']:>7}{n['test']:>7}   {pd.split_hash(split)}")

    # How far does the robot move across the gap? (if tiny, the gap should be longer)
    peak = np.load(os.path.join(args.cache_dir, pd.S1, "peak.npy"))
    y, x = peak // pd.W * 0.1, peak % pd.W * 0.1
    g = layout["gap"]
    step = np.hypot(np.diff(y), np.diff(x))
    far = np.hypot(y[g:] - y[:-g], x[g:] - x[:-g])
    print(f"\nJuly 28: mean step between samples {step.mean()*100:.1f} cm; "
          f"median distance across the {g}-sample gap {np.median(far):.2f} m")
    print("DATA READY")


if __name__ == "__main__":
    main()
