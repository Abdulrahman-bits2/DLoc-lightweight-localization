"""test_paper_data.py DATA_DIR CACHE_DIR -- checks on converted data (synthetic or real July files)."""
import copy
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("core", "models", "configs"):
    sys.path.insert(0, os.path.join(ROOT, sub))
import paper_data as pd  # noqa: E402
from data_loader import load_data  # noqa: E402
from utils import localization_error  # noqa: E402

data, cache = sys.argv[1:3]
layout = pd.load_layout(cache)

# 1. converted files hold the same numbers, in the same axis order, as the old loader
for name in (pd.S2_TF, pd.S2_F, pd.A1):
    if pd.find_mat(data, name) is None:
        continue
    wo, w, lbl = load_data(pd.find_mat(data, name))
    ds = pd.PaperSet(cache, [(name, np.arange(len(pd.file_times(layout, name))))])
    rows = np.arange(len(ds))
    for key, old in (("wo", wo), ("w", w), ("lbl", lbl)):
        old = old.reshape((len(ds),) + ds.arrays[0][key].shape[1:]).numpy()
        assert np.array_equal(old.astype(np.float16), ds.take(key, rows)), (name, key)
    assert np.array_equal(lbl.reshape(len(ds), -1).numpy().argmax(1), ds.peak)
    # 2. new error function = old localization_error
    pred = torch.rand(len(ds), 1, pd.H, pd.W)
    old_err = localization_error(pred.numpy(), lbl.reshape(-1, 1, pd.H, pd.W).numpy(), scale=0.1)
    assert np.allclose(old_err, pd.errors_m(pred, ds.peak)), "error definition changed"
    print("ok  same data and same error as the old code:", name)

# 3. split: disjoint, gaps respected, and the checker really catches mistakes
for fold in pd.FOLDS:
    split = pd.build_split(fold, layout)
    print("ok ", fold, pd.check_split(split, layout), pd.split_hash(split))
bad = copy.deepcopy(pd.build_split("july", layout))
name, idx = bad["val"][0]
for wrong in (idx[:1], idx[:1] - 1):               # a validation sample, then its neighbour
    b = copy.deepcopy(bad)
    b["train"].append((name, wrong))
    try:
        pd.check_split(b, layout)
    except AssertionError:
        continue
    raise SystemExit("checker missed a leak")
print("ok  leak checker catches a shared sample and a too-close sample")

# 4. batches: every row once, right content; corruption identical on every call
split = pd.build_split("july", layout)
ds = pd.PaperSet(cache, split["train"]).thin(64)
order = np.random.default_rng(0).permutation(len(ds))
seen = []
for b in pd.batches(ds, order, 7, ["w", "lbl"], torch.device("cpu")):
    assert np.array_equal(b["w"].numpy(), ds.take("w", b["rows"]).astype(np.float32))
    assert (b["lbl"].reshape(len(b["rows"]), -1).argmax(1).numpy() == ds.peak[b["rows"]]).mean() > 0.95
    seen.append(b["rows"])
assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(len(ds)))
f = lambda x: x.mean(1, keepdim=True)
for c in ({"name": "n", "noise": 0.1}, {"name": "r", "rand_ap": 1}, {"name": "b", "blur": 5}):
    a, b = (pd.predict_errors(f, ds, torch.device("cpu"), c) for _ in range(2))
    assert np.array_equal(a, b)
clean = pd.predict_errors(f, ds, torch.device("cpu"))
assert not np.array_equal(clean, pd.predict_errors(f, ds, torch.device("cpu"), {"noise": 0.5}))
print("ok  batches and corruptions\nALL DATA CHECKS PASSED")
