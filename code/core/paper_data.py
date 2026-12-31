"""
paper_data.py -- data layer for the journal-paper runs.

What it fixes compared with the old scripts:
  * Memory. The .mat files are converted once to half-precision .npy files that are
    memory-mapped, so a run only reads the rows it needs. Two runs on one machine share
    the same cached pages.
  * Validation split. Every fold has train / validation / test. Validation is made of
    continuous blocks of time from the TRAINING sessions, with a gap on each side,
    because neighbouring samples are almost identical.
  * Exact labels. The true position is stored as the arg-max of the ORIGINAL label, so
    half precision cannot move it.
"""
import collections
import concurrent.futures
import hashlib
import json
import os

import numpy as np
import torch

H, W = 161, 361
METRES_PER_PIXEL = 0.1

S1 = "dataset_jacobs_July28"
S2_NF = "dataset_non_fov_train_jacobs_July28_2"
S2_F = "dataset_fov_train_jacobs_July28_2"
S2_TF = "dataset_fov_test_jacobs_July28_2"
S2_TNF = "dataset_non_fov_test_jacobs_July28_2"
A1 = "dataset_jacobs_Aug16_1"
A3 = "dataset_jacobs_Aug16_3"
A4 = "dataset_jacobs_Aug16_4_ref"

JULY_TRAIN = [S1, S2_NF, S2_F]
JULY_TEST = [S2_TF, S2_TNF]
FOLDS = {
    "july": (JULY_TRAIN, JULY_TEST),
    "env2": (JULY_TRAIN + [A3, A4], [A1]),
    "env3": (JULY_TRAIN + [A1, A4], [A3]),
    "env4": (JULY_TRAIN + [A1, A3], [A4]),
}
AUGUST = {"Aug16_1": A1, "Aug16_3": A3, "Aug16_4_ref": A4}

# Where each file's samples sit on its session's timeline (1-based, inclusive), taken from
# DLoc's official data_split_ids_*.mat. The files are saved in this order.
# "sessions" = length of the part of the timeline in which validation blocks are placed
# (July 28_2 stops at 9824, where the official test period starts).
LAYOUT = {
    "sessions": {"S1": 7722, "S2": 9824, "A1": 11201, "A3": 8754, "A4": 5486},
    "val_fraction": 0.10, "val_blocks": 4, "gap": 50,
    "files": {
        S1: ["S1", [[1, 2460], [2487, 2488], [2550, 7722]]],
        S2_NF: ["S2", [[1, 3727], [4083, 6079], [6198, 9824]]],
        S2_F: ["S2", [[3728, 4082], [6080, 6197], [10039, 10153]]],
        S2_TF: ["S2", [[10154, 10188], [12396, 12499], [13904, 14016]]],
        S2_TNF: ["S2", [[9825, 10038], [10189, 12395], [12500, 13903], [14017, 14199]]],
        A1: ["A1", [[1, 11201]]],
        A3: ["A3", [[1, 8754]]],
        A4: ["A4", [[1, 5486]]],
    },
}


# ------------------------------------------------------------------ split
def file_times(layout, name):
    return np.concatenate([np.arange(a, b + 1) for a, b in layout["files"][name][1]])


def val_blocks(layout, session):
    """Evenly spaced [start, end) validation blocks on a session timeline."""
    total, k = layout["sessions"][session], layout["val_blocks"]
    length = max(1, int(round(layout["val_fraction"] * total / k)))
    starts = [int(round((i + 0.5) * total / k - length / 2)) + 1 for i in range(k)]
    return [(s, s + length) for s in starts]


def build_split(fold, layout=LAYOUT):
    """-> {'train'|'val'|'test': [(file, row indices), ...]}"""
    train_files, test_files = FOLDS[fold]
    out = {"train": [], "val": [], "test": []}
    gap = layout["gap"]
    for name in train_files:
        t = file_times(layout, name)
        is_val = np.zeros(len(t), bool)
        near = np.zeros(len(t), bool)
        for a, b in val_blocks(layout, layout["files"][name][0]):
            is_val |= (t >= a) & (t < b)
            near |= (t >= a - gap) & (t < b + gap)
        if is_val.any():
            out["val"].append((name, np.flatnonzero(is_val)))
        out["train"].append((name, np.flatnonzero(~near)))
    for name in test_files:
        out["test"].append((name, np.arange(len(file_times(layout, name)))))
    return out


def split_hash(split):
    h = hashlib.sha1()
    for part in ("train", "val", "test"):
        for name, idx in split[part]:
            h.update(f"{part}:{name}:".encode())
            h.update(np.asarray(idx, dtype=np.int64).tobytes())
    return h.hexdigest()[:12]


def check_split(split, layout=LAYOUT):
    """Fail loudly if any sample is in two sets, or if train touches a validation block."""
    seen = {}
    for part in ("train", "val", "test"):
        for name, idx in split[part]:
            for t in file_times(layout, name)[idx]:
                key = (layout["files"][name][0], int(t))
                assert key not in seen, f"sample {key} is in both {seen[key]} and {part}"
                seen[key] = part
    val = collections.defaultdict(list)
    for (session, t), part in seen.items():
        if part == "val":
            val[session].append(t)
    for session, ts in val.items():
        near = {t + d for t in ts for d in range(-layout["gap"], layout["gap"] + 1)}
        bad = [t for t in near if seen.get((session, t)) == "train"]
        assert not bad, f"{len(bad)} training samples are inside the gap in {session}"
    return {p: int(sum(len(i) for _, i in split[p])) for p in split}


# ------------------------------------------------------------------ conversion
def _find(keys, *names):
    for n in names:
        if n in keys:
            return n
    raise KeyError(f"none of {names} in {list(keys)}")


def find_mat(data_dir, name):
    for cand in (name, name.replace("dataset_jacobs_Aug", "dataset_train_jacobs_Aug")):
        p = os.path.join(data_dir, cand + ".mat")
        if os.path.exists(p):
            return p
    return None


def convert_file(src, dst, expected=None):
    """One .mat (MATLAB axis order, so sample is the LAST HDF5 axis) -> fp16 .npy files."""
    import h5py
    if os.path.exists(os.path.join(dst, "meta.json")):
        return f"[skip] {os.path.basename(dst)} already converted"
    os.makedirs(dst, exist_ok=True)
    meta = {"source": os.path.basename(src)}
    with h5py.File(src, "r") as f:
        names = {
            "w": _find(f.keys(), "features_w_offset", "features_with_offset"),
            "wo": _find(f.keys(), "features_wo_offset", "features_without_offset"),
            "lbl": "labels_gaussian_2d",
        }
        n = f[names["w"]].shape[-1]
        if expected is not None and n != expected:
            raise ValueError(f"{src}: {n} samples, expected {expected}. Is the download complete?")
        for key, hname in names.items():
            ds = f[hname]
            shape = (n, 1, H, W) if key == "lbl" else (n,) + ds.shape[:-1][::-1]
            out = np.lib.format.open_memmap(os.path.join(dst, key + ".npy"), mode="w+",
                                            dtype=np.float16, shape=shape)
            xy = np.zeros(n, np.int64) if key == "lbl" else None
            chunk = ds.chunks[-1] if ds.chunks else 512
            step = chunk * max(1, 512 // chunk)      # read every compressed chunk only once
            top = 0.0
            for a in range(0, n, step):
                b = min(n, a + step)
                block = np.ascontiguousarray(np.asarray(ds[..., a:b], dtype=np.float32).T)
                block = block.reshape((b - a,) + shape[1:])
                if not np.isfinite(block).all():
                    raise ValueError(f"{src}:{hname} has NaN or Inf in rows {a}-{b}")
                top = max(top, float(np.abs(block).max()))
                if key == "lbl":
                    xy[a:b] = block.reshape(b - a, -1).argmax(1)
                out[a:b] = block
            if top > 60000:
                raise ValueError(f"{src}:{hname} max {top} does not fit half precision")
            out.flush()
            del out
            meta[key + "_max"] = top
            if key == "lbl":
                np.save(os.path.join(dst, "peak.npy"), xy)
    meta["n"] = int(n)
    with open(os.path.join(dst, "meta.json"), "w") as f:   # written last = conversion finished
        json.dump(meta, f, indent=2)
    return f"[done] {os.path.basename(dst)}: {n} samples"


def load_layout(cache_dir):
    p = os.path.join(cache_dir, "layout.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return LAYOUT


# ------------------------------------------------------------------ reading
class PaperSet:
    """Rows picked from several converted files, addressed 0..len-1."""

    def __init__(self, cache_dir, parts):
        self.arrays, self.fid, self.row, peaks = [], [], [], []
        for k, (name, idx) in enumerate(parts):
            d = os.path.join(cache_dir, name)
            if not os.path.exists(os.path.join(d, "meta.json")):
                raise FileNotFoundError(f"{d} is not converted. Run prepare_paper_data.py first.")
            self.arrays.append({key: np.load(os.path.join(d, key + ".npy"), mmap_mode="r")
                                for key in ("w", "wo", "lbl")})
            self.fid.append(np.full(len(idx), k))
            self.row.append(np.asarray(idx))
            peaks.append(np.load(os.path.join(d, "peak.npy"))[idx])
        self.fid, self.row = np.concatenate(self.fid), np.concatenate(self.row)
        self.peak = np.concatenate(peaks)

    def __len__(self):
        return len(self.row)

    def thin(self, n):
        """Keep n evenly spaced rows (quick tests only)."""
        if n and n < len(self):
            keep = np.linspace(0, len(self) - 1, n).astype(int)
            self.fid, self.row, self.peak = self.fid[keep], self.row[keep], self.peak[keep]
        return self

    def take(self, key, rows):
        first = self.arrays[0][key]
        out = np.empty((len(rows),) + first.shape[1:], dtype=first.dtype)
        fid, loc = self.fid[rows], self.row[rows]
        for k in np.unique(fid):
            m = fid == k
            out[m] = np.take(self.arrays[k][key], loc[m], axis=0)
        return out


def batches(ds, order, batch, keys, device, signals=None, workers=4):
    """Yield {'rows', key: float32 tensor on device}. Reading happens in background threads."""
    chunks = [np.sort(order[i:i + batch]) for i in range(0, len(order), batch)]
    pin = device.type == "cuda"

    def load(rows):
        d = {k: torch.from_numpy(ds.take(k, rows)) for k in keys}
        for k, arr in (signals or {}).items():
            d[k] = torch.from_numpy(np.take(arr, rows, axis=0))
        return rows, {k: (v.pin_memory() if pin else v) for k, v in d.items()}

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        todo, it = collections.deque(), iter(chunks)
        for c in it:
            todo.append(pool.submit(load, c))
            if len(todo) >= workers + 2:
                break
        while todo:
            rows, d = todo.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                todo.append(pool.submit(load, nxt))
            out = {k: v.to(device, non_blocking=True).float() for k, v in d.items()}
            out["rows"] = rows
            yield out


# ------------------------------------------------------------------ metrics
def errors_m(pred, peak):
    """Distance in metres between arg-max of the prediction and of the true label.
    Same definition as utils.localization_error, without the per-sample Python loop."""
    p = pred.detach().reshape(pred.shape[0], -1).cpu().numpy().argmax(1)
    dy = p // W - peak // W
    dx = p % W - peak % W
    return METRES_PER_PIXEL * np.sqrt((dy * dy + dx * dx).astype(np.float64))


def metrics(err):
    err = np.asarray(err, dtype=np.float64)
    return dict(mean=float(err.mean()), median=float(np.median(err)),
                p90=float(np.percentile(err, 90)), p99=float(np.percentile(err, 99)), n=len(err))


def corrupt(x, c, gen):
    """x on CPU so that every machine sees the same random corruption."""
    if "noise" in c:
        x = x + torch.randn(x.shape, generator=gen) * c["noise"]
    if "drop_ap" in c:
        x[:, c["drop_ap"]] = 0.0
    if "rand_ap" in c:
        x[torch.arange(len(x)), torch.randint(0, x.shape[1], (len(x),), generator=gen)] = 0.0
    if "blur" in c:
        from torchvision.transforms.functional import gaussian_blur
        x = gaussian_blur(x, kernel_size=c["blur"], sigma=1.0)
    return x


@torch.no_grad()
def predict_errors(forward, ds, device, corruption=None, batch=32):
    """Per-sample errors of forward(x) on a PaperSet, optionally with a corruption."""
    c = {k: v for k, v in (corruption or {}).items() if k != "name"}
    gen = torch.Generator().manual_seed(1234)
    cpu = torch.device("cpu")
    out = []
    for b in batches(ds, np.arange(len(ds)), batch, ["w"], cpu if c else device):
        x = corrupt(b["w"], c, gen).to(device) if c else b["w"]
        out.append(errors_m(forward(x), ds.peak[b["rows"]]))
    return np.concatenate(out)
