"""make_synthetic_wild.py OUT_DIR -- tiny fake WILD files with the real names and axis order,
so the whole pipeline can be tested without the 60 GB of data."""
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import paper_data as pd  # noqa: E402

LAYOUT = {
    "sessions": {"S1": 60, "S2": 70, "A1": 40, "A3": 40, "A4": 40},
    "val_fraction": 0.2, "val_blocks": 2, "gap": 3,
    "files": {
        pd.S1: ["S1", [[1, 20], [23, 60]]],
        pd.S2_NF: ["S2", [[1, 30], [41, 70]]],
        pd.S2_F: ["S2", [[31, 40], [81, 84]]],
        pd.S2_TF: ["S2", [[85, 90]]],
        pd.S2_TNF: ["S2", [[71, 80], [91, 100]]],
        pd.A1: ["A1", [[1, 40]]], pd.A3: ["A3", [[1, 40]]], pd.A4: ["A4", [[1, 40]]],
    },
}


def main(out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "layout.json"), "w") as f:
        json.dump(LAYOUT, f)
    yy, xx = np.mgrid[0:pd.H, 0:pd.W]
    for k, name in enumerate(LAYOUT["files"]):
        rng = np.random.default_rng(k)
        n = len(pd.file_times(LAYOUT, name))
        cy, cx = rng.integers(0, pd.H, n), rng.integers(0, pd.W, n)
        lbl = np.stack([np.exp(-((yy - a) ** 2 + (xx - b) ** 2) / 50.0) for a, b in zip(cy, cx)]).astype("f4")
        w = lbl[:, None] * 0.5 + rng.random((n, 4, pd.H, pd.W), dtype="f4") * 0.3
        wo = lbl[:, None] * 0.8 + rng.random((n, 4, pd.H, pd.W), dtype="f4") * 0.1
        with h5py.File(os.path.join(out, name + ".mat"), "w") as f:       # MATLAB order: sample last
            for key, arr in (("features_w_offset", w), ("features_wo_offset", wo), ("labels_gaussian_2d", lbl)):
                f.create_dataset(key, data=arr.T, compression="gzip", compression_opts=1, chunks=True)
    print("synthetic data in", out)


if __name__ == "__main__":
    main(sys.argv[1])
