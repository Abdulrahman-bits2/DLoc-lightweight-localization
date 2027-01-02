"""
paper_report.py -- turn results_paper/ into the paper's tables and the error CDF.

  python code/evaluation/paper_report.py

Writes results_paper/TABLES.md and results_paper/cdf_july.png. Values are mean +- sample
standard deviation over seeds, in metres. Runs that are missing are simply not listed.
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np


def ms(values):
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else " (1 seed)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="./results_paper")
    a = p.parse_args()
    groups = collections.OrderedDict()
    for path in sorted(glob.glob(os.path.join(a.results_dir, "*", "summary.json"))):
        with open(path) as f:
            s = json.load(f)
        s["dir"] = os.path.dirname(path)
        # K3 seed 42 and K4 seeds 123, 777 are the same experiment
        key = re.sub(r"_s\d+$", "", s["name"])
        key = re.sub(r"^K[34]_", "K3-4_", key)
        key = key.replace("C3_unet_fitnet_w1.0", "L3_unet_fitnet_w1.0")     # the same here, seed 42 and 123, 777
        groups.setdefault(key, []).append(s)
    if not groups:
        raise SystemExit(f"No finished runs in {a.results_dir}")
    for fold in {s["fold"] for g in groups.values() for s in g}:
        ids = {s["split_id"] for g in groups.values() for s in g if s["fold"] == fold}
        if len(ids) > 1:
            raise SystemExit(f"Runs of fold {fold} used different splits: {ids}. They cannot be compared.")

    lines = ["# Paper results", "", "Best epoch chosen on validation; test set used once.", ""]

    def table(title, head, rows):
        if rows:
            lines.extend(["## " + title, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
            lines.extend("| " + " | ".join(r) + " |" for r in rows)
            lines.append("")

    keys = ["mean", "median", "p90", "p99"]
    for fold in ("july", "env2", "env3", "env4"):
        g = {k: v for k, v in groups.items() if v[0]["fold"] == fold}
        table(f"Clean test error, {fold}", ["run", "params (M)", "seeds", "val mean"] + keys,
              [[k, f"{v[0]['params']/1e6:.3f}", str(len(v)), ms([s["best_val_mean"] for s in v])]
               + [ms([s["test"]["clean"][m] for s in v]) for m in keys] for k, v in g.items()])
    july = {k: v for k, v in groups.items() if v[0]["fold"] == "july"}
    if july:
        cs = [c for c in next(iter(july.values()))[0]["test"] if c != "clean"]
        table("Mean error with corrupted input, july", ["run"] + cs,
              [[k] + [ms([s["test"][c]["mean"] for s in v]) for c in cs] for k, v in july.items()])
    rows = []
    for k, v in july.items():
        aug = []
        for s in v:
            path = os.path.join(s["dir"], "august.json")
            if os.path.exists(path):
                with open(path) as f:
                    aug.append(json.load(f))
        if aug:
            rows.append([k] + [ms([x[c]["mean"] for x in aug]) for c in aug[0]])
    table("Trained on July, tested on August (mean error)", ["run", "Aug16_1", "Aug16_3", "Aug16_4_ref"], rows)

    out = os.path.join(a.results_dir, "TABLES.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, no CDF figure")
        return
    pick = [k for k in july if re.match(r"(L1|L2|L3|L4|K1|K2|K3-4)_", k)]
    if not pick:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in pick:
        e = np.sort(np.concatenate([np.load(os.path.join(s["dir"], "test_clean.npy")) for s in july[k]]))
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), label=k, lw=1.4)
    ax.set(xlim=(0, 4), ylim=(0, 1), xlabel="Localization error (m)", ylabel="Fraction of test samples")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results_dir, "cdf_july.png"), dpi=200)
    print("Written:", out)


if __name__ == "__main__":
    main()
