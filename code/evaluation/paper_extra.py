"""
paper_extra.py -- evaluations that need no training. Finished results are skipped.

  python code/evaluation/paper_extra.py august   July-trained models on the three August sessions
  python code/evaluation/paper_extra.py drift    how far training moved the pretrained encoder
  python code/evaluation/paper_extra.py costs    parameters, FLOPs, speed on CPU and GPU
"""
import os as _os, sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("core", "models", "configs", "training"):
    _sys.path.insert(0, _os.path.join(_CODE_ROOT, _sub))

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import paper_data as pd
from paper_common import save_json
from paper_models import MODELS, DLocTeacher, build_model


def finished(args, want=lambda s: True):
    for p in sorted(glob.glob(os.path.join(args.results_dir, "*", "summary.json"))):
        with open(p) as f:
            s = json.load(f)
        weights = os.path.join(args.runs_dir, s["name"], "best.pth")
        if want(s):
            if os.path.exists(weights):
                yield s, weights
            else:
                print(f"  weights missing, skipped: {s['name']}")


def load(s, weights, args, device):
    state = torch.load(weights, map_location=device, weights_only=True)
    m = DLocTeacher(os.path.dirname(weights)) if s["kind"] == "teacher" else build_model(s["model"]).to(device)
    m.load(state) if s["kind"] == "teacher" else m.load_state_dict(state)
    m.eval()
    return m


def august(args, device):
    layout = pd.load_layout(args.cache_dir)
    sets = {k: pd.PaperSet(args.cache_dir, [(f, np.arange(len(pd.file_times(layout, f))))])
            for k, f in pd.AUGUST.items()}
    for s, weights in finished(args, lambda s: s["fold"] == "july"):
        out = os.path.join(args.results_dir, s["name"], "august.json")
        if os.path.exists(out):
            continue
        model, res = load(s, weights, args, device), {}
        for k, ds in sets.items():
            err = pd.predict_errors(model, ds, device)
            np.save(os.path.join(args.results_dir, s["name"], f"august_{k}.npy"), err.astype(np.float32))
            res[k] = pd.metrics(err)
        save_json(out, res)
        print(f"  {s['name']:<32}" + "  ".join(f"{k} {v['mean']:.3f}" for k, v in res.items()), flush=True)


def drift(args, device):
    """|w - w0| / |w0| of the convolution weights in each pretrained encoder stage."""
    out = {}
    for s, weights in finished(args, lambda s: s["fold"] == "july" and s.get("model") in ("unet", "mobilenet")):
        now, start = torch.load(weights, map_location="cpu", weights_only=True), build_model(s["model"]).state_dict()
        row = {}
        for stage in ("enc1", "enc2", "enc3", "enc4"):
            keys = [k for k in start if k.startswith(stage + ".") and start[k].dim() == 4]
            a = torch.cat([start[k].flatten() for k in keys])
            b = torch.cat([now[k].flatten() for k in keys])
            row[stage] = float((b - a).norm() / a.norm())
        out[s["name"]] = row
        print(f"  {s['name']:<32}" + "  ".join(f"{k} {v:.4f}" for k, v in row.items()))
    save_json(os.path.join(args.results_dir, "weight_drift.json"), out)


@torch.no_grad()
def costs(args, device):
    from torch.utils.flop_counter import FlopCounterMode
    out = {}

    def measure(name, fn, params, dev):
        x = torch.zeros(1, 4, pd.H, pd.W, device=dev)
        fc = FlopCounterMode(display=False)
        with fc:
            fn(x)
        times = []
        for i in range(args.repeats + 5):
            t0 = time.perf_counter()
            fn(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        r = out.setdefault(name, dict(params=params, gflops=fc.get_total_flops() / 1e9))
        r[f"ms_{dev.type}"] = float(np.median(times[5:]) * 1000)
        print(f"  {name:<16}{params/1e6:8.3f} M {r['gflops']:8.2f} GFLOPs {r[f'ms_{dev.type}']:8.1f} ms {dev.type}", flush=True)

    for dev in {str(device): device, "cpu": torch.device("cpu")}.values():
        for name in MODELS:
            if name == "mamba":
                continue                     # needs mamba-ssm; measured on the H100 machine
            m = build_model(name).to(dev).eval()   # eval: ASPP has batch-norm on 1x1 maps
            measure(name, m, sum(p.numel() for p in m.parameters()), dev)
        if torch.cuda.is_available():
            t = DLocTeacher(os.path.join(args.runs_dir, "_costs"))
            t.eval()
            enc, dec = (t._bare(t.parts[k].net).to(dev) for k in ("encoder", "decoder"))
            n = sum(p.numel() for m in (enc, dec) for p in m.parameters())
            measure("dloc (inference)", lambda x: dec(enc(x)), n, dev)
    save_json(os.path.join(args.results_dir, "costs.json"),
              dict(models=out, cpu_threads=torch.get_num_threads(),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["august", "drift", "costs"])
    p.add_argument("--cache_dir", default="./cache_paper")
    p.add_argument("--runs_dir", default="./runs_paper")
    p.add_argument("--results_dir", default="./results_paper")
    p.add_argument("--repeats", type=int, default=50)
    a = p.parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    globals()[a.what](a, torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
