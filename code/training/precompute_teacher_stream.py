#!/usr/bin/python
"""
precompute_teacher_stream.py
Precompute the DLoc teacher's OUTPUT heatmap and ENCODER BOTTLENECK for every TRAIN
sample, writing them INCREMENTALLY to on-disk .npy memmaps (fp16). Then
`train_studyC.py --teacher_mode stream` mmaps these and gathers the per-batch rows,
so KD training runs at student speed (no live teacher forward) AND stays under the
60 GB cap (file-backed pages are reclaimable, unlike an in-RAM tensor).

Why a new script: precompute_teacher_bottleneck.py builds the whole ~33 GB bottleneck
tensor IN RAM (plus loads wo+w+lbl ~52 GB) -> OOMs a 60 GB box. This one loads only
w+lbl (~20 GB; the teacher encoder/decoder never use wo) and streams each batch
straight to the disk memmap, so RAM stays ~20 GB.

Outputs (default ./data):
  teacher_train_outputs.npy      fp16 [N,1,161,361]     (~4 GB)
  teacher_train_bottleneck.npy   fp16 [N,256,H',W']     (~33 GB)

Row i corresponds to train sample i in the SAME order train_studyC.py loads
(trainpath + load_split), so the index-gather in stream mode is aligned.

Usage:
  python code/training/precompute_teacher_stream.py \
    --teacher_dir ./runs/2026-05-21-06-51-03 --data_dir ./data
"""

# --- path bootstrap ---
import os as _os, sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("core", "models", "configs"):
    _p = _os.path.join(_CODE_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --- end bootstrap ---

import os
import time
import argparse
import warnings
import numpy as np
import torch
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)

from data_loader import load_data


def build_teacher(teacher_dir):
    from modelADT import ModelADT
    from joint_model import Enc_2Dec_Network
    from params_storage.params_fig10b_single_gpu import (
        opt_exp, opt_encoder, opt_decoder, opt_offset_decoder)
    for opt in (opt_encoder, opt_decoder, opt_offset_decoder):
        opt.checkpoints_load_dir = teacher_dir
    enc = ModelADT(); enc.initialize(opt_encoder); enc.setup(opt_encoder)
    dec = ModelADT(); dec.initialize(opt_decoder); dec.setup(opt_decoder)
    off = ModelADT(); off.initialize(opt_offset_decoder); off.setup(opt_offset_decoder)
    teacher = Enc_2Dec_Network()
    teacher.initialize(opt_exp, enc, dec, off, gpu_ids=opt_exp.gpu_ids)
    for m in (enc, dec, off):
        m.load_networks("best", load_dir=teacher_dir)
    teacher.eval()
    return teacher, enc, dec


def load_w_lbl(paths):
    ws, lbls = [], []
    for fp in paths:
        _, w, lbl = load_data(fp)       # discard wo -- teacher encoder/decoder never use it
        if lbl.dim() == 3:
            lbl = lbl.unsqueeze(1)
        ws.append(w); lbls.append(lbl)
    return torch.cat(ws, 0), torch.cat(lbls, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_dir", default="./runs/2026-05-21-06-51-03")
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out_dir", default="./data")
    ap.add_argument("--force", action="store_true", help="overwrite existing .npy memmaps")
    args = ap.parse_args()

    out_path = os.path.join(args.out_dir, "teacher_train_outputs.npy")
    bot_path = os.path.join(args.out_dir, "teacher_train_bottleneck.npy")
    if os.path.exists(out_path) and os.path.exists(bot_path) and not args.force:
        print(f"[skip] {out_path} and {bot_path} already exist. Use --force to rebuild.")
        return

    d = args.data_dir
    trainpath = [f"{d}/dataset_jacobs_July28.mat",
                 f"{d}/dataset_non_fov_train_jacobs_July28_2.mat",
                 f"{d}/dataset_fov_train_jacobs_July28_2.mat"]
    print("Loading train w+lbl (no wo)...")
    tr_w, tr_lbl = load_w_lbl(trainpath)
    N = tr_w.shape[0]
    print(f"Train samples: {N}")

    print(f"Loading teacher from {args.teacher_dir} ...")
    teacher, enc, dec = build_teacher(args.teacher_dir)

    # discover output/bottleneck shapes with a 1-sample forward
    with torch.no_grad():
        teacher.set_input(tr_w[:1], tr_lbl[:1], tr_w[:1], shuffle_channel=False)
        teacher.test()
        oshape = tuple(dec.output.shape[1:])
        bshape = tuple(enc.output.shape[1:])
    print(f"output shape/sample={oshape} | bottleneck shape/sample={bshape}")

    out_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(N,) + oshape)
    bot_mm = np.lib.format.open_memmap(bot_path, mode="w+", dtype=np.float16, shape=(N,) + bshape)
    print(f"Writing memmaps:\n  {out_path} {out_mm.shape}\n  {bot_path} {bot_mm.shape}")

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(tr_w, tr_lbl),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    off = 0
    t0 = time.time()
    with torch.no_grad():
        for i, (w, lbl) in enumerate(loader):
            teacher.set_input(w, lbl, w, shuffle_channel=False)  # encoder/decoder use w only
            teacher.test()
            o = dec.output.detach().half().cpu().numpy()
            b = enc.output.detach().half().cpu().numpy()
            n = o.shape[0]
            out_mm[off:off + n] = o
            bot_mm[off:off + n] = b
            off += n
            if (i + 1) % 50 == 0:
                out_mm.flush(); bot_mm.flush()   # bound dirty-page buildup
                print(f"  {off}/{N}  ({time.time()-t0:.0f}s)")
    out_mm.flush(); bot_mm.flush()
    assert off == N, f"wrote {off} rows, expected {N}"
    ob = os.path.getsize(out_path) / 1e9
    bb = os.path.getsize(bot_path) / 1e9
    print(f"Done in {time.time()-t0:.0f}s. Sizes: outputs {ob:.2f} GB, bottleneck {bb:.2f} GB.")
    print("Now run train_studyC.py --teacher_mode stream (or run_studyC.sh with TEACHER_MODE=stream).")


if __name__ == "__main__":
    main()
