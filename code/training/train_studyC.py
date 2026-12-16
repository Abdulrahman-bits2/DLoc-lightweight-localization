#!/usr/bin/python
"""
train_studyC.py
Train ONE Study C distillation variant (MobileNet student, fig10b, 50 epochs).

Every variant is identical except the KD loss term, so any two runs are a controlled
comparison of *which kind of teacher knowledge helps*.

TEACHER SIGNALS -- two modes (--teacher_mode):
  onfly (DEFAULT): the DLoc teacher is loaded once onto the GPU and run per-batch to
    produce the output heatmap (decoder.output) and the encoder bottleneck (enc.output).
    No giant precomputed tensor is held in RAM -> fits the 60 GB cap (~25 GB peak).
    The teacher's encoder+decoder depend ONLY on `w` (set_input feeds the encoder
    `input` twice; the offset decoder -- the only consumer of `wo` -- is never read),
    so the signals are identical to the precomputed ones, bit-for-bit.
  precomputed: load teacher_train_outputs.pt / teacher_train_bottleneck.pt (student-speed
    but needs ~33 GB RAM for the bottleneck tensor -> only on big-RAM boxes).
    Run precompute_teacher.py + precompute_teacher_bottleneck.py first.

The KD-term weight is auto-balanced on the first batch so AT / FitNets / output start at
the same relative strength (kd_ratio of the GT term) -- removing hand-tuning as a confound.
Student signals (forward hooks): encoder bottleneck ('deep') + encoder[13] ('mid').

MID-RUN RESUME: full state (student+optim+sched+regressor+beta+RNG) is checkpointed every
epoch to runs_studyC/resume_<variant>_seed<seed>.pt (atomic); a restart continues from the
last completed epoch. A completed variant skips via its summary.json. Lets the run be
stopped for a shared-machine hand-off and continued with near-zero loss.

Usage:
  python train_studyC.py --variant gt_kd_out --seed 42                 # on-the-fly teacher
  python train_studyC.py --variant gt_only --seed 777                  # no teacher needed
  python train_studyC.py --variant gt_at_multi --teacher_mode precomputed --seed 123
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
import json
import time
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)

from utils import localization_error, write_log
from data_loader import load_data
from student_mobilenet import MobileNetStudent
from kd_losses import attention_transfer_loss, FitNetRegressor, fitnet_loss
from studyC_configs import variant_by_name

NEED_OUT = {"output", "at_multi"}                 # methods that use the teacher output heatmap
NEED_BOT = {"at_single", "at_multi", "fitnet"}    # methods that use the teacher bottleneck feature


def parse_args():
    p = argparse.ArgumentParser(description="Train one Study C distillation variant.")
    p.add_argument("--variant", required=True, help="name from studyC_configs.VARIANTS")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)  # 0 = no RAM-heavy worker forks (safe on <256GB boxes)
    p.add_argument("--teacher_mode", choices=["onfly", "stream", "precomputed"], default="onfly",
                   help="onfly=teacher per batch (slow, fits 60GB); stream=mmap precomputed .npy "
                        "per batch (student-speed, fits 60GB); precomputed=load full .pt (big-RAM only)")
    p.add_argument("--teacher_dir", type=str, default="./runs/2026-05-21-06-51-03",
                   help="DLoc teacher checkpoint dir (onfly mode)")
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--teacher_out", type=str, default="./data/teacher_train_outputs.pt")
    p.add_argument("--teacher_bottleneck", type=str, default="./data/teacher_train_bottleneck.pt")
    p.add_argument("--teacher_out_npy", type=str, default="./data/teacher_train_outputs.npy",
                   help="stream mode: mmap'd teacher output heatmaps")
    p.add_argument("--teacher_bot_npy", type=str, default="./data/teacher_train_bottleneck.npy",
                   help="stream mode: mmap'd teacher bottleneck features")
    p.add_argument("--out_dir", type=str, default="./runs_studyC")
    p.add_argument("--results_dir", type=str, default="./results_studyC")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(paths):
    ws, lbls = [], []
    for fp in paths:
        _, w, lbl = load_data(fp)
        if lbl.dim() == 3:
            lbl = lbl.unsqueeze(1)
        ws.append(w); lbls.append(lbl)
    return torch.cat(ws, 0), torch.cat(lbls, 0)


def build_teacher(teacher_dir, device):
    """Load the DLoc teacher (enc/dec/offset) exactly as the precompute scripts do.
    Returns (teacher, enc, dec); enc.output is the bottleneck, dec.output the heatmap."""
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


def main():
    args = parse_args()
    v = variant_by_name(args.variant)
    method, gt_w, kd_ratio = v["method"], float(v["gt_weight"]), float(v["kd_ratio"])
    run_label = f"{args.variant}_seed{args.seed}"
    need_out, need_bot = method in NEED_OUT, method in NEED_BOT
    need_teacher = need_out or need_bot

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.results_dir, f"summary_{run_label}.json")
    if os.path.exists(summary_path) and not args.force:
        print(f"[skip] {run_label} already done. Use --force to re-run.")
        return

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save_name = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    save_dir = os.path.join(args.out_dir, f"{run_label}_{save_name}")
    os.makedirs(save_dir, exist_ok=True)

    print(f"=== Study C: {run_label} | method={method} gt_w={gt_w} kd_ratio={kd_ratio} ===")
    print(f"Device: {device} | epochs {args.epochs} | need_out={need_out} need_bot={need_bot} "
          f"| teacher_mode={args.teacher_mode if need_teacher else 'n/a (gt_only)'}")

    # --- data ---
    d = args.data_dir
    trainpath = [f"{d}/dataset_jacobs_July28.mat",
                 f"{d}/dataset_non_fov_train_jacobs_July28_2.mat",
                 f"{d}/dataset_fov_train_jacobs_July28_2.mat"]
    testpath = [f"{d}/dataset_fov_test_jacobs_July28_2.mat",
                f"{d}/dataset_non_fov_test_jacobs_July28_2.mat"]
    print("Loading data...")
    tr_w, tr_lbl = load_split(trainpath)
    te_w, te_lbl = load_split(testpath)
    print(f"Train {tr_w.shape[0]} | Test {te_w.shape[0]}")

    # --- teacher signals: onfly (live) / stream (mmap .npy) / precomputed (.pt in RAM) ---
    teacher = enc = dec = None
    onfly = (need_teacher and args.teacher_mode == "onfly")
    stream = (need_teacher and args.teacher_mode == "stream")
    t_out_mm = t_bot_mm = None
    i_out = i_bot = None
    t_bot_channels = None

    if onfly:
        print(f"Loading teacher (on-the-fly) from {args.teacher_dir} ...")
        teacher, enc, dec = build_teacher(args.teacher_dir, device)
        # discover bottleneck channel count with a 1-sample forward (for the FitNets regressor)
        with torch.no_grad():
            teacher.set_input(tr_w[:1], tr_lbl[:1], tr_w[:1], shuffle_channel=False)
            teacher.test()
            t_bot_channels = enc.output.shape[1]
        print(f"Teacher ready. bottleneck channels={t_bot_channels}")
    elif stream:
        if need_out:
            t_out_mm = np.load(args.teacher_out_npy, mmap_mode="r")
            assert t_out_mm.shape[0] == tr_w.shape[0], f"stream out {t_out_mm.shape[0]} != {tr_w.shape[0]}"
            print(f"stream teacher outputs (mmap): {t_out_mm.shape}")
        if need_bot:
            t_bot_mm = np.load(args.teacher_bot_npy, mmap_mode="r")
            assert t_bot_mm.shape[0] == tr_w.shape[0], f"stream bot {t_bot_mm.shape[0]} != {tr_w.shape[0]}"
            t_bot_channels = int(t_bot_mm.shape[1])
            print(f"stream teacher bottleneck (mmap): {t_bot_mm.shape}")

    # dataset: stream prepends the sample index so we can gather teacher rows from the mmap
    if stream:
        tensors = [torch.arange(tr_w.shape[0], dtype=torch.long), tr_w, tr_lbl]
    else:
        tensors = [tr_w, tr_lbl]
        if need_teacher and args.teacher_mode == "precomputed":
            if need_out:
                t_out = torch.load(args.teacher_out, weights_only=True)
                assert t_out.shape[0] == tr_w.shape[0], f"teacher_out {t_out.shape[0]} != {tr_w.shape[0]}"
                i_out = len(tensors); tensors.append(t_out)
                print(f"teacher outputs: {tuple(t_out.shape)}")
            if need_bot:
                t_bot = torch.load(args.teacher_bottleneck, weights_only=True)
                assert t_bot.shape[0] == tr_w.shape[0], f"teacher_bot {t_bot.shape[0]} != {tr_w.shape[0]}"
                t_bot_channels = t_bot.shape[1]
                i_bot = len(tensors); tensors.append(t_bot)
                print(f"teacher bottleneck: {tuple(t_bot.shape)}")

    g = torch.Generator(); g.manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*tensors), batch_size=args.batch_size,
        shuffle=True, generator=g, num_workers=args.num_workers, pin_memory=False)
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(te_w, te_lbl), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=False)

    # --- student + feature hooks ---
    student = MobileNetStudent(input_nc=4).to(device)
    sfeat = {}
    student.encoder.register_forward_hook(lambda m, i, o: sfeat.__setitem__("deep", o))
    student.encoder[13].register_forward_hook(lambda m, i, o: sfeat.__setitem__("mid", o))

    criterion = nn.MSELoss()
    params = list(student.parameters())
    regressor = None
    if method == "fitnet":
        regressor = FitNetRegressor(320, t_bot_channels).to(device)
        params += list(regressor.parameters())
        print(f"FitNets regressor: student 320ch -> teacher {t_bot_channels}ch")

    def teacher_signals(w_batch, lbl_batch):
        """On-the-fly: return (t_out_b, t_bot_b) from the live teacher; depends only on w."""
        with torch.no_grad():
            teacher.set_input(w_batch, lbl_batch, w_batch, shuffle_channel=False)
            teacher.test()
            t_out_b = dec.output.detach() if need_out else None
            t_bot_b = enc.output.detach().float() if need_bot else None
        return t_out_b, t_bot_b

    def aux_loss(student_out, t_out_b, t_bot_b):
        if method == "output":
            return criterion(student_out, t_out_b)
        if method == "at_single":
            return attention_transfer_loss(sfeat["deep"], t_bot_b)
        if method == "at_multi":
            return attention_transfer_loss([sfeat["deep"], sfeat["mid"]], [t_bot_b, t_out_b])
        if method == "fitnet":
            return fitnet_loss(sfeat["deep"], t_bot_b, regressor)
        raise ValueError(method)

    optimizer = torch.optim.Adam(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    beta = None
    best = dict(mean=float("inf"), median=None, p90=None, p99=None, epoch=-1)
    best_errors = None

    # --- mid-run resume ---
    ckpt_path = os.path.join(args.out_dir, f"resume_{run_label}.pt")
    start_epoch = 1
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(ck["student"])
        optimizer.load_state_dict(ck["optim"])
        scheduler.load_state_dict(ck["sched"])
        if regressor is not None and ck.get("regressor") is not None:
            regressor.load_state_dict(ck["regressor"])
        beta = ck["beta"]
        best, best_errors, start_epoch = ck["best"], ck["best_errors"], ck["epoch"] + 1
        torch.set_rng_state(ck["torch_rng"]); np.random.set_state(ck["np_rng"])
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        print(f"[resume] {run_label}: continuing from epoch {start_epoch} "
              f"(best mean={best['mean']:.4f}m @ epoch {best['epoch']}, beta={beta})")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        student.train()
        for data in train_loader:
            if stream:
                idx = data[0].numpy()
                w = data[1].to(device); lbl = data[2].to(device)
                t_out_b = (torch.from_numpy(np.ascontiguousarray(t_out_mm[idx])).float().to(device)
                           if need_out else None)
                t_bot_b = (torch.from_numpy(np.ascontiguousarray(t_bot_mm[idx])).float().to(device)
                           if need_bot else None)
            else:
                w = data[0].to(device); lbl = data[1].to(device)
                if onfly:
                    t_out_b, t_bot_b = teacher_signals(w, lbl)
                else:
                    t_out_b = data[i_out].to(device) if i_out is not None else None
                    t_bot_b = data[i_bot].to(device).float() if i_bot is not None else None  # fp16

            out = student(w)
            L_GT = criterion(out, lbl)
            if method == "none":
                loss = L_GT
            else:
                L_aux = aux_loss(out, t_out_b, t_bot_b)
                if beta is None:
                    beta = 1.0 if gt_w == 0.0 else float(kd_ratio * (gt_w * L_GT.detach())
                                                          / (L_aux.detach() + 1e-12))
                    print(f"  auto-balanced beta = {beta:.4g}")
                loss = gt_w * L_GT + beta * L_aux

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # --- test (student only) ---
        student.eval()
        errs = []
        with torch.no_grad():
            for w, lbl in test_loader:
                out = student(w.to(device))
                errs.extend(localization_error(out.cpu().numpy(), lbl.numpy(), scale=0.1))
        errs = np.asarray(errs, dtype=np.float64)
        mean_e, median_e = float(errs.mean()), float(np.median(errs))
        p90, p99 = float(np.percentile(errs, 90)), float(np.percentile(errs, 99))
        scheduler.step()

        write_log([str(mean_e)], run_label, log_dir=save_dir, log_type="test_mean_error")
        write_log([str(median_e)], run_label, log_dir=save_dir, log_type="test_median_error")
        write_log([str(p90)], run_label, log_dir=save_dir, log_type="test_90_error")

        is_best = mean_e < best["mean"]
        print(f"Epoch {epoch}/{args.epochs} | {time.time()-t0:.0f}s | "
              f"mean={mean_e:.3f}m median={median_e:.3f}m P90={p90:.3f}m"
              f"{'  <-- BEST' if is_best else ''}")
        if is_best:
            best = dict(mean=mean_e, median=median_e, p90=p90, p99=p99, epoch=epoch)
            best_errors = errs.copy()
            torch.save(student.state_dict(), os.path.join(save_dir, f"best_{args.variant}.pth"))
        torch.save(student.state_dict(), os.path.join(save_dir, f"latest_{args.variant}.pth"))

        # resume checkpoint (atomic) -- full state to continue after an interruption
        torch.save({
            "epoch": epoch, "student": student.state_dict(),
            "optim": optimizer.state_dict(), "sched": scheduler.state_dict(),
            "regressor": regressor.state_dict() if regressor is not None else None,
            "beta": beta, "best": best, "best_errors": best_errors,
            "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    # --- persist ---
    err_path = os.path.join(args.results_dir, f"errors_{run_label}.npy")
    np.save(err_path, best_errors)
    summary = dict(variant=args.variant, run_label=run_label, seed=args.seed, method=method,
                   gt_weight=gt_w, kd_ratio=kd_ratio, beta=beta, epochs=args.epochs,
                   teacher_mode=(args.teacher_mode if need_teacher else "none"),
                   best=best, best_weights=os.path.join(save_dir, f"best_{args.variant}.pth"),
                   errors_file=os.path.basename(err_path))
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    if os.path.exists(ckpt_path):      # variant complete -> drop its resume checkpoint
        os.remove(ckpt_path)
    print(f"\nDone {run_label}: best mean={best['mean']:.4f}m (epoch {best['epoch']})")


if __name__ == "__main__":
    main()
