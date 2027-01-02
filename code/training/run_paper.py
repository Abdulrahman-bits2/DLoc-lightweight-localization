"""
run_paper.py -- one launcher for all 75 runs of the journal paper.

  python code/training/run_paper.py lab --list          what is done, what is next
  python code/training/run_paper.py lab --quick         test everything in a few minutes
  python code/training/run_paper.py lab                 the real runs
  python code/training/run_paper.py lab --noise 0.1     same, once the noise level is known
  python code/training/run_paper.py kaggle --hours 11.3 --only K1,K2 --restore /kaggle/input/...
  python code/training/run_paper.py h100 --jobs 5       24 runs: August sessions, and Mamba
  python code/training/run_paper.py h100_noise --jobs 5     18 runs: August sessions with noise in training
  python code/training/run_paper.py july --jobs 3 --hours 24     all 51 July runs (lab + kaggle) on one
                                                                 machine, most important first

Stop it with Ctrl+C at any time. The same command continues: finished runs are skipped and an
interrupted run goes on from its last finished epoch.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 123, 777]
NOISE_LEVELS = [0.05, 0.1, 0.2]
PAUSED = 3
# Chosen on July VALIDATION data before any August run (results_paper/CONTROL_RUNS.md): the FitNets weight
# 1.0 was better than 0.1 and 0.3, noise 0.1 was better than 0.05 and 0.2.
AUGUST_KD_RATIO, AUGUST_NOISE = 1.0, 0.1
AUGUST_FOLDS = ("env2", "env3", "env4")
# One machine, limited money: every line that finishes completes another table of the paper.
JULY_ORDER = [
    ("L1", None), ("K2", 42), ("K1", 42), ("K3", None), ("L3", 42), ("L2", 42),   # teacher, skips x FitNets
    ("K2 K1 L3 L2", 123), ("K2 K1 L3 L2", 777),                                   # the same with 3 seeds
    ("K4", None), ("L4", None),                                                   # noise in training
    ("K10", None), ("L5", None), ("L8", None), ("L6", None),                      # models of the NILES paper
    ("K5 K6 K7 K8", 42), ("K5 K6 K7 K8", 123), ("K5 K6 K7 K8", 777),              # Study A table
    ("K9", None), ("L7", None),
]


def student(group, label, model, seeds=SEEDS, **kw):
    out = []
    for s in seeds:
        t = dict(kind="student", group=group, name=f"{group}_{label}_s{s}", model=model, seed=s,
                 kd="none", noise=0.0, fold="july")
        t.update(kw)
        out.append(t)
    return out


def teacher(group, fold):
    name = f"{group}_teacher_{fold}"
    return [dict(kind="teacher", group=group, name=name, fold=fold, seed=42),
            dict(kind="signals", group=group, name=f"signals_{fold}", fold=fold, seed=42, teacher=name)]


def run_list(machine, noise):
    """noise = chosen level for K4 and L4, or None if it is not known yet."""
    tag = f"noise{noise}" if noise else "noiseTBD"
    if machine == "lab":
        return (teacher("L1", "july")
                + student("L2", "mobilenet_fitnet", "mobilenet", kd="fitnet")
                + student("L3", "unet_fitnet", "unet", kd="fitnet")
                + student("L4", f"unet_fitnet_{tag}", "unet", kd="fitnet", noise=noise)
                + student("L5", "mobilenet_output", "mobilenet", kd="output")
                + student("L6", "unet_output", "unet", kd="output")
                + student("L8", "tinycnn_output", "tinycnn", kd="output")
                + student("L7", "unet_attention", "unet", kd="attention"))
    if machine == "kaggle":
        out = student("K2", "unet_gt", "unet")
        for n in NOISE_LEVELS:
            out += student("K3", f"unet_noise{n}", "unet", seeds=[42], noise=n)
        return (out + student("K1", "mobilenet_gt", "mobilenet")
                + student("K4", f"unet_{tag}", "unet", seeds=[123, 777], noise=noise)
                + student("K10", "tinycnn_gt", "tinycnn")
                + student("K5", "mobilenet_d05_gt", "mobilenet_d05")
                + student("K6", "mobilenet_d20_gt", "mobilenet_d20")
                + student("K7", "unet_d05_gt", "unet_d05")
                + student("K8", "unet_d20_gt", "unet_d20")
                + student("K9", "unet_aspp_gt", "unet_aspp"))
    if machine == "july":
        every = run_list("lab", noise) + run_list("kaggle", noise)
        return [t for groups, seed in JULY_ORDER for t in every
                if t["group"] in groups.split() and seed in (None, t["seed"])]
    fit = dict(kd="fitnet", kd_ratio=AUGUST_KD_RATIO)
    label, out = f"unet_fitnet_w{AUGUST_KD_RATIO}", []
    if machine == "h100_noise":
        for fold in AUGUST_FOLDS:
            i = AUGUST_FOLDS.index(fold) + 1
            out += (teacher(f"H{i}", fold)
                    + student("H8", f"unet_noise{AUGUST_NOISE}_{fold}", "unet", fold=fold, noise=AUGUST_NOISE)
                    + student("H7", f"{label}_noise{AUGUST_NOISE}_{fold}", "unet", fold=fold, noise=AUGUST_NOISE, **fit))
        return out
    mamba = student("H6", "mamba_gt", "mamba")
    for i, fold in enumerate(AUGUST_FOLDS):       # fold by fold: the disk holds the signals of one fold
        out += (teacher(f"H{i + 1}", fold) + student("H4", f"unet_gt_{fold}", "unet", fold=fold) + [mamba[i]]
                + student("H5", f"{label}_{fold}", "unet", fold=fold, **fit))
    return out


def choose_noise(results_dir):
    """Rule fixed before the runs: lowest average validation error over clean, noise 0.1, noise 0.2."""
    score = {}
    for n in NOISE_LEVELS:
        p = os.path.join(results_dir, f"K3_unet_noise{n}_s42", "summary.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            val = json.load(f)["val"]
        score[n] = sum(v["mean"] for v in val.values()) / len(val)
    best = min(score, key=score.get)
    print(f"Noise level chosen on validation: {best}  {score}")
    return best


class Launcher:
    def __init__(self, a):
        self.a = a
        self.stop_at = time.time() + a.hours * 3600 if a.hours else 0
        self.running, self.tries, self.failed, self.paused = {}, {}, set(), False

    def tasks(self):
        noise = self.a.noise or (0.1 if self.a.quick else choose_noise(self.a.results_dir)
                                 if self.a.machine in ("kaggle", "july") else None)
        out = run_list(self.a.machine, noise)
        if self.a.quick:
            out = [t for t in out if t["seed"] == 42 or t["group"] == "K4"]
        if self.a.only:
            keep = self.a.only.split(",")
            out = [t for t in out if t["group"] in keep]
        return out

    def saved(self, fold):
        return os.path.exists(os.path.join(self.a.signals_dir, fold, "meta.json"))

    def used_up(self, fold):
        """August only: every distillation run of this fold in our list is finished (or failed twice)."""
        users = [t for t in self.tasks_now if t["fold"] == fold and t.get("kd", "none") != "none"]
        return fold in AUGUST_FOLDS and bool(users) and all(self.is_done(t) or t["name"] in self.failed for t in users)

    def free_disk(self):
        for fold in AUGUST_FOLDS:
            if self.saved(fold) and self.used_up(fold):
                shutil.rmtree(os.path.join(self.a.signals_dir, fold))
                print(f"Deleted the teacher signals of {fold}: all its runs are finished", flush=True)

    def is_done(self, t):
        if t["kind"] == "signals":
            return self.saved(t["fold"]) or self.used_up(t["fold"])
        return os.path.exists(os.path.join(self.a.results_dir, t["name"], "summary.json"))

    def blocked(self, t):
        if t.get("noise", 0) is None:
            return "needs the noise level (finish K3, then add --noise on the lab machine)"
        if t["kind"] == "signals" and not self.is_done(dict(kind="teacher", name=t["teacher"])):
            return f"needs {t['teacher']}"
        if t["kind"] == "signals" and t["fold"] in AUGUST_FOLDS:
            busy = [f for f in ("july",) + AUGUST_FOLDS if f != t["fold"]
                    and os.path.exists(os.path.join(self.a.signals_dir, f))]
            if busy:
                return f"waits: the disk still holds the signals of {busy[0]}"
        if t.get("kd", "none") != "none" and not self.is_done(dict(kind="signals", fold=t["fold"])):
            return f"needs signals_{t['fold']}"
        return None

    def progress(self, t):
        if self.is_done(t):
            return "done"
        log = os.path.join(self.a.results_dir, t["name"], "log.csv")
        if os.path.exists(log):
            with open(log) as f:
                return f"started, epoch {f.read().strip().splitlines()[-1].split(',')[0]}"
        return self.blocked(t) or "ready"

    def command(self, t):
        a = self.a
        script = {"teacher": "train_paper_teacher.py", "signals": "save_teacher_signals.py",
                  "student": "train_paper.py"}[t["kind"]]
        c = [sys.executable, os.path.join(HERE, script), "--fold", t["fold"], "--cache_dir", a.cache_dir,
             "--runs_dir", a.runs_dir, "--results_dir", a.results_dir]
        if t["kind"] == "signals":
            c += ["--teacher", t["teacher"], "--signals_dir", a.signals_dir]
        else:
            c += ["--name", t["name"], "--seed", str(t["seed"]), "--stop_at", str(self.stop_at)]
        if t["kind"] == "student":
            c += ["--model", t["model"], "--kd", t["kd"], "--noise", str(t["noise"]),
                  "--signals_dir", a.signals_dir]
            if "kd_ratio" in t:
                c += ["--kd_ratio", str(t["kd_ratio"])]
        if a.quick:
            c += ["--max_samples", str(a.quick_samples)]
            if t["kind"] != "signals":
                c += ["--epochs", "2"]
        if a.batch_size:
            c += ["--batch_size", str(a.batch_size)]
        return c

    def start(self, t, slot):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env["CUDA_VISIBLE_DEVICES"] = self.a.gpu_list[slot % len(self.a.gpu_list)]
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[k] = "4"
        d = os.path.join(self.a.runs_dir, t["name"])
        os.makedirs(d, exist_ok=True)
        print(f"\n>>> START {t['name']}  ({time.strftime('%d %b %H:%M')})", flush=True)
        p = subprocess.Popen(self.command(t), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")

        def relay():
            with open(os.path.join(d, "console.txt"), "a", encoding="utf-8") as f:
                for line in p.stdout:
                    f.write(line)
                    f.flush()
                    print(line, end="", flush=True)
        th = threading.Thread(target=relay, daemon=True)
        th.start()
        self.running[slot] = (t, p, th)

    def reap(self):
        for slot, (t, p, th) in list(self.running.items()):
            if p.poll() is None:
                continue
            th.join(10)
            del self.running[slot]
            if p.returncode == PAUSED:
                self.paused = True
            elif p.returncode != 0 or not self.is_done(t):
                n = self.tries[t["name"]] = self.tries.get(t["name"], 0) + 1
                print(f"!!! {t['name']} stopped with code {p.returncode} (try {n} of 2)", flush=True)
                if n >= 2:
                    self.failed.add(t["name"])

    def next_task(self):
        busy = {t["name"] for t, _, _ in self.running.values()}
        mamba = any(t.get("model") == "mamba" for t, _, _ in self.running.values())   # needs a lot of GPU memory
        for t in self.tasks_now:
            if mamba and t.get("model") == "mamba":
                continue
            if t["name"] not in busy | self.failed and not self.is_done(t) and not self.blocked(t):
                return t
        return None

    def loop(self):
        slots = len(self.a.gpu_list) * self.a.jobs
        try:
            while True:
                self.reap()
                self.tasks_now = self.tasks()
                self.free_disk()
                late = self.stop_at and time.time() > self.stop_at - 600
                for slot in range(slots):
                    if slot in self.running or self.paused or late:
                        continue
                    t = self.next_task()
                    if t:
                        self.start(t, slot)
                if not self.running:
                    break
                while all(p.poll() is None for _, p, _ in self.running.values()):
                    time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping. The same command continues from the last finished epoch.")
            for _, p, _ in self.running.values():
                p.terminate()
        self.table()

    def table(self):
        self.tasks_now = self.tasks()
        print()
        for t in self.tasks_now:
            state = "FAILED, see console.txt in its runs folder" if t["name"] in self.failed else self.progress(t)
            print(f"  {t['name']:<42}{state}")
        left = [t for t in self.tasks_now if not self.is_done(t)]
        print(f"\n{len(self.tasks_now) - len(left)} of {len(self.tasks_now)} finished."
              + ("" if left else "  ALL DONE"))
        return left


def main():
    p = argparse.ArgumentParser()
    p.add_argument("machine", choices=["lab", "kaggle", "h100", "h100_noise", "july"])
    p.add_argument("--list", action="store_true")
    p.add_argument("--quick", action="store_true", help="2 short epochs of one seed of every run type")
    p.add_argument("--quick_samples", type=int, default=320)
    p.add_argument("--only", default="", help="groups, e.g. K1,K2")
    p.add_argument("--noise", type=float, default=None, help="chosen noise level for L4 / K4")
    p.add_argument("--hours", type=float, default=0, help="pause cleanly before this many hours")
    p.add_argument("--jobs", type=int, default=1, help="runs at the same time on each GPU")
    p.add_argument("--batch_size", type=int, default=0, help="tests on a small GPU only")
    p.add_argument("--restore", default="", help="folder with results_paper/ and runs_paper/ of an earlier session")
    p.add_argument("--cache_dir", default="./cache_paper")
    p.add_argument("--signals_dir", default="./signals_paper")
    p.add_argument("--runs_dir", default="./runs_paper")
    p.add_argument("--results_dir", default="./results_paper")
    a = p.parse_args()
    if a.batch_size and not a.quick:
        sys.exit("--batch_size is only for --quick; the real runs use fixed batch sizes.")
    if a.quick:
        a.signals_dir, a.runs_dir, a.results_dir = "./quick/signals", "./quick/runs", "./quick/results"
    if a.restore:
        for src, dst in (("results_paper", a.results_dir), ("runs_paper", a.runs_dir)):
            s = os.path.join(a.restore, src)
            if os.path.isdir(s) and not os.path.exists(dst):
                shutil.copytree(s, dst)
                print(f"Restored {src} from the earlier session")
    ids = os.environ.get("CUDA_VISIBLE_DEVICES")
    if ids:
        a.gpu_list = ids.split(",")
    else:
        import torch
        a.gpu_list = [str(i) for i in range(max(1, torch.cuda.device_count()))]
    run = Launcher(a)
    if a.list:
        run.table()
        return
    run.loop()
    sys.exit(1 if run.failed else 0)


if __name__ == "__main__":
    main()
