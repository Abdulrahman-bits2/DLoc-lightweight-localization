"""
forecast.py -- how long do all runs take, what do they cost, and how far does our money go?

  python code/training/forecast.py --measure                      speed test on this machine, about 8 minutes
  python code/training/forecast.py --money 65 --price 2.25 --jobs 3      once, when the real runs start
  python code/training/forecast.py                                later: the same report with today's numbers

Speeds come from the speed test. As soon as real runs of a type have finished epochs, their real
times are used instead. The report is also written to results_paper/PROGRESS.md.
"""
import argparse
import csv
import glob
import heapq
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "core")]
import paper_data as pd  # noqa: E402
from run_paper import JULY_ORDER, choose_noise, run_list  # noqa: E402

N = 1600                                      # samples in the speed test
MAMBA_HOURS, SIGNAL_HOURS = 2.0, 0.1          # not measured: our estimates (signals: per 15,000 samples)


def read_log(path, skip_first=True):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)]
    return [r for r in rows if int(r["epoch"]) > 1] if skip_first else rows


# ------------------------------------------------------------------ speed test
def measure(a):
    root = "./speed_test"
    shutil.rmtree(root, ignore_errors=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    dirs = ["--cache_dir", a.cache_dir, "--runs_dir", root + "/runs", "--results_dir", root + "/results"]
    small = ["--max_samples", str(a.samples)]

    def script(name, *args):
        return [sys.executable, os.path.join(HERE, name), *dirs, *small, *args]

    def must(cmd):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            sys.exit(f"FAILED: {' '.join(cmd)}\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")

    out = {"samples": a.samples, "train": {}, "val": {}, "slower": {}}
    extra = ["--batch_size", str(a.batch_size)] if a.batch_size else []
    print("teacher ...", flush=True)
    must(script("train_paper_teacher.py", "--name", "T", "--epochs", "2", *extra))
    must(script("save_teacher_signals.py", "--fold", "july", "--teacher", "T", "--signals_dir", root + "/signals",
                *extra))
    with open(root + "/results/T/summary.json") as f:
        s = json.load(f)
    out["test_per_sample"] = s["test_seconds"] / (9 * s["counts"]["test"] + 3 * s["counts"]["val"])
    out["gpu"], counts = s["gpu"], s["counts"]

    def speed(names):
        rows = [r for n in names for r in read_log(f"{root}/results/{n}/log.csv")]
        if not rows:
            sys.exit(f"{names[0]}: no second epoch within {a.seconds} s. Use a larger --seconds.")
        tr = statistics.median(float(r["train_seconds"]) for r in rows) / counts["train"]
        va = statistics.median(float(r["seconds"]) - float(r["train_seconds"]) for r in rows) / counts["val"]
        return tr, va
    out["train"]["teacher"], out["val"]["teacher"] = speed(["T"])

    def students(model, kd, jobs):
        names = [f"{model}_{kd}_{jobs}at1_{i}" for i in range(jobs)]
        stop = str(time.time() + a.seconds)
        ps = [subprocess.Popen(script("train_paper.py", "--name", n, "--model", model, "--kd", kd, "--seed", str(i),
                                      "--epochs", "500", "--stop_at", stop, "--signals_dir", root + "/signals", *extra),
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
              for i, n in enumerate(names)]
        for n, p in zip(names, ps):
            err = p.communicate()[1]
            if p.returncode != 3:                 # 3 = paused at the time limit, as planned
                sys.exit(f"FAILED {n}: {err[-3000:]}")
        return speed(names)

    for model, kd in (("unet", "none"), ("unet", "fitnet"), ("unet", "attention"), ("unet", "output"),
                      ("mobilenet", "none"), ("mobilenet", "fitnet"), ("tinycnn", "none")):
        key = f"{model}-{kd}"
        out["train"][key], out["val"][key] = students(model, kd, 1)
        print(f"{key:<20}{epoch_seconds(out, key, 15018, 1756):6.1f} s per real epoch", flush=True)
    for jobs in a.try_jobs:
        factors = {}
        for kd in ("none", "fitnet"):
            tr, va = students("unet", kd, jobs)
            one = epoch_seconds(out, f"unet-{kd}", 15018, 1756)
            factors[kd] = (tr * 15018 + va * 1756) / one
            print(f"{jobs} at once, {kd:<7} each run {factors[kd]:.2f}x slower -> "
                  f"{jobs/factors[kd]:.2f}x more work per hour", flush=True)
        out["slower"][str(jobs)] = factors
    os.makedirs(a.results_dir, exist_ok=True)
    with open(os.path.join(a.results_dir, "speed.json"), "w") as f:
        json.dump(out, f, indent=2)
    shutil.rmtree(root)
    print("SPEED TEST DONE")


def epoch_seconds(sp, key, n_train, n_val):
    if key not in sp["train"]:                     # other decoder sizes: same speed as U-Net
        key = "unet-" + key.split("-")[1]
    return sp["train"][key] * n_train + sp["val"][key] * n_val


# ------------------------------------------------------------------ forecast
class Forecast:
    def __init__(self, a, jobs):
        self.a, self.jobs = a, jobs
        with open(os.path.join(a.results_dir, "speed.json")) as f:
            self.sp = json.load(f)
        layout = pd.load_layout(a.cache_dir)
        self.n = {k: {p: sum(len(i) for _, i in s) for p, s in pd.build_split(k, layout).items()} for k in pd.FOLDS}
        self.real = {}
        for path in glob.glob(os.path.join(a.results_dir, "*", "log.csv")):
            name = os.path.basename(os.path.dirname(path))
            self.real[name] = [float(r["seconds"]) for r in read_log(path)]

    @staticmethod
    def key(t):
        return "teacher" if t["kind"] == "teacher" else f"{t['model']}-{t['kd']}"

    def hours_left(self, t, same_type):
        """Hours this run still needs, and whether it is finished."""
        res = self.a.results_dir
        if t["kind"] == "signals":
            n = self.n[t["fold"]]["train"]
            users = [u for (k, fold), names in same_type.items() for u in names
                     if fold == t["fold"] and k.endswith(("-fitnet", "-attention", "-output"))]
            used = all(os.path.exists(os.path.join(res, u, "summary.json")) for u in users)   # then they are deleted
            return (0.0, True) if used or os.path.exists(os.path.join(self.a.signals_dir, t["fold"], "meta.json")) \
                else (SIGNAL_HOURS * n / 15000, False)
        if os.path.exists(os.path.join(res, t["name"], "summary.json")):
            return 0.0, True
        if t.get("model") == "mamba":
            return MAMBA_HOURS, False
        n, k = self.n[t["fold"]], self.key(t)
        seen = [s for name in same_type[(k, t["fold"])] for s in self.real.get(name, [])]
        if len(seen) >= 3:
            sec = statistics.median(seen)
        else:
            f = self.sp["slower"].get(str(self.jobs), {"none": 1.0, "fitnet": 1.0})
            heavy = k.endswith(("fitnet", "attention"))
            sec = epoch_seconds(self.sp, k, n["train"], n["val"]) * f["fitnet" if heavy else "none"]
        epochs = 50 if t["kind"] == "teacher" else 120
        log = os.path.join(res, t["name"], "log.csv")
        if os.path.exists(log):
            epochs -= int(read_log(log, False)[-1]["epoch"])
        tests = n["test"] * (9 if t["fold"] == "july" else 1) + 3 * n["val"]
        return (epochs * sec + tests * self.sp["test_per_sample"] + 15) / 3600, False

    def plan(self, tasks):
        """Play the queue on self.jobs places, like the launcher. -> rows with start, end (hours from now)"""
        same = {}
        for t in tasks:
            if t["kind"] != "signals":
                same.setdefault((self.key(t), t["fold"]), []).append(t["name"])
        rows = []
        for t in tasks:
            h, done = self.hours_left(t, same)
            rows.append(dict(t=t, h=h, done=done, start=0.0 if done else None, end=0.0 if done else None))
        end = {r["t"]["name"]: r["end"] for r in rows}
        places = [0.0] * self.jobs
        heapq.heapify(places)
        todo = [r for r in rows if not r["done"]]
        while todo:
            now = heapq.heappop(places)
            ready = None
            for r in todo:
                t = r["t"]
                need = t["teacher"] if t["kind"] == "signals" else \
                    f"signals_{t['fold']}" if t.get("kd", "none") != "none" else None
                if need in end and (end[need] is None or end[need] > now):
                    continue
                if t["group"] in ("K4", "L4"):       # wait for the noise level
                    k3 = [end[x["t"]["name"]] for x in rows if x["t"]["group"] == "K3"]
                    if any(e is None or e > now for e in k3):
                        continue
                ready = r
                break
            if ready is None:                        # everything waits: move on to the next finished run
                heapq.heappush(places, min(e for e in end.values() if e is not None and e > now))
                continue
            ready["start"], ready["end"] = now, now + ready["h"]
            end[ready["t"]["name"]] = ready["end"]
            heapq.heappush(places, ready["end"])
            todo.remove(ready)
        return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--measure", action="store_true")
    p.add_argument("--money", type=float, help="dollars we can use from now on")
    p.add_argument("--price", type=float, help="dollars per hour, disk included")
    p.add_argument("--jobs", type=int, help="runs at the same time")
    p.add_argument("--cache_dir", default="./cache_paper")
    p.add_argument("--signals_dir", default="./signals_paper")
    p.add_argument("--results_dir", default="./results_paper")
    p.add_argument("--samples", type=int, default=N)
    p.add_argument("--seconds", type=float, default=40, help="length of each measurement")
    p.add_argument("--try_jobs", type=lambda s: [int(x) for x in s.split(",")], default=[3, 5])
    p.add_argument("--batch_size", type=int, default=0, help="tests on a small GPU only")
    a = p.parse_args()
    if a.measure:
        measure(a)
        return
    path = os.path.join(a.results_dir, "budget.json")
    if a.money:
        if not a.price or not a.jobs:
            sys.exit("--money also needs --price and --jobs")
        with open(path, "w") as f:
            json.dump(dict(money=a.money, price=a.price, jobs=a.jobs, started=time.time()), f)
    if not os.path.exists(path):
        sys.exit("Give --money, --price and --jobs the first time.")
    with open(path) as f:
        b = json.load(f)
    spent = (time.time() - b["started"]) / 3600 * b["price"]
    left = max(0.0, b["money"] - spent)
    hours = left / b["price"]

    noise = choose_noise(a.results_dir)
    fc = Forecast(a, b["jobs"])
    july, august = run_list("july", noise), run_list("h100", noise)
    rows, rows_b = fc.plan(july), fc.plan(august)

    def runs(rs):
        return [r for r in rs if r["t"]["kind"] != "signals"]

    full = Forecast.__new__(Forecast)             # the same work if nothing had been done yet: for percentages
    full.__dict__.update(fc.__dict__)
    full.a = argparse.Namespace(**{**vars(a), "results_dir": "/nonexistent", "signals_dir": "/nonexistent"})
    work = {r["t"]["name"]: r["h"] for r in full.plan(july) + full.plan(august)}
    total_july = sum(work[r["t"]["name"]] for r in rows)
    total = total_july + sum(work[r["t"]["name"]] for r in rows_b)
    now_done = sum(work[r["t"]["name"]] - r["h"] for r in rows)
    then = now_done + sum(max(0.0, min(r["end"], hours) - r["start"]) for r in rows if not r["done"])
    n_then = sum(r["end"] <= hours for r in runs(rows))
    wall, wall_b = max(r["end"] for r in rows), max(r["end"] for r in rows_b)

    L = ["# Progress of the paper runs", "",
         f"{time.strftime('%d %b %Y %H:%M')} UTC{time.strftime('%z')}, {b['jobs']} run(s) at the same time, ${b['price']:.2f} per hour", "",
         "| | July runs | All 75 runs |", "|---|---|---|",
         f"| Finished now | {sum(r['done'] for r in runs(rows))} of {len(runs(rows))} ({100*now_done/total_july:.0f}% of the work) "
         f"| {100*now_done/total:.0f}% of the work |",
         f"| **When this money ends** | **{n_then} of {len(runs(rows))} ({100*then/total_july:.0f}% of the work)** "
         f"| **{100*then/total:.0f}% of the work** |",
         f"| Time still needed | {wall:.1f} h | {wall+wall_b:.1f} h |",
         f"| Money still needed | ${wall*b['price']:.0f} | ${(wall+wall_b)*b['price']:.0f} |",
         f"| Top-up needed | ${max(0, wall*b['price']-left):.0f} | ${max(0, (wall+wall_b)*b['price']-left):.0f} |", "",
         f"Money: ${spent:.2f} spent, ${left:.2f} left = {hours:.1f} hours.", "",
         "| Step | Runs | Finished | Ready after | Covered by this money |", "|---|---|---|---|---|"]
    for groups, seed in JULY_ORDER:
        rs = [r for r in runs(rows) if r["t"]["group"] in groups.split() and seed in (None, r["t"]["seed"])]
        ok = sum(r["end"] <= hours for r in rs)
        end = max(r["end"] for r in rs)
        L.append(f"| {groups}{f' seed {seed}' if seed else ''} | {len(rs)} | {sum(r['done'] for r in rs)} | "
                 f"{'done' if all(r['done'] for r in rs) else f'{end:.1f} h'} | "
                 f"{'yes' if ok == len(rs) else f'{ok} of {len(rs)}' if ok else 'no'} |")
    L += [f"| August and Mamba | {len(runs(rows_b))} | {sum(r['done'] for r in runs(rows_b))} | another {wall_b:.1f} h | no |", "",
          "Setup, downloads and repeated runs are not included. Mamba (2 h each) is an estimate, not measured.", ""]
    text = "\n".join(L)
    with open(os.path.join(a.results_dir, "PROGRESS.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
