"""Regenerate the Study A gradient figures as 3-seed (42/123/777) mean +/- band."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = {"42": "grads", "123": "results_studyA/grads_s123", "777": "results_studyA/grads_s777"}
ORDER = ["inc", "enc1", "enc2", "enc3", "enc4", "dec1", "dec2", "dec3", "final"]
OUT = "StudyA-figs"
C_NO, C_SK = "#c0392b", "#2471a3"

def load(tag):
    recs = {}
    for s, d in SEEDS.items():
        with open(os.path.join(d, f"grad_{tag}.json")) as f:
            recs[s] = json.load(f)
    return recs

no, sk = load("noskip"), load("skip")

def profile_at(recs, ep_idx=0):
    """returns {group: [vals across seeds]} at the given epoch index."""
    out = {g: [] for g in ORDER}
    for s, r in recs.items():
        gn = r["epochs"][ep_idx]["grad_norms"]
        for g in ORDER:
            if g in gn:
                out[g].append(gn[g])
    return {g: v for g, v in out.items() if v}

# ---- Fig 1: gradient-vs-depth profile, 3-seed mean +/- min-max band (epoch 1) ----
pn, ps = profile_at(no), profile_at(sk)
groups = [g for g in ORDER if g in pn and g in ps]
x = np.arange(len(groups))
def stats(p):
    m = np.array([np.mean(p[g]) for g in groups])
    lo = np.array([np.min(p[g]) for g in groups]); hi = np.array([np.max(p[g]) for g in groups])
    return m, lo, hi
mn, lon, hin = stats(pn); ms, los, his = stats(ps)
plt.figure(figsize=(7, 4))
plt.fill_between(x, lon, hin, color=C_NO, alpha=.15)
plt.fill_between(x, los, his, color=C_SK, alpha=.15)
plt.semilogy(x, mn, "o-", color=C_NO, label="no-skip (plain)")
plt.semilogy(x, ms, "s-", color=C_SK, label="skip (U-Net)")
plt.xticks(x, groups, rotation=45, ha="right")
plt.axvspan(-0.5, 1.5, color="gold", alpha=.12)
plt.xlabel("layer group  (input  ->  output)"); plt.ylabel("gradient L2 norm (log)")
plt.title("Gradient reaching each layer (epoch 1, mean of 3 seeds, band = min--max)")
plt.legend(); plt.grid(alpha=.3, which="both"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig-grad-profile.png"), dpi=150); plt.close()

# ---- Fig 2: early-layer (inc) gradient vs epoch, 3-seed mean +/- band ----
def curve(recs, key, group=None):
    E = min(len(r["epochs"]) for r in recs.values())
    arr = []
    for s, r in recs.items():
        if group:
            arr.append([r["epochs"][i]["grad_norms"].get(group, np.nan) for i in range(E)])
        else:
            arr.append([r["epochs"][i][key] for i in range(E)])
    a = np.array(arr); return np.arange(1, E + 1), a.mean(0), a.min(0), a.max(0)
plt.figure(figsize=(6.5, 4))
for recs, lab, c in [(no, "no-skip", C_NO), (sk, "skip", C_SK)]:
    ep, m, lo, hi = curve(recs, None, group="inc")
    plt.fill_between(ep, lo, hi, color=c, alpha=.15)
    plt.semilogy(ep, m, color=c, label=f"{lab}: inc (first conv)")
plt.xlabel("epoch"); plt.ylabel("gradient L2 norm at first layer (log)")
plt.title("Early-layer gradient over training (3 seeds)")
plt.legend(); plt.grid(alpha=.3, which="both"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig-grad-early.png"), dpi=150); plt.close()

# ---- Fig 3: training curve, 3-seed mean +/- band ----
plt.figure(figsize=(6.5, 4))
for recs, lab, c in [(no, "no-skip (plain)", C_NO), (sk, "skip (U-Net)", C_SK)]:
    ep, m, lo, hi = curve(recs, "test_mean")
    plt.fill_between(ep, lo, hi, color=c, alpha=.15)
    plt.plot(ep, m, color=c, label=lab)
plt.xlabel("epoch"); plt.ylabel("test mean error (m)")
plt.title("Training dynamics, 60-epoch diagnostic (3 seeds)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig-training-curves.png"), dpi=150); plt.close()

# ---- print the 3-seed early-layer numbers for the report ----
print("3-seed early-layer gradient (epoch 1):")
for g in ["inc", "enc1"]:
    nvals = [no[s]["epochs"][0]["grad_norms"][g] for s in SEEDS]
    svals = [sk[s]["epochs"][0]["grad_norms"][g] for s in SEEDS]
    print(f"  {g}: no-skip {np.mean(nvals):.3f} (per-seed {[round(v,3) for v in nvals]})")
    print(f"      skip    {np.mean(svals):.4f} (per-seed {[round(v,4) for v in svals]})")
    print(f"      ratio no-skip/skip = {np.mean(nvals)/np.mean(svals):.1f}x")
print("Wrote 3 figures to", OUT)
