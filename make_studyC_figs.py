"""Study C figures from results_studyC/studyC_summary.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("StudyC-figs", exist_ok=True)
rows = json.load(open("results_studyC/studyC_summary.json"))["rows"]
by = {r["variant"]: r for r in rows}
ORDER = ["gt_only", "kd_out_only", "gt_kd_out", "gt_at_single", "gt_at_multi", "gt_fitnet"]
LABEL = {"gt_only": "no-KD\n(baseline)", "kd_out_only": "output\n(no GT)",
         "gt_kd_out": "output+GT", "gt_at_single": "attn\n(single)",
         "gt_at_multi": "attn\n(multi)", "gt_fitnet": "FitNets\n(feature)"}
HL = "#27ae60"  # highlight fitnet
BASE = "#95a5a6"

# ---- Fig 1: degradation vs noise severity (the money figure) ----
sev = ["clean", "noise_0.1", "noise_0.2"]
xt = ["clean", r"noise $\sigma$=0.1", r"noise $\sigma$=0.2"]
x = np.arange(len(sev))
plt.figure(figsize=(7, 4.4))
for v in ORDER:
    y = [by[v][s] for s in sev]
    is_fit = (v == "gt_fitnet"); is_base = (v == "gt_only")
    plt.plot(x, y, "o-" if is_fit else "o--",
             lw=2.6 if is_fit else 1.4, ms=7 if is_fit else 5,
             color=HL if is_fit else ("#c0392b" if is_base else None),
             label=v.replace("gt_", "").replace("_", " "),
             zorder=5 if is_fit else 2)
plt.xticks(x, xt); plt.ylabel("mean localization error (m)")
plt.title("Robustness to input noise: FitNets stays flat while the rest blow up")
plt.legend(fontsize=8, ncol=2); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("StudyC-figs/fig-studyC-degradation.png", dpi=150); plt.close()

# ---- Fig 2: noise sigma=0.1 robustness bar across variants (+/- std) ----
plt.figure(figsize=(7, 4))
vals = [by[v]["noise_0.1"] for v in ORDER]
errs = [by[v]["noise_0.1_std"] for v in ORDER]
colors = [HL if v == "gt_fitnet" else BASE for v in ORDER]
bars = plt.bar(range(len(ORDER)), vals, yerr=errs, capsize=4, color=colors, edgecolor="k", linewidth=.5)
plt.axhline(by["gt_only"]["noise_0.1"], color="#c0392b", ls=":", lw=1, label="no-KD baseline")
plt.xticks(range(len(ORDER)), [LABEL[v] for v in ORDER], fontsize=8)
plt.ylabel(r"error at noise $\sigma$=0.1 (m)")
plt.title(r"Noise robustness ($\sigma$=0.1): FitNets $\approx$4.4$\times$ better than baseline")
for i, v in enumerate(vals):
    plt.text(i, v + errs[i] + 0.2, f"{v:.1f}", ha="center", fontsize=8)
plt.legend(fontsize=8); plt.grid(alpha=.3, axis="y"); plt.tight_layout()
plt.savefig("StudyC-figs/fig-studyC-robustness.png", dpi=150); plt.close()
print("wrote 2 figures to StudyC-figs/")
for v in ORDER:
    r = by[v]
    print(f"  {v:14s} n={r['n_seeds']} clean={r['clean']:.3f} n0.1={r['noise_0.1']:.3f} n0.2={r['noise_0.2']:.3f}")
