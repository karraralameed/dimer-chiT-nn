"""Fig. 5: network J against published J for the literature curves, from results/real_data.csv."""
import csv, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = pathlib.Path(__file__).resolve().parents[1]
R = list(csv.DictReader(open(root / "results" / "real_data.csv", encoding="utf-8")))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
col = {"Cu": "#b5651d", "Ni": "#2a7f62", "Cr": "#7b3fa0", "Mn": "#c0392b", "Fe": "#3b5bb5"}
fig, ax = plt.subplots(figsize=(5.6, 5.0), constrained_layout=True)
for r in R:
    Jn, lo, hi = float(r["J_nn"]), *sorted([float(r["J_lo"]), float(r["J_hi"])])
    ax.errorbar(float(r["J_pub"]), Jn, yerr=[[max(Jn - lo, 0)], [max(hi - Jn, 0)]], fmt="o", ms=5,
                color=col[r["metal"]], mec="white", mew=0.6, elinewidth=1, capsize=2)
lim = [-300, 150]
ax.plot(lim, lim, "k--", lw=0.8)
ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
ticks = [-100, -10, -1, 0, 1, 10, 100]
lab = [f"{t:g}".replace("-", "−") for t in ticks]
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(matplotlib.ticker.FixedFormatter(lab))
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("published $J$ / cm$^{-1}$ (−2$J$ convention)"); ax.set_ylabel("network $J$ / cm$^{-1}$ (95% interval)")
for m, c in col.items():
    if any(r["metal"] == m for r in R):
        ax.plot([], [], "o", color=c, label=m)
ax.legend(frameon=False, loc="upper left")
fig.savefig(root / "figures" / "fig_real_J.png", dpi=300)
print("done")
