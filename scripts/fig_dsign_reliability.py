"""Reliability diagram for the predicted probability that D > 0 (ESI Fig. S3)."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = pathlib.Path(__file__).resolve().parents[1]
d = json.load(open(root / "results" / "dsign_confidence.json"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
fig, ax = plt.subplots(figsize=(4.6, 4.3), constrained_layout=True)
ax.plot([0, 1], [0, 1], "--", color="0.5", lw=1, label="perfect calibration")
for m, c, lab in (("S1", "#2a7f62", "S = 1 (Ni(II))"), ("S3/2", "#7b3fa0", "S = 3/2 (Cr(III))"), ("S5/2", "#3b5bb5", "S = 5/2 (Mn(II), Fe(III))")):
    pts = [b for b in d[m]["reliability"] if b["n"] >= 20]   # bins with fewer than 20 curves are omitted
    ax.plot([b["mean_pred"] for b in pts], [b["obs_frac"] for b in pts], "o-", color=c, ms=4, lw=1.5,
            label=f"{lab}  (Brier {d[m]['brier']:.3f})")
ax.text(0.98, 0.02, "points: mean prediction in each 0.1-wide bin;\nbins with < 20 curves omitted", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7.5, color="0.35")
ax.set_xlabel("predicted probability that D > 0"); ax.set_ylabel("observed fraction with D > 0")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.savefig(root / "figures" / "figS3_Dsign_reliability.png", dpi=300)
