"""ESI Fig. S1: validation loss during training for the 12 ensemble members, read from logs/train_*.log."""
import pathlib, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
models = [("S1-2", "$S$ = 1/2"), ("S1", "$S$ = 1"), ("S3-2", "$S$ = 3/2"), ("S5-2", "$S$ = 5/2")]
cols = ["#3b5bb5", "#d0582c", "#2a7f62"]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.8), constrained_layout=True)
for ax, (m, title) in zip(axs, models):
    for seed, c in zip(range(3), cols):
        f = root / "logs" / f"train_{m}_seed{seed}.log"
        if not f.exists():
            continue
        ep, nll = zip(*[(int(a), float(b)) for a, b in re.findall(r"epoch\s+(\d+)\s+val NLL\s+(-?[\d.]+)", f.read_text())])
        ax.plot(ep, nll, "o-", ms=3, lw=1.2, color=c, label=f"seed {seed}")
    ax.set_title(title); ax.set_xlabel("epoch")
axs[0].set_ylabel("validation loss (negative log-likelihood)")
axs[0].legend(frameon=False, fontsize=8)
fig.savefig(root / "figures" / "figS1_training.png", dpi=300)
print("done")
