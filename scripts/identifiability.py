"""
How much information does a powder chiT(T) curve (1.8-300 K, 0.1 T) carry about D, the
sign of D and J, for each spin model?  Writes results/identifiability.json and
figures/fig_identifiability.png.

For each (J, |D|) the largest change in chiT over the temperature range is computed when
D is switched on and when its sign is reversed, expressed as a fraction of the Curie
constant of the uncoupled dimer. One per cent of that constant is about what careful
measurements (or digitised figures) can resolve once noise, TIP and impurity are allowed for.
For J, the same measure is computed for a 5 % change in J.
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from chitnet.physics import chiT_dimer, curie_dimer
from chitnet.data import SPIN_MODELS

root = pathlib.Path(__file__).resolve().parents[1]
T = np.geomspace(1.8, 300, 120)
g = 2.0
LEVEL = 0.01
out = {}
maps = {}
for model in ("S1", "S3/2", "S5/2"):
    m = SPIN_MODELS[model]; s = m["s"]; J0 = m["J0"]
    Js = J0 * np.sinh(np.linspace(np.arcsinh(m["J"][0] / J0), np.arcsinh(m["J"][1] / J0), 121))
    Ds = np.linspace(0.02 * m["D"][1], m["D"][1], 50)
    JJ, DD = np.meshgrid(Js, Ds)
    j, d = JJ.ravel(), DD.ravel()
    C = curie_dimer(g, s)
    cp = chiT_dimer(s, j, d, 0 * d, g, 0.0, 0.1, T)
    cm = chiT_dimer(s, j, -d, 0 * d, g, 0.0, 0.1, T)
    c0 = chiT_dimer(s, j, 0 * d, 0 * d, g, 0.0, 0.1, T)
    mag = (np.maximum(np.abs(cp - c0), np.abs(cm - c0)).max(1) / C).reshape(JJ.shape)
    sgn = (np.abs(cp - cm).max(1) / C).reshape(JJ.shape)
    maps[model] = (Js, Ds, mag, sgn)
    # J above which (for each |D|) D becomes visible; summarise at half the D range
    k = np.argmin(np.abs(Ds - 0.5 * m["D"][1]))
    vis = Js[mag[k] > LEVEL]; svis = Js[sgn[k] > LEVEL]
    out[model] = {"D_half_range": float(Ds[k]),
                  "D_visible_for_J_above": float(vis.min()) if len(vis) else None,
                  "D_sign_visible_for_J_above": float(svis.min()) if len(svis) else None,
                  "max_mag_fraction_at_Dmax_Jmin": float(mag[-1, 0]),
                  "fraction_of_prior_box_with_D_visible": float((mag > LEVEL).mean()),
                  "fraction_of_prior_box_with_sign_visible": float((sgn > LEVEL).mean())}

# J sensitivity: change in chiT for a 5 % change in J, all spins, D = 0
Jcurves = {}
for model in ("S1/2", "S1", "S3/2", "S5/2"):
    m = SPIN_MODELS[model]; s = m["s"]
    Ja = -np.geomspace(0.3, 600, 160)[::-1]
    Jf = np.geomspace(0.3, 200, 120)
    Jall = np.concatenate([Ja, Jf])
    C = curie_dimer(g, s)
    a = chiT_dimer(s, Jall, 0, 0, g, 0.0, 0.1, T)
    b = chiT_dimer(s, Jall * 1.05, 0, 0, g, 0.0, 0.1, T)
    sens = np.abs(a - b).max(1) / C
    Jcurves[model] = (Jall, sens)
    strong = Ja < -5.0
    lost = Ja[strong][sens[:len(Ja)][strong] < LEVEL]
    # strongly AF couplings beyond this value change chiT by less than LEVEL for a 5 % change in J
    out.setdefault(model, {})["J_5pct_lost_below"] = float(lost.max()) if len(lost) else None
json.dump(out, open(root / "results" / "identifiability.json", "w"), indent=1)
print(json.dumps(out, indent=1))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig = plt.figure(figsize=(11, 8.2), constrained_layout=True)
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.9])
norm = LogNorm(1e-4, 1)
labels = iter("abcdefg")
for col, model in enumerate(("S1", "S3/2", "S5/2")):
    Js, Ds, mag, sgn = maps[model]
    for row, (Z, what) in enumerate(((mag, "D switched on"), (sgn, "sign of D reversed"))):
        ax = fig.add_subplot(gs[row, col])
        im = ax.pcolormesh(Js, Ds, np.clip(Z, 1e-4, 1), norm=norm, cmap="magma", shading="auto", rasterized=True)
        ax.contour(Js, Ds, Z, levels=[LEVEL], colors="#7fe3ff", linewidths=1.8)
        ax.set_xscale("symlog", linthresh=SPIN_MODELS[model]["J0"])
        lo_, hi_ = SPIN_MODELS[model]["J"]
        tk = [t for t in (-100, -30, -10, -3, 0, 3, 10, 30) if lo_ <= t <= hi_]
        ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.minorticks_off()
        ax.axvline(0, color="white", lw=0.7, ls="--", alpha=0.7)
        ax.set_title(f"{SPIN_MODELS[model]['label']}: {what}", fontsize=9, loc="left")
        ax.text(-0.13, 1.04, next(labels), transform=ax.transAxes, fontweight="bold", fontsize=11)
        if col == 0: ax.set_ylabel("|D| / cm$^{-1}$")
        ax.set_xlabel("J / cm$^{-1}$ (−2J convention)")
cb = fig.colorbar(im, ax=fig.axes, location="right", shrink=0.6, pad=0.01)
cb.set_label("largest change in χT / Curie constant")
ax = fig.add_subplot(gs[2, :])
colors = {"S1/2": "#b5651d", "S1": "#2a7f62", "S3/2": "#7b3fa0", "S5/2": "#3b5bb5"}
for model, (Jall, sens) in Jcurves.items():
    neg = Jall < 0
    ax.plot(Jall[neg], sens[neg], color=colors[model], lw=1.8, label=SPIN_MODELS[model]["label"])
    ax.plot(Jall[~neg], sens[~neg], color=colors[model], lw=1.8)
ax.axhline(LEVEL, color="0.4", ls="--", lw=1)
ax.text(0.5, 0.93, "dashed line: ≈ resolution of a careful measurement (1 % of the Curie constant)", transform=ax.transAxes,
        ha="center", fontsize=8, color="0.3")
ax.axvspan(-0.3, 0.3, color="0.92", lw=0)
ax.set_xscale("symlog", linthresh=0.3); ax.set_yscale("log"); ax.set_ylim(1e-5, 1)
tk = [-500, -100, -10, -1, 0, 1, 10, 100]
ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.minorticks_off()
ax.set_xlabel("J / cm$^{-1}$ (−2J convention)"); ax.set_ylabel("change in χT for a 5 % change in J\n/ Curie constant")
ax.text(-0.04, 1.04, next(labels), transform=ax.transAxes, fontweight="bold", fontsize=11)
ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.savefig(root / "figures" / "fig_identifiability.png", dpi=300)
print("done")
