"""
Re-analysis of the digitised literature curves.

For each compound in data/experimental/metadata.csv the script
  * converts the digitised data to chiT per dimer (cm^3 K mol^-1),
  * predicts J, D, E, g, zJ' with the network ensemble,
  * runs the best-practice multistart least-squares fit on the same points,
  * compares both with the published fit and, where available, with D measured
    independently (EPR, INS, FIRMS).
Writes results/real_data.csv, results/real_data_summary.json and figures/fig_real_*.png.
"""
import csv, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import nnls
from chitnet import api
from chitnet.data import METAL_TO_MODEL, SPIN_MODELS
from chitnet.expdata import to_chiT_per_dimer, J_to_minus2J
from chitnet.fit import multistart_fit, sign_ambiguity
from chitnet.physics import chiT_dimer, curie_dimer

root = pathlib.Path(__file__).resolve().parents[1]
exp = root / "data" / "experimental"
(root / "results").mkdir(exist_ok=True); (root / "figures").mkdir(exist_ok=True)


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


rows = list(csv.DictReader(open(exp / "metadata.csv", encoding="utf-8")))
results, curves = [], {}
for r in rows:
    if r.get("use", "1") == "0":
        continue
    d = np.genfromtxt(exp / f"{r['id']}.csv", delimiter=",", names=True)
    T, y = d["T"], d[d.dtype.names[1]]
    chiT = to_chiT_per_dimer(T, y, r["quantity"], r["per"], r.get("units", "cgs") or "cgs")
    o = np.argsort(T); T, chiT = T[o], chiT[o]
    model = METAL_TO_MODEL[r["metal"]]
    B = fnum(r["field_T"]); B = 0.1 if np.isnan(B) else B
    t0 = time.perf_counter()
    nn = api.predict_curve(T, chiT, model=model, field=B)
    t1 = time.perf_counter()
    mins = multistart_fit(T, chiT, model, B=B)
    t2 = time.perf_counter()
    best = mins[0]
    Jpub = J_to_minus2J(fnum(r["J_pub"]), r["convention"], r.get("J_unit", "cm-1") or "cm-1")
    out = dict(id=r["id"], metal=r["metal"], model=model, compound=r["compound"], doi=r["doi"],
               n_points=len(T), Tmin=T.min(), Tmax=T.max(),
               J_pub=Jpub, J_nn=nn["J"]["median"], J_lo=nn["J"]["lo"], J_hi=nn["J"]["hi"],
               J_fit=best["J"], g_pub=fnum(r["g_pub"]), g_fixed=r.get("g_fixed", ""),
               g_nn=nn["g"]["mean"], g_sig=nn["g"]["sigma"], g_fit=best["g"],
               zJ_nn=nn["zJ"]["mean"], zJ_sig=nn["zJ"]["sigma"], J_in_prior=nn["J_in_prior"],
               t_nn=t1 - t0, t_fit=t2 - t1)
    out["J_fit_in_95"] = bool(min(nn["J"]["lo"], nn["J"]["hi"]) <= best["J"] <= max(nn["J"]["lo"], nn["J"]["hi"]))
    out["J_pub_in_95"] = bool(min(nn["J"]["lo"], nn["J"]["hi"]) <= Jpub <= max(nn["J"]["lo"], nn["J"]["hi"]))
    if "D" in nn:
        out.update(D_pub=fnum(r["D_pub"]), D_indep=fnum(r.get("D_indep")), D_method=r.get("D_method", ""),
                   D_nn=nn["D"]["mean"], D_sig=nn["D"]["sigma"], p_pos=nn["D"]["p_pos"],
                   D_pos_mode=nn["D"]["pos_mode"], D_neg_mode=nn["D"]["neg_mode"], w_pos=nn["D"]["w_pos"],
                   E_nn=nn["E"]["mean"], D_fit=best["D"], fit_sign_ambiguous=sign_ambiguity(mins),
                   n_fit_minima=len(mins))
    # curve from the network's J, D, E, g, zJ' with TIP, impurity and scale refitted linearly
    s = SPIN_MODELS[model]["s"]
    base = chiT_dimer(s, nn["J"]["median"], nn.get("D", {}).get("mean", 0.0), nn.get("E", {}).get("mean", 0.0),
                      nn["g"]["mean"], nn["zJ"]["mean"], B, T)[0]
    A = np.stack([base, np.full_like(T, curie_dimer(nn["g"]["mean"], s)), T, -T], 1)
    coef, _ = nnls(A / np.maximum(chiT, 0.02 * chiT.max())[:, None], chiT / np.maximum(chiT, 0.02 * chiT.max()))
    recon = A @ coef
    out["recon_rel_rms"] = float(np.sqrt(np.mean(((recon - chiT) / np.maximum(chiT, 0.02 * chiT.max())) ** 2)))
    results.append(out)
    curves[r["id"]] = (T, chiT, recon, out)
    print(f"{r['id']:10s} {r['metal']}  J_pub {Jpub:+8.2f}  J_nn {out['J_nn']:+8.2f} [{out['J_lo']:+.2f}, {out['J_hi']:+.2f}]"
          f"  J_fit {best['J']:+8.2f}" + (f"  D_pub {out['D_pub']:+.2f} D_indep {out['D_indep']:+.2f}  P(D>0) {out['p_pos']:.2f}"
                                          if "D" in nn else ""), flush=True)

keys = sorted({k for r in results for k in r})
with open(root / "results" / "real_data.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(results)

# ---------------- summary statistics
R = results
Jp, Jn, Jf = (np.array([r[k] for r in R]) for k in ("J_pub", "J_nn", "J_fit"))
summ = {"n_compounds": len(R), "n_papers": len({r["doi"] for r in R}),
        "by_metal": {m: sum(r["metal"] == m for r in R) for m in sorted({r["metal"] for r in R})},
        "J_pub_inside_nn_95": int(sum(r["J_pub_in_95"] for r in R)),
        "median_abs_dev_nn_vs_pub": float(np.median(np.abs(Jn - Jp))),
        "median_rel_dev_nn_vs_pub": float(np.median(np.abs(Jn - Jp) / np.maximum(np.abs(Jp), 0.5))),
        "median_abs_dev_fit_vs_pub": float(np.median(np.abs(Jf - Jp))),
        "median_rel_dev_fit_vs_pub": float(np.median(np.abs(Jf - Jp) / np.maximum(np.abs(Jp), 0.5))),
        "median_rel_dev_nn_vs_fit": float(np.median(np.abs(Jn - Jf) / np.maximum(np.abs(Jf), 0.5))),
        "J_fit_inside_nn_95": int(sum(r["J_fit_in_95"] for r in R)),
        "t_nn_total_s": float(sum(r["t_nn"] for r in R)), "t_fit_total_s": float(sum(r["t_fit"] for r in R)),
        "sign_of_J_agrees_nn": int(np.sum(np.sign(Jn) == np.sign(Jp))),
        "median_recon_rel_rms": float(np.median([r["recon_rel_rms"] for r in R]))}
gfree = [r for r in R if r["g_fixed"] not in ("1", "yes", "True") and not np.isnan(r["g_pub"])]
if gfree:
    summ["g_free_n"] = len(gfree)
    summ["g_median_abs_dev"] = float(np.median([abs(r["g_nn"] - r["g_pub"]) for r in gfree]))
Dind = [r for r in R if "D_indep" in r and not np.isnan(r["D_indep"])]
summ["D_independent"] = [{k: r[k] for k in ("id", "J_pub", "D_indep", "D_method", "D_pub", "D_nn", "D_sig", "p_pos",
                                            "D_fit", "fit_sign_ambiguous")} for r in Dind]
json.dump(summ, open(root / "results" / "real_data_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in summ.items() if k != "D_independent"}, indent=1))

# ---------------- figures
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
col = {"Cu": "#b5651d", "Ni": "#2a7f62", "Cr": "#7b3fa0", "Mn": "#c0392b", "Fe": "#3b5bb5"}
import subprocess
subprocess.run([sys.executable, str(root / "scripts" / "fig_real_J.py")], check=True)   # Fig. 5 from results/real_data.csv

ids = list(curves)
nc = 6; nr = int(np.ceil(len(ids) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.15 * nr), constrained_layout=True, squeeze=False)
for a_, k in zip(axs.flat, ids):
    T, c, rec, r = curves[k]
    a_.plot(T, c, "o", ms=2.5, color="0.45")
    a_.plot(T, rec, "-", color=col[r["metal"]], lw=1.4)
    a_.set_xscale("log")
    a_.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 10, 100]))
    a_.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["1", "10", "100"]))
    a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    met, auth, num = r["id"].split("_")
    name = f"{met}, {auth[:-4].capitalize()} {auth[-4:]} ({num})"
    a_.set_title(f"{name}\nJ$_{{NN}}$ = {r['J_nn']:+.3g}, published {r['J_pub']:+.3g}".replace("-", "\u2212"), fontsize=7.5)
    a_.tick_params(labelsize=7)
for a_ in list(axs.flat)[len(ids):]:
    a_.axis("off")
fig.supxlabel("T / K", fontsize=9); fig.supylabel("χT / cm$^3$ K mol$^{-1}$", fontsize=9)
fig.savefig(root / "figures" / "fig_real_curves.png", dpi=250)
print("done")
