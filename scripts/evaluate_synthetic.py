"""
Synthetic evaluation of the trained ensembles.

Writes results/synthetic.json and figures/fig_parity.png, fig_Dsign.png, fig_sigmaD.png.

  python scripts/evaluate_synthetic.py            # all spin models
  python scripts/evaluate_synthetic.py --quick    # fewer curves, for a smoke test
"""
import argparse, json, glob, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import ndtr
from chitnet.data import SPIN_MODELS, make_dataset, T_DENSE, resample
from chitnet.model import load_member, predict
from chitnet.physics import T_GRID, chiT_dimer_tilted, add_nuisances
from chitnet.fit import multistart_fit, sign_ambiguity

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--n-fit", type=int, default=40)
a = ap.parse_args()
N = 2000 if a.quick else 10_000
NFIT = 8 if a.quick else a.n_fit
root = pathlib.Path(__file__).resolve().parents[1]
(root / "results").mkdir(exist_ok=True); (root / "figures").mkdir(exist_ok=True)


def ensemble(model):
    files = sorted(glob.glob(str(root / "models" / f"{model.replace('/', '-')}_seed*.npz")))
    return [load_member(f) for f in files]


def regime(J):
    return {"strong AF (J < -10)": J < -10, "weak AF (-10 <= J < 0)": (J >= -10) & (J < 0),
            "FM (J >= 0)": J >= 0}


out, store = {}, {}
for model in SPIN_MODELS:
    mem = ensemble(model)
    if not mem:
        print("no models for", model); continue
    rng = np.random.default_rng(2026)
    d = make_dataset(model, N, rng, return_raw=True)
    t0 = time.time()
    p = predict(mem, d["x"], d["mask"], d["logB"])
    dt = (time.time() - t0) / N
    J = d["params"]["J"]; g = d["params"]["g"]
    res = {"n_members": len(mem), "n_test": N, "ms_per_curve": 1e3 * dt}
    eJ = np.abs(p["J"]["median"] - J)
    res["J_MAE"] = float(eJ.mean()); res["J_median_AE"] = float(np.median(eJ))
    res["J_median_rel_err"] = float(np.median(eJ / np.maximum(np.abs(J), 0.5)))
    res["J_cov95"] = float(((J >= p["J"]["lo"]) & (J <= p["J"]["hi"])).mean())
    tJ = np.arcsinh(J / SPIN_MODELS[model]["J0"])
    zJ = (tJ - p["J"]["t_mean"]) / p["J"]["t_sigma"]
    res["J_cov68"] = float((np.abs(zJ) < 1).mean())
    res["g_MAE"] = float(np.abs(p["g"]["mean"] - g).mean())
    res["g_cov95"] = float((np.abs(p["g"]["mean"] - g) < 1.96 * p["g"]["sigma"]).mean())
    res["zJ_MAE"] = float(np.abs(p["zJ"]["mean"] - d["params"]["zJ"]).mean())
    res["zJ_cov95"] = float((np.abs(p["zJ"]["mean"] - d["params"]["zJ"]) < 1.96 * p["zJ"]["sigma"]).mean())
    if "E" in p:
        res["E_cov95"] = float((np.abs(p["E"]["mean"] - d["params"]["E"]) < 1.96 * p["E"]["sigma"]).mean())
    res["by_regime"] = {}
    for nm, m in regime(J).items():
        if m.sum() == 0: continue
        r = {"n": int(m.sum()), "J_median_AE": float(np.median(eJ[m])),
             "J_cov95": float(((J[m] >= p["J"]["lo"][m]) & (J[m] <= p["J"]["hi"][m])).mean()),
             "J_median_rel_err": float(np.median(eJ[m] / np.maximum(np.abs(J[m]), 0.5))),
             "g_MAE": float(np.abs(p["g"]["mean"][m] - g[m]).mean())}
        if "D" in p:
            D = d["params"]["D"]
            r["D_MAE"] = float(np.abs(p["D"]["mean"][m] - D[m]).mean())
            big = m & (np.abs(D) > 0.2 * SPIN_MODELS[model]["D"][1])
            r["D_sign_acc(|D|>20% range)"] = float(((p["D"]["p_pos"][big] > 0.5) == (D[big] > 0)).mean())
            r["median_sigma_D"] = float(np.median(p["D"]["sigma"][m]))
        res["by_regime"][nm] = r
    if "D" in p:
        D = d["params"]["D"]
        # calibration of the D mixture: probability integral transform
        res["D_sign_brier"] = float(np.mean((p["D"]["p_pos"] - (D > 0)) ** 2))
        res["E_MAE"] = float(np.abs(p["E"]["mean"] - d["params"]["E"]).mean())
        res["E_median_sigma"] = float(np.median(p["E"]["sigma"]))
    # ---------- best-practice least-squares baseline on the same inputs
    idx = rng.choice(N, NFIT, replace=False)
    fits, amb, tfit = [], 0, time.time()
    for i in idx:
        ts, ys = d["raw"][i]          # the fit receives the sampled points themselves
        mins = multistart_fit(ts, ys, model, B=10 ** d["logB"][i])
        fits.append(mins[0]); amb += sign_ambiguity(mins)
    tfit = (time.time() - tfit) / NFIT
    fJ = np.array([f["J"] for f in fits]); fg = np.array([f["g"] for f in fits])
    res["baseline"] = {"n": NFIT, "s_per_curve": tfit,
                       "fit_J_median_AE": float(np.median(np.abs(fJ - J[idx]))),
                       "nn_J_median_AE": float(np.median(eJ[idx])),
                       "fit_J_MAE": float(np.abs(fJ - J[idx]).mean()), "nn_J_MAE": float(eJ[idx].mean()),
                       "fit_g_MAE": float(np.abs(fg - g[idx]).mean()),
                       "nn_g_MAE": float(np.abs(p["g"]["mean"][idx] - g[idx]).mean()),
                       "fit_bad_J(>20%)": int((np.abs(fJ - J[idx]) > 0.2 * np.maximum(np.abs(J[idx]), 1)).sum()),
                       "nn_bad_J(>20%)": int((eJ[idx] > 0.2 * np.maximum(np.abs(J[idx]), 1)).sum())}
    if "D" in p:
        fD = np.array([f["D"] for f in fits]); Di = d["params"]["D"][idx]
        big = np.abs(Di) > 0.2 * SPIN_MODELS[model]["D"][1]
        res["baseline"].update({"fit_sign_ambiguous": int(amb),
                                "fit_D_sign_acc(|D|>20%)": float(((fD[big] > 0) == (Di[big] > 0)).mean()),
                                "nn_D_sign_acc(|D|>20%)": float(((p["D"]["p_pos"][idx][big] > 0.5) == (Di[big] > 0)).mean())})
    out[model] = res
    store[model] = (d, p)
    print(model, json.dumps({k: v for k, v in res.items() if k != "by_regime"}, indent=1), flush=True)

# ---------- out-of-model tests (S = 1): non-collinear D axes, J outside prior, heavy impurity
if "S1" in store:
    mem = ensemble("S1"); rng = np.random.default_rng(77); n = 300 if a.quick else 1500
    ood = {}
    J = rng.uniform(-40, 30, n); D = rng.uniform(-20, 20, n); g = rng.uniform(2.05, 2.3, n)
    for th in (0, 30, 60, 90):
        c = chiT_dimer_tilted(1, J, D, g, np.full(n, th), 0.1, T_DENSE)
        c = add_nuisances(c, 1, g, T_DENSE, 1e-4, 0.01, 1.0)
        x, mk = resample(c, rng, tmin=2.0, tmax=300.0)
        pp = predict(mem, x, mk, np.full(n, -1.0))
        fm = J > 0
        ood[f"tilt_{th}deg"] = {"J_median_AE": float(np.median(np.abs(pp["J"]["median"] - J))),
                                "FM_D_sign_acc": float(((pp["D"]["p_pos"][fm] > 0.5) == (D[fm] > 0)).mean()),
                                "J_cov95": float(((J >= pp["J"]["lo"]) & (J <= pp["J"]["hi"])).mean()),
                                "FM_D_MAE": float(np.abs(pp["D"]["mean"][fm] - D[fm]).mean()),
                                "FM_median_sigma_D": float(np.median(pp["D"]["sigma"][fm]))}
    from chitnet.physics import chiT_dimer
    for nm, Jv in (("J=-150 (outside prior)", -150.0), ("J=+80 (outside prior)", 80.0)):
        c = chiT_dimer(1, np.full(n, Jv), D, 0 * D, g, 0.0, 0.1, T_DENSE)
        x, mk = resample(add_nuisances(c, 1, g, T_DENSE, 1e-4, 0.01, 1.0), rng, 2.0, 300.0)
        pp = predict(mem, x, mk, np.full(n, -1.0))
        ood[nm] = {"J_median_pred": float(np.median(pp["J"]["median"])),
                   "median_95_interval": [float(np.median(pp["J"]["lo"])), float(np.median(pp["J"]["hi"]))]}
    c = chiT_dimer(1, J, D, 0 * D, g, 0.0, 0.1, T_DENSE)
    for rho in (0.05, 0.10, 0.15):
        x, mk = resample(add_nuisances(c, 1, g, T_DENSE, 1e-4, rho, 1.0), rng, 2.0, 300.0)
        pp = predict(mem, x, mk, np.full(n, -1.0))
        ood[f"impurity_{int(rho*100)}%"] = {"J_median_AE": float(np.median(np.abs(pp["J"]["median"] - J))),
                                           "J_cov95": float(((J >= pp["J"]["lo"]) & (J <= pp["J"]["hi"])).mean())}
    out["S1_out_of_model"] = ood
    print(json.dumps(ood, indent=1))

json.dump(out, open(root / "results" / "synthetic.json", "w"), indent=1)

# ---------- figures
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
models = [m for m in SPIN_MODELS if m in store]
fig, ax = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.3), constrained_layout=True)
for a_, model in zip(np.atleast_1d(ax), models):
    d, p = store[model]; J = d["params"]["J"]
    k = slice(0, 3000)
    lim = SPIN_MODELS[model]["J"]
    a_.scatter(J[k], p["J"]["median"][k], s=2, alpha=0.35, c=np.where(J[k] < 0, "#3b5bb5", "#d0582c"), lw=0, rasterized=True)
    a_.plot(lim, lim, "k--", lw=0.7)
    a_.set_xscale("symlog", linthresh=SPIN_MODELS[model]["J0"]); a_.set_yscale("symlog", linthresh=SPIN_MODELS[model]["J0"])
    a_.set_title(SPIN_MODELS[model]["label"], fontsize=9.5)
    a_.set_xlabel("true J / cm$^{-1}$"); a_.set_ylabel("predicted J / cm$^{-1}$")
fig.savefig(root / "figures" / "fig_parity.png", dpi=300)

if "S1" in store:
    d, p = store["S1"]; J, D = d["params"]["J"], d["params"]["D"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for a_, m, t in ((ax[0], J >= 2, "ferromagnetic (J ≥ 2 cm$^{-1}$)"), (ax[1], J < -10, "antiferromagnetic (J < −10 cm$^{-1}$)")):
        sc = a_.scatter(D[m], p["D"]["p_pos"][m], c=np.abs(J[m]), s=4, cmap="viridis", alpha=0.7, lw=0, rasterized=True)
        a_.axhline(0.5, color="0.5", lw=0.7, ls=":"); a_.axvline(0, color="0.5", lw=0.7, ls=":")
        a_.set_xlabel("true D / cm$^{-1}$"); a_.set_ylabel("predicted P(D > 0)"); a_.set_title(t, loc="left", fontsize=10)
        fig.colorbar(sc, ax=a_, label="|J| / cm$^{-1}$")
    fig.savefig(root / "figures" / "fig_Dsign.png", dpi=300)
    fig, ax = plt.subplots(figsize=(7, 4.3), constrained_layout=True)
    o = np.argsort(np.abs(D))
    sc = ax.scatter(J[o], p["D"]["sigma"][o], c=np.abs(D)[o], s=4, cmap="viridis", alpha=0.7, lw=0, rasterized=True)
    ax.set_xscale("symlog", linthresh=5); ax.set_xlabel("true J / cm$^{-1}$"); ax.set_ylabel("predicted σ$_D$ / cm$^{-1}$")
    ax.axhline(60 / np.sqrt(12), color="#c0392b", ls="--", lw=1.2)
    ax.text(-95, 60 / np.sqrt(12) + 0.6, "spread of D in the training set (17.3 cm$^{-1}$)", color="#c0392b", fontsize=8.5)
    fig.colorbar(sc, label="true |D| / cm$^{-1}$")
    fig.savefig(root / "figures" / "fig_sigmaD.png", dpi=300)
print("done")
