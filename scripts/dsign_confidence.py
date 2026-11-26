"""Confidence and calibration of the predicted probability that D > 0, and the effect of the
lowest measured temperature on sigma_D (Sections 3.3-3.4, Fig. S3). Writes
results/dsign_confidence.json."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from chitnet.data import make_dataset, SPIN_MODELS
from chitnet.api import load_ensemble
from chitnet.model import predict
from chitnet.physics import T_GRID

root = pathlib.Path(__file__).resolve().parents[1]
out = {}
for model in ("S1", "S3/2", "S5/2"):
    d = make_dataset(model, 10000, np.random.default_rng(2026))
    p = predict(load_ensemble(model), d["x"], d["mask"], d["logB"])
    J, D, P, sD = d["params"]["J"], d["params"]["D"], p["D"]["p_pos"], p["D"]["sigma"]
    conf = (P > 0.9) | (P < 0.1)
    acc = (P > 0.5) == (D > 0)
    r = {}
    for nm, m in (("all", np.ones_like(J, bool)), ("FM_J>=2", J >= 2), ("strong_AF_J<-10", J < -10)):
        r[nm] = {"n": int(m.sum()), "decisive_frac": float(conf[m].mean()),
                 "acc_when_decisive": float(acc[m & conf].mean()) if (m & conf).any() else None,
                 "n_decisive": int((m & conf).sum())}
    r["brier"] = float(np.mean((P - (D > 0)) ** 2))
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(P, bins) - 1, 0, 9)
    r["reliability"] = [{"mean_pred": float(P[idx == i].mean()) if (idx == i).any() else None,
                         "obs_frac": float((D > 0)[idx == i].mean()) if (idx == i).any() else None,
                         "n": int((idx == i).sum())} for i in range(10)]
    dprior = SPIN_MODELS[model]["D"]; spread = (dprior[1] - dprior[0]) / np.sqrt(12)
    r["prior_spread_D"] = float(spread)
    r["frac_sigmaD_above_prior_spread"] = float((sD > spread).mean())
    r["max_sigmaD"] = float(sD.max())
    fm = J >= 2
    # median P(D>0) against true D for FM dimers
    edges = np.linspace(dprior[0], dprior[1], 13)
    r["FM_median_ppos_by_D"] = [{"D_mid": float(0.5 * (a + b)), "median_ppos": float(np.median(P[fm & (D >= a) & (D < b)]))}
                                for a, b in zip(edges[:-1], edges[1:]) if (fm & (D >= a) & (D < b)).sum() > 20]
    # lowest measured temperature: first unmasked grid point
    tmin = T_GRID[np.argmax(d["mask"] > 0, axis=1)]
    r["FM_by_Tmin"] = []
    for a, b in ((0, 2.5), (2.5, 5.0), (5.0, 11.0)):
        m = fm & (tmin >= a) & (tmin < b)
        r["FM_by_Tmin"].append({"Tmin_range": [a, b], "n": int(m.sum()), "median_sigmaD": float(np.median(sD[m])),
                                "decisive_frac": float(conf[m].mean())})
    # sigma_D spread by |D| for FM
    r["FM_sigmaD_p10_p90_by_absD"] = []
    for a, b in ((0, 0.1), (0.1, 0.5), (0.5, 1.01)):
        m = fm & (np.abs(D) >= a * dprior[1]) & (np.abs(D) < b * dprior[1])
        r["FM_sigmaD_p10_p90_by_absD"].append({"absD_frac_range": [a, b], "p10": float(np.percentile(sD[m], 10)),
                                               "median": float(np.median(sD[m])), "p90": float(np.percentile(sD[m], 90))})
    out[model] = r
    print(model, json.dumps({k: v for k, v in r.items() if k not in ("reliability", "FM_median_ppos_by_D")}), flush=True)
json.dump(out, open(root / "results" / "dsign_confidence.json", "w"), indent=1)
