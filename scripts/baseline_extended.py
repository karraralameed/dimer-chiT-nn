"""Networks against best-practice multistart fits on a larger sample (150 curves per spin
model, same test-set generator and seed as evaluate_synthetic.py). Writes results/baseline.json."""
import json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from chitnet.data import SPIN_MODELS, make_dataset
from chitnet.api import load_ensemble
from chitnet.model import predict
from chitnet.physics import T_GRID
from chitnet.fit import multistart_fit, sign_ambiguity

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
ONLY = sys.argv[2] if len(sys.argv) > 2 else None      # optional: one spin model (to run models in parallel)
root = pathlib.Path(__file__).resolve().parents[1]
res_file = root / "results" / "baseline.json"
out = json.load(open(res_file)) if ONLY and res_file.exists() else {}
for model in SPIN_MODELS:
    if ONLY and model != ONLY:
        continue
    rng = np.random.default_rng(31)
    d = make_dataset(model, N, rng, return_raw=True)
    p = predict(load_ensemble(model), d["x"], d["mask"], d["logB"])
    J, g = d["params"]["J"], d["params"]["g"]
    fits, amb, t0 = [], [], time.time()
    for i in range(N):
        ts, ys = d["raw"][i]          # the fit receives the sampled points themselves
        mins = multistart_fit(ts, ys, model, B=10 ** d["logB"][i])
        fits.append(mins[0]); amb.append(sign_ambiguity(mins))
    fJ = np.array([f["J"] for f in fits]); fg = np.array([f["g"] for f in fits]); amb = np.array(amb)
    eJn, eJf = np.abs(p["J"]["median"] - J), np.abs(fJ - J)
    bad = lambda e: int((e > 0.2 * np.maximum(np.abs(J), 1)).sum())
    r = {"n": N, "fit_s_per_curve": (time.time() - t0) / N,
         "J_median_AE_fit": float(np.median(eJf)), "J_median_AE_nn": float(np.median(eJn)),
         "J_median_rel_fit": float(np.median(eJf / np.maximum(np.abs(J), 0.5))),
         "J_median_rel_nn": float(np.median(eJn / np.maximum(np.abs(J), 0.5))),
         "J_bad20_fit": bad(eJf), "J_bad20_nn": bad(eJn),
         "nn_better_J_fraction": float((eJn < eJf).mean()),
         "median_AE_ratio_fit_over_nn_CI95": [float(v) for v in np.percentile(
             [np.median(eJf[k]) / np.median(eJn[k]) for k in
              np.random.default_rng(0).integers(0, N, (2000, N))], [2.5, 97.5])],
         "g_MAE_fit": float(np.abs(fg - g).mean()), "g_MAE_nn": float(np.abs(p["g"]["mean"] - g).mean()),
         "nn_J_cov95": float(((J >= p["J"]["lo"]) & (J <= p["J"]["hi"])).mean())}
    if SPIN_MODELS[model]["D"] is not None:
        D = d["params"]["D"]; fD = np.array([f["D"] for f in fits]); P = p["D"]["p_pos"]
        big = np.abs(D) > 0.2 * SPIN_MODELS[model]["D"][1]
        conf = (P > 0.9) | (P < 0.1)
        r["fit_sign_ambiguous"] = int(amb.sum())
        for nm, m in (("FM", J >= 0), ("AF", J < 0)):
            s = m & big
            r[f"{nm}_n_bigD"] = int(s.sum())
            r[f"{nm}_sign_acc_fit"] = float(((fD[s] > 0) == (D[s] > 0)).mean()) if s.any() else None
            r[f"{nm}_sign_acc_nn"] = float(((P[s] > 0.5) == (D[s] > 0)).mean()) if s.any() else None
            r[f"{nm}_nn_confident_frac"] = float(conf[s].mean()) if s.any() else None
            r[f"{nm}_nn_acc_when_confident"] = float(((P[s & conf] > 0.5) == (D[s & conf] > 0)).mean()) if (s & conf).any() else None
            r[f"{nm}_fit_acc_when_not_ambiguous"] = float(((fD[s & ~amb] > 0) == (D[s & ~amb] > 0)).mean()) if (s & ~amb).any() else None
            r[f"{nm}_fit_not_ambiguous_frac"] = float((~amb[s]).mean()) if s.any() else None
    out[model] = r
    print(model, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    if ONLY:                       # merge with whatever another process has written meanwhile
        cur = json.load(open(res_file)) if res_file.exists() else {}
        cur[model] = r; out = cur
    json.dump(out, open(res_file, "w"), indent=1)
print("done")
