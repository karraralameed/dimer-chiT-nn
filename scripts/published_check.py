"""
How well do the published parameters reproduce each digitised curve within the networks' Hamiltonian?

For every curve in results/real_data.csv the published J (converted to the -2J convention), the published
D (or the independently measured D, or zero) and the published g (or 2.00) are inserted into the simulator
of Section 2.1 with E = zJ' = 0, and TIP, an impurity and the overall scale are refitted linearly exactly as
for the network reconstruction in scripts/real_data.py. A published parameter set that reproduces the curve
as well as the network's indicates that the data allow both (a genuine ambiguity); one that does not
indicates that the published analysis used terms outside this Hamiltonian (biquadratic or anisotropic
exchange, inequivalent ions) or a different treatment of the data.
Writes results/published_check.json.
"""
import csv, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import nnls
from chitnet.data import SPIN_MODELS
from chitnet.expdata import to_chiT_per_dimer
from chitnet.physics import chiT_dimer, curie_dimer

root = pathlib.Path(__file__).resolve().parents[1]
meta = {r["id"]: r for r in csv.DictReader(open(root / "data/experimental/metadata.csv", encoding="utf-8"))}
res = list(csv.DictReader(open(root / "results/real_data.csv", encoding="utf-8")))


def num(s, default=np.nan):
    try:
        v = float(s)
        return default if np.isnan(v) else v
    except (TypeError, ValueError):
        return default


out = {}
for r in res:
    m = meta[r["id"]]
    d = np.genfromtxt(root / f"data/experimental/{r['id']}.csv", delimiter=",", names=True)
    T, y = d["T"], d[d.dtype.names[1]]
    c = to_chiT_per_dimer(T, y, m["quantity"], m["per"], m.get("units") or "cgs")
    o = np.argsort(T); T, c = T[o], c[o]
    s = SPIN_MODELS[r["model"]]["s"]
    D = num(m["D_pub"], num(m.get("D_indep"), 0.0)) if s >= 1 else 0.0
    g = num(m["g_pub"], 2.0)
    base = chiT_dimer(s, float(r["J_pub"]), D, 0.0, g, 0.0, num(m["field_T"], 0.1), T)[0]
    A = np.stack([base, np.full_like(T, curie_dimer(g, s)), T, -T], 1)
    w = np.maximum(c, 0.02 * c.max())
    coef, _ = nnls(A / w[:, None], c / w)
    rms = float(np.sqrt(np.mean(((A @ coef - c) / w) ** 2)))
    out[r["id"]] = dict(published_rms=rms, network_rms=float(r["recon_rel_rms"]), J_pub=float(r["J_pub"]), D_used=D, g_used=g)
    print(f"{r['id']:22s} published {rms:.3f}   network {float(r['recon_rel_rms']):.3f}")
pub = np.array([v["published_rms"] for v in out.values()]); net = np.array([v["network_rms"] for v in out.values()])
summary = dict(median_published_rms=float(np.median(pub)), median_network_rms=float(np.median(net)),
               n_published_within_1p5x_network=int(np.sum(pub <= 1.5 * net + 0.005)), n=len(pub))
print(summary)
json.dump(dict(curves=out, summary=summary), open(root / "results/published_check.json", "w"), indent=1)
