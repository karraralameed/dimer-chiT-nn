"""
Best-practice least-squares fitting, used as the baseline.

Following common practice (and Reviewer 3's description of it), the fit uses the
minimal model (J, g, zJ', and D for S >= 1; no E), adds TIP and a Curie impurity within
the same ranges as the networks' training data, and is
started from several J values in both D wells (+D and -D). All distinct minima are
kept, so that a user can see when a +D and a -D solution fit the data almost equally
well.
"""
import numpy as np
from scipy.optimize import least_squares
from .physics import chiT_dimer, add_nuisances
from .data import SPIN_MODELS


def _model_curve(p, s, T, B, with_d):
    J, g, zJ, tip, rho = p[0], p[1], p[2], p[-2] * 1e-4, p[-1]
    D = p[3] if with_d else 0.0
    c = chiT_dimer(s, J, D, 0.0, g, zJ, B, T)
    return add_nuisances(c, s, g, T, tip, rho)[0]


def multistart_fit(T, chiT, model, B=0.1, J_starts=None, D_starts=None, rel_weight=True):
    """Fit one curve. Returns a list of minima sorted by cost (best first).

    Each minimum: dict(J, D, g, tip, rho, cost, sign) where sign = +1/-1/0 for D.
    """
    m = SPIN_MODELS[model]
    s, with_d = m["s"], m["D"] is not None
    T, chiT = np.asarray(T, float), np.asarray(chiT, float)
    w = 1.0 / np.maximum(np.abs(chiT), 0.02 * np.abs(chiT).max()) if rel_weight else np.ones_like(chiT)
    if J_starts is None:
        J_starts = m["J0"] * np.sinh(np.linspace(np.arcsinh(m["J"][0] / m["J0"]),
                                                 np.arcsinh(m["J"][1] / m["J0"]), 5))
    if with_d and D_starts is None:
        dmax = m["D"][1]
        D_starts = [0.15 * dmax, 0.4 * dmax, -0.15 * dmax, -0.4 * dmax]
    # same physically sensible ranges as the networks' training data (g, zJ', D, TIP,
    # impurity); J is allowed 50 % beyond the training range
    lo = [m["J"][0] * 1.5, m["g"][0], m["zJ"][0]]
    hi = [m["J"][1] * 1.5, m["g"][1], m["zJ"][1]]
    if with_d:
        lo.append(m["D"][0]); hi.append(m["D"][1])
    lo += [-4.0, 0.0]; hi += [8.0, 0.05]
    g0 = float(np.mean(m["g"]))
    sols = []
    for J0 in J_starts:
        for D0 in (D_starts if with_d else [None]):
            x0 = [J0, g0, 0.0] + ([D0] if with_d else []) + [1.0, 0.01]
            x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r = least_squares(lambda p: (_model_curve(p, s, T, B, with_d) - chiT) * w,
                                  x0, bounds=(lo, hi), x_scale="jac", max_nfev=400)
            except Exception:
                continue
            p = r.x
            sols.append(dict(J=p[0], g=p[1], zJ=p[2], D=p[3] if with_d else 0.0, tip=p[-2] * 1e-4,
                             rho=p[-1], cost=2 * r.cost))
    sols.sort(key=lambda d: d["cost"])
    uniq = []
    for d in sols:                       # merge starts that reached the same minimum
        if not any(abs(d["J"] - u["J"]) < 0.02 * max(1, abs(u["J"])) and abs(d["D"] - u["D"]) < 0.1
                   and abs(d["g"] - u["g"]) < 0.005 for u in uniq):
            uniq.append(d)
    for d in uniq:
        d["sign"] = int(np.sign(round(d["D"], 2)))
    return uniq


def sign_ambiguity(minima, ratio=1.05):
    """True if the best +D and best -D minima differ in cost by less than `ratio`."""
    pos = [m for m in minima if m["sign"] > 0]
    neg = [m for m in minima if m["sign"] < 0]
    if not pos or not neg:
        return False
    a, b = sorted([pos[0]["cost"], neg[0]["cost"]])
    return b <= ratio * max(a, 1e-30)
