"""
Priors, synthetic training data and input featurisation.

Each spin model covers the homodinuclear, spin-only dimers of one local spin S.
Synthetic curves are generated the way real data reach the network: the exact powder
chiT is computed, experimental nuisances are added, the curve is sampled at a random
set of temperatures between a random Tmin and Tmax (as in a measurement or a digitised
figure), noise is added, and the points are interpolated onto the fixed input grid,
with a mask marking grid points outside the measured range.
"""
import numpy as np
from .physics import T_GRID, chiT_dimer, add_nuisances, curie_dimer

# J ranges in the -2J convention (cm^-1); J is sampled uniformly in asinh(J / J0)
SPIN_MODELS = {
    "S1/2": dict(s=0.5, label="S = 1/2 (e.g. Cu(II))", J=(-400.0, 100.0), J0=10.0,
                 D=None, g=(1.98, 2.35), zJ=(-1.0, 0.3)),
    "S1": dict(s=1.0, label="S = 1 (e.g. Ni(II))", J=(-100.0, 50.0), J0=5.0,
               D=(-30.0, 30.0), g=(1.95, 2.35), zJ=(-0.5, 0.2)),
    "S3/2": dict(s=1.5, label="S = 3/2 (e.g. Cr(III))", J=(-60.0, 20.0), J0=3.0,
                 D=(-3.0, 3.0), g=(1.94, 2.02), zJ=(-0.2, 0.1)),
    "S5/2": dict(s=2.5, label="S = 5/2 (e.g. Mn(II), Fe(III))", J=(-80.0, 10.0), J0=2.0,
                 D=(-5.0, 5.0), g=(1.97, 2.03), zJ=(-0.1, 0.05)),
}
METAL_TO_MODEL = {"Cu": "S1/2", "Ni": "S1", "Cr": "S3/2", "Mn": "S5/2", "Fe": "S5/2"}

T_DENSE = np.geomspace(1.8, 300.0, 200)


def target_names(model):
    return ["J", "g", "zJ"] if SPIN_MODELS[model]["D"] is None else ["J", "D", "E", "g", "zJ"]


def sample_parameters(model, n, rng):
    m = SPIN_MODELS[model]
    J0 = m["J0"]
    t = rng.uniform(np.arcsinh(m["J"][0] / J0), np.arcsinh(m["J"][1] / J0), n)
    p = {"J": J0 * np.sinh(t), "g": rng.uniform(*m["g"], n)}
    if m["D"] is None:
        p["D"] = np.zeros(n)
        p["E"] = np.zeros(n)
    else:
        p["D"] = rng.uniform(*m["D"], n)
        lam = np.where(rng.random(n) < 0.35, 0.0, rng.uniform(0, 1 / 3, n))
        p["E"] = lam * np.abs(p["D"])
    p["zJ"] = np.where(rng.random(n) < 0.4, 0.0, rng.uniform(*m["zJ"], n))
    return p


def sample_conditions(n, rng):
    """Measuring field and experimental nuisances."""
    return dict(
        B=10 ** rng.uniform(np.log10(0.05), np.log10(1.0), n),
        tip=rng.uniform(-4e-4, 8e-4, n),          # TIP or diamagnetic-correction error
        rho=np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 0.05, n)),
        scale=np.clip(rng.normal(1.0, 0.04, n), 0.9, 1.1),
    )


def resample(chiT_dense, rng, tmin=None, tmax=None, return_raw=False):
    """Emulate a measured or digitised data set and project it onto T_GRID.

    Returns (x, mask): chiT values on T_GRID (0 where masked) and the 0/1 mask, and with
    return_raw=True also the list of sampled (T, chiT) points before projection.
    """
    n = chiT_dense.shape[0]
    lt_dense, lt_grid = np.log(T_DENSE), np.log(T_GRID)
    tmin = 10 ** rng.uniform(np.log10(1.8), 1.0, n) if tmin is None else np.full(n, tmin)
    tmax = rng.uniform(150.0, 300.0, n) if tmax is None else np.full(n, tmax)
    x = np.zeros((n, len(T_GRID)))
    mask = np.zeros((n, len(T_GRID)))
    raw = []
    for i in range(n):
        k = rng.integers(12, 81)
        if rng.random() < 0.5:                       # log-spaced, like low-T protocols
            ts = np.exp(np.sort(rng.uniform(np.log(tmin[i]), np.log(tmax[i]), k)))
        else:                                        # linear steps with a dense low-T part
            ts = np.sort(np.concatenate([rng.uniform(tmin[i], tmax[i], k // 2),
                                         rng.uniform(tmin[i], min(30.0, tmax[i]), k - k // 2)]))
        ts[0], ts[-1] = tmin[i], tmax[i]
        ys = np.interp(np.log(ts), lt_dense, chiT_dense[i])
        top = ys.max()
        ys = ys * (1 + rng.uniform(0, 0.02) * rng.standard_normal(k)) \
            + rng.uniform(0, 0.008) * top * rng.standard_normal(k)
        inside = (T_GRID >= tmin[i] * 0.999) & (T_GRID <= tmax[i] * 1.001)
        x[i, inside] = np.interp(lt_grid[inside], np.log(ts), ys)
        mask[i, inside] = 1.0
        if return_raw:
            raw.append((ts, ys))
    return (x, mask, raw) if return_raw else (x, mask)


def make_dataset(model, n, rng, return_raw=False):
    m = SPIN_MODELS[model]
    p = sample_parameters(model, n, rng)
    c = sample_conditions(n, rng)
    clean = chiT_dimer(m["s"], p["J"], p["D"], p["E"], p["g"], p["zJ"], c["B"], T_DENSE)
    dirty = add_nuisances(clean, m["s"], p["g"], T_DENSE, c["tip"], c["rho"], c["scale"])
    if return_raw:
        x, mask, raw = resample(dirty, rng, return_raw=True)
        return dict(x=x, mask=mask, logB=np.log10(c["B"]), params=p, cond=c, raw=raw)
    x, mask = resample(dirty, rng)
    return dict(x=x, mask=mask, logB=np.log10(c["B"]), params=p, cond=c)


def featurise(x, mask, logB, model):
    """Network input: scaled chiT, masked first differences, mask and log10(B)."""
    s = SPIN_MODELS[model]["s"]
    y = x / curie_dimer(2.0, s) * mask
    dy = np.diff(y, axis=1) * (mask[:, 1:] * mask[:, :-1]) * 5.0
    return np.concatenate([y, dy, mask, np.atleast_1d(logB)[:, None]], 1).astype(np.float32)


def curve_to_grid(T, chiT):
    """Project one measured curve (any T points) onto T_GRID for prediction."""
    T, chiT = np.asarray(T, float), np.asarray(chiT, float)
    o = np.argsort(T)
    T, chiT = T[o], chiT[o]
    inside = (T_GRID >= T[0] * 0.999) & (T_GRID <= T[-1] * 1.001)
    x = np.zeros(len(T_GRID))
    x[inside] = np.interp(np.log(T_GRID[inside]), np.log(T), chiT)
    return x[None, :], inside.astype(float)[None, :]
