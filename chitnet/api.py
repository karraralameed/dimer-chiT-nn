"""
High-level interface.

    from chitnet import api
    res = api.predict_curve(T, chiT, metal="Ni", field=0.1)     # chiT per dimer, cm^3 K mol^-1
    print(api.report(res))
"""
import glob
import pathlib
import numpy as np
from .data import METAL_TO_MODEL, SPIN_MODELS, curve_to_grid
from .model import load_member, predict

MODEL_DIR = pathlib.Path(__file__).resolve().parents[1] / "models"
_CACHE = {}


def load_ensemble(model, model_dir=MODEL_DIR):
    key = (model, str(model_dir))
    if key not in _CACHE:
        files = sorted(glob.glob(str(pathlib.Path(model_dir) / f"{model.replace('/', '-')}_seed*.npz")))
        if not files:
            raise FileNotFoundError(f"no trained members for {model} in {model_dir}")
        _CACHE[key] = [load_member(f) for f in files]
    return _CACHE[key]


def predict_curve(T, chiT, metal=None, model=None, field=0.1, model_dir=MODEL_DIR):
    """Predict J (-2J convention), D, E, g and zJ' with uncertainties for one curve.

    metal : 'Cu', 'Ni', 'Cr', 'Mn' or 'Fe' (selects the spin model), or give model='S1' etc.
    field : measuring field in tesla.
    """
    model = model or METAL_TO_MODEL[metal]
    x, mask = curve_to_grid(T, chiT)
    p = predict(load_ensemble(model, model_dir), x, mask, np.array([np.log10(field)]))
    out = {"model": model, "Tmin": float(np.min(T)), "Tmax": float(np.max(T)), "prior": p.pop("prior")}
    for k, v in p.items():
        out[k] = {kk: float(vv[0]) for kk, vv in v.items()}
    lo, hi = out["prior"]["J"]
    # flag when the 95 % interval reaches the edge of the training range: J may lie beyond it
    out["J_in_prior"] = lo < min(out["J"]["lo"], out["J"]["hi"]) and max(out["J"]["lo"], out["J"]["hi"]) < hi
    return out


def report(res):
    J = res["J"]
    lines = [f"spin model {res['model']}   data {res['Tmin']:.1f}-{res['Tmax']:.0f} K",
             f"J   = {J['median']:+.3g} cm-1   95 % interval [{J['lo']:+.3g}, {J['hi']:+.3g}]   (-2J convention)"]
    if "D" in res:
        D = res["D"]
        lines.append(f"D   = {D['mean']:+.3g} +/- {D['sigma']:.2g} cm-1   P(D > 0) = {D['p_pos']:.2f}"
                     f"   modes {D['pos_mode']:+.3g} (w {D['w_pos']:.2f}) / {D['neg_mode']:+.3g} (w {1 - D['w_pos']:.2f})")
        lo, hi = res["prior"]["D"]
        lines.append(f"      (training range of D: {lo:+g} to {hi:+g} cm-1; a sigma close to {(hi - lo) / 12 ** 0.5:.3g}"
                     f" cm-1 means the data do not determine D)")
        lines.append(f"E   = {res['E']['mean']:.2g} +/- {res['E']['sigma']:.2g} cm-1")
    lines.append(f"g   = {res['g']['mean']:.3f} +/- {res['g']['sigma']:.3f}")
    lines.append(f"zJ' = {res['zJ']['mean']:+.3f} +/- {res['zJ']['sigma']:.3f} cm-1")
    if not res["J_in_prior"]:
        lines.append("warning: the J interval reaches the edge of the training range; |J| may be larger, treat the value as a bound")
    if res["Tmin"] > 10.0:
        # training curves start between 1.8 and 10 K; on literature curves starting at 18-36 K the network
        # overestimated |J| for weakly coupled Cr(III) dimers (manuscript Section 3.7)
        lines.append("warning: the data start above 10 K, outside the temperature ranges used in training; "
                     "the result, including its interval, may be biased - compare with a conventional fit")
    return "\n".join(lines)
