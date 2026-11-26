"""
NumPy neural network with uncertainty outputs, its training loop and ensemble prediction.

Every target except D has a Gaussian output (mean and log-variance). D has a
two-component Gaussian mixture, so that the network can say "D is about +5 or about -5
cm^-1" when the data do not fix its sign, instead of averaging the two to zero.
J is learned as asinh(J / J0), which treats a 1 cm^-1 error on a 2 cm^-1 coupling and
a 20 cm^-1 error on a 200 cm^-1 coupling alike.
"""
import json
import time
import numpy as np
from scipy.special import ndtr
from .data import SPIN_MODELS, target_names, make_dataset, featurise

CLIP = (-12.0, 6.0)


def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class MLP:
    def __init__(self, sizes, rng):
        self.W = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x):
        self.h, self.z = [x], []
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            self.z.append(z)
            h = z if i == len(self.W) - 1 else z * _sig(z)                 # SiLU
            self.h.append(h)
        return h

    def backward(self, g):
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                sg = _sig(self.z[i])
                g = g * sg * (1 + self.z[i] * (1 - sg))
            gW.insert(0, self.h[i].T @ g)
            gb.insert(0, g.sum(0))
            g = g @ self.W[i].T
        return gW + gb

    def step(self, grads, lr, wd=1e-5, b1=0.9, b2=0.999):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.W + self.b, grads)):
            g = g + wd * p
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            p -= lr * (self.m[i] / (1 - b1 ** self.t)) / (np.sqrt(self.v[i] / (1 - b2 ** self.t)) + 1e-8)


# ---------------------------------------------------------------- output layout
def layout(model):
    """Column indices of each target's outputs."""
    names, cols, k = target_names(model), {}, 0
    for nm in names:
        if nm == "D":
            cols[nm] = list(range(k, k + 5)); k += 5        # mu1, s1, mu2, s2, logit w1
        else:
            cols[nm] = [k, k + 1]; k += 2                    # mu, s
    return cols, k


def to_targets(params, model):
    m = SPIN_MODELS[model]
    out = []
    for nm in target_names(model):
        v = params[nm]
        out.append(np.arcsinh(v / m["J0"]) if nm == "J" else v)
    return np.stack(out, 1).astype(np.float32)


def loss_and_grad(out, y, cols, names):
    """Negative log-likelihood (per sample) and its gradient w.r.t. the outputs."""
    grad = np.zeros_like(out)
    nll = np.zeros(len(out))
    for j, nm in enumerate(names):
        c = cols[nm]
        if nm == "D":
            m1, s1, m2, s2, a = (out[:, i] for i in c)
            s1c, s2c = np.clip(s1, *CLIP), np.clip(s2, *CLIP)
            w1 = _sig(a)
            l1 = np.log(w1 + 1e-12) - 0.5 * ((y[:, j] - m1) ** 2 * np.exp(-s1c) + s1c)
            l2 = np.log(1 - w1 + 1e-12) - 0.5 * ((y[:, j] - m2) ** 2 * np.exp(-s2c) + s2c)
            mx = np.maximum(l1, l2)
            lse = mx + np.log(np.exp(l1 - mx) + np.exp(l2 - mx))
            r1 = np.exp(l1 - lse); r2 = 1 - r1
            nll += -lse
            in1 = (s1 > CLIP[0]) & (s1 < CLIP[1]); in2 = (s2 > CLIP[0]) & (s2 < CLIP[1])
            grad[:, c[0]] = r1 * (m1 - y[:, j]) * np.exp(-s1c)
            grad[:, c[1]] = r1 * 0.5 * (1 - (y[:, j] - m1) ** 2 * np.exp(-s1c)) * in1
            grad[:, c[2]] = r2 * (m2 - y[:, j]) * np.exp(-s2c)
            grad[:, c[3]] = r2 * 0.5 * (1 - (y[:, j] - m2) ** 2 * np.exp(-s2c)) * in2
            grad[:, c[4]] = w1 - r1
        else:
            mu, s = out[:, c[0]], out[:, c[1]]
            sc = np.clip(s, *CLIP)
            e = mu - y[:, j]
            nll += 0.5 * (e ** 2 * np.exp(-sc) + sc)
            grad[:, c[0]] = e * np.exp(-sc)
            grad[:, c[1]] = 0.5 * (1 - e ** 2 * np.exp(-sc)) * ((s > CLIP[0]) & (s < CLIP[1]))
    return nll, np.clip(grad, -50, 50)


# ---------------------------------------------------------------- training
def train(model, n_train=150_000, n_val=6_000, epochs=40, seed=0, hidden=(256, 256, 128),
          batch=256, lr0=2e-3, log=print):
    """Train one ensemble member.

    The exact clean curves (the expensive part) are simulated once. Every epoch the
    experimental nuisances (TIP/diamagnetic error, impurity, scale error) are redrawn and
    each curve is resampled with new temperatures and noise, so the network never sees
    the same input twice; this removes the overfitting seen with a fixed training set.
    """
    from .data import sample_parameters, sample_conditions, resample, T_DENSE
    from .physics import chiT_dimer, add_nuisances
    rng = np.random.default_rng(seed)
    t0 = time.time()
    spin = SPIN_MODELS[model]["s"]
    p = sample_parameters(model, n_train, rng)
    B = sample_conditions(n_train, rng)["B"]
    clean = chiT_dimer(spin, p["J"], p["D"], p["E"], p["g"], p["zJ"], B, T_DENSE)
    va = make_dataset(model, n_val, rng)
    log(f"[{model} seed {seed}] clean curves simulated in {time.time() - t0:.0f} s")

    def draw_inputs():
        c = sample_conditions(n_train, rng)
        x, mask = resample(add_nuisances(clean, spin, p["g"], T_DENSE, c["tip"], c["rho"], c["scale"]), rng)
        return featurise(x, mask, np.log10(B), model)

    Xtr = draw_inputs()
    Xva = featurise(va["x"], va["mask"], va["logB"], model)
    Ytr, Yva = to_targets(p, model), to_targets(va["params"], model)
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 0.02)   # floor: near-constant mask columns
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-9
    Ztr, Zva = (Ytr - ymu) / ysd, (Yva - ymu) / ysd
    Xva = (Xva - mu) / sd
    cols, nout = layout(model)
    names = target_names(model)
    net = MLP([Xtr.shape[1], *hidden, nout], rng)
    if "D" in cols:   # start the two D components apart so they can specialise on +D and -D
        net.b[-1][cols["D"][0]] = 0.8; net.b[-1][cols["D"][2]] = -0.8
    best, best_w, hist = np.inf, None, []
    for ep in range(epochs):
        if ep > 0:
            Xtr = draw_inputs()
        Xs = (Xtr - mu) / sd
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        idx = rng.permutation(len(Xs))
        for k in range(0, len(idx), batch):
            j = idx[k:k + batch]
            _, g = loss_and_grad(net.forward(Xs[j]), Ztr[j], cols, names)
            net.step(net.backward((g / len(j)).astype(np.float32)), lr)
        vnll = loss_and_grad(net.forward(Xva), Zva, cols, names)[0].mean()
        hist.append([ep, float(vnll)])
        if vnll < best:
            best = vnll
            best_w = ([w.copy() for w in net.W], [b.copy() for b in net.b])
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"[{model} seed {seed}] epoch {ep:3d}  val NLL {vnll:.4f}  ({time.time() - t0:.0f} s)")
    net.W, net.b = best_w
    return dict(W=net.W, b=net.b, mu=mu, sd=sd, ymu=ymu, ysd=ysd, model=model, seed=seed, history=hist)


def save_member(m, path):
    n = len(m["W"])
    prior = {k: v for k, v in SPIN_MODELS[m["model"]].items() if k != "label"}
    np.savez_compressed(path, *m["W"], *m["b"], n=n, mu=m["mu"], sd=m["sd"], ymu=m["ymu"],
                        ysd=m["ysd"], model=m["model"], seed=m["seed"],
                        history=json.dumps(m["history"]), prior=json.dumps(prior))


def load_member(path):
    d = np.load(path, allow_pickle=False)
    n = int(d["n"])
    return dict(W=[d[f"arr_{i}"] for i in range(n)], b=[d[f"arr_{i}"] for i in range(n, 2 * n)],
                mu=d["mu"], sd=d["sd"], ymu=d["ymu"], ysd=d["ysd"], model=str(d["model"]),
                seed=int(d["seed"]), history=json.loads(str(d["history"])),
                prior=json.loads(str(d["prior"])) if "prior" in d.files else None)


def _forward(m, X):
    h = (X - m["mu"]) / m["sd"]
    for i, (W, b) in enumerate(zip(m["W"], m["b"])):
        h = h @ W + b
        if i < len(m["W"]) - 1:
            h = h * _sig(h)
    return h


# ---------------------------------------------------------------- prediction
def predict(members, x, mask, logB):
    """Ensemble prediction. Returns a dict of arrays, one entry per target.

    J: median, 2.5 % and 97.5 % quantiles (cm^-1) plus an equivalent sigma.
    D: mixture mean, sigma, P(D > 0), and the dominant positive and negative modes.
    others: mean and sigma.
    """
    model = members[0]["model"]
    X = featurise(x, mask, logB, model)
    cols, _ = layout(model)
    names = target_names(model)
    # the training ranges stored with the model (they may differ from the defaults if the
    # model was trained with --priors)
    prior = members[0].get("prior") or SPIN_MODELS[model]
    J0 = prior["J0"]
    res = {"prior": prior}
    for j, nm in enumerate(names):
        mus, vars_, ws = [], [], []
        for m in members:
            o = _forward(m, X).astype(np.float64)
            sc, mu0 = m["ysd"][j], m["ymu"][j]
            c = cols[nm]
            if nm == "D":
                w1 = _sig(o[:, c[4]])
                for (cm, cs, w) in ((c[0], c[1], w1), (c[2], c[3], 1 - w1)):
                    mus.append(o[:, cm] * sc + mu0)
                    vars_.append(np.exp(np.clip(o[:, cs], *CLIP)) * sc ** 2)
                    ws.append(w / len(members))
            else:
                mus.append(o[:, c[0]] * sc + mu0)
                vars_.append(np.exp(np.clip(o[:, c[1]], *CLIP)) * sc ** 2)
                ws.append(np.full(len(X), 1.0 / len(members)))
        mus, vars_, ws = np.array(mus), np.array(vars_), np.array(ws)
        mean = (ws * mus).sum(0)
        var = (ws * (vars_ + mus ** 2)).sum(0) - mean ** 2
        sig = np.sqrt(np.maximum(var, 1e-12))
        if nm == "J":
            lo, hi = mean - 1.96 * sig, mean + 1.96 * sig
            res["J"] = dict(median=J0 * np.sinh(mean), lo=J0 * np.sinh(lo), hi=J0 * np.sinh(hi),
                            sigma=J0 * np.cosh(mean) * sig, t_mean=mean, t_sigma=sig)
        elif nm == "D":
            sd_c = np.sqrt(vars_)
            p_pos = (ws * ndtr(mus / sd_c)).sum(0)
            pos = np.where(mus > 0, ws, 0); neg = np.where(mus <= 0, ws, 0)
            res["D"] = dict(mean=mean, sigma=sig, p_pos=p_pos,
                            pos_mode=(pos * mus).sum(0) / np.maximum(pos.sum(0), 1e-12),
                            neg_mode=(neg * mus).sum(0) / np.maximum(neg.sum(0), 1e-12),
                            w_pos=pos.sum(0))
        else:
            res[nm] = dict(mean=mean, sigma=sig)
    return res
