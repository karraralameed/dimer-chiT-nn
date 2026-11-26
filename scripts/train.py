"""Train one ensemble member: python scripts/train.py --model S1 --seed 0"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from chitnet.model import train, save_member

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["S1/2", "S1", "S3/2", "S5/2"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-train", type=int, default=150_000)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--out", default="models")
ap.add_argument("--priors", help="JSON file overriding the prior ranges of the chosen model, e.g. {\"J\": [-50, 20], \"D\": [-10, 10]}")
a = ap.parse_args()
if a.priors:
    import json
    from chitnet.data import SPIN_MODELS
    SPIN_MODELS[a.model].update({k: tuple(v) if isinstance(v, list) else v for k, v in json.load(open(a.priors)).items()})
m = train(a.model, n_train=a.n_train, epochs=a.epochs, seed=a.seed, log=lambda s: print(s, flush=True))
name = a.model.replace("/", "-")
pathlib.Path(a.out).mkdir(exist_ok=True)
save_member(m, f"{a.out}/{name}_seed{a.seed}.npz")
print("saved", f"{a.out}/{name}_seed{a.seed}.npz", flush=True)
