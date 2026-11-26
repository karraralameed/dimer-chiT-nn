"""Apply the trained ensemble to a measured curve.

  python scripts/predict.py data.csv --metal Ni --field 0.1
  python scripts/predict.py data.csv --metal Cu --quantity chi --per metal

data.csv: two columns, T (K) and the measured quantity (header optional).
"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from chitnet import api
from chitnet.expdata import to_chiT_per_dimer

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--metal", required=True, choices=["Cu", "Ni", "Cr", "Mn", "Fe"])
ap.add_argument("--field", type=float, default=0.1, help="measuring field, T")
ap.add_argument("--quantity", default="chiT", choices=["chiT", "chi", "mueff", "inv_chi"])
ap.add_argument("--per", default="dimer", choices=["dimer", "metal"])
ap.add_argument("--units", default="cgs", choices=["cgs", "SI"])
a = ap.parse_args()
d = np.genfromtxt(a.csv, delimiter=",", comments="#", skip_header=0)
d = d[~np.isnan(d).any(1)]
chiT = to_chiT_per_dimer(d[:, 0], d[:, 1], a.quantity, a.per, a.units)
print(api.report(api.predict_curve(d[:, 0], chiT, metal=a.metal, field=a.field)))
