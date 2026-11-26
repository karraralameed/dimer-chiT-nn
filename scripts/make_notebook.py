"""Builds notebooks/reproduce_paper.ipynb (run once; the notebook itself is committed)."""
import pathlib
import nbformat as nbf

root = pathlib.Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Reproducing the key results\n\n"
       "This notebook reproduces the main findings of the article with the trained models deposited in "
       "`models/`. It runs in under a minute on a laptop CPU (plus five to eight minutes for the literature re-analysis, almost all of it spent on the conventional multistart fits). Sections:\n\n"
       "1. environment and simulator checks (ESI Section S1)\n"
       "2. accuracy and calibration on unseen synthetic curves (Sections 3.2-3.5, Table 1, Fig. 2)\n"
       "3. the sign of D, and what chiT can determine (Sections 3.1, 3.3-3.4, Figs. 1 and 3)\n"
       "4. re-analysis of 31 published experimental curves from 12 papers (Section 3.7, Table 3, Figs. 5-6)\n"
       "5. analysing a new curve, and training and testing with new data (README)\n\n"
       "Run it from the repository root after following the installation steps in `README.md`."),
    code("import os, sys, pathlib, json, platform\n"
         "root = pathlib.Path.cwd()\n"
         "if not (root / 'chitnet').exists():\n"
         "    root = root.parent\n"
         "os.chdir(root); sys.path.insert(0, str(root))\n"
         "import numpy as np, scipy, matplotlib\n"
         "import matplotlib.pyplot as plt\n"
         "print('Python', platform.python_version(), '| numpy', np.__version__, '| scipy', scipy.__version__,\n"
         "      '| matplotlib', matplotlib.__version__)"),
    md("## 1. Simulator checks\n\nThe exact simulator is compared with closed-form results: the Curie limit for "
       "every spin, the Bleaney-Bowers equation for S = 1/2 and the S = 2 ground state of a ferromagnetic Ni(II) dimer."),
    code("import subprocess\n"
         "print(subprocess.run([sys.executable, '-m', 'pytest', '-q', '--color=no', '-p', 'no:cacheprovider', 'tests'], capture_output=True, text=True).stdout)"),
    md("## 2. Synthetic test set\n\n10,000 unseen curves per spin model with every nuisance switched on. For speed this "
       "cell uses 2,000 curves per model; `python scripts/evaluate_synthetic.py` runs the full set and the "
       "least-squares baseline."),
    code("from chitnet.data import SPIN_MODELS, make_dataset\n"
         "from chitnet.api import load_ensemble\n"
         "from chitnet.model import predict\n"
         "store = {}\n"
         "for model in SPIN_MODELS:\n"
         "    d = make_dataset(model, 2000, np.random.default_rng(2026))\n"
         "    p = predict(load_ensemble(model), d['x'], d['mask'], d['logB'])\n"
         "    J = d['params']['J']\n"
         "    cov = ((J >= p['J']['lo']) & (J <= p['J']['hi'])).mean()\n"
         "    rel = np.median(np.abs(p['J']['median'] - J) / np.maximum(np.abs(J), 0.5))\n"
         "    print(f\"{model:5s} median relative error in J {rel:.3f} | 95 % coverage {cov:.3f} | \"\n"
         "          f\"MAE g {np.abs(p['g']['mean'] - d['params']['g']).mean():.4f}\")\n"
         "    store[model] = (d, p)"),
    code("fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)\n"
         "for a, (model, (d, p)) in zip(ax, store.items()):\n"
         "    J = d['params']['J']; lim = SPIN_MODELS[model]['J']\n"
         "    a.scatter(J, p['J']['median'], s=2, alpha=0.4, c=np.where(J < 0, '#3b5bb5', '#d0582c'))\n"
         "    a.plot(lim, lim, 'k--', lw=0.7)\n"
         "    a.set_xscale('symlog', linthresh=SPIN_MODELS[model]['J0']); a.set_yscale('symlog', linthresh=SPIN_MODELS[model]['J0'])\n"
         "    a.set_title(SPIN_MODELS[model]['label'], fontsize=9); a.set_xlabel('true J / cm$^{-1}$')\n"
         "ax[0].set_ylabel('predicted J / cm$^{-1}$');"),
    md("## 3. The sign of D\n\nFor Ni(II) dimers the network returns the probability that D is positive. For "
       "ferromagnetic dimers the sign is recovered once |D| is a few cm⁻¹; for antiferromagnetic dimers P(D > 0) "
       "stays near 0.5 because the diamagnetic ground state hides the anisotropy."),
    code("d, p = store['S1']; J, D = d['params']['J'], d['params']['D']\n"
         "fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)\n"
         "for a, m, t in ((ax[0], J >= 2, 'ferromagnetic'), (ax[1], J < -10, 'antiferromagnetic')):\n"
         "    a.scatter(D[m], p['D']['p_pos'][m], s=4, c=np.abs(J[m]), cmap='viridis')\n"
         "    a.axhline(0.5, color='0.5', ls=':'); a.set_xlabel('true D / cm$^{-1}$'); a.set_ylabel('P(D > 0)'); a.set_title(t)"),
    md("## 3b. What chiT can determine\n\nThe sensitivity map of Fig. 1 (about 30 s)."),
    code("subprocess.run([sys.executable, 'scripts/identifiability.py'], capture_output=True)\n"
         "from IPython.display import Image, display\n"
         "display(Image('figures/fig_identifiability.png', width=760))"),
    md("## 4. Published experimental curves\n\nThe digitised curves in `data/experimental/` are re-analysed with "
       "the networks and with the multistart least-squares fit, and compared with the published fits and with "
       "independently measured D values. This runs `scripts/real_data.py` (five to eight minutes, almost all of it for the multistart fits)."),
    code("if pathlib.Path('data/experimental/metadata.csv').exists():\n"
         "    r = subprocess.run([sys.executable, 'scripts/real_data.py'], capture_output=True, text=True)\n"
         "    print(r.stdout[-6000:]); print(r.stderr[-2000:])\n"
         "else:\n"
         "    print('data/experimental/metadata.csv not found: the literature re-analysis is skipped')"),
    code("import csv\n"
         "rows = list(csv.DictReader(open('results/real_data.csv'))) if pathlib.Path('results/real_data.csv').exists() else []\n"
         "print(f\"{'id':10s} {'metal':5s} {'J_pub':>8s} {'J_nn':>8s} {'95 % interval':>20s} {'J_fit':>8s}\")\n"
         "for r in rows:\n"
         "    print(f\"{r['id']:10s} {r['metal']:5s} {float(r['J_pub']):+8.2f} {float(r['J_nn']):+8.2f} \"\n"
         "          f\"[{float(r['J_lo']):+8.2f}, {float(r['J_hi']):+8.2f}] {float(r['J_fit']):+8.2f}\")"),
    code("from IPython.display import Image, display\n"
         "for f in ('figures/fig_real_J.png', 'figures/fig_real_curves.png'):\n"
         "    if pathlib.Path(f).exists(): display(Image(f, width=520))"),
    md("## 5. A new curve, and training and testing with new data\n\n"
       "`api.predict_curve` analyses any measured curve. Below, a new Ni(II)₂ curve is simulated with a "
       "Hamiltonian the network never saw (non-collinear anisotropy axes, 40°) and analysed."),
    code("from chitnet import api\n"
         "from chitnet.physics import chiT_dimer_tilted, add_nuisances\n"
         "T = np.geomspace(2, 300, 45)\n"
         "c = add_nuisances(chiT_dimer_tilted(1, 6.0, -7.0, 2.15, 40.0, 0.1, T), 1, 2.15, T, 2e-4, 0.01, 1.0)[0]\n"
         "print(api.report(api.predict_curve(T, c, metal='Ni', field=0.1)))"),
    md("To train on new prior ranges and test on new data, pass a priors file to `scripts/train.py` "
       "(see `README.md`). The cell below trains a small demonstration model (about 2 minutes) for S = 1 with "
       "a narrower J range and tests it on fresh curves drawn from the same prior."),
    code("from chitnet.data import SPIN_MODELS as SM\n"
         "from chitnet.model import train\n"
         "default_S1 = dict(SM['S1'])\n"
         "SM['S1'] = dict(default_S1, J=(-30.0, 30.0))       # new training range for this demonstration\n"
         "try:\n"
         "    m = train('S1', n_train=20000, n_val=2000, epochs=6, seed=11, log=lambda s: None)\n"
         "    m['prior'] = {k: v for k, v in SM['S1'].items() if k != 'label'}\n"
         "    d = make_dataset('S1', 2000, np.random.default_rng(5))\n"
         "    p = predict([m], d['x'], d['mask'], d['logB'])\n"
         "    print('demo model, median |error| in J:', np.median(np.abs(p['J']['median'] - d['params']['J'])).round(3), 'cm-1')\n"
         "finally:\n"
         "    SM['S1'] = default_S1                           # restore the default ranges"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
(root / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, root / "notebooks" / "reproduce_paper.ipynb")
print("written")
