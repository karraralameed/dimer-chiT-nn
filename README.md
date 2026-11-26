# dimer-chiT-nn

Uncertainty-aware neural networks that read a powder χT(T) curve of a homodinuclear,
spin-only transition-metal dimer and return the spin-Hamiltonian parameters J, D, E, g and
zJ′, each with an uncertainty. For D the network returns a two-peaked answer, with the
probability that D is positive, so a sign that the data cannot fix is reported as such.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24568404.svg)](https://doi.org/10.5281/zenodo.24568404)

Code and data for the article:

> K. Al-Ameed, *Learning spin Hamiltonians from magnetic susceptibility: uncertainty-aware neural
> networks for exchange-coupled dimers that report which parameters the data determine*,
> resubmitted to *Digital Discovery* (2026). The version used for the article is archived on Zenodo,
> DOI [10.5281/zenodo.24568404](https://doi.org/10.5281/zenodo.24568404) (release v2.0.0).

| Spin model | Typical metal ions | J range (−2J convention, cm⁻¹) | D range (cm⁻¹) |
| --- | --- | --- | --- |
| `S1/2` | Cu(II) | −400 to +100 | — |
| `S1` | Ni(II) | −100 to +50 | −30 to +30 |
| `S3/2` | Cr(III) | −60 to +20 | −3 to +3 |
| `S5/2` | Mn(II), Fe(III) | −80 to +10 | −5 to +5 |

Hamiltonian (powder average with a 50-point Lebedev quadrature, accurate to better than 0.1 % at finite field): H = −2J S₁·S₂ + Σᵢ {D[S²z,i − S(S+1)/3] + E(S²x,i − S²y,i)} + gμB B·(S₁ + S₂),
with mean-field intermolecular coupling zJ′. Training curves include TIP and
diamagnetic-correction errors of either sign, a Curie impurity, a ±4 % scale error (weighing,
molar mass, solvent loss), measuring fields from 0.05 to 1 T, variable temperature ranges
and digitisation-like sampling and noise.

## Installation

### Installation of a virtual environment

Create an isolated environment to avoid conflicts with system packages.

Create a working folder:

    mkdir test && cd test

Clone the repository:

    git clone https://github.com/karraralameed/dimer-chiT-nn.git
    cd dimer-chiT-nn

Create a virtual environment with Python's venv:

    python -m venv dimer-chiT-nn-env

Activate it (Linux/macOS):

    source ./dimer-chiT-nn-env/bin/activate

On Windows PowerShell use `.\dimer-chiT-nn-env\Scripts\Activate.ps1` instead.

### Installation of dependencies and packages

    (dimer-chiT-nn-env) $ python -m pip install -r requirements.txt

Conda option, via the environment.yml file:

    conda env create -f environment.yml
    conda activate dimer-chiT-nn

Check the installation (runs the simulator tests against analytic results):

    python -m pytest -q tests

Tested with Python 3.13 on Linux and macOS. No GPU, external data or online services are needed.
The library versions used for the article are pinned in `requirements.txt`; `environment.yml` also fixes Python 3.13.

## Quick start: analyse your own data

Prepare a CSV file with two columns, T in kelvin and the measured quantity. Then run:

    python scripts/predict.py mydata.csv --metal Ni --field 0.1

The script accepts χT, χ, μeff or 1/χ (`--quantity`), data per dimer or per metal ion (`--per`),
and cgs or SI units (`--units`). χ must be corrected for the diamagnetism of the sample.
Example output, for the bundled file `data/example_Ni2.csv`:

    spin model S1   data 2.0-300 K
    J   = +5.89 cm-1   95 % interval [+4.8, +7.11]   (-2J convention)
    D   = -3.42 +/- 6.6 cm-1   P(D > 0) = 0.37   modes +4.73 (w 0.38) / -8.32 (w 0.62)
          (training range of D: -30 to +30 cm-1; a sigma close to 17.3 cm-1 means the data do not determine D)
    E   = 0.98 +/- 0.88 cm-1
    g   = 2.184 +/- 0.052
    zJ' = -0.025 +/- 0.048 cm-1

The curve was simulated with J = +6.0 cm⁻¹, D = −7.0 cm⁻¹, E = 1.0 cm⁻¹, g = 2.18 and zJ′ = −0.05 cm⁻¹
plus TIP, 1 % impurity and noise. J is recovered within its interval; for D the network reports a
probability of 0.62 that D is negative, with the negative solution near −8 cm⁻¹.

The same is available from Python:

    from chitnet import api
    res = api.predict_curve(T, chiT, metal="Ni", field=0.1)
    print(api.report(res))

## Reproducing the paper

The worked example `notebooks/reproduce_paper.ipynb` reproduces the key results in about a minute
on a laptop CPU with the deposited trained models (plus five to eight minutes for the literature re-analysis, almost all of it spent on the conventional multistart fits). Each step can also be run from the command line:

| File | Purpose | Inputs | Outputs | Relation to the paper |
| --- | --- | --- | --- | --- |
| `notebooks/reproduce_paper.ipynb` (executed copy with outputs: `reproduce_paper_executed.ipynb`) | worked example: simulator checks, synthetic accuracy, sign of D, identifiability map, literature re-analysis, prediction on a new curve, training and testing on a new range | `models/`, `data/experimental/` | figures and tables in the notebook | Tables 1 and 3, Figs. 1-3 and 5-6 |
| `scripts/train_all.sh` | trains all 12 ensemble members (4 spin models x 3 seeds), skipping finished ones | none (data are simulated) | `models/*.npz`, `logs/` | Section 2.3 (about 2.5 h on 2 CPU cores) |
| `scripts/train.py` | trains one member; `--priors` file sets new training ranges, which are stored in the model file | optional priors JSON | one `models/*.npz` | Section 2.3, ESI Section S2 |
| `scripts/evaluate_synthetic.py` | test set, calibration, least-squares baseline (40 curves), out-of-model tests | `models/` | `results/synthetic.json`, `figures/fig_parity.png`, `fig_Dsign.png`, `fig_sigmaD.png` | Sections 3.2-3.4 and 3.6, Table 1, Figs. 2-4, ESI Table S4 |
| `scripts/baseline_extended.py` | networks against the multistart fit on 150 curves per spin model, with bootstrap intervals | `models/` | `results/baseline.json` | Section 3.5, Table 2, ESI Table S6 |
| `scripts/dsign_confidence.py` | how often the sign of D is decided, its calibration, and sigma_D against the lowest temperature | `models/` | `results/dsign_confidence.json` | Sections 3.3-3.4, ESI Fig. S2 |
| `scripts/fig_dsign_reliability.py` | reliability diagram for the probability that D > 0 | `results/dsign_confidence.json` | `figures/figS3_Dsign_reliability.png` | ESI Fig. S2 |
| `scripts/identifiability.py` | how much chiT changes when D, its sign or J changes, for each spin model | none | `results/identifiability.json`, `figures/fig_identifiability.png` | Section 3.1, Fig. 1 |
| `scripts/real_data.py` | re-analysis of the digitised literature curves with the networks and the multistart fit | `data/experimental/` | `results/real_data.csv`, `results/real_data_summary.json`, `figures/fig_real_*.png` | Section 3.7, Table 3, Figs. 5-6 |
| `scripts/published_check.py` | how well the published parameters reproduce each digitised curve within the networks' Hamiltonian | `results/real_data.csv`, `data/experimental/` | `results/published_check.json` | Section 3.7, ESI Table S7 |
| `scripts/fig_real_J.py` | network against published J for the literature curves (called by `real_data.py`) | `results/real_data.csv` | `figures/fig_real_J.png` | Fig. 5 |
| `scripts/simulator_checks.py` | simulator against analytic limits and a 3,000-direction powder average | none | `results/simulator_checks.json` | ESI Table S2 |
| `scripts/fig_training_history.py` | validation loss during training for the 12 networks | `logs/train_*.log` | `figures/figS1_training.png` | ESI Fig. S1 |
| `scripts/digitize_figures.py` | records how each literature figure was digitised (axis calibration, marker detection, overlay check) | figure images (not redistributed) | `data/experimental/*.csv`, overlay images | ESI Section S5 |
| `scripts/predict.py` | prediction for a user's own measured curve | CSV file | printed report | README quick start |
| `scripts/make_notebook.py` | regenerates the notebook from source | none | `notebooks/reproduce_paper.ipynb` | — |
| `tests/test_physics.py` | simulator checks against analytic limits and a dense powder average | none | pass/fail | ESI Section S1 |

## Training and testing with new data

To retrain with different prior ranges, write them to a JSON file and pass it with `--priors`:

    echo '{"J": [-30, 30], "D": [-10, 10]}' > my_priors.json
    python scripts/train.py --model S1 --seed 0 --priors my_priors.json --out my_models

To test a model on new experimental curves, add one CSV per compound to
`data/experimental/` and a row to `data/experimental/metadata.csv`, then run
`python scripts/real_data.py`.

## Repository layout

    chitnet/            package: physics (simulator), data (priors, featurisation), model (network,
                        training, ensemble prediction), fit (multistart least squares), expdata (units,
                        conventions), digitize (figure digitisation), api (high-level interface)
    scripts/            command-line entry points (see the table above)
    notebooks/          reproduce_paper.ipynb
    models/             trained ensemble members used in the article
    data/experimental/  digitised literature curves and their metadata (DOIs, conventions, published fits)
    results/, figures/  outputs of the scripts
    tests/              unit tests

## Licence and citation

MIT licence (`LICENSE`). Please cite the article if you use this code (`CITATION.cff`).
