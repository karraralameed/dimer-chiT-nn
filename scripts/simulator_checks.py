"""Numbers for ESI Table S1: the simulator against analytic limits and against a dense powder average.
Writes results/simulator_checks.json."""
import json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from chitnet.physics import chiT_dimer, curie_dimer, dimer_ops, MU_B, K_B, NA_MUB, NMUB2_K

root = pathlib.Path(__file__).resolve().parents[1]


def powder(s, J, D, E, g, B, T, dirs):
    op = dimer_ops(s)
    H0 = -2 * J * op["s1s2"] + D * op["zfs_d"] + E * op["zfs_e"]
    chi = np.zeros(len(T))
    for nx, ny, nz in dirs:
        Sn = nx * op["tot"][0] + ny * op["tot"][1] + nz * op["tot"][2]
        En, V = np.linalg.eigh(H0 + g * MU_B * B * Sn)
        se = np.einsum("ji,jk,ki->i", V.conj(), Sn, V).real
        w = np.exp(-(En - En[0])[:, None] / (K_B * T)[None, :])
        chi += -NA_MUB * g * (se[:, None] * w).sum(0) / w.sum(0) / (B * 1e4) / len(dirs)
    return chi * T


n = 3000
i = np.arange(n) + 0.5
z = 1 - 2 * i / n; ph = np.pi * (1 + 5 ** 0.5) * i; r = np.sqrt(1 - z * z)
dense = list(zip(r * np.cos(ph), r * np.sin(ph), z))
axes3 = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

out = {}
out["curie_300K"] = {str(s): dict(computed=float(chiT_dimer(s, 0, 0, 0, 2.0, T=np.array([300.0]))[0, 0]),
                                  expected=float(curie_dimer(2.0, s))) for s in (0.5, 1, 1.5, 2.5)}
T = np.array([2.0, 5.0, 30.0, 100.0, 300.0]); J, g = -50.0, 2.1
bb = 2 * NMUB2_K * g ** 2 / (3 + np.exp(-2 * J / (K_B * T)))
out["bleaney_bowers_max_rel_dev"] = float(np.max(np.abs(chiT_dimer(0.5, J, 0, 0, g, B=1e-3, T=T)[0] - bb) / np.maximum(bb, 1e-3)))
out["ni2_FM_S2_2K"] = float(chiT_dimer(1, 10.0, 0, 0, 2.0, B=1e-3, T=np.array([2.0]))[0, 0])
cases = [(1, 10.0, -10.0, 3.0), (1, 10.0, 10.0, 0.0), (1, -5.0, 15.0, 2.0), (1.5, 5.0, -2.5, 0.5),
         (1.5, 2.0, 3.0, 0.0), (2.5, 2.0, -3.0, 0.8), (2.5, 0.5, 4.0, 0.0), (0.5, 50.0, 0.0, 0.0)]
Tq = np.array([1.8, 3.0, 5.0, 10.0, 30.0])
leb, ax = [], []
for B in (0.1, 1.0):
    for s, J, D, E in cases:
        ref = powder(s, J, D, E, 2.0, B, Tq, dense)
        leb.append(float(np.max(np.abs(chiT_dimer(s, J, D, E, 2.0, 0.0, B, Tq)[0] / ref - 1))))
        ax.append(float(np.max(np.abs(powder(s, J, D, E, 2.0, B, Tq, axes3) / ref - 1))))
out["lebedev50_vs_dense3000_max_rel_dev"] = max(leb)
out["three_axis_vs_dense3000_max_rel_dev"] = max(ax)
rng = np.random.default_rng(0)
t0 = time.perf_counter()
chiT_dimer(1, rng.uniform(-100, 50, 2000), rng.uniform(-30, 30, 2000), np.zeros(2000), np.full(2000, 2.1), 0.0, 0.1)
out["throughput_s_2000_curves_S1_64T"] = time.perf_counter() - t0
json.dump(out, open(root / "results/simulator_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
