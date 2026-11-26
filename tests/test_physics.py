"""Simulator checks against analytic results: run with  python -m pytest -q"""
import numpy as np
from chitnet.physics import chiT_dimer, chiT_dimer_tilted, curie_dimer, K_B, NMUB2_K
from chitnet.expdata import to_chiT_per_dimer, J_to_minus2J


def test_curie_limit():
    for s in (0.5, 1, 1.5, 2.5):
        c = chiT_dimer(s, 0.0, 0.0, 0.0, 2.0, T=np.array([300.0]))[0, 0]
        assert abs(c - curie_dimer(2.0, s)) < 2e-3 * curie_dimer(2.0, s)


def test_bleaney_bowers():
    T = np.array([5.0, 30.0, 100.0, 300.0]); J, g = -50.0, 2.1
    bb = 2 * NMUB2_K * g ** 2 / (3 + np.exp(-2 * J / (K_B * T)))
    assert np.allclose(chiT_dimer(0.5, J, 0, 0, g, B=1e-3, T=T)[0], bb, rtol=1e-3, atol=1e-6)


def test_ferromagnetic_ground_state():
    # Ni2, J = +10 cm-1: S = 2 ground state, chiT -> 0.125 g^2 S(S+1) = 3.0
    c = chiT_dimer(1, 10.0, 0, 0, 2.0, B=1e-3, T=np.array([2.0]))[0, 0]
    assert abs(c - NMUB2_K / 3 * 4 * 6) < 5e-3


def test_tilted_reduces_to_collinear():
    T = np.array([2.0, 10.0, 100.0])
    a = chiT_dimer(1, 5.0, -8.0, 0.0, 2.1, 0.0, 0.1, T)[0]
    b = chiT_dimer_tilted(1, 5.0, -8.0, 2.1, 0.0, 0.1, T)[0]
    assert np.allclose(a, b, rtol=1e-10)


def test_units_and_conventions():
    assert abs(to_chiT_per_dimer([300], [3.1], "mueff", "metal")[0] - 2 * 3.1 ** 2 / 7.99723) < 1e-9
    assert J_to_minus2J(-20, "-J") == -10 and J_to_minus2J(20, "+J") == -10
    assert abs(J_to_minus2J(-10, "-2J", "K") + 6.950348) < 1e-9


def _dense_powder(s, J, D, E, g, B, T, n=2000):
    """Reference powder average over n quasi-uniform directions (Fibonacci sphere)."""
    from chitnet.physics import dimer_ops, MU_B, K_B, NA_MUB
    op = dimer_ops(s)
    H0 = -2 * J * op["s1s2"] + D * op["zfs_d"] + E * op["zfs_e"]
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n; ph = np.pi * (1 + 5 ** 0.5) * i; r = np.sqrt(1 - z * z)
    chi = np.zeros(len(T))
    for nx, ny, nz in zip(r * np.cos(ph), r * np.sin(ph), z):
        Sn = nx * op["tot"][0] + ny * op["tot"][1] + nz * op["tot"][2]
        En, V = np.linalg.eigh(H0 + g * MU_B * B * Sn)
        se = np.einsum("ji,jk,ki->i", V.conj(), Sn, V).real
        w = np.exp(-(En - En[0])[:, None] / (K_B * T)[None, :])
        chi += -NA_MUB * g * (se[:, None] * w).sum(0) / w.sum(0) / (B * 1e4) / n
    return chi * T


def test_powder_average_at_finite_field():
    # ferromagnetic dimers at 1 T and 1.8 K, where a three-axis average fails by up to 25 %
    T = np.array([1.8, 3.0, 10.0])
    for s, J, D, E in ((1, 10.0, -10.0, 3.0), (1.5, 5.0, -2.5, 0.5), (2.5, 2.0, -3.0, 0.8)):
        ref = _dense_powder(s, J, D, E, 2.0, 1.0, T)
        sim = chiT_dimer(s, J, D, E, 2.0, 0.0, 1.0, T)[0]
        assert np.allclose(sim, ref, rtol=2e-3)


def test_tilted_quadrature_matches_collinear_at_finite_field():
    T = np.array([1.8, 10.0])
    a = chiT_dimer(1, 10.0, -10.0, 0.0, 2.0, 0.0, 1.0, T)[0]
    b = chiT_dimer_tilted(1, 10.0, -10.0, 2.0, 0.0, 1.0, T)[0]
    assert np.allclose(a, b, rtol=1e-6)
