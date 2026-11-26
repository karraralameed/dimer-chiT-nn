"""
Exact spin-Hamiltonian simulator for homodinuclear, spin-only dimers (S1 = S2 = S).

    H = -2J S1.S2 + sum_i { D [S_z,i^2 - S(S+1)/3] + E [S_x,i^2 - S_y,i^2] }
        + g muB B.(S1 + S2)

Convention: -2J (J < 0 antiferromagnetic, J > 0 ferromagnetic); all energies in cm^-1.
Collinear, equal single-ion D and E tensors on both centres; isotropic g.

The powder susceptibility is the average over field directions (50-point Lebedev
quadrature) of the exact thermal magnetisation at the finite field B (Hellmann-Feynman),
so field saturation at low temperature is included. An intermolecular interaction zJ' is added
in the usual mean-field form. Everything is vectorised over batches of parameter sets.
"""
import numpy as np

MU_B = 0.4668645          # Bohr magneton, cm^-1 T^-1
K_B = 0.6950348           # Boltzmann constant, cm^-1 K^-1
NA_MUB = 5585.0           # N_A mu_B, emu G mol^-1
NMUB2_K = 0.375148        # N_A mu_B^2 / k_B, cm^3 K mol^-1  (Curie constant = this * g^2 S(S+1)/3)

T_GRID = np.geomspace(1.8, 300.0, 64)   # K; the network's fixed input grid

_OPS = {}

# Powder average over field directions. At finite field the response is not linear, so the
# mean over x, y and z is NOT the powder average (errors of up to 25 % at 1 T and 2 K were
# found for ferromagnetic dimers). We use the 50-point Lebedev quadrature (exact for
# spherical harmonics up to degree 11). The Hamiltonian with collinear D and E is invariant
# under C2 rotations about x, y and z, and time reversal maps B to -B, so all sign changes of
# a direction are equivalent and the 50 points reduce to 10 unique directions in one octant.
_a, _c = 1 / np.sqrt(2), 1 / np.sqrt(3)
_l, _m = 3 / np.sqrt(11), 1 / np.sqrt(11)
LEBEDEV50_OCTANT = [((1, 0, 0), 2 * 4 / 315), ((0, 1, 0), 2 * 4 / 315), ((0, 0, 1), 2 * 4 / 315),
                    ((_a, _a, 0), 4 * 64 / 2835), ((_a, 0, _a), 4 * 64 / 2835), ((0, _a, _a), 4 * 64 / 2835),
                    ((_c, _c, _c), 8 * 27 / 1280),
                    ((_m, _m, _l), 8 * 14641 / 725760), ((_m, _l, _m), 8 * 14641 / 725760),
                    ((_l, _m, _m), 8 * 14641 / 725760)]


def lebedev50_half():
    """All 50 Lebedev points reduced only by time reversal (n ~ -n): 25 directions, for
    Hamiltonians without the octant symmetry (e.g. non-collinear anisotropy axes)."""
    pts, wts = [], []
    for (x, y, z), w in LEBEDEV50_OCTANT:
        n0 = np.array([x, y, z], float)
        k = int(np.count_nonzero(n0))
        signs = {tuple(np.sign(v) if v != 0 else 0 for v in n0 * np.array(sg))
                 for sg in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3)}
        dirs = []
        for sg in signs:
            v = np.abs(n0) * np.array([1 if t >= 0 else -1 for t in sg])
            if not any(np.allclose(v, -d) or np.allclose(v, d) for d in dirs):
                dirs.append(v)
        for d in dirs:
            pts.append(d); wts.append(w / len(dirs))
    return np.array(pts), np.array(wts)


def spin_ops(s):
    """Return (Sx, Sy, Sz) for a single spin s in the |m> basis, m = s ... -s."""
    m = np.arange(s, -s - 1, -1)
    n = len(m)
    sz = np.diag(m).astype(complex)
    sp = np.zeros((n, n), complex)
    for i in range(1, n):
        sp[i - 1, i] = np.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    sx = 0.5 * (sp + sp.conj().T)
    sy = -0.5j * (sp - sp.conj().T)
    return sx, sy, sz


def dimer_ops(s):
    """Cached operator set for a homodinuclear dimer of spin s."""
    if s in _OPS:
        return _OPS[s]
    sx, sy, sz = spin_ops(s)
    one = np.eye(len(sz))
    S1 = [np.kron(o, one) for o in (sx, sy, sz)]
    S2 = [np.kron(one, o) for o in (sx, sy, sz)]
    tot = [a + b for a, b in zip(S1, S2)]
    s1s2 = sum(a @ b for a, b in zip(S1, S2))
    c = s * (s + 1) / 3.0
    dim = len(s1s2)
    zfs_d = sum(S[2] @ S[2] for S in (S1, S2)) - 2 * c * np.eye(dim)
    zfs_e = sum(S[0] @ S[0] - S[1] @ S[1] for S in (S1, S2))
    _OPS[s] = dict(tot=tot, s1s2=s1s2, zfs_d=zfs_d, zfs_e=zfs_e, dim=dim)
    return _OPS[s]


def curie_dimer(g, s):
    """Spin-only Curie constant of two uncoupled ions, cm^3 K mol^-1."""
    return 2 * NMUB2_K * np.asarray(g) ** 2 * s * (s + 1) / 3.0


def chi_powder(s, J, D, E, g, B=0.1, T=T_GRID, chunk=4096):
    """Powder molar susceptibility chi (cm^3 mol^-1 per dimer), shape (n, len(T)).

    J, D, E, g, B : arrays (n,) or scalars (B in tesla).
    """
    J, D, E, g, B = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, float)) for x in (J, D, E, g, B)])
    n = len(J)
    out = np.empty((n, len(T)))
    for a in range(0, n, chunk):
        sl = slice(a, a + chunk)
        out[sl] = _chi_chunk(s, J[sl], D[sl], E[sl], g[sl], B[sl], np.asarray(T, float))
    return out


def _chi_chunk(s, J, D, E, g, B, T):
    op = dimer_ops(s)
    H0 = (-2 * J[:, None, None] * op["s1s2"]
          + D[:, None, None] * op["zfs_d"]
          + E[:, None, None] * op["zfs_e"])
    beta = 1.0 / (K_B * T)
    chi = np.zeros((len(J), len(T)))
    for (nx, ny, nz), wq in LEBEDEV50_OCTANT:
        Sa = nx * op["tot"][0] + ny * op["tot"][1] + nz * op["tot"][2]   # S along the field
        H = H0 + (g * MU_B * B)[:, None, None] * Sa
        En, V = np.linalg.eigh(H)
        sexp = np.einsum("nji,jk,nki->ni", V.conj(), Sa, V).real      # <n|S.n|n>
        w = np.exp(-(En - En[:, :1])[:, :, None] * beta[None, None, :])
        smean = (sexp[:, :, None] * w).sum(1) / w.sum(1)
        M = -NA_MUB * g[:, None] * smean                              # emu mol^-1
        chi += wq * M / (B[:, None] * 1e4)
    return chi


def chiT_dimer(s, J, D, E, g, zJ=0.0, B=0.1, T=T_GRID):
    """chi*T (cm^3 K mol^-1 per dimer) with optional mean-field zJ' (cm^-1)."""
    chi0 = chi_powder(s, J, D, E, g, B, T)
    g = np.broadcast_to(np.atleast_1d(np.asarray(g, float)), (chi0.shape[0],))
    zJ = np.broadcast_to(np.atleast_1d(np.asarray(zJ, float)), (chi0.shape[0],))
    # mean field: chi = chi0 / (1 - (2 zJ' / N g^2 muB^2) chi0), zJ' converted to kelvin
    lam = 2 * (zJ / K_B)[:, None] / (NMUB2_K * g[:, None] ** 2)
    chi = chi0 / (1 - lam * chi0)
    return chi * np.asarray(T)[None, :]


def add_nuisances(chiT, s, g, T=T_GRID, tip=0.0, rho=0.0, scale=1.0):
    """Experimental nuisances on a clean chiT curve.

    tip   : linear term chi_TIP (cm^3 mol^-1); a negative value mimics an over-estimated
            diamagnetic correction, a positive one TIP or an under-correction.
    rho   : fraction of uncoupled paramagnetic ions (Curie impurity, two per formula unit).
    scale : multiplicative error (molar mass, solvent loss, weighing).
    """
    n = chiT.shape[0]
    f = lambda x: np.broadcast_to(np.atleast_1d(np.asarray(x, float)), (n,))[:, None]
    g, tip, rho, scale = f(g), f(tip), f(rho), f(scale)
    curie = curie_dimer(g, s)
    return scale * ((1 - rho) * chiT + rho * curie + tip * np.asarray(T)[None, :])


if __name__ == "__main__":
    # analytic checks
    for s in (0.5, 1, 1.5, 2.5):
        c = chiT_dimer(s, 0.0, 0.0, 0.0, 2.0, T=np.array([300.0]))[0, 0]
        print(f"S={s}: uncoupled chiT(300 K) = {c:.4f}  expected {curie_dimer(2.0, s):.4f}")
    # Bleaney-Bowers for Cu2 (exact closed form, low-field limit)
    T = np.array([5.0, 50.0, 150.0, 300.0]); J = -50.0; g = 2.1
    bb = 2 * NMUB2_K * g**2 / 3 * 3 / (3 + np.exp(-2 * J / (K_B * T)))  # chiT per dimer
    sim = chiT_dimer(0.5, J, 0, 0, g, B=0.001, T=T)[0]
    print("Bleaney-Bowers  ", np.round(bb, 5), "\nsimulator       ", np.round(sim, 5))
    # ferromagnetic Ni2 ground state S = 2 at low T, low field
    print("Ni2 J=+10, 2 K: ", chiT_dimer(1, 10.0, 0, 0, 2.0, B=0.001, T=np.array([2.0]))[0, 0].round(4), "expected 3.0015")
    # field saturation lowers chiT of an FM dimer at 2 K
    print("Ni2 J=+10, 2 K, 1 T:", chiT_dimer(1, 10.0, 0, 0, 2.0, B=1.0, T=np.array([2.0]))[0, 0].round(4))
    # zJ' < 0 lowers low-T chiT
    print("zJ'=-0.5 at 2 K:", chiT_dimer(1, 10.0, 0, 0, 2.0, zJ=-0.5, B=0.001, T=np.array([2.0]))[0, 0].round(4))
    import time
    t = time.time(); n = 2000
    r = np.random.default_rng(0)
    chiT_dimer(2.5, r.uniform(-20, 5, n), r.uniform(-1, 1, n), 0.1, 2.0)
    print(f"S=5/2: {n} curves in {time.time()-t:.2f} s")


_HALF = None


def chiT_dimer_tilted(s, J, D, g, theta_deg, B=0.1, T=T_GRID):
    """Out-of-model test: as chiT_dimer with E = zJ' = 0, but the D axis of ion 2 is
    tilted by theta (degrees) from that of ion 1 (non-collinear anisotropy).
    Batched over J, D, g and theta; powder average with the 50-point Lebedev quadrature.
    """
    J, D, g, th, B = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, float))
                                           for x in (J, D, g, theta_deg, B)])
    global _HALF
    if _HALF is None:
        _HALF = lebedev50_half()
    op = dimer_ops(s)
    sx, sy, sz = spin_ops(s)
    one = np.eye(len(sz))
    c = s * (s + 1) / 3.0
    z1 = np.kron(sz @ sz, one) - c * np.eye(op["dim"])
    out = np.empty((len(J), len(T)))
    beta = 1.0 / (K_B * np.asarray(T, float))
    for i in range(len(J)):
        t = np.radians(th[i])
        nS = np.sin(t) * sx + np.cos(t) * sz
        z2 = np.kron(one, nS @ nS) - c * np.eye(op["dim"])
        H0 = -2 * J[i] * op["s1s2"] + D[i] * (z1 + z2)
        chi = np.zeros(len(T))
        for n, wq in zip(*_HALF):
            Sa = n[0] * op["tot"][0] + n[1] * op["tot"][1] + n[2] * op["tot"][2]
            En, V = np.linalg.eigh(H0 + g[i] * MU_B * B[i] * Sa)
            sexp = np.einsum("ji,jk,ki->i", V.conj(), Sa, V).real
            w = np.exp(-(En - En[0])[:, None] * beta[None, :])
            chi += wq * -NA_MUB * g[i] * (sexp[:, None] * w).sum(0) / w.sum(0) / (B[i] * 1e4)
        out[i] = chi * np.asarray(T)
    return out
