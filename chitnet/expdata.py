"""
Experimental (or digitised) data: unit and convention handling.

All curves are stored as chi*T per formula unit of dimer, in cm^3 K mol^-1, and all
exchange constants are reported in the -2J convention, in cm^-1.
"""
import numpy as np

K_TO_CM = 0.6950348
MUEFF2_TO_CHIT = 1 / 7.99723          # chi T = mu_eff^2 / 7.997 (cgs, mu_eff in muB)

# multiply a published J by this factor to obtain J in the -2J convention
CONVENTION_FACTOR = {"-2J": 1.0, "-J": 0.5, "+J": -0.5, "+2J": -1.0}


def to_chiT_per_dimer(T, y, quantity, per="dimer", units="cgs"):
    """Convert a measured quantity to chiT per dimer (cm^3 K mol^-1).

    quantity : 'chiT' | 'chi' | 'mueff' | 'inv_chi'
    per      : 'dimer' or 'metal' (data normalised per metal ion)
    units    : 'cgs' (cm^3 mol^-1) or 'SI' (m^3 mol^-1), for chi and chiT only
    """
    T, y = np.asarray(T, float), np.asarray(y, float)
    if quantity == "chiT":
        c = y
    elif quantity == "chi":
        c = y * T
    elif quantity == "inv_chi":
        c = T / y
    elif quantity == "mueff":
        c = y ** 2 * MUEFF2_TO_CHIT
        if per == "dimer":                 # mu_eff quoted per dimer already
            return c
    else:
        raise ValueError(quantity)
    if units == "SI" and quantity in ("chiT", "chi", "inv_chi"):
        c = c * 1e6 / (4 * np.pi) if quantity != "inv_chi" else c * 1e6 / (4 * np.pi)
    return c * (2.0 if per == "metal" else 1.0)


def J_to_minus2J(J, convention, unit="cm-1"):
    J = float(J) * CONVENTION_FACTOR[convention]
    return J * K_TO_CM if unit == "K" else J
