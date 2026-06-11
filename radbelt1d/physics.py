"""
Loss processes, boundary geometry, and simulation setup helpers.
================================================================

Like the diffusion coefficients, the loss and magnetopause models take the
current *driver state* (a mapping of named environmental quantities) rather
than a bare Kp, so the whole physics layer shares one abstraction. The bundled
models below currently read ``drivers['Kp']``; a model parameterised on other
drivers (e.g. a Shue-style magnetopause from Pdyn and Bz) can be dropped in the
same way the diffusion coefficients can.

Also provides initial-condition profiles and a synthetic storm Kp profile for
driving the solver without observational data.

References
----------
Lyons, L. R., & Thorne, R. M. (1973). JGR, 78(13), 2142-2149.
Shprits, Y. Y., et al. (2008). JASTP, 70, 1694.
Carpenter, D. L., & Anderson, R. R. (1992). JGR, 97(A2), 1097.
Shue, J.-H., et al. (1997). JGR, 102(A5), 9497-9511.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .diffusion import Drivers, require_driver


# ---------------------------------------------------------------------------
# Loss processes
# ---------------------------------------------------------------------------

def loss_timescale(L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
    """Combined pitch-angle scattering loss timescale ``tau(L, Kp)`` in days.

    Reads ``drivers['Kp']``. Hiss inside the plasmapause, chorus outside, long
    lifetimes in the inner zone; plasmapause from Carpenter & Anderson (1992).

    If you drive D_LL purely by solar-wind features (no Kp), either also supply
    ``Kp`` for this loss model, or pass a custom ``loss_model`` to the solver.
    """
    L = np.asarray(L, dtype=float)
    Kp = require_driver(drivers, "Kp", "loss_timescale")
    L_pp = max(5.6 - 0.46 * Kp, 2.0)

    tau = np.full_like(L, np.inf)
    tau[L >= L_pp] = max(3.0 / max(Kp, 0.1), 0.5)   # chorus, outside plasmapause
    tau[L < L_pp] = max(10.0 - 1.5 * Kp, 1.0)        # hiss, inside plasmapause
    tau[L < 2.0] = 365.0                              # inner zone
    return tau


def magnetopause_loss(L: ArrayLike, f: NDArray[np.floating],
                      drivers: Drivers) -> NDArray[np.floating]:
    """Magnetopause shadowing: zero ``f`` beyond the last closed drift shell.

    Reads ``drivers['Kp']`` and uses a simplified Shue et al. (1997) standoff,
    ``L_max = 11.0 - 0.8 Kp`` (floored at 6.0). ``f`` is modified in place.
    """
    L = np.asarray(L, dtype=float)
    Kp = require_driver(drivers, "Kp", "magnetopause_loss")
    L_max = max(11.0 - 0.8 * Kp, 6.0)
    f[L > L_max] = 0.0
    return f


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------

def initial_condition_gaussian(L: ArrayLike, f0: float = 1e-5,
                               L0: float = 4.5, sigma: float = 0.5) -> NDArray[np.floating]:
    """Gaussian PSD profile, ``f = f0 exp(-(L-L0)^2 / 2 sigma^2)``."""
    L = np.asarray(L, dtype=float)
    return f0 * np.exp(-0.5 * ((L - L0) / sigma) ** 2)


def initial_condition_powerlaw(L: ArrayLike, f_ref: float = 1e-4,
                               L_ref: float = 6.6, n: float = -4.0) -> NDArray[np.floating]:
    """Power-law PSD profile, ``f = f_ref (L / L_ref)^n``."""
    L = np.asarray(L, dtype=float)
    return f_ref * (L / L_ref) ** n


# ---------------------------------------------------------------------------
# Synthetic activity driver
# ---------------------------------------------------------------------------

def kp_profile_storm(t_days: ArrayLike, t_onset: float = 2.0, t_peak: float = 2.5,
                     Kp_quiet: float = 2.0, Kp_max: float = 7.0,
                     t_decay: float = 1.5) -> NDArray[np.floating]:
    """Synthetic storm Kp profile: quiet, linear rise, exponential recovery."""
    t_days = np.asarray(t_days, dtype=float)
    Kp = np.full_like(t_days, Kp_quiet)

    rising = (t_days >= t_onset) & (t_days < t_peak)
    Kp[rising] = Kp_quiet + (Kp_max - Kp_quiet) * (
        (t_days[rising] - t_onset) / (t_peak - t_onset)
    )
    recovery = t_days >= t_peak
    Kp[recovery] = Kp_quiet + (Kp_max - Kp_quiet) * np.exp(
        -(t_days[recovery] - t_peak) / t_decay
    )
    return np.clip(Kp, 0.0, 9.0)
