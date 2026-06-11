"""
Crank-Nicolson solver for the 1D radial diffusion equation.
===========================================================

Solves the phase space density f(L*, t) at fixed first (mu) and second (K)
adiabatic invariants::

    df/dt = L^2 d/dL [ D_LL / L^2 . df/dL ] - f/tau + S(L, t)

with Dirichlet boundary conditions, using Crank-Nicolson (theta = 0.5):
unconditionally stable, second-order in space and time.

The physics (D_LL, loss, magnetopause) is evaluated against a *driver state* --
a mapping of named environmental quantities at the current time. Drivers are
supplied to :meth:`RadialDiffusionSolver.solve` as constants or callables of
time; at each step they are sampled at the temporal midpoint and passed to the
models. This is what lets D_LL be parameterised by features other than Kp (e.g.
Sym-H, Bz, V, Pdyn).

The optional source term ``S`` lets the Method of Manufactured Solutions drive
this solver directly (see ``tests/``); it is also useful for prescribed sources.

References
----------
Schulz, M., & Lanzerotti, L. J. (1974). Particle Diffusion in the Radiation Belts.
Crank, J., & Nicolson, P. (1947). Proc. Camb. Phil. Soc. 43, 50-67.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded

from .diffusion import DLLSpec, Drivers, get_dll_model
from .physics import loss_timescale, magnetopause_loss


# A driver value is either a constant or a function of time (days).
DriverValue = Union[float, Callable[[float], float]]
SourceFunc = Callable[[NDArray[np.floating], float], NDArray[np.floating]]


def _as_time_function(value: DriverValue) -> Callable[[float], float]:
    """Coerce a constant-or-callable into a callable ``g(t_days) -> float``."""
    if callable(value):
        return value
    const = float(value)
    return lambda t, _c=const: _c


class RadialDiffusionSolver:
    """1D Fokker-Planck radial diffusion solver (Crank-Nicolson).

    Parameters
    ----------
    L_min, L_max : float
        Inner and outer L* boundaries.
    N_L : int
        Number of grid points, inclusive of both boundaries.
    dt_hours : float
        Time step in hours.
    dll_model : str or callable
        Diffusion coefficient: a registry alias (``'brautigam_albert'``,
        ``'ozeke'``) or any callable ``D_LL(L, drivers)`` returning day^-1.
        See :mod:`radbelt1d.diffusion`.
    loss_model : callable, optional
        ``tau(L, drivers) -> ndarray`` in days. Defaults to
        :func:`radbelt1d.physics.loss_timescale`. Return ``inf`` everywhere to
        disable losses.
    """

    def __init__(self, L_min: float = 1.0, L_max: float = 7.0, N_L: int = 121,
                 dt_hours: float = 1.0, dll_model: DLLSpec = "brautigam_albert",
                 loss_model: Optional[Callable] = None):
        if N_L < 3:
            raise ValueError("N_L must be at least 3 (two boundaries + interior).")
        self.L: NDArray[np.floating] = np.linspace(L_min, L_max, N_L)
        self.dL: float = float(self.L[1] - self.L[0])
        self.dt: float = dt_hours / 24.0
        self.N_L: int = N_L
        self.dll_model = get_dll_model(dll_model)
        self.loss_model = loss_model if loss_model is not None else loss_timescale

    # -- assembly ----------------------------------------------------------

    def _coefficients(self, drivers: Drivers):
        """Build the Crank-Nicolson coupling coefficients for a driver state.

        Returns the implicit banded matrix ``A_band`` (3 x N_int), the explicit
        bands ``(B_sub, B_main, B_sup)``, and the half-grid coupling arrays
        ``s_minus`` / ``s_plus`` (needed for the boundary terms).
        """
        L, dL, dt, N = self.L, self.dL, self.dt, self.N_L

        D_tilde = np.asarray(self.dll_model(L, drivers), dtype=float) / L ** 2
        # D~ at interfaces i+1/2 for i = 0 .. N-2.
        D_half = 0.5 * (D_tilde[:-1] + D_tilde[1:])

        # Interior point i (1 .. N-2): lower interface (i-1/2) -> D_half[i-1],
        # upper interface (i+1/2) -> D_half[i].
        coef = 0.5 * dt * L[1:-1] ** 2 / dL ** 2
        s_minus = coef * D_half[:-1]
        s_plus = coef * D_half[1:]

        tau = np.asarray(self.loss_model(L[1:-1], drivers), dtype=float)
        loss = np.where(np.isfinite(tau), 0.5 * dt / tau, 0.0)

        N_int = N - 2
        A_main = 1.0 + s_minus + s_plus + loss
        B_main = 1.0 - s_minus - s_plus - loss

        A_band = np.zeros((3, N_int))
        A_band[0, 1:] = -s_plus[:-1]
        A_band[1, :] = A_main
        A_band[2, :-1] = -s_minus[1:]

        return A_band, (s_minus[1:], B_main, s_plus[:-1]), s_minus, s_plus

    # -- integration -------------------------------------------------------

    def solve(self, t_total_days: float, f0: ArrayLike,
              drivers: Optional[Mapping[str, DriverValue]] = None,
              Kp_func: Optional[DriverValue] = None,
              f_inner: float = 0.0,
              f_outer_func: Optional[DriverValue] = None,
              source_func: Optional[SourceFunc] = None,
              store_every: int = 1, apply_mp_shadow: bool = True) -> dict:
        """Integrate the radial diffusion equation forward in time.

        Parameters
        ----------
        t_total_days : float
            Total simulation time in days.
        f0 : array_like
            Initial PSD on the L* grid (length ``N_L``).
        drivers : mapping, optional
            ``{name: constant_or_callable_of_t_days}`` for every environmental
            quantity the models need, e.g.
            ``{"Sym_H": symh_fn, "Bz": bz_fn, "V": v_fn, "Pdyn": p_fn,
            "Kp": kp_fn}``. Sampled at each step's temporal midpoint.
        Kp_func : float or callable, optional
            Backward-compatible shortcut for ``drivers={'Kp': Kp_func}``. If
            both are given, an explicit ``drivers['Kp']`` wins. If neither
            ``drivers`` nor ``Kp_func`` is supplied, a quiet ``Kp = 2`` default
            is used (so the bundled Kp-based physics still runs).
        f_inner : float
            Inner-boundary PSD (held constant in time).
        f_outer_func : float or callable, optional
            Outer-boundary PSD vs time. Defaults to the initial outer value.
        source_func : callable, optional
            ``S(L_interior, t_days) -> ndarray`` of length ``N_L - 2``, added to
            the RHS at the temporal midpoint (used by MMS verification).
        store_every : int
            Store every ``store_every`` steps. The initial and final states are
            *always* stored regardless of this value.
        apply_mp_shadow : bool
            Apply magnetopause shadowing each step.

        Returns
        -------
        dict
            Keys ``'t'`` (days), ``'L'``, ``'f'`` (N_times x N_L), and ``'Kp'``
            (the Kp at each stored time if present in the drivers, else NaN).
        """
        f0 = np.asarray(f0, dtype=float)
        if f0.shape != (self.N_L,):
            raise ValueError(f"f0 has shape {f0.shape}, expected ({self.N_L},).")

        # ---- Assemble the driver set ----
        driver_spec: dict[str, DriverValue] = dict(drivers) if drivers else {}
        if Kp_func is not None and "Kp" not in driver_spec:
            driver_spec["Kp"] = Kp_func
        if not driver_spec:
            driver_spec = {"Kp": 2.0}   # preserve historic quiet-time default
        driver_fns = {name: _as_time_function(val) for name, val in driver_spec.items()}

        def driver_state(t_days: float) -> dict:
            return {name: float(fn(t_days)) for name, fn in driver_fns.items()}

        N_steps = int(np.ceil(t_total_days / self.dt))
        f_outer_func = _as_time_function(
            f_outer_func if f_outer_func is not None else float(f0[-1]))

        # Storage schedule: always include the first and last step.
        store_set = set(range(0, N_steps + 1, max(store_every, 1)))
        store_set.update({0, N_steps})
        store_idx = sorted(store_set)
        index_of = {step: k for k, step in enumerate(store_idx)}

        f = f0.copy()
        f_stored = np.zeros((len(store_idx), self.N_L))
        t_stored = np.zeros(len(store_idx))
        Kp_stored = np.full(len(store_idx), np.nan)

        env0 = driver_state(0.0)
        f_stored[0] = f
        t_stored[0] = 0.0
        Kp_stored[0] = env0.get("Kp", np.nan)

        L_int = self.L[1:-1]

        for n in range(N_steps):
            t_n = n * self.dt
            t_mid = t_n + 0.5 * self.dt
            t_np1 = (n + 1) * self.dt
            env = driver_state(t_mid)

            A_band, (B_sub, B_main, B_sup), s_minus, s_plus = self._coefficients(env)

            f_int = f[1:-1]
            rhs = B_main * f_int
            rhs[1:] += B_sub * f_int[:-1]
            rhs[:-1] += B_sup * f_int[1:]

            # Dirichlet boundary contributions (CN averages old and new BC).
            f_R_old = f_outer_func(t_n)
            f_R_new = f_outer_func(t_np1)
            rhs[0] += s_minus[0] * (f_inner + f_inner)
            rhs[-1] += s_plus[-1] * (f_R_old + f_R_new)

            if source_func is not None:
                rhs += self.dt * source_func(L_int, t_mid)

            f_new_int = np.maximum(solve_banded((1, 1), A_band, rhs), 0.0)

            f[0] = f_inner
            f[1:-1] = f_new_int
            f[-1] = f_R_new

            if apply_mp_shadow:
                f = magnetopause_loss(self.L, f, env)

            step = n + 1
            if step in index_of:
                k = index_of[step]
                f_stored[k] = f
                t_stored[k] = t_np1
                Kp_stored[k] = env.get("Kp", np.nan)

        return {"t": t_stored, "L": self.L.copy(), "f": f_stored, "Kp": Kp_stored}
