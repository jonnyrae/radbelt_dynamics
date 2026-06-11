"""
Radial diffusion coefficient (D_LL) formalisms.
===============================================

This module is the extensibility point of the package. A radial diffusion
coefficient is *anything callable* with the signature::

    D_LL(L, drivers) -> ndarray              # units: day^-1

where ``L`` is the L* grid (an array) and ``drivers`` is a mapping of named
environmental quantities at the current time, e.g.
``{"Kp": 3.0, "Sym_H": -45.0, "Bz": -6.0, "V": 620.0, "Pdyn": 4.1}``. A model
reads whatever keys it needs and ignores the rest. This is what lets a model
be parameterised by features *other than* Kp.

That minimal contract is captured by the :class:`DiffusionCoefficient`
Protocol. To plug in a new formalism you can:

  * pass a bare function or lambda::

        solver = RadialDiffusionSolver(
            dll_model=lambda L, d: 1e-9 * L**8 * (1 + d["Kp"]))

  * implement a small class (recommended for anything with parameters),
    optionally giving it a ``name`` attribute used as a plot label.

Bundled formalisms
-------------------
  * :class:`BrautigamAlbert` — Brautigam & Albert (2000), reads ``Kp``.
  * :class:`Ozeke` — Ozeke et al. (2014), reads ``Kp``; electric/magnetic
    components toggle independently.
  * :class:`LogLinearDLL` — a generic ``log10(D_LL) = c + sum_j a_j * x_j``
    multi-linear-regression engine over *named, normalised* drivers. This is
    the functional form used by Murphy et al. (2023).
  * :class:`MurphyEtAl2023` — sums an electric and a magnetic
    :class:`LogLinearDLL` (the Murphy et al. 2023 structure). The published
    Table S2 coefficients are provided via :func:`murphy_2023`.

References
----------
Brautigam, D. H., & Albert, J. M. (2000). JGR, 105(A1), 291-309.
Ozeke, L. G., et al. (2014). JGR Space Physics, 119, 1587-1605.
Murphy, K. R., Sandhu, J., Rae, I. J., et al. (2023). A new four-component
    L*-dependent model for radial diffusion based on solar wind and
    magnetospheric drivers of ULF waves. Space Weather, 21, e2023SW003440.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable, Union, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


# A "driver state": named environmental quantities at one instant.
Drivers = Mapping[str, float]


def require_driver(drivers: Drivers, name: str, who: str = "model") -> float:
    """Fetch ``drivers[name]`` or raise a clear, actionable error.

    Centralising this gives every model and physics function the same helpful
    message when a required driver is missing.
    """
    try:
        return drivers[name]
    except (KeyError, TypeError) as exc:
        avail = ", ".join(sorted(drivers)) if isinstance(drivers, Mapping) else "(none)"
        raise KeyError(
            f"{who} requires driver '{name}', which was not supplied. "
            f"Available drivers: {avail or '(none)'}. Provide it via "
            f"solve(drivers={{'{name}': value_or_callable_of_t_days, ...}})."
        ) from exc


@runtime_checkable
class DiffusionCoefficient(Protocol):
    """Structural type for a radial diffusion coefficient.

    Any object callable as ``model(L, drivers)`` returning D_LL in day^-1
    satisfies this Protocol. ``drivers`` is a mapping of named environmental
    quantities at the current time. Implementations exposing a ``name`` string
    get nicer plot labels, but ``name`` is optional.
    """

    def __call__(self, L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
        ...


# ---------------------------------------------------------------------------
# Kp-parameterised formalisms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BrautigamAlbert:
    """Brautigam & Albert (2000) electromagnetic D_LL.

    ``D_LL^EM = 10^(0.506 Kp - 9.325) L^10``  [day^-1]. Reads ``drivers['Kp']``.
    """

    name: str = "Brautigam & Albert (2000)"

    def __call__(self, L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
        L = np.asarray(L, dtype=float)
        Kp = require_driver(drivers, "Kp", self.name)
        return 10.0 ** (0.506 * Kp - 9.325) * L ** 10


@dataclass(frozen=True)
class Ozeke:
    """Ozeke et al. (2014) D_LL from combined electric and magnetic ULF fields.

    ``D_LL^E = 2.16e-8  10^(0.71 Kp) L^6``,
    ``D_LL^B = 6.62e-13 10^(0.43 Kp) L^8``  [day^-1]. Reads ``drivers['Kp']``.
    Components toggle independently.
    """

    name: str = "Ozeke et al. (2014)"
    include_electric: bool = True
    include_magnetic: bool = True

    def __call__(self, L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
        L = np.asarray(L, dtype=float)
        Kp = require_driver(drivers, "Kp", self.name)
        total = np.zeros_like(L)
        if self.include_electric:
            total = total + 2.16e-8 * 10.0 ** (0.71 * Kp) * L ** 6
        if self.include_magnetic:
            total = total + 6.62e-13 * 10.0 ** (0.43 * Kp) * L ** 8
        return total


# ---------------------------------------------------------------------------
# Generic multi-linear-regression engine (the Murphy et al. 2023 form)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinearTerm:
    """One term ``a_j * normalise(x_j)`` in a :class:`LogLinearDLL`.

    Parameters
    ----------
    driver : str
        Name of the driver this term consumes. The special name matching the
        owning model's ``l_star_key`` (default ``"L_star"``) is fed the L* grid
        array rather than a scalar from the driver mapping.
    coeff : float
        The regression coefficient ``a_j`` (fit to the *normalised* input).
    vmin, vmax : float
        Min/max used to normalise the input to [0, 1] before applying ``coeff``
        (i.e. ``x' = (x - vmin) / (vmax - vmin)``). Defaults give the identity.
        These are the per-variable normalisation constants reported alongside
        the regression coefficients (Murphy et al. 2023, Table S2).
    """

    driver: str
    coeff: float
    vmin: float = 0.0
    vmax: float = 1.0

    def __post_init__(self):
        if self.vmax == self.vmin:
            raise ValueError(
                f"LinearTerm('{self.driver}') has vmin == vmax == {self.vmin}; "
                f"normalisation would divide by zero."
            )

    def normalise(self, x):
        return (np.asarray(x, dtype=float) - self.vmin) / (self.vmax - self.vmin)


@dataclass(frozen=True)
class LogLinearDLL:
    """Multi-linear regression of ``log10(D_LL)`` over named, normalised drivers.

    Implements ``log10(D_LL) = intercept + sum_j coeff_j * normalise_j(x_j)``
    and returns ``D_LL = 10 ** (...)`` in day^-1. This is the functional form
    of Murphy et al. (2023), Equations 3-4.

    The term whose ``driver`` equals ``l_star_key`` is evaluated on the L* grid
    array; all other terms read scalars from the ``drivers`` mapping.

    Notes
    -----
    The published Murphy et al. (2023) model was trained on L* in [3, 7]; values
    outside that range are extrapolation and should be treated with caution.
    """

    intercept: float
    terms: tuple[LinearTerm, ...] = field(default_factory=tuple)
    name: str = "log-linear D_LL"
    l_star_key: str = "L_star"

    def __call__(self, L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
        L = np.asarray(L, dtype=float)
        exponent = np.full_like(L, float(self.intercept))
        for term in self.terms:
            if term.driver == self.l_star_key:
                x = L
            else:
                x = require_driver(drivers, term.driver, self.name)
            exponent = exponent + term.coeff * term.normalise(x)
        return 10.0 ** exponent


@dataclass(frozen=True)
class MurphyEtAl2023:
    """Murphy et al. (2023) four-component L*-dependent D_LL.

    Sums a magnetic and an electric :class:`LogLinearDLL`, each a regression in
    ``(L*, Sym-H, Bz, V, Pdyn)``. Components toggle independently (the solver
    consumes the total). Use :func:`murphy_2023` for the published Table S2
    coefficients, or construct directly with your own coefficients.

    Required drivers: ``Sym_H`` (nT), ``Bz`` (nT, GSM), ``V`` (km/s),
    ``Pdyn`` (nPa). (L* is supplied by the solver grid.)
    """

    magnetic: LogLinearDLL
    electric: LogLinearDLL
    include_magnetic: bool = True
    include_electric: bool = True
    name: str = "Murphy et al. (2023)"

    def __call__(self, L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
        L = np.asarray(L, dtype=float)
        total = np.zeros_like(L)
        if self.include_magnetic:
            total = total + self.magnetic(L, drivers)
        if self.include_electric:
            total = total + self.electric(L, drivers)
        return total


# Murphy et al. (2023), Space Weather, doi:10.1029/2023SW003440,
# Supporting Information S1, Table S2. Each row is (driver, coeff, vmin, vmax):
# the regression slope a_j acts on the input normalised to [0, 1] by the
# train-set (vmin, vmax), so
#     log10(D_LL) = intercept + sum_j a_j * (x_j - vmin_j) / (vmax_j - vmin_j).
# The magnetic (B) and electric (E) components have independent coefficients AND
# independent normalisation ranges (they were fit on different data volumes).
_MURPHY_2023_TABLE_S2 = {
    "B": {
        "intercept": -0.33823768,
        "terms": (
            ("L_star", 4.2384115, 3.00001, 6.99997),
            ("Sym_H", -6.0111539, -215.000, 78.000),
            ("Bz", -2.7546722, -30.4600, 28.2700),
            ("V", 1.3773411, 239.800, 924.400),
            ("Pdyn", 8.7776065, 0.0500000, 40.1100),
        ),
    },
    "E": {
        "intercept": -1.9675309,
        "terms": (
            ("L_star", 4.6635730, 3.00009, 6.99997),
            ("Sym_H", -3.2927855, -169.000, 59.0000),
            ("Bz", -1.5571645, -19.9500, 23.1500),
            ("V", 1.7016774, 244.100, 924.400),
            ("Pdyn", 4.9563413, 0.0700000, 40.1100),
        ),
    },
}


def _murphy_component(key: str, name: str) -> LogLinearDLL:
    spec = _MURPHY_2023_TABLE_S2[key]
    terms = tuple(LinearTerm(d, c, vmin=lo, vmax=hi)
                  for d, c, lo, hi in spec["terms"])
    return LogLinearDLL(intercept=spec["intercept"], terms=terms, name=name)


def murphy_2023(include_magnetic: bool = True,
                include_electric: bool = True) -> MurphyEtAl2023:
    """Murphy et al. (2023) D_LL with the published Table S2 coefficients.

    Total D_LL = D_LL^B + D_LL^E, each a log-linear regression in
    (L*, Sym-H, Bz, V, Pdyn). Required drivers: ``Sym_H`` (nT), ``Bz`` (nT),
    ``V`` (km/s), ``Pdyn`` (nPa); L* is supplied by the solver grid.

    Coefficients: Murphy et al. (2023), Space Weather, doi:10.1029/2023SW003440,
    Supporting Information S1, Table S2. Trained on L* in [3, 7]; outside that
    range is extrapolation. Note that during extreme dynamic pressure the model
    can return D_LL > 10/day, where the radial-diffusion approximation itself
    starts to break down (Murphy et al. 2023, Section 5).

    Parameters
    ----------
    include_magnetic, include_electric : bool
        Toggle the two components (both on -> total).
    """
    return MurphyEtAl2023(
        magnetic=_murphy_component("B", "Murphy et al. (2023) D_LL^B"),
        electric=_murphy_component("E", "Murphy et al. (2023) D_LL^E"),
        include_magnetic=include_magnetic,
        include_electric=include_electric,
        name="Murphy et al. (2023)",
    )


# ---------------------------------------------------------------------------
# Convenience registry & resolver
# ---------------------------------------------------------------------------

#: String aliases for bundled, ready-to-use formalisms. ``'murphy_2023'``
#: requires solar-wind drivers (Sym_H, Bz, V, Pdyn) to be supplied to solve();
#: it raises a clear error if they are missing.
DLL_MODELS: dict[str, DiffusionCoefficient] = {
    "brautigam_albert": BrautigamAlbert(),
    "ozeke": Ozeke(),
    "murphy_2023": murphy_2023(),
}

DLLSpec = Union[str, DiffusionCoefficient, Callable[[ArrayLike, Drivers], NDArray]]


def get_dll_model(spec: DLLSpec) -> DiffusionCoefficient:
    """Resolve a D_LL specification (string alias or callable) into a callable."""
    if isinstance(spec, str):
        try:
            return DLL_MODELS[spec]
        except KeyError as exc:
            known = ", ".join(sorted(DLL_MODELS))
            raise KeyError(
                f"Unknown D_LL model '{spec}'. Known aliases: {known}. "
                f"Alternatively pass any callable D_LL(L, drivers)."
            ) from exc
    if callable(spec):
        return spec
    raise TypeError(
        f"D_LL model must be a string alias or a callable D_LL(L, drivers), "
        f"got {type(spec).__name__}."
    )


def model_label(model: DiffusionCoefficient, default: str = "custom D_LL") -> str:
    """Best-effort human-readable label for a D_LL model (for plot legends)."""
    return getattr(model, "name", default)
