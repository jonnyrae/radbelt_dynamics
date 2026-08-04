"""
radbelt1d a 1D Fokker-Planck radial diffusion model for Earth's radiation belts.
================================================================================

Solves the 1D radial diffusion equation for phase space density at fixed
adiabatic invariants (Crank-Nicolson). The radial diffusion coefficient D_LL is
a *plug-and-play* component: pass any callable ``D_LL(L, drivers)`` to the
solver, where ``drivers`` is a mapping of named environmental quantities. This
supports models parameterised by features other than Kp (e.g. Sym-H, Bz, V,
Pdyn -- the Murphy et al. 2023 form).

Quick start
-----------
>>> from radbelt1d import RadialDiffusionSolver, initial_condition_gaussian
>>> solver = RadialDiffusionSolver(N_L=121, dt_hours=0.5, dll_model="brautigam_albert")
>>> f0 = initial_condition_gaussian(solver.L, f0=1e-4, L0=5.0, sigma=0.4)
>>> result = solver.solve(t_total_days=10.0, f0=f0, Kp_func=2.0)
>>> result["f"].shape[1] == solver.N_L
True
"""

from __future__ import annotations

from .diffusion import (
    DiffusionCoefficient,
    Drivers,
    require_driver,
    BrautigamAlbert,
    Ozeke,
    LinearTerm,
    LogLinearDLL,
    MurphyEtAl2023,
    murphy_2023,
    DLL_MODELS,
    get_dll_model,
    model_label,
)
from .physics import (
    loss_timescale,
    magnetopause_loss,
    initial_condition_gaussian,
    initial_condition_powerlaw,
    kp_profile_storm,
)
from .boundary import (
    BoundaryCondition,
    TimeSeries,
    flux_to_psd,
    psd_to_flux,
    map_to_solver_boundary,
    build_boundary,
)
from .solver import RadialDiffusionSolver
from .viz import plot_results, plot_dll_comparison


from .load_rbsp import (initial_condition_from_rbsp,
                        rbsp_boundary_series)
from .fixed_mu import (initial_condition_fixed_mu,
                       fixed_mu_boundary_series, fixed_mu_energy,
                       mu_from_energy, fedu_psd_at_mu)

from .sweep import run_mu_sweep

try:  # single source of truth is pyproject.toml; resolved once installed
    from importlib.metadata import version as _version, PackageNotFoundError as _PNF
    __version__ = _version("radbelt1d")
except _PNF:  # running from a source tree without installation
    __version__ = "2.1.0+local"

__all__ = [
    # diffusion coefficients (the plug-point)
    "DiffusionCoefficient",
    "Drivers",
    "require_driver",
    "BrautigamAlbert",
    "Ozeke",
    "LinearTerm",
    "LogLinearDLL",
    "MurphyEtAl2023",
    "murphy_2023",
    "DLL_MODELS",
    "get_dll_model",
    "model_label",
    # physics setup
    "loss_timescale",
    "magnetopause_loss",
    "initial_condition_gaussian",
    "initial_condition_powerlaw",
    "kp_profile_storm",
    # boundary conditions (the new extensibility point)
    "BoundaryCondition",
    "TimeSeries",
    "flux_to_psd",
    "psd_to_flux",
    "map_to_solver_boundary",
    "build_boundary",
    # solver
    "RadialDiffusionSolver",
    # visualisation
    "plot_results",
    "plot_dll_comparison",
    # RBSP data (fixed-energy) -- loading itself is in radbelt1d.data_loader.rbsp_fesa
    "initial_condition_from_rbsp",
    "rbsp_boundary_series",
    # fixed-mu (90-degree) from FEDU -- loading itself is in radbelt1d.data_loader.rbsp_fedu
    "initial_condition_fixed_mu",
    "fixed_mu_boundary_series",
    "fixed_mu_energy",
    "mu_from_energy",
    "fedu_psd_at_mu",
    # parallel sweep
    "run_mu_sweep", 
]
    
