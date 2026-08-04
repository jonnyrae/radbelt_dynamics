"""
radbelt1d.sweep -- parallel parameter sweeps over the radial diffusion solver.
==============================================================================

:func:`run_mu_sweep` runs the fixed-mu (90 deg) model for a list of mu values
across a list of D_LL models, dispatching every (mu, model) solve to worker
processes (joblib if installed, else concurrent.futures). The expensive FEDU
data stays in the parent; only small per-solve arrays are sent to workers.

Multiprocessing note
--------------------
The CALLER must guard execution under ``if __name__ == "__main__":``. On Windows
(spawn start method) run from a terminal, NOT an interactive Spyder/IPython
console, or worker processes fail to start.
"""
from __future__ import annotations

import numpy as np

from .solver import RadialDiffusionSolver
from .boundary import flux_to_psd, TimeSeries, build_boundary
from .diffusion import Ozeke, BrautigamAlbert, murphy_2023
from .fixed_mu import initial_condition_fixed_mu, fixed_mu_boundary_series

# instantiate fresh per worker (avoids pickling model instances)
_MODEL_CTORS = {"ozeke": Ozeke, "brautigam_albert": BrautigamAlbert,
                "murphy_2023": murphy_2023}


def _sweep_task(task):
    """One (mu, model) solve. Top-level + picklable args (spawn-safe)."""
    t0 = task["doy_start"]

    def _interp(doy, vals):                  # built in-process (lambdas aren't pickled)
        vals = np.asarray(vals, float); doy = np.asarray(doy, float)
        g = np.isfinite(vals); d, v = doy[g], vals[g]
        return lambda t: float(np.interp(t0 + t, d, v, left=v[0], right=v[-1]))

    drivers = {name: _interp(dy, vv) for name, (dy, vv) in task["driver_data"].items()}

    psd = flux_to_psd(np.asarray(task["bnd_flux"], float),
                      E_MeV=task["bnd_energy"], delta_E_MeV=1.0)
    lstar = np.full(psd.shape, float(task["L_outer"]))
    ts = TimeSeries(t_days=np.asarray(task["bnd_doy"], float) - t0, psd=psd,
                    epoch=task["epoch"], lstar=lstar,
                    E_MeV=task["bnd_energy"], label=task["label"])
    bc = build_boundary(ts, L_outer=task["L_outer"], smooth_hours=3.0)

    model = _MODEL_CTORS[task["model_key"]]()
    solver = RadialDiffusionSolver(dll_model=model, **task["solver_kw"])
    res = solver.solve(t_total_days=task["t_total"], f0=task["f0"],
                       drivers=drivers, f_outer_func=bc,
                       store_every=task["store_every"])
    doy = t0 + np.array(res["t"])
    return (task["mu"], task["model_key"], doy, solver.L, np.array(res["f"]))


def _dispatch(tasks, n_jobs, verbose):
    try:
        from joblib import Parallel, delayed
        return Parallel(n_jobs=n_jobs, verbose=verbose)(
            delayed(_sweep_task)(t) for t in tasks)
    except ImportError:
        import os
        from concurrent.futures import ProcessPoolExecutor, as_completed
        workers = (os.cpu_count() or 1) if n_jobs in (-1, None) else int(n_jobs)
        out = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_sweep_task, t) for t in tasks]):
                out.append(fut.result())
        return out


def run_mu_sweep(fedu, mu_list, driver_data, models, *,
                 solver_kw, boundary_L, t_total, doy_start, epoch,
                 boundary_tol=0.1, store_every=4, n_jobs=-1, verbose=10):
    """Run the fixed-mu model for each mu across `models`, in parallel.

    For each mu this builds the fixed-mu (90 deg) initial condition and a
    fixed-mu RBSP-FEDU boundary at ``boundary_L`` (at energy E(boundary_L, mu)),
    then dispatches every (mu, model) solve to worker processes.

    Parameters
    ----------
    fedu : dict
        Merged 90-deg FEDU spectrum from
        :func:`radbelt1d.data_loader.rbsp_fedu.load_rbsp_fedu` (or
        :func:`~radbelt1d.data_loader.rbsp_fedu.download_rbsp_fedu_range`).
    mu_list : iterable of float
        First-invariant values to sweep (MeV/G).
    driver_data : dict
        ``{name: (doy_array, value_array)}`` for every driver the models need,
        e.g. ``{"Kp": (kp_doy, kp), "Sym_H": (omni_doy, symh), ...}``. The raw
        arrays are picklable; the interpolators are rebuilt inside each worker.
    models : list of str
        D_LL model keys: any of ``"ozeke"``, ``"brautigam_albert"``,
        ``"murphy_2023"``.
    solver_kw : dict
        ``dict(L_min, L_max, N_L, dt_hours)``; ``L_max`` should equal ``boundary_L``.
    boundary_L : float
        Outer-boundary L (RBSP FEDU sampled near here for each mu).
    t_total : float
        Simulation length in days.
    doy_start : float
        Day-of-year of the window start (for time alignment with the drivers).
    epoch : datetime
        UTC time at t = 0 (for the boundary TimeSeries).
    boundary_tol : float
        L tolerance for selecting FEDU boundary crossings.
    store_every : int
        Store every Nth step (first and last are always stored).
    n_jobs : int
        Parallel workers (-1 = all cores; joblib convention).
    verbose : int
        joblib verbosity (progress printing).

    Returns
    -------
    dict
        ``{mu: [(model_key, doy, L, psd2d), ...]}`` -- panels per mu, with models
        in the order given.

    Notes
    -----
    Uses multiprocessing. The CALLER must guard execution under
    ``if __name__ == "__main__":`` and, on Windows, run from a terminal (not an
    interactive Spyder/IPython console), or worker spawning will fail.
    """
    unknown = set(models) - set(_MODEL_CTORS)
    if unknown:
        raise ValueError(f"unknown model keys {sorted(unknown)}; "
                         f"choose from {sorted(_MODEL_CTORS)}")

    L_grid = np.linspace(solver_kw["L_min"], solver_kw["L_max"], solver_kw["N_L"])
    mu_list = list(mu_list)

    tasks = []
    for mu in mu_list:
        f0 = initial_condition_fixed_mu(fedu, L_grid, mu, doy_start)
        bnd_doy, bnd_flux, E_bnd = fixed_mu_boundary_series(
            fedu, boundary_L, mu, tol=boundary_tol)
        label = (f"RBSP 90deg FEDU @ L={boundary_L:g}, "
                 f"E={E_bnd:.2f} MeV (mu={mu:.0f})")
        for model in models:
            tasks.append(dict(mu=mu, model_key=model, f0=f0,
                              bnd_doy=bnd_doy, bnd_flux=bnd_flux, bnd_energy=E_bnd,
                              L_outer=boundary_L, label=label,
                              driver_data=driver_data, solver_kw=solver_kw,
                              t_total=t_total, doy_start=doy_start, epoch=epoch,
                              store_every=store_every))

    results = _dispatch(tasks, n_jobs, verbose)

    by_mu = {}
    for mu, key, doy, L, psd2d in results:
        by_mu.setdefault(mu, []).append((key, doy, L, psd2d))
    order = {k: i for i, k in enumerate(models)}
    for mu in by_mu:
        by_mu[mu].sort(key=lambda p: order.get(p[0], 99))
    return by_mu