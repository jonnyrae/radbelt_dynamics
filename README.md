# radbelt1d

A 1D Fokker-Planck radial diffusion model for Earth's radiation belts, with a
plug-and-play, driver-based `D_LL` interface.

[![tests](https://github.com/jonnyrae/radbelt_dynamics/actions/workflows/tests.yml/badge.svg)](https://github.com/jonnyrae/radbelt_dynamics/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<!-- Add the Zenodo DOI badge here after the first archived release, e.g.:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

## What this is

`radbelt1d` solves the 1D radial diffusion equation for electron phase space
density (PSD) at fixed first and second adiabatic invariants (mu, K):

```
df/dt = L^2 d/dL [ D_LL / L^2 . df/dL ] - f/tau + S(L, t)
```

using an unconditionally stable, second-order Crank-Nicolson scheme
(theta = 0.5) with Dirichlet boundary conditions. Radial diffusion is the
dominant transport process shaping the outer electron radiation belt on
timescales of hours to days (Schulz & Lanzerotti, 1974), and this package
gives you a fast, well-tested 1D solver for it plus the surrounding
machinery (initial/boundary conditions, loss, magnetopause shadowing,
satellite data ingestion) needed to actually drive it with real or
synthetic geomagnetic activity.

The radial diffusion coefficient `D_LL` is the extensibility point of the
package: it is *anything callable* as `D_LL(L, drivers) -> ndarray` (day⁻¹),
where `drivers` is a mapping of named environmental quantities (e.g. `Kp`,
`Sym_H`, `Bz`, `V`, `Pdyn`) at the current time. This lets a `D_LL`
formalism be parameterised by whatever combination of solar-wind or
geomagnetic features it needs, not just Kp — including the four-component,
solar-wind-driven form of Murphy et al. (2023).

## Installation

Requires Python ≥ 3.9.

```bash
git clone https://github.com/jonnyrae/radbelt_dynamics.git
cd radbelt_dynamics
pip install -e .
```

Core dependencies (`numpy`, `scipy`, `matplotlib`) are installed
automatically. A few modules use optional, separately installable
dependencies and degrade gracefully (with a clear error at the point of use)
if they're missing:

| Extra | Installs | Enables |
|-------|----------|---------|
| `.[rbsp]`  | `cdflib`   | Loading Van Allen Probes (RBSP) ECT-REPT / MagEIS CDF data (`radbelt1d.data_loader.rbsp_fesa`, `radbelt1d.data_loader.rbsp_fedu`) |
| `.[goes]`  | `requests` | Downloading real-time GOES electron flux / Kp from NOAA SWPC (`radbelt1d.data_loader.goes`), and faster downloads generally (`radbelt1d.data_loader.omni`/`rbsp_fedu` fall back to `urllib` without it) |
| `.[sweep]` | `joblib`   | Parallel multi-core `mu` sweeps (`radbelt1d.sweep`); falls back to `concurrent.futures` if not installed |
| `.[dev]`   | `pytest`   | Running the test suite |

Accurate L* at the GOES position additionally requires
[SpacePy/IRBEM](https://spacepy.github.io/) (`pip install spacepy`), which
has its own build requirements and isn't listed as a pip extra here; without
it, `radbelt1d.data_loader.goes` falls back to the L* = 6.6 dipole
approximation.

Install everything at once for development:

```bash
pip install -e ".[dev,rbsp,goes,sweep]"
```

## Quick start

```python
from radbelt1d import RadialDiffusionSolver, initial_condition_gaussian

solver = RadialDiffusionSolver(N_L=121, dt_hours=0.5, dll_model="brautigam_albert")
f0 = initial_condition_gaussian(solver.L, f0=1e-4, L0=5.0, sigma=0.4)
result = solver.solve(t_total_days=10.0, f0=f0, Kp_func=2.0)

# result["t"]: time (days), result["L"]: L* grid, result["f"]: PSD (N_times x N_L)
```

Swap in a different, custom `D_LL` formalism by passing any callable:

```python
solver = RadialDiffusionSolver(
    dll_model=lambda L, drivers: 1e-9 * L**8 * (1 + drivers["Kp"]))
```

See [`examples/run_examples.py`](examples/run_examples.py) for complete,
runnable simulations (quiet time, a synthetic storm, a `D_LL` model
comparison, and solar-wind-feature-driven diffusion).

## Bundled D_LL formalisms

| Model | Registry alias | Drivers required | Reference |
|-------|-----------------|-------------------|-----------|
| Brautigam & Albert (2000) | `"brautigam_albert"` | `Kp` | Brautigam & Albert (2000), *JGR*, 105(A1), 291-309 |
| Ozeke et al. (2014) | `"ozeke"` | `Kp` | Ozeke et al. (2014), *JGR Space Physics*, 119, 1587-1605 |
| Murphy et al. (2023) | `"murphy_2023"` | `Sym_H`, `Bz`, `V`, `Pdyn` | Murphy et al. (2023), *Space Weather*, 21, e2023SW003440, doi:10.1029/2023SW003440 |

All three are `dataclass`-based implementations of the
`radbelt1d.diffusion.DiffusionCoefficient` protocol; each electric/magnetic
component of Ozeke and Murphy et al. can be toggled on or off independently.
`radbelt1d.diffusion.LogLinearDLL` also exposes the generic multi-linear
`log10(D_LL) = intercept + sum a_j * x_j` regression engine underlying the
Murphy et al. (2023) form, for fitting/plugging in your own coefficients.

## Boundary conditions

The outer boundary is anything callable as `bc(t_days) -> float`
(`radbelt1d.boundary.BoundaryCondition`). Built-in sources:

- **Synthetic** — a constant or a hand-written function of time (e.g.
  `radbelt1d.physics.kp_profile_storm` for a synthetic storm Kp profile).
- **Any satellite** — `radbelt1d.boundary.TimeSeries` wraps a time-tagged PSD
  array (with optional L* per sample) into a callable boundary; `build_boundary`
  applies running-mean smoothing and L*-aware mapping onto the solver's fixed
  outer boundary.
- **GOES** (`radbelt1d.data_loader.goes`) — downloads real-time GOES
  relativistic electron flux and Kp from NOAA SWPC and builds a ready-to-use
  `GOESBoundary` (requires the `goes` extra; optionally `spacepy` for IRBEM
  L*).
- **RBSP** — builds initial conditions and boundary series from Van Allen
  Probes ECT-REPT FESA (fixed-energy, `radbelt1d.load_rbsp`) or merged
  MagEIS+REPT FEDU (fixed first-invariant `mu`, the physically correct
  quantity conserved by radial diffusion, `radbelt1d.fixed_mu`) CDF files.
  Loading the CDFs themselves is in `radbelt1d.data_loader.rbsp_fesa` /
  `radbelt1d.data_loader.rbsp_fedu` (requires the `rbsp` extra) — either
  from files already on disk, or, for FEDU,
  `radbelt1d.data_loader.rbsp_fedu.download_rbsp_fedu_range(t_start, t_end)`
  fetches and caches them directly from NASA SPDF (one CDF per day per
  instrument; capped at a month by default via `max_days=`, since files run
  ~30-50 MB each — pass a larger `max_days=` explicitly for longer ranges).

## Real space-weather drivers: `radbelt1d.data_loader.omni`

`radbelt1d.data_loader.omni` downloads and parses NASA's OMNI2
low-resolution (hourly) dataset — Kp, Dst, IMF `Bz` (GSM), solar wind
speed, flow pressure, and dozens of other space-weather quantities — for
any date range, ready to drive the `D_LL` formalisms and loss/magnetopause
models with real history instead of a synthetic profile.

```python
from datetime import datetime, timezone
from radbelt1d.data_loader.omni import OMNIData

omni = OMNIData.from_range(
    datetime(2017, 9, 1, tzinfo=timezone.utc),
    datetime(2017, 10, 1, tzinfo=timezone.utc))

result = solver.solve(t_total_days=omni.t_days[-1], f0=f0, drivers=omni.drivers())
```

- **Every field is parsed**, not just the five the solver needs (`.kp`,
  `.dst`, `.bz_gsm`, `.plasma_speed`, `.flow_pressure`, `.ae`, `.al_index`,
  `.f10_7`, ... — see `_OMNI2_FIELDS` in `radbelt1d/data_loader/omni.py`),
  so the loader doubles as a general space-weather visualisation tool, not
  just a Kp source.
- **`.drivers()`** returns `{"Kp", "Bz", "V", "Pdyn", "Sym_H"}` as callables
  ready for `solver.solve(drivers=...)`; **`.driver_arrays()`** returns the
  raw-array form for `run_mu_sweep`'s `driver_data=`. Data gaps (fill/
  sentinel values in the source file) are dropped before interpolating, so
  a missing hour can't silently corrupt a run.
- **`Sym_H` caveat**: the low-resolution OMNI2 file has no true Sym-H index
  (that only exists in NASA's separate high-resolution 1-min/5-min OMNI
  dataset, a different format). `.drivers()` supplies hourly **Dst** under
  the key `"Sym_H"` as an approximation by default — physically the same
  quantity (ring current disturbance) at a coarser cadence, but it
  understates rapid storm-onset excursions relative to the true index
  Murphy et al. (2023) was fit against. Pass `use_dst_as_sym_h=False` to
  omit it.
- **Caching**: downloaded `omni2_{year}.dat` files are cached in a
  predictable, package-anchored `data_cache/omni_cache/` directory (resolved
  from the installed package's own location, not the caller's current
  working directory) — the same cache is reused whether this is called from
  the repo root, `notebooks/`, or anywhere else. Every loader in
  `radbelt1d.data_loader` shares this same predictable-cache-directory
  helper and a common HTTP-fetch-with-cache implementation
  (`radbelt1d.data_loader._cache`, `._http`), so all downloaded data lives
  under one `data_cache/` directory, in its own named subdirectory per
  source: `data_cache/goes_cache/`, `data_cache/omni_cache/`,
  `data_cache/rbsp_fedu_cache/`.
- Not re-exported from the top-level `radbelt1d` namespace (it does network
  I/O, like every submodule of `radbelt1d.data_loader`) — import it
  explicitly via `from radbelt1d.data_loader.omni import OMNIData`. No
  extra dependency is required: `requests` (from the `goes` extra) is used
  if present for faster downloads, otherwise it falls back to the standard
  library's `urllib`.

## Parallel mu sweeps

`radbelt1d.sweep.run_mu_sweep` runs the fixed-mu (90°) model for a list of
first-invariant (`mu`) values across a list of `D_LL` formalisms, dispatching
every `(mu, model)` solve to a separate worker **process** (via
[joblib](https://joblib.readthedocs.io/) if installed, else
`concurrent.futures.ProcessPoolExecutor`) rather than a thread — the solver
is NumPy/SciPy-bound, so threads would just serialize on the GIL.

Because Windows' `spawn` multiprocessing start method can't pickle closures,
lambdas, or live model instances across the process boundary, each task is
built from plain picklable data: driver histories travel as raw
`(doy_array, value_array)` pairs (the interpolating callables are rebuilt
*inside* the worker), and `D_LL` models travel as string keys
(`"brautigam_albert"`, `"ozeke"`, `"murphy_2023"`) instantiated fresh in the
worker, rather than as pickled model objects. Results come back as
`{mu: [(model_key, doy, L, psd2d), ...]}`.

```python
from radbelt1d import run_mu_sweep

by_mu = run_mu_sweep(
    fedu, mu_list=[200.0, 800.0], driver_data={"Kp": (kp_doy, kp_vals)},
    models=["brautigam_albert", "ozeke"],
    solver_kw=dict(L_min=2.0, L_max=6.6, N_L=61, dt_hours=2.0),
    boundary_L=6.6, t_total=4.0, doy_start=12.0, epoch=epoch,
    n_jobs=-1,   # -1 = all cores
)
```

`fedu` is a merged 90° FEDU spectrum from
`radbelt1d.data_loader.rbsp_fedu.load_rbsp_fedu` (local CDFs) or
`download_rbsp_fedu_range` (fetched from NASA SPDF on demand) — real RBSP
data either way.
[`examples/run_parallel_sweep.py`](examples/run_parallel_sweep.py)
is a fully self-contained, runnable version of the above that fabricates a
synthetic FEDU-like "orbit" in place of real RBSP data, so it needs no
`cdflib`/downloaded CDFs to try out the parallel dispatch mechanics:

```bash
python examples/run_parallel_sweep.py
```

As with `sweep.py` itself, the caller must guard execution under
`if __name__ == "__main__":`, and on Windows must be run from a terminal
(not an interactive Spyder/IPython console) or worker processes fail to
start.

## Package layout

Every module that downloads or parses an external file lives under
`radbelt1d.data_loader` and does nothing else; the physics/analysis
functions that consume the data it returns (initial conditions, boundary
series, dipole relations) stay in their own top-level modules and remain
directly importable from `radbelt1d` as before. None of `data_loader`'s
submodules are re-exported at the top level — import them explicitly.

| Module | Purpose |
|--------|---------|
| `radbelt1d.solver` | The Crank-Nicolson `RadialDiffusionSolver` |
| `radbelt1d.diffusion` | `D_LL` formalisms and the plug-in protocol/registry |
| `radbelt1d.physics` | Loss timescales, magnetopause shadowing, initial conditions, synthetic Kp storm profile |
| `radbelt1d.boundary` | Boundary-condition protocol, flux↔PSD conversion, satellite-agnostic `TimeSeries`/`build_boundary` |
| `radbelt1d.viz` | Plotting: `plot_results`, `plot_dll_comparison` |
| `radbelt1d.load_rbsp` | RBSP FESA physics: initial condition / boundary series from an already-loaded FESA dict |
| `radbelt1d.fixed_mu` | Fixed-mu (90°) physics: dipole `mu`↔energy relations, initial condition / boundary series from an already-loaded FEDU dict |
| `radbelt1d.sweep` | Parallel `mu` sweeps across models/drivers |
| `radbelt1d.data_loader.goes` | Real-time GOES (NOAA SWPC) data-driven boundary |
| `radbelt1d.data_loader.omni` | OMNI2 hourly space-weather loader (Kp, Dst, Bz, solar wind, ...) for `D_LL`/loss drivers |
| `radbelt1d.data_loader.rbsp_fesa` | RBSP ECT-REPT FESA (fixed-energy) CDF loading, from local files |
| `radbelt1d.data_loader.rbsp_fedu` | RBSP ECT MagEIS+REPT FEDU (fixed-mu/90°) CDF loading — from local files, or downloaded on demand from NASA SPDF |
| `radbelt1d.data_loader._cache`, `._http` | Shared predictable-cache-directory and HTTP-fetch-with-cache helpers used by every submodule above |

## Notebooks

For a guided, heavily-annotated walkthrough (rather than a plain script),
see [`notebooks/`](notebooks/):

- [`01_single_simulation.ipynb`](notebooks/01_single_simulation.ipynb) —
  every step of a normal run, driven by **real** solar-wind/geomagnetic
  history for the severe September 2017 storm (2017-09-01 to 2017-09-30):
  the physics being solved, building the solver, choosing a `D_LL`
  formalism, the initial condition, downloading and visualising real OMNI2
  drivers (`radbelt1d.data_loader.omni`, its own dedicated section), running `solve()`,
  visualizing results, loss/magnetopause physics, comparing formalisms, and
  feature-driven (Murphy et al. 2023) diffusion on the same real event.
- [`02_parallel_mu_sweep.ipynb`](notebooks/02_parallel_mu_sweep.ipynb) — the
  same depth of explanation for `run_mu_sweep`, on the *same* real RBSP +
  OMNI2 September 2017 data as the companion notebook: the fixed-mu
  physics, why parallel dispatch uses processes (not threads) and
  picklable task data, and a measured serial-vs-parallel timing comparison
  sweeping four GEO-referenced `mu` populations across all three bundled
  `D_LL` formalisms.

Both notebooks use real data for the same September 2017 window and need
network access on first run (RBSP MagEIS+REPT CDFs for `02_parallel_mu_sweep.ipynb`
also require the `rbsp` extra, i.e. `cdflib`); afterward both are served
from the predictable `data_cache/` directory described above — running
`01_single_simulation.ipynb` first means `02_parallel_mu_sweep.ipynb`
hits a warm cache and downloads nothing new. For a fully self-contained,
no-network version of the parallel-sweep mechanics (synthetic FEDU/drivers),
see [`examples/run_parallel_sweep.py`](examples/run_parallel_sweep.py) below.

## Examples and tests

```bash
# Runnable example simulations -> figures in examples/figures/
python examples/run_examples.py

# Parallel mu-sweep example (synthetic data; see "Parallel mu sweeps" above)
python examples/run_parallel_sweep.py

# Test suite (unit tests, a Method-of-Manufactured-Solutions convergence
# check against the production solver, and plotting smoke tests)
pip install -e ".[dev]"
pytest
```

## Citing

If you use `radbelt1d` in published work, please cite this software (see
[`CITATION.cff`](CITATION.cff); once archived on Zenodo, cite the specific
version DOI shown there) alongside the relevant physics references:

- Schulz, M., & Lanzerotti, L. J. (1974). *Particle Diffusion in the
  Radiation Belts*. Springer.
- Brautigam, D. H., & Albert, J. M. (2000). Radial diffusion analysis of
  outer radiation belt electrons during the October 9, 1990, magnetic storm.
  *JGR*, 105(A1), 291-309.
- Ozeke, L. G., Mann, I. R., Murphy, K. R., Rae, I. J., & Milling, D. K.
  (2014). Analytic expressions for ULF wave radiation belt radial diffusion
  coefficients. *JGR Space Physics*, 119, 1587-1605.
- Murphy, K. R., Sandhu, J., Rae, I. J., et al. (2023). A new four-component
  L*-dependent model for radial diffusion based on solar wind and
  magnetospheric drivers of ULF waves. *Space Weather*, 21, e2023SW003440.
  doi:10.1029/2023SW003440.

## Authors

I. Jonathan Rae, Kyle Murphy, Dylan Weston.

## License

MIT — see [LICENSE](LICENSE).
