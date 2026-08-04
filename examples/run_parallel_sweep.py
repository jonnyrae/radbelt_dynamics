"""
Parallel mu-sweep example for the radbelt1d package.
=====================================================

Demonstrates :func:`radbelt1d.run_mu_sweep`: running the fixed-mu (90-degree)
model for several first-invariant (mu) values, each across several D_LL
formalisms, with every (mu, model) solve dispatched to a separate worker
process (via joblib if installed, else ``concurrent.futures.ProcessPoolExecutor``
-- see ``radbelt1d/sweep.py``).

This uses a small in-memory *synthetic* stand-in for a merged RBSP
MagEIS+REPT FEDU spectrum (an oscillating L(t) "orbit" with a power-law
energy spectrum) so the example is self-contained -- no real RBSP CDF files
or the ``cdflib``-dependent ``rbsp`` extra are required. Swap
``_synthetic_fedu()`` for
:func:`radbelt1d.data_loader.rbsp_fedu.load_rbsp_fedu` (local files) or
:func:`~radbelt1d.data_loader.rbsp_fedu.download_rbsp_fedu_range`
(downloaded on demand) to run this on real data.

Requires the package to be installed (``pip install -e .`` from the repo
root). Run::

    python examples/run_parallel_sweep.py

Multiprocessing note (see ``radbelt1d/sweep.py``): this script's
``if __name__ == "__main__":`` guard is required -- on Windows (spawn start
method) it must be run from a terminal, not an interactive Spyder/IPython
console, or worker processes fail to start.

Figures are written to ``examples/figures/`` (gitignored).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radbelt1d import run_mu_sweep, kp_profile_storm

FIG_DIR = Path(__file__).resolve().parent / "figures"


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


def _synthetic_fedu(doy_start: float = 10.0, doy_end: float = 14.0,
                    samples_per_orbit: int = 60, orbit_period_days: float = 0.375,
                    L_perigee: float = 2.0, L_apogee: float = 6.6,
                    n_energy: int = 25, e_min: float = 0.03, e_max: float = 8.0,
                    seed: int = 0) -> dict:
    """Fabricate a plausible 90-deg FEDU-like dict for this example.

    Mimics an RBSP-style elliptical orbit: L oscillates sinusoidally between
    perigee and apogee once per ``orbit_period_days`` (~9 h, like RBSP); the
    energy spectrum follows a soft power law (``E^-3``) whose amplitude is
    modulated by a synthetic "storm" bump in time, so mu-dependent D_LL
    differences are visible in the sweep output. Real usage would call
    :func:`radbelt1d.data_loader.rbsp_fedu.load_rbsp_fedu` (or
    :func:`~radbelt1d.data_loader.rbsp_fedu.download_rbsp_fedu_range`)
    instead.
    """
    rng = np.random.default_rng(seed)
    dt = orbit_period_days / samples_per_orbit
    doy = np.arange(doy_start, doy_end, dt)
    phase = 2 * np.pi * (doy - doy_start) / orbit_period_days
    L = 0.5 * (L_apogee + L_perigee) + 0.5 * (L_apogee - L_perigee) * np.sin(phase)

    energy = np.logspace(np.log10(e_min), np.log10(e_max), n_energy)   # MeV
    storm = np.exp(-0.5 * ((doy - 0.5 * (doy_start + doy_end)) / 0.6) ** 2)
    amp = 2000.0 * (1.0 + 3.0 * storm)
    flux = amp[:, None] * (energy[None, :] / 0.3) ** -3.0
    flux *= 1.0 + 0.03 * rng.standard_normal(flux.shape)
    return dict(doy=doy, L=L, energy=energy, flux=np.clip(flux, 1.0, None))


def main():
    print("=" * 60)
    print("Parallel mu-sweep (synthetic FEDU stand-in)")
    print("=" * 60)

    fedu = _synthetic_fedu()
    doy = fedu["doy"]
    doy_start = doy[0] + 2 * 0.375   # a couple of orbits in, so the fixed-mu
                                     # IC has real "last half orbit" data before it
    t_total = doy[-1] - doy_start

    # Kp drives the bundled loss/magnetopause models and the Kp-based D_LL
    # formalisms; built on the same time base as the synthetic FEDU "orbit".
    kp = kp_profile_storm(doy - doy[0], t_onset=1.0, t_peak=2.0,
                          Kp_quiet=2.0, Kp_max=6.0, t_decay=1.0)
    driver_data = {"Kp": (doy, kp)}

    mu_list = [200.0, 800.0]                        # MeV/G
    models = ["brautigam_albert", "ozeke"]
    solver_kw = dict(L_min=2.0, L_max=6.6, N_L=61, dt_hours=2.0)

    by_mu = run_mu_sweep(
        fedu, mu_list=mu_list, driver_data=driver_data, models=models,
        solver_kw=solver_kw, boundary_L=6.6, t_total=t_total,
        doy_start=doy_start, epoch=datetime(2017, 1, 1, tzinfo=timezone.utc),
        store_every=6, n_jobs=-1, verbose=5,
    )

    fig, axes = plt.subplots(1, len(mu_list), figsize=(6 * len(mu_list), 5),
                             constrained_layout=True, sharey=True)
    for ax, mu in zip(axes, mu_list):
        for model_key, doy_out, L, psd2d in by_mu[mu]:
            mask = psd2d[-1] > 0
            ax.semilogy(L[mask], psd2d[-1][mask], "-", lw=2, label=model_key)
        ax.set_xlabel("L*")
        ax.set_ylabel("PSD")
        ax.set_title(f"mu = {mu:.0f} MeV/G, final-time PSD")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    _save(fig, "parallel_mu_sweep.png")

    print("\nSummary:")
    for mu, panels in by_mu.items():
        for model_key, doy_out, L, psd2d in panels:
            print(f"  mu={mu:>5.0f} MeV/G  {model_key:16s} "
                 f"psd2d shape={psd2d.shape}  "
                 f"range=({psd2d.min():.2e}, {psd2d.max():.2e})")

    return by_mu


if __name__ == "__main__":
    main()
    print("\nDone.")
