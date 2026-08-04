"""
Plotting helpers for the 1D radial diffusion model.
===================================================

  * :func:`plot_results` — three-panel overview of a single simulation.
  * :func:`plot_dll_comparison` — compare two simulations run with different
    D_LL formalisms, plus the coefficient curves across a set of driver states.

Functions return Matplotlib figures and never call ``plt.show`` / ``savefig``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm

from .diffusion import DiffusionCoefficient, model_label


def _positive_floor(f: np.ndarray, floor: float = 1e-20) -> np.ndarray:
    return np.maximum(f, floor)


def plot_results(result: dict, title: str = "1D Radial Diffusion Simulation"):
    """Three-panel overview: L*-t PSD map, radial snapshots, Kp profile.

    The Kp panel is drawn only if Kp was tracked (finite values in the result).
    """
    t, L, f, Kp = result["t"], result["L"], result["f"], result["Kp"]
    has_kp = np.isfinite(Kp).any()

    n_panels = 3 if has_kp else 2
    ratios = [3, 2, 1] if has_kp else [3, 2]
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 4 * n_panels),
                             height_ratios=ratios, constrained_layout=True)

    ax = axes[0]
    f_plot = _positive_floor(f)
    T, Lg = np.meshgrid(t, L, indexing="ij")
    pos = f_plot[f_plot > 0]
    norm = LogNorm(vmin=pos.min(), vmax=pos.max()) if pos.size else None
    pcm = ax.pcolormesh(T, Lg, f_plot, norm=norm, cmap="inferno", shading="auto")
    fig.colorbar(pcm, ax=ax, label="Phase Space Density (PSD)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("L*")
    ax.set_title(title)

    ax2 = axes[1]
    n_snap = min(6, len(t))
    snap_idx = np.linspace(0, len(t) - 1, n_snap, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, n_snap))
    for i, idx in enumerate(snap_idx):
        mask = f[idx] > 0
        if mask.any():
            ax2.semilogy(L[mask], f[idx][mask], "-", color=colors[i],
                         lw=1.5, label=f"t = {t[idx]:.1f} d")
    ax2.set_xlabel("L*")
    ax2.set_ylabel("PSD")
    ax2.set_title("PSD Radial Profiles")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(L[0], L[-1])

    if has_kp:
        ax3 = axes[2]
        ax3.plot(t, Kp, "r-", lw=2)
        ax3.set_xlabel("Time (days)")
        ax3.set_ylabel("Kp")
        ax3.set_title("Geomagnetic Activity")
        ax3.set_ylim(0, 9)
        ax3.grid(True, alpha=0.3)

    return fig


def plot_dll_comparison(result_a: dict, result_b: dict,
                        model_a: DiffusionCoefficient,
                        model_b: DiffusionCoefficient,
                        snap_times: Optional[Sequence[float]] = None,
                        driver_states: Optional[Sequence[tuple[str, Mapping]]] = None):
    """Compare two simulations that differ only in their D_LL formalism.

    Parameters
    ----------
    result_a, result_b
        Solver outputs (same L* and time grids assumed).
    model_a, model_b
        The D_LL models used, for labels and coefficient curves.
    snap_times
        Times (days) for the overlaid radial PSD profiles. Defaults to four
        evenly spaced times.
    driver_states
        Sequence of ``(label, drivers_mapping)`` at which to evaluate and plot
        the coefficient curves D_LL(L*). Defaults to four Kp levels -- override
        this when comparing models parameterised by other drivers.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        ``(psd_figure, coefficient_figure)``.
    """
    L, t = result_a["L"], result_a["t"]
    label_a, label_b = model_label(model_a), model_label(model_b)
    if snap_times is None:
        snap_times = np.linspace(t[0], t[-1], 4)
    if driver_states is None:
        driver_states = [(f"Kp={k}", {"Kp": k}) for k in (1, 3, 5, 7)]

    fig = plt.figure(figsize=(16, 14), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
    T, Lg = np.meshgrid(t, L, indexing="ij")

    # Shared, data-driven colour scale for both PSD maps below -- PSD's numeric
    # range depends on the quantity's normalisation (e.g. fixed-mu PSD can be
    # orders of magnitude larger than flux-derived PSD), so a fixed vmin/vmax
    # would silently saturate one map or the other depending on the run.
    pos_a = _positive_floor(result_a["f"])
    pos_b = _positive_floor(result_b["f"])
    pos_all = np.concatenate([pos_a[pos_a > 0], pos_b[pos_b > 0]])
    vmin, vmax = (pos_all.min(), pos_all.max()) if pos_all.size else (1e-10, 1e-3)

    for col, (res, lab) in enumerate([(result_a, label_a), (result_b, label_b)]):
        ax = fig.add_subplot(gs[0, col])
        pcm = ax.pcolormesh(T, Lg, _positive_floor(res["f"]),
                            norm=LogNorm(vmin=vmin, vmax=vmax),
                            cmap="inferno", shading="auto")
        fig.colorbar(pcm, ax=ax, label="PSD")
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("L*")
        ax.set_title(lab)

    ax3 = fig.add_subplot(gs[1, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(result_a["f"] / np.maximum(result_b["f"], 1e-30))
        log_ratio[~np.isfinite(log_ratio)] = 0.0
    rlim = max(np.abs(log_ratio).max(), 1.0)
    pcm = ax3.pcolormesh(T, Lg, log_ratio, vmin=-rlim, vmax=rlim,
                         cmap="RdBu_r", shading="auto")
    fig.colorbar(pcm, ax=ax3, label="log10(A / B)")
    ax3.set_xlabel("Time (days)")
    ax3.set_ylabel("L*")
    ax3.set_title("PSD ratio (red = A higher, blue = B higher)")

    ax4 = fig.add_subplot(gs[1, 1])
    abs_diff = result_a["f"] - result_b["f"]
    dlim = max(np.abs(abs_diff).max(), 1e-15)
    # Symmetric log: this is a signed PSD difference (can't use a plain log
    # scale), but PSD differences can still span many orders of magnitude,
    # so a purely linear scale would wash out everything but the single
    # largest excursion. linthresh keeps a small linear region around zero.
    pcm = ax4.pcolormesh(T, Lg, abs_diff,
                         norm=SymLogNorm(linthresh=max(dlim * 1e-3, 1e-15),
                                         vmin=-dlim, vmax=dlim),
                         cmap="RdBu_r", shading="auto")
    fig.colorbar(pcm, ax=ax4, label="delta f (A - B)")
    ax4.set_xlabel("Time (days)")
    ax4.set_ylabel("L*")
    ax4.set_title("Absolute difference (red = A higher)")

    ax5 = fig.add_subplot(gs[2, :])
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for si, st in enumerate(snap_times):
        idx = int(np.argmin(np.abs(t - st)))
        c = colors[si % len(colors)]
        for res, ls, tag in [(result_a, "-", "A"), (result_b, "--", "B")]:
            prof = res["f"][idx]
            mask = prof > 0
            if mask.any():
                ax5.semilogy(L[mask], prof[mask], ls, color=c, lw=2.0,
                             label=f"{tag}  t={t[idx]:.1f}d")
    ax5.set_xlabel("L*")
    ax5.set_ylabel("PSD")
    ax5.set_title(f"PSD profiles: {label_a} (solid) vs {label_b} (dashed)")
    ax5.legend(fontsize=8, ncol=4, loc="upper left")
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(L[0], L[-1])

    # Coefficient curves across the supplied driver states.
    fig2, (axd1, axd2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    L_fine = np.linspace(L[0], L[-1], 200)
    linestyles = ["-", "--", "-.", ":"]
    for i, (state_label, state) in enumerate(driver_states):
        ls = linestyles[i % len(linestyles)]
        d_a = np.asarray(model_a(L_fine, state))
        d_b = np.asarray(model_b(L_fine, state))
        axd1.semilogy(L_fine, d_a, ls, color="C0", lw=1.5,
                      label=f"{label_a}" if i == 0 else "")
        axd1.semilogy(L_fine, d_b, ls, color="C1", lw=1.5,
                      label=f"{label_b}" if i == 0 else "")
        axd2.plot(L_fine, d_a / np.maximum(d_b, 1e-30), ls,
                  color="C3", lw=1.5, label=state_label)
    axd1.set_xlabel("L*")
    axd1.set_ylabel("D_LL (day^-1)")
    axd1.set_title(f"D_LL: {label_a} (blue) vs {label_b} (orange)\n"
                   f"line styles = driver states")
    axd1.legend(fontsize=9)
    axd1.grid(True, alpha=0.3)
    axd1.set_ylim(1e-15, 1e5)
    axd2.set_xlabel("L*")
    axd2.set_ylabel("D_LL(A) / D_LL(B)")
    axd2.set_title("Ratio of diffusion coefficients")
    axd2.axhline(1.0, color="k", ls="-", lw=0.8)
    axd2.set_yscale("log")
    axd2.legend(fontsize=9)
    axd2.grid(True, alpha=0.3)

    return fig, fig2
