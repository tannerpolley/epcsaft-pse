"""Plot already evaluated regression diagnostics on caller-owned axes."""

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import ArrayLike

START = "#a54b00"
FIT = "#006a76"
INK = "#263546"


def parity(ax: Axes, observed: ArrayLike, start: ArrayLike, fitted: ArrayLike, quantity: str) -> None:
    """Compare discrete predictions against observations with a single parity diagonal."""
    obs = np.asarray(observed, dtype=float)
    lo, hi = float(obs.min()), float(obs.max())
    ax.plot([lo, hi], [lo, hi], ":", color=INK, label="Parity")
    ax.plot(obs, start, "o", mfc="white", color=START, label="Start")
    ax.plot(obs, fitted, "x", color=FIT, label="Fit")
    ax.set(xlabel=f"Observed {quantity}", ylabel=f"Calculated {quantity}")
    ax.legend(frameon=False)


def residuals(ax: Axes, x: ArrayLike, start: ArrayLike, fitted: ArrayLike, xlabel: str) -> None:
    """Plot signed log-ratio residuals against the experimental settings."""
    ax.axhline(0, color=INK, lw=0.8)
    ax.plot(x, start, "--o", mfc="white", color=START, label="Start")
    ax.plot(x, fitted, "-x", color=FIT, label="Fit")
    ax.set(xlabel=xlabel, ylabel="Log-ratio residual (1)")
    ax.legend(frameon=False)


def correlation(ax: Axes, matrix: ArrayLike, labels: Sequence[str]) -> None:
    """Show pairwise correlations and their signed values on a common scale."""
    image = ax.imshow(matrix, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    for i, row in enumerate(image.get_array()):
        for j, value in enumerate(row):
            color = "white" if abs(value) > 0.55 else INK
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", color=color)
    ax.get_figure().colorbar(image, ax=ax, label="Correlation (1)", shrink=0.8)


def profile(
    ax: Axes, grid: ArrayLike, delta: ArrayLike, cutoff: float, wald: tuple[float, float], xlabel: str
) -> None:
    """Overlay the scaled profile, reference threshold and local interval."""
    ax.axvspan(*wald, color=FIT, alpha=0.12, label="Wald interval")
    ax.plot(grid, delta, "-o", ms=4, color=FIT, label="Profile")
    ax.axhline(cutoff, color=START, ls="--", label=r"95% $\chi^2_1$")
    ax.set(xlabel=xlabel, ylabel=r"$\Delta / s^2$ (1)")
    ax.legend(frameon=False, loc="upper center")


def intervals(
    ax: Axes,
    draws: ArrayLike,
    wald: tuple[float, float],
    crossing: tuple[float, float],
    percentile: tuple[float, float],
) -> None:
    """Compare the refit distribution and three interval estimates."""
    ax.hist(draws, bins=20, color="#a9cfd1", edgecolor="white", label="Row refits")
    ax.margins(y=0.36)
    for limits, height, color, label in (
        (wald, 0.94, START, "Wald"),
        (crossing, 0.86, INK, "Profile"),
        (percentile, 0.78, FIT, "Percentile"),
    ):
        ax.plot(
            limits, [height, height], transform=ax.get_xaxis_transform(),
            color=color, marker="|", ms=10, mew=2, label=label,
        )
    ax.set(xlabel=r"$k_{\mathrm{Na,w}}$ (1)", ylabel="Refits per bin (count)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.74))
