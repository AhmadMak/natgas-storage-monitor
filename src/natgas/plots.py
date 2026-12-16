"""Charts saved to outputs/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, GREY, RED = "#1f5aa6", "#9aa4b1", "#c0392b"


def storage_band(feats: pd.DataFrame, path: Path, years: int = 3) -> None:
    """Storage over the last few years against the 5-year min-max range and average."""
    d = feats.dropna(subset=["avg5"])
    d = d[d.index >= d.index.max() - pd.DateOffset(years=years)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(d.index, d["min5"], d["max5"], color=GREY, alpha=0.35, label="5-year range")
    ax.plot(d.index, d["avg5"], color=GREY, lw=1.5, ls="--", label="5-year average")
    ax.plot(d.index, d["storage"], color=BLUE, lw=2, label="Working gas in storage")
    ax.set_title("US Lower 48 working gas in storage vs 5-year range")
    ax.set_ylabel("Bcf")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _scatter_with_fit(x, y, xlabel, ylabel, title, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y, s=12, alpha=0.45, color=BLUE)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, intercept + slope * xs, color=RED, lw=2, label=f"OLS fit (slope {slope:.3f})")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def surprise_scatter(events: pd.DataFrame, path: Path) -> None:
    _scatter_with_fit(events["surprise"], events["ret"] * 100,
                      "Storage surprise vs 5-year average change (Bcf)",
                      "Front-month return on release day (%)",
                      "Storage surprises vs price reaction", path)


def spread_scatter(events: pd.DataFrame, path: Path) -> None:
    _scatter_with_fit(events["deviation_pct"] * 100, events["spread"] * 100,
                      "Storage vs 5-year average (%)",
                      "Front minus second month, log spread (%)",
                      "Theory of storage: inventories vs curve shape", path)
