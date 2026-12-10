"""Part C charts. Each function returns a matplotlib Figure and never saves a file."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, one bar each."""
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METRO)].groupby("city")["resolution_hours"].mean().reindex(METRO)
    slow, fast = means.idxmax(), means.idxmin()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(means.index, means.values, color="#4C72B0")
    ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title(f"{slow} is slowest at {means[slow]:.1f} hours, {fast} fastest at {means[fast]:.1f}")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours for closed tickets."""
    values = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=30, color="#4C72B0", edgecolor="white")
    ax.axvline(values.median(), color="#C44E52", linestyle="--")
    ax.axvline(values.mean(), color="#55A868", linestyle=":")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.set_title(f"Most tickets close fast but a long tail runs on: median {values.median():.1f} h, mean {values.mean():.1f} h")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of subscriber_features.csv."""
    corr = features.select_dtypes("number").corr()
    names = list(corr.columns)
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pair = upper.abs().stack().idxmax()
    r = corr.loc[pair[0], pair[1]]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=60, ha="right")
    ax.set_yticklabels(names)
    fig.colorbar(im, ax=ax, label="Correlation")
    ax.set_title(f"Strongest link: {pair[0]} and {pair[1]} (r = {r:.2f})")
    fig.tight_layout()
    return fig