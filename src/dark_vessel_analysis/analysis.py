"""Scene-level summary statistics and figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .constants import EVENT_DATE


def assign_season(value: pd.Timestamp) -> str:
    """Return meteorological season code (DJF, MAM, JJA, SON)."""
    month = pd.Timestamp(value).month
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def assign_period(
    value: pd.Timestamp, *, event_date: pd.Timestamp = EVENT_DATE
) -> str:
    """Assign scenes on and after 2022-02-24 to the post-event period."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return "post" if timestamp >= event_date else "pre"


def add_analysis_columns(
    summary: pd.DataFrame, *, event_date: pd.Timestamp = EVENT_DATE
) -> pd.DataFrame:
    """Add period, matched count, valid total, and candidate-dark-vessel rate."""
    result = summary.copy()
    if "date" in result.columns:
        result["date"] = pd.to_datetime(result["date"], utc=True, errors="coerce")
    else:
        result.index = pd.to_datetime(result.index, utc=True, errors="coerce")
        result = result.rename_axis("date").reset_index()

    result["period"] = result["date"].map(
        lambda value: assign_period(value, event_date=event_date)
    )
    result["season"] = result["date"].map(assign_season)
    result["matched"] = result["strong"] + result["plausible"]
    result["valid_total"] = result["matched"] + result["dark_vessels"]
    result["dark_vessel_rate"] = np.where(
        result["valid_total"] > 0,
        result["dark_vessels"] / result["valid_total"],
        np.nan,
    )
    return result


def mann_whitney_summary(analysis_df: pd.DataFrame) -> dict[str, float | int]:
    """Compare scene-level rates using a two-sided Mann-Whitney U test."""
    clean = analysis_df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["period", "dark_vessel_rate"]
    )
    pre = clean.loc[clean["period"] == "pre", "dark_vessel_rate"]
    post = clean.loc[clean["period"] == "post", "dark_vessel_rate"]
    if pre.empty or post.empty:
        raise ValueError("Both pre- and post-event samples are required.")

    u_statistic, p_value = mannwhitneyu(pre, post, alternative="two-sided")
    rank_biserial = (2 * u_statistic) / (len(pre) * len(post)) - 1
    return {
        "n_pre": len(pre),
        "n_post": len(post),
        "pre_mean": float(pre.mean()),
        "post_mean": float(post.mean()),
        "pre_median": float(pre.median()),
        "post_median": float(post.median()),
        "u_statistic": float(u_statistic),
        "p_value": float(p_value),
        "rank_biserial": float(rank_biserial),
    }


def grouped_summary(analysis_df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics by period and season."""
    return (
        analysis_df.groupby(["period", "season"], observed=False)[
            "dark_vessel_rate"
        ]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )


def save_standard_figures(
    analysis_df: pd.DataFrame, output_dir: str | Path
) -> list[Path]:
    """Create the three figures used for the final scene-level interpretation."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = analysis_df.dropna(subset=["dark_vessel_rate", "period"]).copy()
    paths: list[Path] = []

    # Period boxplot.
    fig, ax = plt.subplots(figsize=(7, 5))
    values = [
        clean.loc[clean["period"] == "pre", "dark_vessel_rate"],
        clean.loc[clean["period"] == "post", "dark_vessel_rate"],
    ]
    ax.boxplot(values, tick_labels=["Pre-event", "Post-event"], showmeans=True)
    ax.set_ylabel("Candidate dark-vessel rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path = output_dir / "candidate_dark_vessel_rate_by_period.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)

    # Time series.
    fig, ax = plt.subplots(figsize=(9, 5))
    for period, label in (("pre", "Pre-event"), ("post", "Post-event")):
        subset = clean[clean["period"] == period].sort_values("date")
        ax.scatter(subset["date"], subset["dark_vessel_rate"], label=label)
    ax.axvline(EVENT_DATE, linestyle="--", linewidth=1.2, label="Event date")
    ax.set_xlabel("Scene date")
    ax.set_ylabel("Candidate dark-vessel rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "candidate_dark_vessel_rate_over_time.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)

    # Detection count versus rate.
    fig, ax = plt.subplots(figsize=(8, 5))
    for period, label in (("pre", "Pre-event"), ("post", "Post-event")):
        subset = clean[clean["period"] == period]
        ax.scatter(subset["total_detections"], subset["dark_vessel_rate"], label=label)
    if len(clean) >= 2 and clean["total_detections"].nunique() > 1:
        slope, intercept = np.polyfit(
            clean["total_detections"], clean["dark_vessel_rate"], 1
        )
        x_values = np.linspace(
            clean["total_detections"].min(),
            clean["total_detections"].max(),
            100,
        )
        ax.plot(x_values, slope * x_values + intercept, linestyle="--", label="Linear trend")
    ax.set_xlabel("Total model vessel detections per scene")
    ax.set_ylabel("Candidate dark-vessel rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "detections_vs_candidate_dark_vessel_rate.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)

    return paths
