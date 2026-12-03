"""Matplotlib charts + CSV export → output/.

Owned by Author #2: Aradhana (Ara) Anandkumar.

Files written:
    focus_timeline.png                 one session, minute by minute
    focus_by_subject.png               focused / distracted / away minutes per subject
    focus_over_time.png                daily focus % and study minutes
    comparison_with_external_data.png  you vs. the public student-habits sample
    exported_session_summary.csv       one row per session (via stats.export_summary)

Uses the Agg backend: charts are saved as PNGs, never opened in their own window,
so they are safe to generate from inside the Tkinter app.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import config  # noqa: E402
from focusbuddy.analysis import stats  # noqa: E402

# Same color means the same state in every chart.
COLORS = {"focused": "#257de0", "distracted": "#f47230", "away": "#9c9c9c"}
PUBLIC_COLOR = "#9c9c9c"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
DPI = 150


def _style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title: str, subtitle: str = "") -> None:
    fig.text(0.02, 0.97, title, fontsize=13, fontweight="bold", color=TEXT, va="top")
    if subtitle:
        fig.text(0.02, 0.915, subtitle, fontsize=9, color=MUTED, va="top")


def _legend(ax, labels=("focused", "distracted", "away"), **kw) -> None:
    handles = [Patch(facecolor=COLORS[l], label=l.capitalize()) for l in labels]
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=TEXT, **kw)


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def _empty_chart(out_dir: Path, name: str, title: str, message: str) -> Path:
    fig = plt.figure(figsize=(8, 3))
    _title(fig, title)
    fig.text(0.5, 0.45, message, ha="center", color=MUTED, fontsize=11)
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------- timeline
def plot_focus_timeline(
    session_id: str,
    data: Optional[Dict[str, pd.DataFrame]] = None,
    summary: Optional[pd.DataFrame] = None,
    out_dir: Path = config.OUTPUT_DIR,
) -> Path:
    data = data if data is not None else stats.load_data()
    ev = stats.session_events(session_id, data)
    name = "focus_timeline.png"
    if ev.empty:
        return _empty_chart(out_dir, name, "Focus timeline", "No focus events logged for this session.")

    t0 = ev["timestamp"].iloc[0]
    ev = ev.assign(start_min=(ev["timestamp"] - t0).dt.total_seconds() / 60, dur_min=ev["duration_sec"] / 60)
    eps = stats.episodes(ev).assign(start_min=lambda d: (d["start"] - t0).dt.total_seconds() / 60)

    fig, ax = plt.subplots(figsize=(10, 2.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.22)
    for label, color in COLORS.items():
        rows = ev[ev["smoothed_label"] == label]
        ax.broken_barh(list(zip(rows["start_min"], rows["dur_min"])), (0, 1), facecolors=color, linewidth=0)

    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlim(0, max((ev["start_min"] + ev["dur_min"]).max(), 1))
    ax.set_xlabel("Minutes since session start", color=MUTED, fontsize=9)
    _style(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)

    row = summary[summary["session_id"] == session_id].iloc[0] if summary is not None and (summary["session_id"] == session_id).any() else None
    if row is not None:
        sub = (f"{row['subject']} · {row['date']:%b %d, %Y} · focus {row['focus_pct']:.0f}% · "
               f"{int(row['distraction_count'])} distractions ≥{stats.MIN_EPISODE:.0f}s")
    else:
        sub = f"Session {session_id}"
    long_d = int(((eps["label"] == "distracted") & (eps["duration_sec"] >= stats.MIN_EPISODE)).sum())
    _title(fig, "Focus timeline", sub if row is not None else f"{sub} · {long_d} distractions")
    _legend(ax, loc="upper right", bbox_to_anchor=(1.0, 1.42), ncol=3)
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------- by subject
def plot_focus_by_subject(summary: pd.DataFrame, out_dir: Path = config.OUTPUT_DIR) -> Path:
    name = "focus_by_subject.png"
    subj = stats.by_subject(summary)
    if subj.empty:
        return _empty_chart(out_dir, name, "Focus by subject", "No sessions yet.")
    subj = subj.sort_values("study_min")  # largest at top of a horizontal bar chart

    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.7 * len(subj)))
    fig.subplots_adjust(left=0.2, right=0.88, top=1 - 1.2 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
    left = pd.Series(0.0, index=subj.index)
    for label in ("focused", "distracted", "away"):
        vals = subj[f"{label}_min"]
        ax.barh(subj.index, vals, left=left, color=COLORS[label], height=0.55,
                edgecolor="white", linewidth=2)  # 2px gap between segments
        left += vals
    for y, (idx, r) in enumerate(subj.iterrows()):
        ax.text(r["study_min"] + subj["study_min"].max() * 0.01, y,
                f"{r['focus_pct']:.0f}% focused · {int(r['sessions'])} sessions",
                va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Minutes tracked", color=MUTED, fontsize=9)
    ax.set_xlim(0, subj["study_min"].max() * 1.32)
    ax.tick_params(axis="y", labelsize=10, colors=TEXT)
    _style(ax, grid_axis="x")
    _title(fig, "Focus by subject", "Total minutes in each state, all sessions in the current filter")
    _legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------- over time
def plot_focus_over_time(summary: pd.DataFrame, out_dir: Path = config.OUTPUT_DIR, freq: str = "D") -> Path:
    name = "focus_over_time.png"
    daily = stats.over_time(summary, freq)
    if daily.empty:
        return _empty_chart(out_dir, name, "Focus over time", "No sessions yet.")

    # Two panels sharing the date axis instead of one dual-axis chart.
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2]})
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.07, hspace=0.25)
    x = daily.index
    top.plot(x, daily["focus_pct"], color=COLORS["focused"], linewidth=2, marker="o", markersize=6)
    top.set_ylim(0, 100)
    top.set_ylabel("Focus %", color=MUTED, fontsize=9)
    best, worst = daily["focus_pct"].idxmax(), daily["focus_pct"].idxmin()
    for when in {best, worst}:
        top.annotate(f"{daily.loc[when, 'focus_pct']:.0f}%", (when, daily.loc[when, "focus_pct"]),
                     textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=TEXT)
    _style(top)

    bottom.bar(x, daily["study_min"], color=COLORS["focused"], alpha=0.45, width=0.7 if freq == "D" else 5)
    bottom.set_ylabel("Minutes", color=MUTED, fontsize=9)
    _style(bottom)
    bottom.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))

    unit = "day" if freq == "D" else "week"
    _title(fig, "Focus over time", f"Top: share of tracked time spent focused, per {unit}. Bottom: minutes tracked.")
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------- external comparison
def plot_comparison_with_external(comparison: Dict[str, float], out_dir: Path = config.OUTPUT_DIR) -> Path:
    """`comparison` comes from suggestions.compare_with_public()."""
    name = "comparison_with_external_data.png"
    if not comparison.get("user_active_days"):
        return _empty_chart(out_dir, name, "You vs. public student sample",
                            "Finish a session first, then compare.")

    panels = [
        ("Study minutes per day", "min", comparison["user_study_min_per_day"], comparison["public_study_min_per_day"],
         "You: average over days you studied"),
        ("Off-task share", "%", comparison["user_offtask_pct"], comparison["public_offtask_pct"],
         "You: distracted + away time. Public: social media +\nstreaming vs. study hours (rough proxy)"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4.2))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.2, wspace=0.35)
    for ax, (title, unit, you, public, note) in zip(axes, panels):
        bars = ax.bar(["You", "Public avg"], [you, public], color=[COLORS["focused"], PUBLIC_COLOR],
                      width=0.55, edgecolor="white", linewidth=2)
        for b, v in zip(bars, (you, public)):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}{'%' if unit == '%' else ' min'}",
                    ha="center", va="bottom", fontsize=10, color=TEXT)
        ax.set_title(title, fontsize=11, color=TEXT, loc="left")
        ax.set_ylim(0, max(you, public) * 1.2 or 1)
        ax.text(0, -0.17, note, transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
        _style(ax)
    _title(fig, "You vs. public student sample",
           f"{comparison.get('dataset_name', 'Public dataset')} · n = {comparison.get('sample_size', 0):,} students")
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------- one call for the UI
def generate_all(
    summary: Optional[pd.DataFrame] = None,
    data: Optional[Dict[str, pd.DataFrame]] = None,
    session_id: Optional[str] = None,
    out_dir: Path = config.OUTPUT_DIR,
) -> Dict[str, Path]:
    """Timeline (selected or latest session), subject + time charts, and the CSV export."""
    data = data if data is not None else stats.load_data()
    summary = summary if summary is not None else stats.session_summary(data)
    out_dir = Path(out_dir)
    if session_id is None and not summary.empty:
        session_id = summary.sort_values("start_time")["session_id"].iloc[-1]
    paths = {
        "focus_by_subject": plot_focus_by_subject(summary, out_dir),
        "focus_over_time": plot_focus_over_time(summary, out_dir),
        "exported_session_summary": stats.export_summary(summary, out_dir / "exported_session_summary.csv")
        if not summary.empty else None,
    }
    if session_id:
        paths["focus_timeline"] = plot_focus_timeline(session_id, data, summary, out_dir)
    return {k: v for k, v in paths.items() if v is not None}
