"""Pandas analysis of FocusBuddy CSVs.

Owned by Author #2: Aradhana (Ara) Anandkumar.

Reads:  data/study_sessions.csv, data/focus_events.csv, data/student_feedback.csv
Builds: one summary row per session, then rolls those up by subject and over time.

How time is measured
--------------------
The pipeline logs one focus event every ~SAMPLE_INTERVAL_SECONDS (1.5 s) while a
session is running. Each event "owns" the time until the next event, like a
fence post owning the fence panel to its right. Gaps longer than
MAX_EVENT_GAP_SECONDS mean the session was paused, so that event only gets one
normal interval instead of the whole gap.

Episodes vs. time
-----------------
Focus/distraction *time* sums every event. Distraction *count* only counts
uninterrupted runs of the same smoothed label that last at least
MIN_EPISODE_SECONDS (the README's "only count a distraction if it lasts longer
than a short threshold").
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

import config

SAMPLE_INTERVAL = float(config.SAMPLE_INTERVAL_SECONDS)
MAX_GAP = float(getattr(config, "MAX_EVENT_GAP_SECONDS", 5.0))
MIN_EPISODE = float(getattr(config, "MIN_EPISODE_SECONDS", 5.0))
LABELS = ("focused", "distracted", "away")


# ---------------------------------------------------------------- loading
def _yes_no(series: pd.Series) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map({"yes": True, "no": False})
    return mapped.astype("boolean")


def load_data(data_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Load the three CSVs with proper dtypes. Missing files → empty frames."""
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    paths = {
        "sessions": data_dir / config.STUDY_SESSIONS_CSV.name,
        "events": data_dir / config.FOCUS_EVENTS_CSV.name,
        "feedback": data_dir / config.STUDENT_FEEDBACK_CSV.name,
    }
    frames: Dict[str, pd.DataFrame] = {}
    for key, path in paths.items():
        if path.exists() and path.stat().st_size > 0:
            frames[key] = pd.read_csv(path, dtype={"session_id": str})
        else:
            frames[key] = pd.DataFrame()

    s = frames["sessions"]
    if not s.empty:
        s["start_time"] = pd.to_datetime(s["start_time"], errors="coerce")
        s["end_time"] = pd.to_datetime(s["end_time"], errors="coerce")
        s["date"] = pd.to_datetime(s["date"], errors="coerce").dt.normalize()
        s["planned_duration_min"] = pd.to_numeric(s["planned_duration_min"], errors="coerce")
        s["goal_completed"] = _yes_no(s["goal_completed"])
        s["self_focus_rating"] = pd.to_numeric(s["self_focus_rating"], errors="coerce")
        s["subject"] = s["subject"].fillna("Untitled").astype(str)

    e = frames["events"]
    if not e.empty:
        e["timestamp"] = pd.to_datetime(e["timestamp"], errors="coerce")
        e["confidence"] = pd.to_numeric(e["confidence"], errors="coerce")
        e["face_detected"] = _yes_no(e["face_detected"])
        e = e.dropna(subset=["timestamp"])
        e = e[e["smoothed_label"].isin(LABELS)]
        frames["events"] = e.sort_values(["session_id", "timestamp"]).reset_index(drop=True)

    f = frames["feedback"]
    if not f.empty:
        f["timestamp"] = pd.to_datetime(f["timestamp"], errors="coerce")
        f["faced_distractions"] = _yes_no(f["faced_distractions"])
        f["goal_completed"] = _yes_no(f["goal_completed"])
        f["self_focus_rating"] = pd.to_numeric(f["self_focus_rating"], errors="coerce")
        # If feedback was submitted twice, the latest wins.
        frames["feedback"] = f.sort_values("timestamp").drop_duplicates("session_id", keep="last")

    return frames


# ---------------------------------------------------------------- events → time
def add_event_durations(events: pd.DataFrame) -> pd.DataFrame:
    """Add duration_sec (time each event owns) and segment (breaks at pauses)."""
    if events.empty:
        return events.assign(duration_sec=pd.Series(dtype=float), segment=pd.Series(dtype=int))
    ev = events.copy()
    next_ts = ev.groupby("session_id")["timestamp"].shift(-1)
    gap = (next_ts - ev["timestamp"]).dt.total_seconds()
    paused_after = gap.isna() | (gap > MAX_GAP)
    ev["duration_sec"] = gap.where(~paused_after, SAMPLE_INTERVAL).clip(lower=0)
    # A new segment starts after every pause, so episodes don't bridge a break.
    ev["segment"] = paused_after.groupby(ev["session_id"]).shift(1, fill_value=False).astype(int)
    ev["segment"] = ev.groupby("session_id")["segment"].cumsum()
    return ev


def episodes(events: pd.DataFrame) -> pd.DataFrame:
    """Collapse consecutive identical smoothed labels into episodes."""
    ev = events if "duration_sec" in events else add_event_durations(events)
    if ev.empty:
        return pd.DataFrame(columns=["session_id", "label", "start", "end", "duration_sec"])
    changed = (
        (ev["smoothed_label"] != ev.groupby("session_id")["smoothed_label"].shift())
        | (ev["segment"] != ev.groupby("session_id")["segment"].shift())
    )
    ev = ev.assign(episode_id=changed.cumsum())
    out = ev.groupby("episode_id").agg(
        session_id=("session_id", "first"),
        label=("smoothed_label", "first"),
        start=("timestamp", "first"),
        end=("timestamp", "last"),
        duration_sec=("duration_sec", "sum"),
    )
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- per session
def session_summary(data: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    """One row per session with every metric the results window shows."""
    data = data if data is not None else load_data()
    sessions, events, feedback = data["sessions"], data["events"], data["feedback"]
    if sessions.empty:
        return pd.DataFrame()

    ev = add_event_durations(events) if not events.empty else events
    if not ev.empty:
        minutes = (
            ev.pivot_table(index="session_id", columns="smoothed_label",
                           values="duration_sec", aggfunc="sum", fill_value=0.0)
            .reindex(columns=list(LABELS), fill_value=0.0) / 60.0
        )
        minutes.columns = [f"{c}_min" for c in minutes.columns]
        eps = episodes(ev)
        long_eps = eps[eps["duration_sec"] >= MIN_EPISODE]
        counts = (
            long_eps.groupby(["session_id", "label"]).size().unstack(fill_value=0)
            .reindex(columns=["distracted", "away"], fill_value=0)
            .rename(columns={"distracted": "distraction_count", "away": "away_count"})
        )
    else:
        minutes = pd.DataFrame(columns=[f"{c}_min" for c in LABELS])
        counts = pd.DataFrame(columns=["distraction_count", "away_count"])

    out = sessions.set_index("session_id").join(minutes).join(counts)
    for col in [f"{c}_min" for c in LABELS] + ["distraction_count", "away_count"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)
    out["distraction_count"] = out["distraction_count"].astype(int)
    out["away_count"] = out["away_count"].astype(int)

    out["study_min"] = out["focused_min"] + out["distracted_min"] + out["away_min"]
    out["focus_pct"] = (out["focused_min"] / out["study_min"] * 100).where(out["study_min"] > 0)
    out["wall_clock_min"] = (out["end_time"] - out["start_time"]).dt.total_seconds() / 60.0
    out["start_hour"] = out["start_time"].dt.hour

    # Feedback overrides the session row's copy when present (it's the latest answer).
    if not feedback.empty:
        fb = feedback.set_index("session_id")[["faced_distractions", "self_focus_rating", "goal_completed"]]
        out = out.join(fb, rsuffix="_fb")
        for col in ("self_focus_rating", "goal_completed"):
            out[col] = out[f"{col}_fb"].combine_first(out[col])
            out = out.drop(columns=f"{col}_fb")
    else:
        out["faced_distractions"] = pd.array([pd.NA] * len(out), dtype="boolean")

    out = out.reset_index().sort_values("start_time").reset_index(drop=True)
    return out


# ---------------------------------------------------------------- filters + rollups
def filter_sessions(
    summary: pd.DataFrame,
    subject: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    finished_only: bool = False,
) -> pd.DataFrame:
    if summary.empty:
        return summary
    mask = pd.Series(True, index=summary.index)
    if subject and subject != "All":
        mask &= summary["subject"].str.lower() == subject.lower()
    if date_from:
        mask &= summary["date"] >= pd.to_datetime(date_from)
    if date_to:
        mask &= summary["date"] <= pd.to_datetime(date_to)
    if finished_only:
        mask &= summary["end_time"].notna()
    return summary[mask]


def totals(summary: pd.DataFrame) -> Dict[str, float]:
    """Headline numbers for whatever sessions are passed in (one or many)."""
    if summary.empty:
        return {"session_count": 0, "study_min": 0.0, "focused_min": 0.0, "distracted_min": 0.0,
                "away_min": 0.0, "focus_pct": float("nan"), "distraction_count": 0,
                "away_count": 0, "goal_completion_rate": float("nan")}
    study = summary["study_min"].sum()
    goals = summary["goal_completed"].dropna()
    return {
        "session_count": int(len(summary)),
        "study_min": float(study),
        "focused_min": float(summary["focused_min"].sum()),
        "distracted_min": float(summary["distracted_min"].sum()),
        "away_min": float(summary["away_min"].sum()),
        # Time-weighted, so a 60-min session counts more than a 5-min one.
        "focus_pct": float(summary["focused_min"].sum() / study * 100) if study > 0 else float("nan"),
        "distraction_count": int(summary["distraction_count"].sum()),
        "away_count": int(summary["away_count"].sum()),
        "goal_completion_rate": float(goals.astype(float).mean() * 100) if len(goals) else float("nan"),
    }


def _rollup(summary: pd.DataFrame, key) -> pd.DataFrame:
    g = summary.assign(goal_num=summary["goal_completed"].astype("Float64")).groupby(key)
    out = g.agg(
        sessions=("session_id", "count"),
        study_min=("study_min", "sum"),
        focused_min=("focused_min", "sum"),
        distracted_min=("distracted_min", "sum"),
        away_min=("away_min", "sum"),
        distraction_count=("distraction_count", "sum"),
        goal_completion_rate=("goal_num", "mean"),
    )
    out["focus_pct"] = (out["focused_min"] / out["study_min"] * 100).where(out["study_min"] > 0)
    out["goal_completion_rate"] = out["goal_completion_rate"].astype(float) * 100
    out["distractions_per_hour"] = (out["distraction_count"] / (out["study_min"] / 60)).where(out["study_min"] > 0)
    return out


def by_subject(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    return _rollup(summary, "subject").sort_values("study_min", ascending=False)


def over_time(summary: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Daily ('D') or weekly ('W') rollup. Days with no sessions are omitted."""
    if summary.empty:
        return pd.DataFrame()
    period = summary["date"].dt.to_period(freq).dt.start_time.rename("period")
    return _rollup(summary.assign(period=period), "period").sort_index()


def by_time_of_day(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    bins = [-1, 11, 16, 20, 24]
    names = ["morning", "afternoon", "evening", "night"]
    bucket = pd.cut(summary["start_hour"], bins=bins, labels=names)
    return _rollup(summary.assign(time_of_day=bucket.astype(str)), "time_of_day")


def session_events(session_id: str, data: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    data = data if data is not None else load_data()
    ev = data["events"]
    if ev.empty:
        return ev
    return add_event_durations(ev[ev["session_id"] == session_id])


def export_summary(summary: pd.DataFrame, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else config.OUTPUT_DIR / "exported_session_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["session_id", "date", "subject", "goal", "planned_duration_min", "start_time", "end_time",
            "wall_clock_min", "study_min", "focused_min", "distracted_min", "away_min", "focus_pct",
            "distraction_count", "away_count", "goal_completed", "self_focus_rating", "faced_distractions"]
    out = summary.reindex(columns=cols).copy()
    num = ["wall_clock_min", "study_min", "focused_min", "distracted_min", "away_min", "focus_pct"]
    out[num] = out[num].round(2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)
    return path
