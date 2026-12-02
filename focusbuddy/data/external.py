"""Fetch and summarize a public student-habits dataset from the web.

Owned by Author #1: Vaishnavi Panchal.

Source: freely available CSV of student lifestyle / study habits
(study hours, social media, Netflix, sleep, exam scores).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests

import config
from focusbuddy.data import storage


def ensure_external_data(force_refresh: bool = False) -> Path:
    """Download the public habits CSV and write benchmark summary CSV."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EXTERNAL_STUDY_CSV
    if path.exists() and path.stat().st_size > 0 and not force_refresh:
        return path

    response = requests.get(config.EXTERNAL_DATA_URL, timeout=30)
    response.raise_for_status()

    raw_path = config.DATA_DIR / "_raw_external.csv"
    raw_path.write_bytes(response.content)
    df = pd.read_csv(raw_path)
    _build_benchmarks(df).to_csv(path, index=False)
    return path


def _build_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw student-habit rows into clear comparison metrics.

    Direct mappings (no unemployment-style proxies):
    - study_hours_per_day → average daily study time
    - social_media_hours + netflix_hours → average daily screen-distraction time
    - sleep_hours → average sleep
    - exam_score → average exam score in the public sample
    """
    required = [
        "study_hours_per_day",
        "social_media_hours",
        "netflix_hours",
        "sleep_hours",
        "exam_score",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Public CSV missing expected columns: {missing}")

    study = pd.to_numeric(df["study_hours_per_day"], errors="coerce")
    social = pd.to_numeric(df["social_media_hours"], errors="coerce")
    netflix = pd.to_numeric(df["netflix_hours"], errors="coerce")
    sleep = pd.to_numeric(df["sleep_hours"], errors="coerce")
    exam = pd.to_numeric(df["exam_score"], errors="coerce")
    distraction = social + netflix

    rows = [
        {
            "source": "student_habits_performance",
            "metric": "sample_size",
            "value": float(len(df)),
            "unit": "students",
            "description": "Number of students in the public habits dataset",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_study_hours_per_day",
            "value": round(float(study.mean()), 2),
            "unit": "hours/day",
            "description": "Average daily study time across public student sample",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_study_minutes_per_day",
            "value": round(float(study.mean()) * 60.0, 1),
            "unit": "minutes/day",
            "description": "Same study average expressed in minutes",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_social_media_hours_per_day",
            "value": round(float(social.mean()), 2),
            "unit": "hours/day",
            "description": "Average daily social-media time (distraction-related)",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_netflix_hours_per_day",
            "value": round(float(netflix.mean()), 2),
            "unit": "hours/day",
            "description": "Average daily Netflix/streaming time (distraction-related)",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_screen_distraction_hours_per_day",
            "value": round(float(distraction.mean()), 2),
            "unit": "hours/day",
            "description": "Social media + Netflix hours combined",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_sleep_hours_per_day",
            "value": round(float(sleep.mean()), 2),
            "unit": "hours/day",
            "description": "Average daily sleep in the public sample",
        },
        {
            "source": "student_habits_performance",
            "metric": "avg_exam_score",
            "value": round(float(exam.mean()), 1),
            "unit": "score",
            "description": "Average exam score in the public sample",
        },
    ]
    return pd.DataFrame(rows)


def load_external_benchmarks() -> pd.DataFrame:
    path = ensure_external_data()
    return pd.read_csv(path)


def _metric_value(benchmarks: pd.DataFrame, metric: str) -> float | None:
    match = benchmarks[benchmarks["metric"] == metric]
    if match.empty:
        return None
    return float(match.iloc[0]["value"])


def _user_session_summary() -> dict[str, Any]:
    """Compute simple averages from local FocusBuddy CSVs."""
    storage.ensure_data_dirs()
    sessions = storage.list_sessions()
    finished = [s for s in sessions if s.get("end_time")]
    if not finished:
        return {
            "session_count": 0,
            "avg_session_minutes": 0.0,
            "latest_subject": "",
        }

    durations = []
    for row in finished:
        try:
            start = pd.to_datetime(row["start_time"])
            end = pd.to_datetime(row["end_time"])
            minutes = max(0.0, (end - start).total_seconds() / 60.0)
            durations.append(minutes)
        except Exception:
            continue

    latest = finished[-1]
    return {
        "session_count": len(finished),
        "avg_session_minutes": round(sum(durations) / len(durations), 1) if durations else 0.0,
        "latest_subject": latest.get("subject", ""),
        "latest_self_focus": latest.get("self_focus_rating", ""),
    }


def compare_user_to_public_habits() -> dict[str, Any]:
    """
    Fetch/load public habits benchmarks and compare to local session history.

    Returns a dict used by the UI for an upfront, readable comparison.
    """
    benchmarks = load_external_benchmarks()
    user = _user_session_summary()

    avg_study_min = _metric_value(benchmarks, "avg_study_minutes_per_day") or 0.0
    avg_distract_hr = _metric_value(benchmarks, "avg_screen_distraction_hours_per_day") or 0.0
    avg_sleep = _metric_value(benchmarks, "avg_sleep_hours_per_day") or 0.0
    avg_exam = _metric_value(benchmarks, "avg_exam_score") or 0.0
    sample_size = int(_metric_value(benchmarks, "sample_size") or 0)

    user_min = float(user["avg_session_minutes"])
    if user["session_count"] == 0:
        study_note = (
            "No finished FocusBuddy sessions yet. Complete a session, then fetch again "
            "to compare your average session length to public daily study time."
        )
    elif user_min >= avg_study_min:
        study_note = (
            f"Your average session ({user_min:.1f} min) is at or above the public "
            f"daily study average ({avg_study_min:.1f} min/day)."
        )
    else:
        study_note = (
            f"Your average session ({user_min:.1f} min) is shorter than the public "
            f"daily study average ({avg_study_min:.1f} min/day). Consider another block today."
        )

    distract_note = (
        f"Public sample averages {avg_distract_hr:.2f} hours/day on social media + streaming. "
        "Use FocusBuddy away/distracted labels to see how often that shows up in your sessions."
    )

    return {
        "dataset_name": config.EXTERNAL_DATA_NAME,
        "source_url": config.EXTERNAL_DATA_URL,
        "sample_size": sample_size,
        "public_avg_study_minutes_per_day": avg_study_min,
        "public_avg_screen_distraction_hours_per_day": avg_distract_hr,
        "public_avg_sleep_hours_per_day": avg_sleep,
        "public_avg_exam_score": avg_exam,
        "user_session_count": user["session_count"],
        "user_avg_session_minutes": user_min,
        "user_latest_subject": user.get("latest_subject", ""),
        "study_note": study_note,
        "distract_note": distract_note,
        "benchmarks_path": str(config.EXTERNAL_STUDY_CSV),
    }


def format_comparison_message(result: dict[str, Any]) -> str:
    """Human-readable summary for the Fetch external data dialog."""
    return (
        f"Fetched: {result['dataset_name']}\n"
        f"Students in sample: {result['sample_size']}\n\n"
        f"Public averages\n"
        f"• Study time: {result['public_avg_study_minutes_per_day']:.1f} min/day\n"
        f"• Social + streaming: {result['public_avg_screen_distraction_hours_per_day']:.2f} hr/day\n"
        f"• Sleep: {result['public_avg_sleep_hours_per_day']:.2f} hr/day\n"
        f"• Exam score: {result['public_avg_exam_score']:.1f}\n\n"
        f"Your FocusBuddy history\n"
        f"• Finished sessions: {result['user_session_count']}\n"
        f"• Avg session length: {result['user_avg_session_minutes']:.1f} min\n\n"
        f"{result['study_note']}\n\n"
        f"{result['distract_note']}\n\n"
        f"Saved benchmarks to:\n{result['benchmarks_path']}"
    )
