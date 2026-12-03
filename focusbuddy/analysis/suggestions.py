"""User stats vs. public benchmarks + rule-based study-habit suggestions.

Owned by Author #2: Aradhana (Ara) Anandkumar.

Each rule is a plain if-statement over numbers from stats.py (and, when
available, the public benchmarks from external.py). Every suggestion carries
the evidence that triggered it, so the user can see *why* — no black box.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

import config
from focusbuddy.analysis import stats

MIN_SESSIONS_FOR_TRENDS = 3


def _benchmark(benchmarks: Optional[pd.DataFrame], metric: str) -> Optional[float]:
    if benchmarks is None or benchmarks.empty:
        return None
    match = benchmarks.loc[benchmarks["metric"] == metric, "value"]
    return float(match.iloc[0]) if not match.empty else None


def compare_with_public(summary: pd.DataFrame, benchmarks: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Put the user's numbers and the public numbers in the same units."""
    tot = stats.totals(summary)
    active_days = int(summary["date"].nunique()) if not summary.empty else 0
    study = tot["study_min"]
    public_study_min = _benchmark(benchmarks, "avg_study_minutes_per_day") or 0.0
    public_screen_hr = _benchmark(benchmarks, "avg_screen_distraction_hours_per_day") or 0.0
    public_study_hr = public_study_min / 60
    denom = public_study_hr + public_screen_hr
    return {
        "dataset_name": config.EXTERNAL_DATA_NAME,
        "sample_size": int(_benchmark(benchmarks, "sample_size") or 0),
        "user_active_days": active_days,
        "user_study_min_per_day": study / active_days if active_days else 0.0,
        "public_study_min_per_day": public_study_min,
        "user_offtask_pct": (tot["distracted_min"] + tot["away_min"]) / study * 100 if study else 0.0,
        # Proxy: of the hours spent studying or on screens, what share went to screens?
        "public_offtask_pct": public_screen_hr / denom * 100 if denom else 0.0,
        "public_sleep_hours": _benchmark(benchmarks, "avg_sleep_hours_per_day") or 0.0,
    }


def _s(title: str, why: str) -> Dict[str, str]:
    return {"title": title, "why": why}


def habit_suggestions(
    summary: pd.DataFrame,
    benchmarks: Optional[pd.DataFrame] = None,
) -> List[Dict[str, str]]:
    """Return a short, ordered list of {'title', 'why'} suggestions."""
    out: List[Dict[str, str]] = []
    if summary.empty or summary["study_min"].sum() == 0:
        return [_s("Finish a tracked session first",
                   "There is no logged focus data yet, so there is nothing to base advice on.")]

    tot = stats.totals(summary)
    n = tot["session_count"]
    hours = tot["study_min"] / 60
    focus = tot["focus_pct"]

    if n < MIN_SESSIONS_FOR_TRENDS:
        out.append(_s("Treat these as early hints",
                      f"Only {n} session(s) so far; patterns firm up after {MIN_SESSIONS_FOR_TRENDS}+."))

    # 1. Block length from overall focus %.
    if focus < 60:
        out.append(_s("Try shorter blocks: 25 min on, 5 min off",
                      f"You were focused {focus:.0f}% of tracked time. Short blocks make it easier to stay on task."))
    elif focus < 80:
        out.append(_s("Keep your block length, protect the middle",
                      f"Focus is {focus:.0f}%. Distractions are spread out rather than dominant."))
    else:
        out.append(_s("You can stretch blocks to 45–50 min",
                      f"Focus is {focus:.0f}%, so longer stretches are likely sustainable."))

    # 2. Distraction rate.
    per_hour = tot["distraction_count"] / hours if hours else 0
    if per_hour >= 10:
        out.append(_s("Move your phone out of reach and close extra tabs",
                      f"{per_hour:.0f} distraction episodes per hour (each ≥{stats.MIN_EPISODE:.0f}s)."))

    # 3. Away time.
    away_pct = tot["away_min"] / tot["study_min"] * 100
    if away_pct >= 12:
        out.append(_s("Schedule breaks instead of drifting away",
                      f"{away_pct:.0f}% of session time you were out of frame. Planned breaks are easier to return from."))

    # 4. Session length vs. focus (needs a few sessions).
    if n >= 5:
        long = summary["study_min"] >= summary["study_min"].median()
        diff = summary.loc[~long, "focus_pct"].mean() - summary.loc[long, "focus_pct"].mean()
        if diff >= 8:
            cap = summary.loc[~long, "study_min"].max()
            out.append(_s(f"Cap sessions near {cap:.0f} min",
                          f"Your shorter sessions average {diff:.0f} points higher focus than your longer ones."))

    # 5. Subject gap.
    subj = stats.by_subject(summary)
    subj = subj[subj["sessions"] >= 2]
    if len(subj) >= 2:
        best, worst = subj["focus_pct"].idxmax(), subj["focus_pct"].idxmin()
        gap = subj.loc[best, "focus_pct"] - subj.loc[worst, "focus_pct"]
        if gap >= 10:
            out.append(_s(f"Give {worst} shorter blocks and a clear sub-goal",
                          f"{worst} focus is {subj.loc[worst, 'focus_pct']:.0f}% vs. "
                          f"{subj.loc[best, 'focus_pct']:.0f}% for {best}."))

    # 6. Best time of day.
    tod = stats.by_time_of_day(summary)
    tod = tod[tod["sessions"] >= 2]
    if len(tod) >= 2:
        best_t = tod["focus_pct"].idxmax()
        lead = tod.loc[best_t, "focus_pct"] - tod["focus_pct"].drop(best_t).mean()
        if lead >= 5:
            out.append(_s(f"Put your hardest subject in the {best_t}",
                          f"{best_t.capitalize()} sessions average {tod.loc[best_t, 'focus_pct']:.0f}% focus, "
                          f"{lead:.0f} points above your other times."))

    # 7. Goal completion.
    rate = tot["goal_completion_rate"]
    if pd.notna(rate) and rate < 60:
        out.append(_s("Set smaller, checkable goals",
                      f"Goals were completed in {rate:.0f}% of sessions."))

    # 8. Self-rating vs. measured focus.
    rated = summary.dropna(subset=["self_focus_rating", "focus_pct"])
    if len(rated) >= MIN_SESSIONS_FOR_TRENDS:
        felt = rated["self_focus_rating"].mean() / 5 * 100
        measured = rated["focus_pct"].mean()
        if felt - measured >= 20:
            out.append(_s("Check in mid-session",
                          f"You rated your focus around {felt:.0f}% but the camera measured {measured:.0f}%."))

    # 9-10. Public benchmarks.
    if benchmarks is not None and not benchmarks.empty:
        cmp = compare_with_public(summary, benchmarks)
        you, pub = cmp["user_study_min_per_day"], cmp["public_study_min_per_day"]
        if pub and you < pub * 0.8:
            out.append(_s("Add one more block on study days",
                          f"You average {you:.0f} tracked min per study day; the public sample reports {pub:.0f} min/day."))
        elif pub:
            out.append(_s("Your study volume is on par with the public sample",
                          f"{you:.0f} min per study day vs. {pub:.0f} min/day publicly."))
        if cmp["user_offtask_pct"] > cmp["public_offtask_pct"]:
            out.append(_s("Your off-task share is above the public proxy",
                          f"{cmp['user_offtask_pct']:.0f}% of your session time vs. ~{cmp['public_offtask_pct']:.0f}% "
                          "(public: social + streaming relative to study hours)."))

    return out


def format_suggestions(items: List[Dict[str, str]]) -> str:
    return "\n\n".join(f"• {s['title']}\n   {s['why']}" for s in items)
