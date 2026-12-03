"""Demo check: are the labels right, and do the results match the CSVs?

Owned by Author #2: Aradhana (Ara) Anandkumar.

    python scripts/demo_check.py                       # check real data/ + output/
    python scripts/demo_check.py --data-dir demo_data --out-dir demo_output
    python scripts/demo_check.py --live                # guided webcam walkthrough (needs a camera)

1. CSV check   Recomputes every session's focused/distracted/away minutes straight
               from focus_events.csv with the plain csv module (no pandas) and
               compares them to stats.py and to exported_session_summary.csv.
2. Chart check Confirms each PNG exists and was generated after the CSVs last changed.
3. Live check  Walks you through: sit centered → leave frame → sit at the edge →
               make a surprised face, and reports whether each label showed up.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from focusbuddy.analysis import stats  # noqa: E402

TOL_MIN = 0.05  # minutes


def _ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def independent_minutes(events_csv: Path):
    """Same timing rule as stats.py, written without pandas so the two can disagree."""
    rows = defaultdict(list)
    with events_csv.open(newline="", encoding="utf-8") as h:
        for r in csv.DictReader(h):
            rows[r["session_id"]].append((datetime.fromisoformat(r["timestamp"]), r["smoothed_label"]))
    out = {}
    for sid, evs in rows.items():
        evs.sort()
        mins = {"focused": 0.0, "distracted": 0.0, "away": 0.0}
        for i, (ts, label) in enumerate(evs):
            gap = (evs[i + 1][0] - ts).total_seconds() if i + 1 < len(evs) else None
            dur = config.SAMPLE_INTERVAL_SECONDS if gap is None or gap > stats.MAX_GAP else gap
            if label in mins:
                mins[label] += dur / 60
        out[sid] = mins
    return out


def csv_check(data_dir: Path, out_dir: Path) -> bool:
    print("\n== 1. CSV check ==")
    events_csv = data_dir / config.FOCUS_EVENTS_CSV.name
    if not events_csv.exists():
        print("  No focus_events.csv yet — run a session first.")
        return False
    truth = independent_minutes(events_csv)
    summary = stats.session_summary(stats.load_data(data_dir)).set_index("session_id")
    all_ok = True
    for sid, mins in truth.items():
        if sid not in summary.index:
            print(f"  FAIL {sid}: events exist but session row is missing from study_sessions.csv")
            all_ok = False
            continue
        row = summary.loc[sid]
        diffs = {k: abs(row[f"{k}_min"] - v) for k, v in mins.items()}
        ok = max(diffs.values()) <= TOL_MIN
        all_ok &= ok
        if not ok:
            print(f"  FAIL {sid}: " + ", ".join(f"{k} stats={row[f'{k}_min']:.2f} csv={mins[k]:.2f}" for k in mins))
    print(f"  {_ok(all_ok)} stats.py matches raw events for {len(truth)} sessions")

    export = out_dir / "exported_session_summary.csv"
    if export.exists():
        bad = 0
        with export.open(newline="", encoding="utf-8") as h:
            for r in csv.DictReader(h):
                if r["session_id"] in truth:
                    focused = float(r["focused_min"] or 0)
                    bad += abs(focused - truth[r["session_id"]]["focused"]) > TOL_MIN
        print(f"  {_ok(bad == 0)} exported_session_summary.csv agrees ({bad} mismatched rows)")
        all_ok &= bad == 0
    else:
        print("  SKIP exported_session_summary.csv not generated yet")
    return all_ok


def chart_check(data_dir: Path, out_dir: Path) -> bool:
    print("\n== 2. Chart check ==")
    newest_csv = max((p.stat().st_mtime for p in data_dir.glob("*.csv")), default=0)
    all_ok = True
    for name in ("focus_timeline.png", "focus_by_subject.png", "focus_over_time.png",
                 "comparison_with_external_data.png", "exported_session_summary.csv"):
        p = out_dir / name
        if not p.exists():
            print(f"  FAIL {name} missing — click Generate charts / Compare in the results window")
            all_ok = False
        elif p.stat().st_mtime < newest_csv:
            print(f"  WARN {name} is older than the CSVs — regenerate before the demo")
        else:
            print(f"  PASS {name}")
    return all_ok


def live_check(seconds_per_step: float = 8.0) -> bool:
    print("\n== 3. Live label check (webcam) ==")
    from focusbuddy.cv.focus_pipeline import FocusPipeline

    pipe = FocusPipeline()
    if not pipe.prepare():
        print(f"  FAIL could not start: {pipe.status_message}")
        return False
    print(f"  {pipe.status_message}; threshold {pipe.confidence_threshold:.2f}")
    steps = [
        ("Sit centered and look at your screen normally", "focused"),
        ("Leave the frame completely", "away"),
        ("Come back but sit near the left or right edge of the frame", "distracted"),
        ("Sit centered and make a big surprised face", "distracted"),
    ]
    results = []
    try:
        for i, (instruction, expected) in enumerate(steps, 1):
            input(f"\n  Step {i}: {instruction}. Press Enter, then hold it for {seconds_per_step:.0f}s…")
            seen, first_hit = [], None
            t0 = time.time()
            while time.time() - t0 < seconds_per_step:
                s = pipe.last_sample
                if s is not None:
                    seen.append(s.smoothed_label)
                    if s.smoothed_label == expected and first_hit is None:
                        first_hit = time.time() - t0
                time.sleep(0.1)
            share = seen.count(expected) / max(len(seen), 1) * 100
            ok = first_hit is not None
            results.append(ok)
            when = f"after {first_hit:.1f}s" if ok else "never"
            print(f"  {_ok(ok)} expected '{expected}': reached {when}, {share:.0f}% of the step")
    finally:
        pipe.stop()
    return all(results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--out-dir", default=str(config.OUTPUT_DIR))
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    ok = csv_check(data_dir, out_dir)
    ok &= chart_check(data_dir, out_dir)
    if args.live:
        ok &= live_check()
    print("\nOVERALL:", _ok(ok))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
