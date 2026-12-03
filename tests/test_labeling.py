"""Unit tests for labeling.py + calibration.py. Run: python -m pytest tests  (or python tests/test_labeling.py)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from focusbuddy.cv.calibration import compute_threshold  # noqa: E402
from focusbuddy.cv.labeling import LabelSmoother, explain_focus_label, map_to_focus_label  # noqa: E402

ENGAGED = dict(understand_score=0.9, not_understand_score=0.1, fer_label="neutral", fer_confidence=0.8)


def test_no_face_is_away():
    assert map_to_focus_label(False, **ENGAGED) == "away"


def test_engaged_and_calm_is_focused():
    assert map_to_focus_label(True, "understand", 0.9, **ENGAGED) == "focused"


def test_off_center_is_distracted():
    label, why = explain_focus_label(True, "understand", 0.9, off_center=True, **ENGAGED)
    assert label == "distracted" and "center" in why


def test_leaning_back_is_distracted():
    assert map_to_focus_label(True, "understand", 0.9, face_too_small=True, **ENGAGED) == "distracted"


def test_distracted_expression():
    sig = dict(ENGAGED, fer_label="surprise", fer_confidence=0.6)
    assert map_to_focus_label(True, "understand", 0.9, **sig) == "distracted"


def test_weak_expression_is_ignored():
    sig = dict(ENGAGED, fer_label="sad", fer_confidence=0.2)
    assert map_to_focus_label(True, "understand", 0.9, **sig) == "focused"


def test_not_understand_score():
    sig = dict(ENGAGED, not_understand_score=0.4)
    assert map_to_focus_label(True, "understand", 0.9, **sig) == "distracted"


def test_before_first_inference_centered_face_is_focused():
    assert map_to_focus_label(True, "unknown", 0.0, fer_label="unknown") == "focused"


def test_low_understand_is_distracted():
    sig = dict(ENGAGED, understand_score=0.4)
    assert map_to_focus_label(True, "understand", 0.4, threshold=0.6, **sig) == "distracted"


def _smoother():
    """Fixed timings so these tests don't depend on whatever config.py is tuned to."""
    return LabelSmoother(smoothing_seconds=3.0, away_smoothing_seconds=1.0,
                         distracted_smoothing_seconds=1.5, grace_seconds=0.25)


def _feed(sm, label, start, seconds, fps=12):
    t = start
    for _ in range(int(seconds * fps)):
        sm.update(label, t)
        t += 1 / fps
    return t


def test_smoother_flips_to_away_in_about_a_second():
    sm = _smoother()
    sm.reset("focused")
    t = _feed(sm, "away", 0.0, 0.9)
    assert sm.current_label == "focused"
    _feed(sm, "away", t, 0.3)
    assert sm.current_label == "away"


def test_smoother_needs_three_seconds_to_become_focused():
    sm = _smoother()
    t = _feed(sm, "focused", 0.0, 2.8)
    assert sm.current_label == "away"
    _feed(sm, "focused", t, 0.4)
    assert sm.current_label == "focused"


def test_single_frame_blip_does_not_reset_timer():
    sm = _smoother()
    sm.reset("focused")
    t = _feed(sm, "distracted", 0.0, 1.0)
    sm.update("focused", t)          # one-frame blip back
    t += 1 / 12
    _feed(sm, "distracted", t, 0.6)
    assert sm.current_label == "distracted"


def test_long_interruption_does_reset_timer():
    sm = _smoother()
    sm.reset("focused")
    t = _feed(sm, "distracted", 0.0, 1.0)
    t = _feed(sm, "focused", t, 1.0)  # genuinely back to work
    _feed(sm, "distracted", t, 1.0)
    assert sm.current_label == "focused"


def test_calibration_threshold():
    assert compute_threshold([0.9] * 3) is None             # too few samples
    th = compute_threshold([0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
    assert 0.6 <= th <= 0.75
    assert compute_threshold([0.1] * 10) == 0.40            # clamped


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(tests)} passed")
