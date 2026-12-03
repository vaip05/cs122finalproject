"""Emotion → focus mapping and temporal smoothing.

Owned by Author #2: Aradhana (Ara) Anandkumar.
Uses gowdaman engagement scores + FER expression + simple pose cues.

Two stages:
  1. map_to_focus_label  — one frame's signals → a *raw* label (focused / distracted / away).
  2. LabelSmoother       — raw labels over time → a *smoothed* label that only changes
                           after the new label has held for a short while.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import config

FOCUS_LABELS = ("focused", "distracted", "away")

FER_MIN_CONFIDENCE = getattr(config, "FER_MIN_CONFIDENCE", 0.30)


def explain_focus_label(
    face_detected: bool,
    emotion_label: str = "",
    confidence: float = 0.0,
    threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD,
    *,
    understand_score: float = 0.0,
    not_understand_score: float = 0.0,
    fer_label: str = "",
    fer_confidence: float = 0.0,
    off_center: bool = False,
    face_too_small: bool = False,
) -> Tuple[str, str]:
    """
    Same rules as map_to_focus_label, but also returns *why* (for demo/debugging).

    Rule order matters: the first rule that fires wins.
    """
    if not face_detected:
        return "away", "no face in frame"

    fer = (fer_label or "").strip().lower()
    fer_counts = fer_confidence >= FER_MIN_CONFIDENCE
    distracted_fer = fer in config.FER_DISTRACTED_LABELS and fer_counts
    focused_fer = fer in config.FER_FOCUSED_LABELS and fer_counts

    # Strong distraction cues first.
    if not_understand_score >= config.NOT_UNDERSTAND_DISTRACT_SCORE:
        return "distracted", f"not_understand score {not_understand_score:.2f}"
    if distracted_fer:
        return "distracted", f"expression '{fer}' ({fer_confidence:.2f})"
    if off_center:
        return "distracted", "face far from frame center"
    if face_too_small:
        return "distracted", "face much smaller than session baseline (leaned back)"

    # No model output yet (first second of a session, or cache still 'unknown'):
    # pose looked fine above, so trust presence rather than defaulting to distracted.
    no_model_signal = (
        understand_score == 0.0
        and not_understand_score == 0.0
        and fer in ("", "unknown")
    )
    if no_model_signal:
        return "focused", "face centered; model has not scored yet"

    # Focused only when engagement + calm expression agree.
    label_lower = (emotion_label or "").lower()
    understands = understand_score >= threshold or (
        "understand" in label_lower and "not" not in label_lower and confidence >= threshold
    )
    if understands and focused_fer:
        return "focused", f"engaged + calm expression '{fer}'"
    if understands and not fer_counts:
        # Weak FER signal — trust engagement model.
        return "focused", "engaged; expression model unsure"

    # Face present but cues disagree / uncertain → distracted for study monitoring.
    if not understands:
        return "distracted", f"understand score {understand_score:.2f} < threshold {threshold:.2f}"
    return "distracted", f"expression '{fer}' is neither calm nor clearly distracted"


def map_to_focus_label(
    face_detected: bool,
    emotion_label: str = "",
    confidence: float = 0.0,
    threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD,
    *,
    understand_score: float = 0.0,
    not_understand_score: float = 0.0,
    fer_label: str = "",
    fer_confidence: float = 0.0,
    off_center: bool = False,
    face_too_small: bool = False,
) -> str:
    """
    Map signals → focused / distracted / away.

    gowdaman alone often stays on "understand"; FER + pose cues unlock distraction.
    Signature unchanged so focus_pipeline.py keeps working.
    """
    label, _reason = explain_focus_label(
        face_detected,
        emotion_label,
        confidence,
        threshold,
        understand_score=understand_score,
        not_understand_score=not_understand_score,
        fer_label=fer_label,
        fer_confidence=fer_confidence,
        off_center=off_center,
        face_too_small=face_too_small,
    )
    return label


class LabelSmoother:
    """
    Accept a label change only after it holds briefly (faster for away/distracted).

    Analogy: a referee who waits to see whether the ball really crossed the line
    before changing the score. A *candidate* label has to keep showing up for
    `_hold_for(label)` seconds before it replaces `current_label`.

    Grace window: the preview loop calls update() ~12x per second, and Haar face
    detection sometimes misses one frame. Without a grace window that single blip
    restarts the candidate's timer. With it, a blip shorter than `grace_seconds`
    is ignored and the candidate keeps its place in line.
    """

    def __init__(
        self,
        smoothing_seconds: float = config.SMOOTHING_SECONDS,
        away_smoothing_seconds: float = config.AWAY_SMOOTHING_SECONDS,
        distracted_smoothing_seconds: float = config.DISTRACTED_SMOOTHING_SECONDS,
        grace_seconds: float = getattr(config, "SMOOTHING_GRACE_SECONDS", 0.25),
    ) -> None:
        self.smoothing_seconds = smoothing_seconds
        self.away_smoothing_seconds = away_smoothing_seconds
        self.distracted_smoothing_seconds = distracted_smoothing_seconds
        self.grace_seconds = grace_seconds
        self.current_label = "away"
        self.last_change_time: Optional[float] = None
        self._candidate: Optional[str] = None
        self._candidate_since: Optional[float] = None
        self._candidate_last_seen: Optional[float] = None

    def _hold_for(self, label: str) -> float:
        if label == "away":
            return self.away_smoothing_seconds
        if label == "distracted":
            return self.distracted_smoothing_seconds
        return self.smoothing_seconds

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_since = None
        self._candidate_last_seen = None

    def _candidate_expired(self, now: float) -> bool:
        return (
            self._candidate_last_seen is None
            or now - self._candidate_last_seen > self.grace_seconds
        )

    def update(self, raw_label: str, now: Optional[float] = None) -> str:
        now = time.time() if now is None else now

        if raw_label == self.current_label:
            # Back to the current label: drop the candidate unless this is just a blip.
            if self._candidate is not None and self._candidate_expired(now):
                self._clear_candidate()
            return self.current_label

        if raw_label != self._candidate:
            # A different label shows up. Replace the candidate only if the old
            # candidate has gone quiet for longer than the grace window.
            if self._candidate is None or self._candidate_expired(now):
                self._candidate = raw_label
                self._candidate_since = now
                self._candidate_last_seen = now
            return self.current_label

        # Same candidate again: has it held long enough?
        self._candidate_last_seen = now
        assert self._candidate_since is not None
        if now - self._candidate_since >= self._hold_for(raw_label):
            self.current_label = raw_label
            self.last_change_time = now
            self._clear_candidate()
        return self.current_label

    def reset(self, label: str = "away") -> None:
        self.current_label = label
        self.last_change_time = None
        self._clear_candidate()
