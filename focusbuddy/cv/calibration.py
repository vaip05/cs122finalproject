"""Optional per-user threshold calibration → data/user_calibration.json.

Owned by Author #2: Aradhana (Ara) Anandkumar.

Idea: the engagement model's "understand" score is not on the same scale for
everyone (lighting, glasses, camera angle). So we ask the user to study normally
for ~20 s, record their understand scores, and set the threshold just under
what *their* focused face usually scores.

Analogy: zeroing a kitchen scale with the empty bowl on it before you weigh flour.

config.load_confidence_threshold() already reads `confidence_threshold` from the
JSON and clamps it to [0.40, 0.90]; FocusPipeline loads it at construction.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Iterable, List, Optional

import config

MIN_SAMPLES = 5
LOW_PERCENTILE = 0.20   # threshold sits at the user's 20th-percentile focused score
MARGIN = 0.05           # ...minus a little slack
CLAMP = (0.40, 0.90)    # same bounds config.load_confidence_threshold enforces
CALIBRATION_SECONDS = getattr(config, "CALIBRATION_SECONDS", 20.0)


def compute_threshold(understand_scores: Iterable[float]) -> Optional[float]:
    """Return a calibrated threshold, or None if there were too few usable samples."""
    scores: List[float] = sorted(float(s) for s in understand_scores if s is not None and s > 0)
    if len(scores) < MIN_SAMPLES:
        return None
    idx = int(LOW_PERCENTILE * (len(scores) - 1))
    value = scores[idx] - MARGIN
    return round(max(CLAMP[0], min(CLAMP[1], value)), 3)


def save_calibration(threshold: float, sample_count: int) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "confidence_threshold": threshold,
        "sample_count": sample_count,
        "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        "default_threshold": config.DEFAULT_CONFIDENCE_THRESHOLD,
    }
    config.CALIBRATION_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def clear_calibration() -> None:
    if config.CALIBRATION_PATH.exists():
        config.CALIBRATION_PATH.unlink()


def collect_understand_scores(pipeline, seconds: float = CALIBRATION_SECONDS) -> List[float]:
    """
    Poll a running FocusPipeline for `seconds` and collect model scores.

    Blocking — call it from a worker thread in the UI. Only samples with a face
    and a fresh model result are kept (the model runs every SAMPLE_INTERVAL_SECONDS).
    """
    scores: List[float] = []
    seen_inferences = set()
    end = time.time() + seconds
    while time.time() < end:
        sample = getattr(pipeline, "last_sample", None)
        # last_sample refreshes ~12x/s but the model only re-scores every 1.5 s,
        # so key on the pipeline's last inference time to avoid counting duplicates.
        infer_key = getattr(pipeline, "_last_infer_time", None)
        if (
            sample is not None
            and sample.face_detected
            and infer_key not in seen_inferences
            and sample.understand_score > 0
        ):
            seen_inferences.add(infer_key)
            scores.append(sample.understand_score)
        time.sleep(0.1)
    return scores


def calibrate(pipeline, seconds: float = CALIBRATION_SECONDS) -> Optional[float]:
    """Collect, compute, save, and apply to the live pipeline. Returns the threshold or None."""
    scores = collect_understand_scores(pipeline, seconds)
    threshold = compute_threshold(scores)
    if threshold is None:
        return None
    save_calibration(threshold, len(scores))
    pipeline.confidence_threshold = threshold
    return threshold
