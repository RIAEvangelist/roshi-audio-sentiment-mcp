"""Canonical `roshi.sentiment.v1` multimodal sentiment envelope & emotion normalization.

100% aligned with `roshi-visual-sentiment-mcp` (Port 8814) so audio and visual sentiment
streams, recorded timelines, and Agent Board `sentiment.*` events fuse seamlessly.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from . import SENTIMENT_SCHEMA_VERSION, SERVICE_ID

CANONICAL_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
    "contempt",
)

EMOTION_ALIASES: dict[str, str] = {
    "neu": "neutral",
    "calm": "neutral",
    "neutral": "neutral",
    "hap": "happy",
    "happy": "happy",
    "joy": "happy",
    "joyful": "happy",
    "excited": "happy",
    "pleasant": "happy",
    "sad": "sad",
    "sadness": "sad",
    "melancholy": "sad",
    "ang": "angry",
    "angry": "angry",
    "anger": "angry",
    "frustrated": "angry",
    "frustration": "angry",
    "fea": "fear",
    "fear": "fear",
    "fearful": "fear",
    "anxious": "fear",
    "anxiety": "fear",
    "nervous": "fear",
    "dis": "disgust",
    "disgust": "disgust",
    "disgusted": "disgust",
    "sur": "surprise",
    "surprise": "surprise",
    "surprised": "surprise",
    "ps": "surprise",
    "con": "contempt",
    "contempt": "contempt",
    "scorn": "contempt",
    "sarcastic": "contempt",
}

# Prior VAD anchors for each canonical emotion (valence [-1, 1], arousal [0, 1], dominance [0, 1])
EMOTION_VAD_PRIORS: dict[str, tuple[float, float, float]] = {
    "neutral": (0.00, 0.28, 0.50),
    "happy": (0.78, 0.66, 0.65),
    "sad": (-0.68, 0.24, 0.25),
    "angry": (-0.75, 0.86, 0.78),
    "fear": (-0.70, 0.80, 0.20),
    "disgust": (-0.72, 0.56, 0.52),
    "surprise": (0.20, 0.82, 0.45),
    "contempt": (-0.55, 0.44, 0.72),
}

EMOTION_COLORS: dict[str, str] = {
    "neutral": "#94a3b8",
    "happy": "#34d399",
    "sad": "#60a5fa",
    "angry": "#f87171",
    "fear": "#c084fc",
    "disgust": "#a3e635",
    "surprise": "#facc15",
    "contempt": "#fb923c",
}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def normalize_emotion_label(raw: str) -> str | None:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if "/" in key:
        # e.g. emotion2vec returns "开心/happy"
        for part in reversed(key.split("/")):
            mapped = EMOTION_ALIASES.get(part.strip())
            if mapped:
                return mapped
    return EMOTION_ALIASES.get(key)


def normalize_emotion_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Normalize arbitrary model emotion logits/probabilities onto the canonical 8-class simplex."""
    acc: dict[str, float] = {e: 0.0 for e in CANONICAL_EMOTIONS}
    for k, v in (raw_scores or {}).items():
        canon = normalize_emotion_label(k)
        if canon is not None:
            acc[canon] += max(0.0, float(v))
    total = sum(acc.values())
    if total <= 1e-9:
        acc["neutral"] = 1.0
        return acc
    return {e: round(acc[e] / total, 4) for e in CANONICAL_EMOTIONS}


def vad_from_emotions(emotions: dict[str, float]) -> tuple[float, float, float]:
    """Estimate dimensional (valence, arousal, dominance) from an 8-class probability distribution."""
    v = sum(emotions.get(e, 0.0) * EMOTION_VAD_PRIORS[e][0] for e in CANONICAL_EMOTIONS)
    a = sum(emotions.get(e, 0.0) * EMOTION_VAD_PRIORS[e][1] for e in CANONICAL_EMOTIONS)
    d = sum(emotions.get(e, 0.0) * EMOTION_VAD_PRIORS[e][2] for e in CANONICAL_EMOTIONS)
    return round(clamp(v, -1.0, 1.0), 4), round(clamp(a, 0.0, 1.0), 4), round(clamp(d, 0.0, 1.0), 4)


def polarity_from_affect(valence: float, emotions: dict[str, float]) -> str:
    """Compute canonical `sentiment_polarity`: positive | neutral | negative | mixed."""
    pos_mass = emotions.get("happy", 0.0) + 0.5 * emotions.get("surprise", 0.0)
    neg_mass = (
        emotions.get("sad", 0.0)
        + emotions.get("angry", 0.0)
        + emotions.get("fear", 0.0)
        + emotions.get("disgust", 0.0)
        + emotions.get("contempt", 0.0)
    )
    if pos_mass >= 0.28 and neg_mass >= 0.28 and abs(valence) < 0.25:
        return "mixed"
    if valence >= 0.16:
        return "positive"
    if valence <= -0.16:
        return "negative"
    return "neutral"


def derive_affect_states(
    *,
    emotions: dict[str, float],
    valence: float,
    arousal: float,
    dominance: float,
    prosody: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute shared `derived_states` matching `roshi.sentiment.v1` (`engaged`, `focused`, `stressed`, `fatigued`, `confused`)."""
    p = prosody or {}
    pause_ratio = float(p.get("pause_ratio", 0.22))
    speech_rate = float(p.get("speech_rate_sps", 3.4))
    energy_norm = float(p.get("energy_norm", 0.45))

    engaged = clamp(0.45 * arousal + 0.30 * energy_norm + 0.25 * (1.0 - emotions.get("sad", 0.0)), 0.0, 1.0)
    focused = clamp(
        0.42 * emotions.get("neutral", 0.0)
        + 0.28 * (1.0 - abs(arousal - 0.52))
        + 0.30 * dominance
        - 0.22 * emotions.get("angry", 0.0),
        0.0,
        1.0,
    )
    stressed = clamp(
        0.40 * emotions.get("angry", 0.0)
        + 0.35 * emotions.get("fear", 0.0)
        + 0.25 * max(0.0, arousal - 0.55) * 1.6
        + 0.12 * max(0.0, -valence),
        0.0,
        1.0,
    )
    fatigued = clamp(
        0.40 * (1.0 - arousal)
        + 0.28 * emotions.get("sad", 0.0)
        + 0.20 * min(1.0, pause_ratio * 1.4)
        + 0.12 * clamp((3.2 - speech_rate) / 2.5, 0.0, 1.0),
        0.0,
        1.0,
    )
    confused = clamp(
        0.42 * emotions.get("surprise", 0.0)
        + 0.28 * emotions.get("fear", 0.0)
        + 0.20 * min(1.0, pause_ratio * 1.3)
        + 0.10 * (1.0 - dominance),
        0.0,
        1.0,
    )
    return {
        "engaged": round(engaged, 4),
        "focused": round(focused, 4),
        "stressed": round(stressed, 4),
        "fatigued": round(fatigued, 4),
        "confused": round(confused, 4),
    }


def build_sentiment_envelope(
    *,
    session_id: str,
    subject_id: str,
    emotions: dict[str, float],
    valence: float,
    arousal: float,
    dominance: float,
    confidence: float,
    subject_label: str = "",
    window_ms: int = 1000,
    start_ms: int | None = None,
    end_ms: int | None = None,
    timestamp_utc: str | None = None,
    modality: str = "audio",
    source: str = SERVICE_ID,
    derived_states: dict[str, float] | None = None,
    modality_signals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a strict `roshi.sentiment.v1` JSON envelope."""
    norm_emotions = normalize_emotion_scores(emotions)
    dominant = max(CANONICAL_EMOTIONS, key=lambda e: norm_emotions[e])
    val = round(clamp(valence, -1.0, 1.0), 4)
    aro = round(clamp(arousal, 0.0, 1.0), 4)
    dom = round(clamp(dominance, 0.0, 1.0), 4)
    conf = round(clamp(confidence, 0.0, 1.0), 4)
    pol = polarity_from_affect(val, norm_emotions)
    derived = derived_states or derive_affect_states(
        emotions=norm_emotions,
        valence=val,
        arousal=aro,
        dominance=dom,
        prosody=(modality_signals or {}).get("prosody") if isinstance(modality_signals, dict) else None,
    )

    env: dict[str, Any] = {
        "schema_version": SENTIMENT_SCHEMA_VERSION,
        "modality": modality,
        "source": source,
        "timestamp_utc": timestamp_utc or utc_now_iso(),
        "window_ms": max(1, int(window_ms)),
        "session_id": str(session_id),
        "subject_id": str(subject_id),
        "subject_label": str(subject_label or ""),
        "affect": {
            "dominant_emotion": dominant,
            "confidence": conf,
            "emotions": norm_emotions,
            "valence": val,
            "arousal": aro,
            "dominance": dom,
            "sentiment_polarity": pol,
            "derived_states": derived,
        },
        "modality_signals": dict(modality_signals or {}),
    }
    if start_ms is not None:
        env["start_ms"] = max(0, int(start_ms))
    if end_ms is not None:
        env["end_ms"] = max(int(start_ms or 0), int(end_ms))
    return env
