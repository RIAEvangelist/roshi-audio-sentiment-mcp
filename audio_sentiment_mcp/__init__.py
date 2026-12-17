"""Roshi's Audio Sentiment MCP — Local Voice Emotion Recognition & Multi-Speaker Sentiment Diarization."""

from __future__ import annotations

__version__ = "0.1.0"

SERVICE_ID = "roshi-audio-sentiment-mcp"
SERVICE_NAME = "Roshi's Audio Sentiment MCP"
SERVICE_SHORT_NAME = "Roshi Audio Sentiment"
LOCAL_HOSTNAME = "roshi.audio-sentiment.local"
DEFAULT_PORT = 8815
CANONICAL_URL = f"https://{LOCAL_HOSTNAME}/"
SENTIMENT_SCHEMA_VERSION = "roshi.sentiment.v1"
SERVICE_BLURB = (
    "100% local voice emotion detection, prosody analysis, continuous Valence/Arousal/Dominance (VAD), "
    "multi-speaker sentiment diarization, live audio streaming, and multimodal fusion."
)
