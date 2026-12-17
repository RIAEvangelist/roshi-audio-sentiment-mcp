"""Real-Time Audio Sentiment Streamer, Meeting/Mic Ingestion & Coalesced Alerting.

Supports two live input paths:
  1. Direct local microphone / loopback capture via `sounddevice` (when installed).
  2. Universal pushed chunk ingestion (`ingest_pcm_chunk` / `POST /api/v1/live/ingest`),
     used by the Studio browser WebAudio mic button, `roshi-google-meet-mcp`, `roshi-emissary-mcp`,
     and custom Python/CLI/Hermes audio pipelines with zero extra OS drivers required.

Publishes `roshi.sentiment.v1` envelopes to:
  - In-memory SSE subscriber queues (`/api/v1/stream/events`)
  - Roshi's Agent Board (`sentiment.audio.update`, `sentiment.audio.shift`, `sentiment.audio.alert`)
    with anti-flood coalescing & per-rule cooldowns.
"""

from __future__ import annotations

import base64
import queue
import secrets
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from .audio_io import TARGET_SAMPLE_RATE, pcm16_bytes_to_float32
from .config import load_engine_settings
from .engines import analyze_segment_affect
from .roshi_ecosystem import notify_speech_alert, publish_agent_board_sentiment
from .schema import build_sentiment_envelope, utc_now_iso
from .vault import SentimentVault


class LiveSentimentManager:
    """Thread-safe real-time rolling audio sentiment engine & SSE broadcaster."""

    def __init__(self, vault: SentimentVault | None = None) -> None:
        self.vault = vault or SentimentVault()
        self._lock = threading.Lock()
        self._active = False
        self._session_id: str = ""
        self._source_label: str = "live"
        self._engine_mode: str = "hybrid"
        self._window_ms: int = 2000
        self._publish_board: bool = True
        self._started_at: float = 0.0
        self._history: deque[dict[str, Any]] = deque(maxlen=240)
        self._latest: dict[str, Any] | None = None
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._last_board_update_at: float = 0.0
        self._rule_last_fired: dict[str, float] = {}
        self._sd_stream: Any = None
        self._pcm_accum: list[np.ndarray] = []
        self._pcm_samples: int = 0

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "session_id": self._session_id,
                "source_label": self._source_label,
                "engine_mode": self._engine_mode,
                "window_ms": self._window_ms,
                "publish_agent_board": self._publish_board,
                "elapsed_seconds": round(time.time() - self._started_at, 1) if self._active else 0.0,
                "events_recorded": len(self._history),
                "subscribers": len(self._subscribers),
                "latest": self._latest,
            }

    def latest(self, limit: int = 20) -> dict[str, Any]:
        with self._lock:
            hist = list(self._history)[-max(1, int(limit)) :]
            return {
                "active": self._active,
                "session_id": self._session_id,
                "count": len(hist),
                "latest": self._latest,
                "history": hist,
            }

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        item = {"event": event_type, "data": payload, "ts": utc_now_iso()}
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(item)
                except Exception:
                    pass

    def start(
        self,
        *,
        source: str = "push",
        device_index: int | None = None,
        engine_mode: str = "hybrid",
        window_ms: int = 2000,
        publish_agent_board: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a live audio sentiment session (`source='push'|'mic'|'meet'`)."""
        with self._lock:
            if self._active:
                self._stop_sd_unlocked()
            self._session_id = session_id or f"live_{secrets.token_hex(5)}"
            self._source_label = str(source or "push")
            self._engine_mode = str(engine_mode or "hybrid")
            self._window_ms = max(400, min(10000, int(window_ms)))
            self._publish_board = bool(publish_agent_board)
            self._started_at = time.time()
            self._history.clear()
            self._latest = None
            self._pcm_accum.clear()
            self._pcm_samples = 0
            self._active = True

        mic_note = ""
        if self._source_label == "mic":
            try:
                import sounddevice as sd  # type: ignore

                target_samples = int(TARGET_SAMPLE_RATE * (self._window_ms / 1000.0))

                def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                    if not self._active:
                        return
                    chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()
                    with self._lock:
                        self._pcm_accum.append(chunk)
                        self._pcm_samples += len(chunk)
                        ready = self._pcm_samples >= target_samples
                        if ready:
                            buf = np.concatenate(self._pcm_accum)
                            self._pcm_accum.clear()
                            self._pcm_samples = 0
                        else:
                            buf = None
                    if buf is not None:
                        self.ingest_float32(buf, sample_rate=TARGET_SAMPLE_RATE, subject_id="mic-speaker", subject_label="Live Microphone")

                stream = sd.InputStream(
                    samplerate=TARGET_SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    device=device_index,
                    callback=_callback,
                )
                stream.start()
                with self._lock:
                    self._sd_stream = stream
                mic_note = "Local microphone capture started via sounddevice."
            except Exception as exc:
                mic_note = (
                    f"sounddevice local mic unavailable ({exc}); stream stays active in push/browser-mic mode "
                    "(use Studio Browser Mic button or POST /api/v1/live/ingest)."
                )

        st = self.status()
        if mic_note:
            st["note"] = mic_note
        self._broadcast("stream_started", st)
        return st

    def _stop_sd_unlocked(self) -> None:
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None

    def stop(self, *, save_to_vault: bool = True) -> dict[str, Any]:
        with self._lock:
            self._stop_sd_unlocked()
            was_active = self._active
            self._active = False
            sid = self._session_id
            hist = list(self._history)
            src = self._source_label
            eng = self._engine_mode

        saved: dict[str, Any] | None = None
        if save_to_vault and hist:
            from .diarizer import detect_emotional_shifts_in_timeline, summarize_speakers_and_dynamics
            from .schema import CANONICAL_EMOTIONS

            shifts = detect_emotional_shifts_in_timeline(hist)
            speakers, dynamics = summarize_speakers_and_dynamics(hist, shifts)
            ov_emo = {
                e: round(float(np.mean([float(h["affect"]["emotions"].get(e, 0.0)) for h in hist])), 4)
                for e in CANONICAL_EMOTIONS
            }
            dom = max(CANONICAL_EMOTIONS, key=lambda e: ov_emo[e])
            dur = round(sum(int(h.get("window_ms", 1000)) for h in hist) / 1000.0, 2)
            saved = self.vault.save_session(
                {
                    "session_id": sid or f"live_{secrets.token_hex(5)}",
                    "title": f"Live Stream ({src}) {utc_now_iso()[:19]}",
                    "source_path": "",
                    "filename": f"{src}.live",
                    "sha256": "",
                    "duration_seconds": dur,
                    "channels_original": 1,
                    "diarization_method": "live_stream",
                    "engine_mode": eng,
                    "engines_used": sorted({e for h in hist for e in (h.get("modality_signals") or {}).get("engines_used", [])}),
                    "overall_affect": {
                        "dominant_emotion": dom,
                        "confidence": round(float(np.mean([float(h["affect"]["confidence"]) for h in hist])), 4),
                        "emotions": ov_emo,
                        "valence": dynamics["overall_valence_mean"],
                        "arousal": dynamics["overall_arousal_mean"],
                        "dominance": round(float(np.mean([float(h["affect"]["dominance"]) for h in hist])), 4),
                    },
                    "dynamics": dynamics,
                    "speakers": speakers,
                    "shifts": shifts,
                    "segments": hist,
                    "waveform_peaks": [],
                    "fallback_notes": [],
                },
                source_kind="live_stream",
            )
        out = {"stopped": True, "was_active": was_active, "session_id": sid, "events_captured": len(hist), "saved_session": saved}
        self._broadcast("stream_stopped", out)
        return out

    def ingest_pcm16_b64(
        self,
        pcm16_b64: str,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        subject_id: str = "speaker-1",
        subject_label: str = "Live Speaker",
        transcript_text: str = "",
    ) -> dict[str, Any]:
        raw = base64.b64decode(pcm16_b64)
        samples = pcm16_bytes_to_float32(raw, src_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)
        return self.ingest_float32(
            samples,
            sample_rate=TARGET_SAMPLE_RATE,
            subject_id=subject_id,
            subject_label=subject_label,
            transcript_text=transcript_text,
        )

    def ingest_float32(
        self,
        samples: np.ndarray,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        subject_id: str = "speaker-1",
        subject_label: str = "Live Speaker",
        transcript_text: str = "",
    ) -> dict[str, Any]:
        if not self._active:
            self.start(source="push")

        win_ms = max(200, int(round(len(samples) * 1000.0 / max(1, sample_rate))))
        elapsed_ms = int(round(max(0.0, time.time() - self._started_at) * 1000.0))
        res = analyze_segment_affect(
            samples,
            sample_rate=sample_rate,
            engine_mode=self._engine_mode,
            transcript_text=transcript_text,
            allow_model_download=False,
        )
        env = build_sentiment_envelope(
            session_id=self._session_id,
            subject_id=subject_id,
            subject_label=subject_label,
            emotions=res["emotions"],
            valence=res["valence"],
            arousal=res["arousal"],
            dominance=res["dominance"],
            confidence=res["confidence"],
            window_ms=win_ms,
            start_ms=max(0, elapsed_ms - win_ms),
            end_ms=elapsed_ms,
            modality_signals={
                "source_label": self._source_label,
                "transcript_snippet": transcript_text,
                "prosody": res["prosody"],
                "divergence": res["divergence"],
                "engines_used": res["engines_used"],
            },
        )

        prev = self._latest
        with self._lock:
            self._history.append(env)
            self._latest = env

        self._broadcast("sentiment.audio.update", env)

        # Detect live shift & evaluate alert rules
        shift_event = self._check_live_shift(prev, env)
        alerts = self._evaluate_alert_rules(env)

        now = time.time()
        if self._publish_board:
            if shift_event:
                publish_agent_board_sentiment(
                    topic="sentiment.audio.shift",
                    subject=f"Audio emotional shift: {shift_event['summary']}",
                    envelope=env,
                    summary=shift_event["summary"],
                    priority="normal",
                )
            elif now - self._last_board_update_at >= 5.0 and not res["prosody"].get("is_silent"):
                self._last_board_update_at = now
                publish_agent_board_sentiment(
                    topic="sentiment.audio.update",
                    subject=f"Audio sentiment: {env['affect']['dominant_emotion']} ({subject_label})",
                    envelope=env,
                    summary=f"{subject_label}: {env['affect']['dominant_emotion']} (V={env['affect']['valence']:+.2f}, A={env['affect']['arousal']:.2f})",
                    priority="low",
                )

        return {"envelope": env, "shift": shift_event, "alerts": alerts}

    def _check_live_shift(self, prev: dict[str, Any] | None, cur: dict[str, Any]) -> dict[str, Any] | None:
        if not prev:
            return None
        settings = load_engine_settings()
        dv = float(cur["affect"]["valence"]) - float(prev["affect"]["valence"])
        da = float(cur["affect"]["arousal"]) - float(prev["affect"]["arousal"])
        v_th = float(settings.get("shift_valence_delta", 0.42))
        a_th = float(settings.get("shift_arousal_delta", 0.35))
        if abs(dv) >= v_th or abs(da) >= a_th:
            ev = {
                "subject_id": cur["subject_id"],
                "subject_label": cur["subject_label"],
                "from_emotion": prev["affect"]["dominant_emotion"],
                "to_emotion": cur["affect"]["dominant_emotion"],
                "valence_delta": round(dv, 4),
                "arousal_delta": round(da, 4),
                "summary": (
                    f"{cur['subject_label']}: {prev['affect']['dominant_emotion']} -> {cur['affect']['dominant_emotion']} "
                    f"(dV={dv:+.2f}, dA={da:+.2f})"
                ),
            }
            self._broadcast("sentiment.audio.shift", ev)
            return ev
        return None

    def _evaluate_alert_rules(self, env: dict[str, Any]) -> list[dict[str, Any]]:
        fired: list[dict[str, Any]] = []
        now = time.time()
        aff = env["affect"]
        div_score = float(((env.get("modality_signals") or {}).get("divergence") or {}).get("divergence_score", 0.0))

        for rule in self.vault.list_alert_rules():
            if not rule.get("enabled"):
                continue
            rid = str(rule["rule_id"])
            if now - self._rule_last_fired.get(rid, 0.0) < int(rule.get("cooldown_seconds") or 30):
                continue

            matched = True
            t_emo = str(rule.get("target_emotion") or "").strip().lower()
            if t_emo and aff["dominant_emotion"] != t_emo:
                matched = False
            if float(aff["confidence"]) < float(rule.get("min_confidence") or 0.0):
                matched = False
            if rule.get("max_valence") is not None and float(aff["valence"]) > float(rule["max_valence"]):
                matched = False
            if rule.get("min_arousal") is not None and float(aff["arousal"]) < float(rule["min_arousal"]):
                matched = False
            if rule.get("min_divergence") is not None and div_score < float(rule["min_divergence"]):
                matched = False

            if matched:
                self._rule_last_fired[rid] = now
                alert = {
                    "rule_id": rid,
                    "rule_name": rule["name"],
                    "subject_label": env["subject_label"],
                    "dominant_emotion": aff["dominant_emotion"],
                    "valence": aff["valence"],
                    "arousal": aff["arousal"],
                    "message": (
                        f"Audio sentiment alert '{rule['name']}': {env['subject_label']} detected "
                        f"{aff['dominant_emotion']} (V={aff['valence']:+.2f}, A={aff['arousal']:.2f})."
                    ),
                }
                fired.append(alert)
                self._broadcast("sentiment.audio.alert", alert)
                if rule.get("notify_agent_board") and self._publish_board:
                    publish_agent_board_sentiment(
                        topic="sentiment.audio.alert",
                        subject=f"Audio Sentiment Alert: {rule['name']}",
                        envelope=env,
                        summary=alert["message"],
                        priority="high",
                    )
                if rule.get("notify_speech"):
                    notify_speech_alert(alert["message"])
        return fired


_GLOBAL_LIVE_MANAGER: LiveSentimentManager | None = None


def get_live_manager(vault: SentimentVault | None = None) -> LiveSentimentManager:
    global _GLOBAL_LIVE_MANAGER
    if _GLOBAL_LIVE_MANAGER is None:
        _GLOBAL_LIVE_MANAGER = LiveSentimentManager(vault=vault)
    return _GLOBAL_LIVE_MANAGER
