"""Real-Time Audio Sentiment Streamer, Native Mic & WASAPI System Loopback, Online Multi-Speaker Diarization & Live Multimodal Fusion.

Supports FOUR real-time capture paths out of the box:
  1. `mic`: Local hardware microphone via `sounddevice` (auto-resampled to 16 kHz mono).
  2. `system` / `loopback`: Native Windows WASAPI system-audio loopback via `pyaudiowpatch`
     (captures calls, Google Meet, Zoom, hearings, podcasts, or any audio playing on speakers/headphones).
  3. `both` / `dual`: Simultaneous local mic (`You (Mic)`) + system loopback (`Remote / System Audio`)
     with automatic real-time multi-speaker separation on the remote stream!
  4. `push` / `browser_mic` / `meet`: Pushed PCM16 chunks via `POST /api/v1/live/ingest` (used by
     Studio's Browser WebAudio Mic, `roshi-google-meet-mcp`, `roshi-live-chat-mcp`, or custom scripts).

Features:
  - Sliding-window sub-second updates (default 1600 ms window, 450 ms hop -> ~2.2 updates/sec)
  - Online acoustic voiceprint diarization (`Speaker 1`, `Speaker 2`, ...) with live speaker renaming
  - Live waveform peaks & dB VU metering on every tick
  - Optional continuous real-time multimodal fusion with sibling `roshi-visual-sentiment-mcp`
  - Coalesced Agent Board pub/sub (`sentiment.audio.update`, `sentiment.audio.shift`, `sentiment.audio.alert`, `sentiment.multimodal.fused`)
"""

from __future__ import annotations

import base64
import math
import queue
import secrets
import sys
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from .audio_io import TARGET_SAMPLE_RATE, _resample_linear, build_waveform_peaks, pcm16_bytes_to_float32
from .config import load_engine_settings
from .diarizer import _speaker_embedding
from .engines import analyze_segment_affect
from .fusion import fuse_live_with_visual_sibling
from .roshi_ecosystem import notify_speech_alert, publish_agent_board_sentiment
from .schema import CANONICAL_EMOTIONS, build_sentiment_envelope, utc_now_iso
from .vault import SentimentVault


def list_audio_devices() -> dict[str, Any]:
    """Enumerate available local microphones (`sounddevice`) and Windows WASAPI system-audio loopbacks (`pyaudiowpatch`)."""
    mics: list[dict[str, Any]] = []
    loopbacks: list[dict[str, Any]] = []
    sd_available = False
    wasapi_available = False
    default_mic_idx: int | None = None
    default_loopback_idx: int | None = None

    try:
        import sounddevice as sd  # type: ignore

        sd_available = True
        try:
            def_in = sd.default.device[0]
            if def_in is not None and int(def_in) >= 0:
                default_mic_idx = int(def_in)
        except Exception:
            pass
        for idx, d in enumerate(sd.query_devices()):
            if int(d.get("max_input_channels") or 0) > 0:
                mics.append(
                    {
                        "index": idx,
                        "name": str(d.get("name") or f"Input {idx}"),
                        "channels": int(d.get("max_input_channels") or 1),
                        "sample_rate": int(d.get("default_samplerate") or 48000),
                        "is_default": idx == default_mic_idx,
                        "kind": "mic",
                    }
                )
    except Exception:
        pass

    try:
        import pyaudiowpatch as pa  # type: ignore

        wasapi_available = True
        p = pa.PyAudio()
        try:
            try:
                wasapi_info = p.get_host_api_info_by_type(pa.paWASAPI)
                def_spk = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
                def_spk_name = str(def_spk.get("name") or "")
            except Exception:
                def_spk_name = ""

            for dev in p.get_loopback_device_info_generator():
                d_idx = int(dev["index"])
                d_name = str(dev.get("name") or f"Loopback {d_idx}")
                is_def = bool(def_spk_name and def_spk_name in d_name)
                if is_def and default_loopback_idx is None:
                    default_loopback_idx = d_idx
                loopbacks.append(
                    {
                        "index": d_idx,
                        "name": d_name,
                        "channels": int(dev.get("maxInputChannels") or 2),
                        "sample_rate": int(dev.get("defaultSampleRate") or 48000),
                        "is_default": is_def,
                        "kind": "system_loopback",
                    }
                )
            if default_loopback_idx is None and loopbacks:
                default_loopback_idx = loopbacks[0]["index"]
                loopbacks[0]["is_default"] = True
        finally:
            p.terminate()
    except Exception:
        pass

    return {
        "sounddevice_available": sd_available,
        "wasapi_loopback_available": wasapi_available,
        "default_mic_index": default_mic_idx,
        "default_loopback_index": default_loopback_idx,
        "microphones": mics,
        "system_loopbacks": loopbacks,
    }


class OnlineSpeakerTracker:
    """Lightweight real-time acoustic speaker clusterer for live multi-voice sentiment diarization."""

    def __init__(self, *, max_speakers: int = 8, similarity_threshold: float = 0.87, roster: list[str] | None = None) -> None:
        self.max_speakers = max(1, int(max_speakers))
        self.similarity_threshold = float(similarity_threshold)
        self.roster = [str(x).strip() for x in (roster or []) if str(x).strip()]
        self._centroids: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}
        self._labels: dict[str, str] = {}
        self._stats: dict[str, dict[str, Any]] = {}

    def reset(self, roster: list[str] | None = None) -> None:
        if roster is not None:
            self.roster = [str(x).strip() for x in roster if str(x).strip()]
        self._centroids.clear()
        self._counts.clear()
        self._labels.clear()
        self._stats.clear()

    def rename(self, subject_id: str, new_label: str) -> dict[str, Any]:
        sid = str(subject_id).strip()
        lbl = str(new_label).strip()
        if sid and lbl:
            self._labels[sid] = lbl
            if sid in self._stats:
                self._stats[sid]["subject_label"] = lbl
        return self.snapshot()

    def assign(self, samples: np.ndarray, sample_rate: int, *, prefix: str = "speaker") -> tuple[str, str]:
        emb = _speaker_embedding(samples, sample_rate)
        if float(np.linalg.norm(emb)) < 1e-6:
            sid = f"{prefix}-1"
            lbl = self._labels.get(sid) or (self.roster[0] if self.roster else "Speaker 1")
            return sid, lbl

        best_sid: str | None = None
        best_sim = -2.0
        for sid, cent in self._centroids.items():
            if not sid.startswith(f"{prefix}-"):
                continue
            sim = float(np.dot(emb, cent))
            if sim > best_sim:
                best_sim = sim
                best_sid = sid

        existing_for_prefix = [k for k in self._centroids if k.startswith(f"{prefix}-")]
        if best_sid is not None and (best_sim >= self.similarity_threshold or len(existing_for_prefix) >= self.max_speakers):
            # Exponential moving average update so centroid adapts smoothly
            n = self._counts.get(best_sid, 1)
            alpha = max(0.08, 1.0 / (n + 1.0))
            updated = (1.0 - alpha) * self._centroids[best_sid] + alpha * emb
            nm = float(np.linalg.norm(updated))
            self._centroids[best_sid] = (updated / nm) if nm > 1e-8 else updated
            self._counts[best_sid] = n + 1
            return best_sid, self._labels.get(best_sid, best_sid)

        idx = len(existing_for_prefix) + 1
        sid = f"{prefix}-{idx}"
        self._centroids[sid] = emb
        self._counts[sid] = 1
        if idx - 1 < len(self.roster):
            lbl = self.roster[idx - 1]
        elif prefix == "remote":
            lbl = f"Remote Speaker {idx}"
        else:
            lbl = f"Speaker {idx}"
        self._labels[sid] = lbl
        return sid, lbl

    def record_affect(self, subject_id: str, subject_label: str, env: dict[str, Any], hop_ms: int) -> None:
        aff = env.get("affect") or {}
        st = self._stats.get(subject_id)
        if st is None:
            st = {
                "subject_id": subject_id,
                "subject_label": self._labels.get(subject_id) or subject_label,
                "updates": 0,
                "talk_seconds": 0.0,
                "dominant_emotion": aff.get("dominant_emotion", "neutral"),
                "last_emotion": aff.get("dominant_emotion", "neutral"),
                "valence_sum": 0.0,
                "arousal_sum": 0.0,
                "stress_sum": 0.0,
                "valence_mean": 0.0,
                "arousal_mean": 0.0,
                "stress_mean": 0.0,
                "last_valence": 0.0,
                "last_arousal": 0.0,
                "last_seen_utc": env.get("timestamp_utc", ""),
            }
            self._stats[subject_id] = st
        st["subject_label"] = self._labels.get(subject_id) or subject_label
        st["updates"] += 1
        st["talk_seconds"] = round(st["talk_seconds"] + hop_ms / 1000.0, 2)
        st["last_emotion"] = str(aff.get("dominant_emotion") or "neutral")
        st["dominant_emotion"] = st["last_emotion"]
        v = float(aff.get("valence", 0.0))
        a = float(aff.get("arousal", 0.0))
        s = float((aff.get("derived_states") or {}).get("stressed", 0.0))
        st["valence_sum"] += v
        st["arousal_sum"] += a
        st["stress_sum"] += s
        st["valence_mean"] = round(st["valence_sum"] / st["updates"], 4)
        st["arousal_mean"] = round(st["arousal_sum"] / st["updates"], 4)
        st["stress_mean"] = round(st["stress_sum"] / st["updates"], 4)
        st["last_valence"] = round(v, 4)
        st["last_arousal"] = round(a, 4)
        st["last_seen_utc"] = str(env.get("timestamp_utc") or utc_now_iso())

    def snapshot(self) -> list[dict[str, Any]]:
        out = []
        for st in self._stats.values():
            out.append({k: v for k, v in st.items() if not k.endswith("_sum")})
        out.sort(key=lambda x: x["talk_seconds"], reverse=True)
        return out


class LiveSentimentManager:
    """Thread-safe real-time rolling audio sentiment engine, online diarizer & SSE broadcaster."""

    def __init__(self, vault: SentimentVault | None = None) -> None:
        self.vault = vault or SentimentVault()
        self._lock = threading.Lock()
        self._active = False
        self._session_id: str = ""
        self._source_label: str = "mic"
        self._engine_mode: str = "hybrid"
        self._window_ms: int = 1600
        self._hop_ms: int = 450
        self._diarize_live: bool = True
        self._auto_fuse_visual: bool = False
        self._publish_board: bool = True
        self._started_at: float = 0.0
        self._history: deque[dict[str, Any]] = deque(maxlen=360)
        self._latest: dict[str, Any] | None = None
        self._latest_fusion: dict[str, Any] | None = None
        self._latest_peaks: list[float] = []
        self._latest_vu_db: float = -90.0
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._last_board_update_at: float = 0.0
        self._last_fusion_at: float = 0.0
        self._rule_last_fired: dict[str, float] = {}
        self._tracker = OnlineSpeakerTracker()

        # Native capture handles
        self._stop_event = threading.Event()
        self._sd_stream: Any = None
        self._pa_instance: Any = None
        self._pa_stream: Any = None
        self._capture_threads: list[threading.Thread] = []
        self._ring_buffers: dict[str, deque[np.ndarray]] = {}
        self._ring_samples: dict[str, int] = {}
        self._hop_samples_acc: dict[str, int] = {}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "session_id": self._session_id,
                "source_label": self._source_label,
                "engine_mode": self._engine_mode,
                "window_ms": self._window_ms,
                "hop_ms": self._hop_ms,
                "diarize_live": self._diarize_live,
                "auto_fuse_visual": self._auto_fuse_visual,
                "publish_agent_board": self._publish_board,
                "elapsed_seconds": round(time.time() - self._started_at, 1) if self._active else 0.0,
                "events_recorded": len(self._history),
                "subscribers": len(self._subscribers),
                "vu_db": self._latest_vu_db,
                "waveform_peaks": list(self._latest_peaks),
                "live_speakers": self._tracker.snapshot(),
                "latest": self._latest,
                "latest_fusion": self._latest_fusion,
            }

    def latest(self, limit: int = 40) -> dict[str, Any]:
        with self._lock:
            hist = list(self._history)[-max(1, int(limit)) :]
            return {
                "active": self._active,
                "session_id": self._session_id,
                "source_label": self._source_label,
                "count": len(hist),
                "vu_db": self._latest_vu_db,
                "waveform_peaks": list(self._latest_peaks),
                "live_speakers": self._tracker.snapshot(),
                "latest": self._latest,
                "latest_fusion": self._latest_fusion,
                "history": hist,
            }

    def rename_live_speaker(self, subject_id: str, label: str) -> dict[str, Any]:
        with self._lock:
            speakers = self._tracker.rename(subject_id, label)
            for item in self._history:
                if item.get("subject_id") == subject_id:
                    item["subject_label"] = label
        self._broadcast("speakers_updated", {"live_speakers": speakers})
        return {"status": "ok", "live_speakers": speakers}

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=96)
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

    def _push_ring_and_maybe_analyze(
        self,
        channel_key: str,
        chunk_16k: np.ndarray,
        *,
        fixed_subject_id: str | None = None,
        fixed_subject_label: str | None = None,
        speaker_prefix: str = "speaker",
    ) -> None:
        if not self._active or len(chunk_16k) == 0:
            return
        win_samples = int(TARGET_SAMPLE_RATE * (self._window_ms / 1000.0))
        hop_samples = int(TARGET_SAMPLE_RATE * (self._hop_ms / 1000.0))

        buf_to_run: np.ndarray | None = None
        with self._lock:
            ring = self._ring_buffers.setdefault(channel_key, deque())
            ring.append(chunk_16k)
            self._ring_samples[channel_key] = self._ring_samples.get(channel_key, 0) + len(chunk_16k)
            self._hop_samples_acc[channel_key] = self._hop_samples_acc.get(channel_key, 0) + len(chunk_16k)

            # Trim oldest chunks past window length
            while self._ring_samples[channel_key] > win_samples + TARGET_SAMPLE_RATE and len(ring) > 1:
                dropped = ring.popleft()
                self._ring_samples[channel_key] -= len(dropped)

            if self._hop_samples_acc[channel_key] >= hop_samples and self._ring_samples[channel_key] >= min(win_samples, int(0.6 * TARGET_SAMPLE_RATE)):
                self._hop_samples_acc[channel_key] = 0
                joined = np.concatenate(list(ring))
                buf_to_run = joined[-win_samples:] if len(joined) > win_samples else joined

        if buf_to_run is not None:
            self.ingest_float32(
                buf_to_run,
                sample_rate=TARGET_SAMPLE_RATE,
                subject_id=fixed_subject_id or "",
                subject_label=fixed_subject_label or "",
                auto_diarize=bool(self._diarize_live and not fixed_subject_id),
                speaker_prefix=speaker_prefix,
            )

    def _start_sounddevice_mic(self, device_index: int | None, *, fixed_label: str | None = None) -> str:
        import sounddevice as sd  # type: ignore

        dev_info = sd.query_devices(device_index, "input") if device_index is not None else sd.query_devices(kind="input")
        native_sr = int(dev_info.get("default_samplerate") or 48000)
        dev_name = str(dev_info.get("name") or "Microphone")

        def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if not self._active or self._stop_event.is_set():
                return
            mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim > 1 else np.asarray(indata, dtype=np.float32).reshape(-1)
            pcm16k = _resample_linear(mono, native_sr, TARGET_SAMPLE_RATE)
            self._push_ring_and_maybe_analyze(
                "mic",
                pcm16k,
                fixed_subject_id="mic-you" if fixed_label else None,
                fixed_subject_label=fixed_label,
                speaker_prefix="speaker",
            )

        stream = sd.InputStream(
            samplerate=native_sr,
            channels=1,
            dtype="float32",
            device=device_index,
            blocksize=int(native_sr * 0.1),
            callback=_cb,
        )
        stream.start()
        with self._lock:
            self._sd_stream = stream
        return f"Hardware microphone live: {dev_name} ({native_sr} Hz -> 16 kHz)"

    def _start_wasapi_loopback(self, device_index: int | None) -> str:
        import pyaudiowpatch as pa  # type: ignore

        p = pa.PyAudio()
        target_dev: dict[str, Any] | None = None
        if device_index is not None:
            target_dev = p.get_device_info_by_index(int(device_index))
        else:
            try:
                wasapi_info = p.get_host_api_info_by_type(pa.paWASAPI)
                def_spk = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
                for dev in p.get_loopback_device_info_generator():
                    if str(def_spk.get("name") or "") in str(dev.get("name") or ""):
                        target_dev = dev
                        break
            except Exception:
                pass
            if target_dev is None:
                for dev in p.get_loopback_device_info_generator():
                    target_dev = dev
                    break

        if not target_dev:
            p.terminate()
            raise RuntimeError("No Windows WASAPI loopback device found.")

        ch = max(1, int(target_dev.get("maxInputChannels") or 2))
        sr = int(target_dev.get("defaultSampleRate") or 48000)
        dev_name = str(target_dev.get("name") or "System Audio Loopback")
        frames_per_buf = int(sr * 0.1)

        stream = p.open(
            format=pa.paFloat32,
            channels=ch,
            rate=sr,
            input=True,
            input_device_index=int(target_dev["index"]),
            frames_per_buffer=frames_per_buf,
        )

        def _reader() -> None:
            try:
                while self._active and not self._stop_event.is_set():
                    try:
                        raw = stream.read(frames_per_buf, exception_on_overflow=False)
                    except Exception:
                        time.sleep(0.05)
                        continue
                    if not raw:
                        continue
                    arr = np.frombuffer(raw, dtype=np.float32)
                    if ch > 1:
                        usable = (len(arr) // ch) * ch
                        mono = arr[:usable].reshape(-1, ch).mean(axis=1)
                    else:
                        mono = arr
                    pcm16k = _resample_linear(mono, sr, TARGET_SAMPLE_RATE)
                    self._push_ring_and_maybe_analyze(
                        "system",
                        pcm16k,
                        fixed_subject_id=None,
                        fixed_subject_label=None,
                        speaker_prefix="remote",
                    )
            finally:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
                try:
                    p.terminate()
                except Exception:
                    pass

        with self._lock:
            self._pa_instance = p
            self._pa_stream = stream
        t = threading.Thread(target=_reader, daemon=True, name="roshi-wasapi-loopback")
        t.start()
        with self._lock:
            self._capture_threads.append(t)
        return f"System audio loopback live (WASAPI): {dev_name} ({sr} Hz, {ch}ch -> 16 kHz)"

    def start(
        self,
        *,
        source: str = "mic",
        device_index: int | None = None,
        loopback_device_index: int | None = None,
        engine_mode: str = "hybrid",
        window_ms: int = 1600,
        hop_ms: int = 450,
        diarize_live: bool = True,
        roster: list[str] | None = None,
        auto_fuse_visual: bool = False,
        publish_agent_board: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a real-time audio sentiment session (`source='mic'|'system'|'loopback'|'both'|'push'|'browser_mic'|'meet'`)."""
        self._stop_capture_handles()
        src = str(source or "mic").strip().lower()
        with self._lock:
            self._stop_event.clear()
            self._session_id = session_id or f"live_{secrets.token_hex(5)}"
            self._source_label = src
            self._engine_mode = str(engine_mode or "hybrid")
            self._window_ms = max(500, min(8000, int(window_ms)))
            self._hop_ms = max(200, min(self._window_ms, int(hop_ms)))
            self._diarize_live = bool(diarize_live)
            self._auto_fuse_visual = bool(auto_fuse_visual)
            self._publish_board = bool(publish_agent_board)
            self._started_at = time.time()
            self._history.clear()
            self._latest = None
            self._latest_fusion = None
            self._latest_peaks = []
            self._latest_vu_db = -90.0
            self._ring_buffers.clear()
            self._ring_samples.clear()
            self._hop_samples_acc.clear()
            self._tracker.reset(roster=roster)
            self._active = True

        notes: list[str] = []
        if src == "mic":
            try:
                notes.append(self._start_sounddevice_mic(device_index))
            except Exception as exc:
                notes.append(f"Hardware mic unavailable ({exc}); stream stays ready for browser mic / push ingestion.")
        elif src in ("system", "loopback", "system_loopback"):
            try:
                notes.append(self._start_wasapi_loopback(loopback_device_index if loopback_device_index is not None else device_index))
            except Exception as exc:
                notes.append(f"WASAPI system loopback unavailable ({exc}); stream stays ready for push ingestion.")
        elif src in ("both", "dual", "mic+system"):
            try:
                notes.append(self._start_sounddevice_mic(device_index, fixed_label=(roster[0] if roster else "You (Mic)")))
            except Exception as exc:
                notes.append(f"Mic stream warning: {exc}")
            try:
                notes.append(self._start_wasapi_loopback(loopback_device_index))
            except Exception as exc:
                notes.append(f"Loopback stream warning: {exc}")
        else:
            notes.append(f"Real-time push stream ready ({src}); send 16kHz PCM16 chunks to POST /api/v1/live/ingest.")

        st = self.status()
        st["notes"] = notes
        st["note"] = " | ".join(notes)
        self._broadcast("stream_started", st)
        return st

    def _stop_capture_handles(self) -> None:
        self._stop_event.set()
        with self._lock:
            sd_s = self._sd_stream
            self._sd_stream = None
            self._pa_stream = None
            self._pa_instance = None
            threads = list(self._capture_threads)
            self._capture_threads.clear()
        if sd_s is not None:
            try:
                sd_s.stop()
                sd_s.close()
            except Exception:
                pass
        for t in threads:
            try:
                t.join(timeout=0.6)
            except Exception:
                pass

    def stop(self, *, save_to_vault: bool = True) -> dict[str, Any]:
        with self._lock:
            was_active = self._active
            self._active = False
            sid = self._session_id
            hist = list(self._history)
            src = self._source_label
            eng = self._engine_mode
        self._stop_capture_handles()

        saved: dict[str, Any] | None = None
        if save_to_vault and hist:
            from .diarizer import detect_emotional_shifts_in_timeline, summarize_speakers_and_dynamics

            # Keep non-silent windows for vaulted timeline clarity (fallback to all if all silent)
            voiced_hist = [h for h in hist if not ((h.get("modality_signals") or {}).get("prosody") or {}).get("is_silent")]
            use_hist = voiced_hist or hist
            shifts = detect_emotional_shifts_in_timeline(use_hist)
            speakers, dynamics = summarize_speakers_and_dynamics(use_hist, shifts)
            ov_emo = {
                e: round(float(np.mean([float(h["affect"]["emotions"].get(e, 0.0)) for h in use_hist])), 4)
                for e in CANONICAL_EMOTIONS
            }
            dom = max(CANONICAL_EMOTIONS, key=lambda e: ov_emo[e])
            dur = round(max(1.0, (int(use_hist[-1].get("end_ms") or 0) - int(use_hist[0].get("start_ms") or 0)) / 1000.0), 2)
            saved = self.vault.save_session(
                {
                    "session_id": sid or f"live_{secrets.token_hex(5)}",
                    "title": f"Live Audio ({src}) {utc_now_iso()[:19]}",
                    "source_path": "",
                    "filename": f"{src}.live",
                    "sha256": "",
                    "duration_seconds": dur,
                    "channels_original": 2 if src in ("both", "dual") else 1,
                    "diarization_method": "live_online_diarization" if self._diarize_live else "live_stream",
                    "engine_mode": eng,
                    "engines_used": sorted({e for h in use_hist for e in (h.get("modality_signals") or {}).get("engines_used", [])}),
                    "overall_affect": {
                        "dominant_emotion": dom,
                        "confidence": round(float(np.mean([float(h["affect"]["confidence"]) for h in use_hist])), 4),
                        "emotions": ov_emo,
                        "valence": dynamics["overall_valence_mean"],
                        "arousal": dynamics["overall_arousal_mean"],
                        "dominance": round(float(np.mean([float(h["affect"]["dominance"]) for h in use_hist])), 4),
                    },
                    "dynamics": dynamics,
                    "speakers": speakers,
                    "shifts": shifts,
                    "segments": use_hist,
                    "waveform_peaks": list(self._latest_peaks),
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
        subject_id: str = "",
        subject_label: str = "",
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
            auto_diarize=bool(self._diarize_live and not subject_id),
        )

    def ingest_float32(
        self,
        samples: np.ndarray,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        subject_id: str = "",
        subject_label: str = "",
        transcript_text: str = "",
        auto_diarize: bool = False,
        speaker_prefix: str = "speaker",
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
        is_silent = bool(res["prosody"].get("is_silent"))
        peaks = build_waveform_peaks(samples, num_bins=48)
        vu_db = float(res["prosody"].get("rms_db", -90.0))

        # Online real-time speaker diarization when voice is active
        if auto_diarize and not is_silent:
            with self._lock:
                sid, slbl = self._tracker.assign(samples, sample_rate, prefix=speaker_prefix)
        elif subject_id:
            sid = subject_id
            slbl = subject_label or subject_id
        else:
            sid = "silence" if is_silent else f"{speaker_prefix}-1"
            slbl = "Listening (quiet)" if is_silent else (subject_label or "Speaker 1")

        env = build_sentiment_envelope(
            session_id=self._session_id,
            subject_id=sid,
            subject_label=slbl,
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
                "is_silent": is_silent,
                "vu_db": vu_db,
                "waveform_peaks": peaks,
                "transcript_snippet": transcript_text,
                "prosody": res["prosody"],
                "divergence": res["divergence"],
                "engines_used": res["engines_used"],
            },
        )

        prev = self._latest
        with self._lock:
            self._latest_peaks = peaks
            self._latest_vu_db = vu_db
            if not is_silent:
                self._tracker.record_affect(sid, slbl, env, self._hop_ms)
                self._history.append(env)
            self._latest = env
            live_speakers = self._tracker.snapshot()

        # Enrich SSE payload with live speakers & meter for smooth 2Hz Studio UI
        sse_payload = {**env, "live_speakers": live_speakers, "vu_db": vu_db, "waveform_peaks": peaks}
        self._broadcast("sentiment.audio.update", sse_payload)

        shift_event = None if is_silent else self._check_live_shift(prev, env)
        alerts = [] if is_silent else self._evaluate_alert_rules(env)

        now = time.time()
        fusion_out: dict[str, Any] | None = None
        if self._auto_fuse_visual and not is_silent and (now - self._last_fusion_at >= 1.5):
            self._last_fusion_at = now
            fused = fuse_live_with_visual_sibling(
                audio_env=env,
                publish_agent_board=self._publish_board,
                vault=self.vault,
            )
            if fused.get("status") == "fused":
                fusion_out = fused
                with self._lock:
                    self._latest_fusion = fused
                self._broadcast("sentiment.multimodal.fused", fused)

        if self._publish_board and not is_silent:
            if shift_event:
                publish_agent_board_sentiment(
                    topic="sentiment.audio.shift",
                    subject=f"Audio emotional shift: {shift_event['summary']}",
                    envelope=env,
                    summary=shift_event["summary"],
                    priority="normal",
                )
            elif now - self._last_board_update_at >= 5.0:
                self._last_board_update_at = now
                publish_agent_board_sentiment(
                    topic="sentiment.audio.update",
                    subject=f"Audio sentiment: {env['affect']['dominant_emotion']} ({slbl})",
                    envelope=env,
                    summary=f"{slbl}: {env['affect']['dominant_emotion']} (V={env['affect']['valence']:+.2f}, A={env['affect']['arousal']:.2f})",
                    priority="low",
                )

        return {"envelope": env, "live_speakers": live_speakers, "shift": shift_event, "alerts": alerts, "fusion": fusion_out}

    def _check_live_shift(self, prev: dict[str, Any] | None, cur: dict[str, Any]) -> dict[str, Any] | None:
        if not prev or ((prev.get("modality_signals") or {}).get("is_silent")):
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
                "timestamp_utc": cur.get("timestamp_utc", utc_now_iso()),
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
