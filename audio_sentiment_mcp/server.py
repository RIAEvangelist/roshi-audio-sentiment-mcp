"""FastMCP Server for Roshi's Audio Sentiment MCP (`roshi-audio-sentiment-mcp`).

Exposes 15 focused local-first MCP tools over stdio for Antigravity, Hermes, OpenClaw,
Claude Code, Codex, VS Code, Cursor, and custom MCP clients:
  - sentiment_doctor
  - analyze_audio_sentiment
  - analyze_sibling_recording
  - list_sessions
  - get_session_details
  - search_sentiment_vault
  - get_speaker_emotional_profile
  - detect_emotional_shifts
  - live_sentiment_stream
  - fuse_multimodal_sentiment
  - export_sentiment_report
  - manage_engines
  - manage_alert_rules
  - manage_privacy_policy
  - manage_hosting
  - open_dashboard
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import CANONICAL_URL, DEFAULT_PORT, LOCAL_HOSTNAME, SENTIMENT_SCHEMA_VERSION, SERVICE_ID, SERVICE_NAME, __version__
from .audio_io import find_ffmpeg
from .config import get_exports_dir, get_service_root, get_state_dir, get_vault_dir, load_engine_settings, save_engine_settings
from .desktop_app import open_dashboard_window
from .diarizer import analyze_audio_file, detect_emotional_shifts_in_timeline
from .engines import detect_engine_capabilities
from .fusion import fuse_live_with_visual_sibling
from .hosting import get_hosting_status, manage_hosting_action
from .live_stream import get_live_manager, list_audio_devices
from .policy import PrivacyPolicy
from .process_identity import apply_current_process_identity
from .resources import compute_resource_budget, get_memory_snapshot
from .roshi_ecosystem import ecosystem_status, register_async
from .sibling_bridge import analyze_from_sibling
from .vault import SentimentVault

mcp = FastMCP(SERVICE_NAME)


def _get_runtime() -> tuple[PrivacyPolicy, SentimentVault]:
    policy = PrivacyPolicy()
    vault = SentimentVault(policy=policy)
    return policy, vault


def _json_out(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.tool()
def sentiment_doctor() -> str:
    """Inspect Roshi's Audio Sentiment MCP health, local SER engines, hardware/RAM, FFmpeg, vault stats, and connected sibling MCPs."""
    policy, vault = _get_runtime()
    return _json_out(
        {
            "status": "ok",
            "service_id": SERVICE_ID,
            "service_name": SERVICE_NAME,
            "version": __version__,
            "schema_version": SENTIMENT_SCHEMA_VERSION,
            "canonical_url": CANONICAL_URL,
            "default_port": DEFAULT_PORT,
            "storage": {
                "service_root": str(get_service_root()),
                "state_dir": str(get_state_dir()),
                "vault_dir": str(get_vault_dir()),
                "exports_dir": str(get_exports_dir()),
            },
            "ffmpeg_available": bool(find_ffmpeg()),
            "engines": detect_engine_capabilities(),
            "resource_budget": compute_resource_budget().to_dict(),
            "memory": get_memory_snapshot(),
            "hosting": get_hosting_status(),
            "vault": vault.stats(),
            "audio_devices": list_audio_devices(),
            "live_stream": get_live_manager(vault).status(),
            "privacy_policy": policy.summary(),
            "ecosystem": ecosystem_status(),
        }
    )


@mcp.tool()
def analyze_audio_sentiment(
    audio_path: str,
    title: str = "",
    engine_mode: str = "hybrid",
    diarization_mode: str = "auto",
    num_speakers: int | None = None,
    max_speakers: int = 8,
    roster: list[str] | None = None,
    transcript_turns: list[dict[str, Any]] | None = None,
    transcription_job_dir: str = "",
    run_transcription_mcp: bool = False,
    allow_model_download: bool = False,
    enable_local_llm: bool = False,
    resource_profile: str = "balanced",
    save_to_vault: bool = True,
    notes: str = "",
) -> str:
    """Analyze voice emotion, continuous Valence/Arousal/Dominance (VAD), prosody, and multi-speaker sentiment diarization on an audio/video file.

    Args:
        audio_path: Path to WAV, MP3, M4A, FLAC, OGG, MP4, MKV, or FTR stem audio file.
        title: Optional friendly session title.
        engine_mode: 'hybrid' (default: prosody + cached neural SER + lexical divergence), 'prosody', or 'neural'.
        diarization_mode: 'auto' (default), 'standalone', 'channels' (stereo/multi-mic stems), or 'transcription_bridge'.
        num_speakers: Optional exact speaker count for standalone clustering.
        max_speakers: Maximum speakers to cluster in standalone mode (default 8).
        roster: Optional speaker names/roles (e.g. ['Judge Rivera', 'Counsel Lee']).
        transcript_turns: Optional pre-diarized turns list [{start_ms, end_ms, speaker, text}].
        transcription_job_dir: Optional path to an existing roshi-transcription-mcp output directory.
        run_transcription_mcp: Set True to invoke roshi-transcription-mcp (Nemotron-3) automatically when installed.
        allow_model_download: Set True to permit downloading HuggingFace neural SER weights if not cached locally.
        enable_local_llm: Set True to run optional local LLM nuance/sarcasm check via Roshi Model Manager.
        resource_profile: 'gentle', 'balanced' (default <=50% CPU), or 'max'.
        save_to_vault: Persist session to local SHA-256 SQLite FTS5 vault (default True).
        notes: Optional user notes indexed in FTS5.
    """
    policy, vault = _get_runtime()
    blocked, reason = policy.is_blocked(source_path=audio_path, speakers=roster or [], text=f"{title} {notes}")
    if blocked:
        raise PermissionError(f"Audio path blocked by local privacy policy ({reason}).")

    result = analyze_audio_file(
        audio_path,
        title=title or None,
        engine_mode=engine_mode,
        diarization_mode=diarization_mode,
        num_speakers=num_speakers,
        max_speakers=max_speakers,
        roster=roster,
        transcript_turns=transcript_turns,
        transcription_job_dir=transcription_job_dir or None,
        run_transcription_mcp=run_transcription_mcp,
        allow_model_download=allow_model_download,
        enable_local_llm=enable_local_llm,
        resource_profile=resource_profile,
    )
    if save_to_vault:
        saved = vault.save_session(result, source_kind="file", notes=notes)
        return _json_out({"status": "ok", "saved": True, "canonical_url": CANONICAL_URL, "session": saved})
    return _json_out({"status": "ok", "saved": False, "canonical_url": CANONICAL_URL, "session": result})


@mcp.tool()
def analyze_sibling_recording(
    sibling: str,
    item_id: str,
    engine_mode: str = "hybrid",
    allow_model_download: bool = False,
    enable_local_llm: bool = False,
    resource_profile: str = "balanced",
) -> str:
    """Run sentiment diarization directly on a recording, courtroom hearing, or transcription job from a sibling Roshi MCP.

    Args:
        sibling: 'transcription' (roshi-transcription-mcp job path/ID), 'ftr' (roshi-ftr-mcp hearing ID), or 'recorder' (roshi-recorder-mcp recording ID).
        item_id: Job directory path or sibling vault recording/hearing ID.
    """
    _, vault = _get_runtime()
    return _json_out(
        analyze_from_sibling(
            sibling=sibling,
            item_id=item_id,
            vault=vault,
            engine_mode=engine_mode,
            allow_model_download=allow_model_download,
            enable_local_llm=enable_local_llm,
            resource_profile=resource_profile,
        )
    )


@mcp.tool()
def list_sessions(limit: int = 50, emotion: str = "") -> str:
    """List analyzed audio sentiment sessions from the local SHA-256 FTS5 vault."""
    _, vault = _get_runtime()
    items = vault.list_sessions(limit=limit, emotion=emotion or None)
    return _json_out({"status": "ok", "count": len(items), "sessions": items})


@mcp.tool()
def get_session_details(session_id: str, include_segments: bool = True) -> str:
    """Retrieve full diarized sentiment timeline, speaker profiles, dynamics, and shifts for a vaulted session."""
    _, vault = _get_runtime()
    sess = vault.get_session(session_id, include_segments=include_segments)
    if not sess:
        return _json_out({"status": "not_found", "session_id": session_id})
    return _json_out({"status": "ok", "session": sess})


@mcp.tool()
def search_sentiment_vault(query: str, limit: int = 30) -> str:
    """Full-text FTS5 search across analyzed sessions, speaker labels, emotions, transcript snippets, and notes."""
    _, vault = _get_runtime()
    hits = vault.search_sessions(query, limit=limit)
    return _json_out({"status": "ok", "query": query, "count": len(hits), "results": hits})


@mcp.tool()
def get_speaker_emotional_profile(session_id: str, speaker: str = "") -> str:
    """Inspect per-speaker emotional profiles (talk time, dominant emotion, VAD trend, volatility, stress, shifts, peak intensity) for a session."""
    _, vault = _get_runtime()
    sess = vault.get_session(session_id, include_segments=False)
    if not sess:
        return _json_out({"status": "not_found", "session_id": session_id})
    speakers = sess.get("speakers") or []
    if speaker.strip():
        q = speaker.strip().lower()
        speakers = [
            s
            for s in speakers
            if q in str(s.get("subject_id", "")).lower() or q in str(s.get("subject_label", "")).lower()
        ]
    return _json_out(
        {
            "status": "ok",
            "session_id": session_id,
            "dynamics": sess.get("dynamics") or {},
            "speaker_count": len(speakers),
            "speakers": speakers,
        }
    )


@mcp.tool()
def detect_emotional_shifts(
    session_id: str,
    valence_delta_threshold: float = 0.40,
    arousal_delta_threshold: float = 0.34,
) -> str:
    """Re-scan a vaulted session with custom sensitivity thresholds to pinpoint sudden emotional shifts, escalations, or tone drops."""
    _, vault = _get_runtime()
    sess = vault.get_session(session_id, include_segments=True)
    if not sess:
        return _json_out({"status": "not_found", "session_id": session_id})
    shifts = detect_emotional_shifts_in_timeline(
        sess.get("segments") or [],
        valence_delta_threshold=valence_delta_threshold,
        arousal_delta_threshold=arousal_delta_threshold,
    )
    return _json_out({"status": "ok", "session_id": session_id, "count": len(shifts), "shifts": shifts})


@mcp.tool()
def live_sentiment_stream(
    action: str = "status",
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
    pcm16_b64: str = "",
    sample_rate: int = 16000,
    subject_id: str = "",
    subject_label: str = "",
    transcript_text: str = "",
    save_to_vault: bool = True,
    limit: int = 30,
) -> str:
    """Real-time audio sentiment & online multi-speaker diarization for live microphones, Windows WASAPI system audio (calls/Meet/videos), dual mic+system, or pushed PCM16 chunks.

    Actions:
      - 'devices': list available hardware microphones and Windows WASAPI system-audio loopbacks.
      - 'start': begin real-time sliding-window capture (`source='mic'|'system'|'loopback'|'both'|'push'|'browser_mic'|'meet'`).
      - 'status': current live affect, VU dB, active speakers, and multimodal fusion state.
      - 'latest': most recent real-time `roshi.sentiment.v1` envelopes and live speaker profiles.
      - 'rename_speaker': rename a live-diarized speaker (`subject_id`, `subject_label`).
      - 'ingest_chunk': push a base64 PCM16 audio chunk (`pcm16_b64`).
      - 'stop': stop live capture and optionally save the diarized session to the FTS5 vault.
    """
    _, vault = _get_runtime()
    mgr = get_live_manager(vault)
    act = str(action or "status").strip().lower()
    if act == "devices":
        return _json_out({"status": "ok", **list_audio_devices()})
    if act == "status":
        return _json_out({"status": "ok", **mgr.status()})
    if act == "start":
        return _json_out(
            {
                "status": "ok",
                **mgr.start(
                    source=source,
                    device_index=device_index,
                    loopback_device_index=loopback_device_index,
                    engine_mode=engine_mode,
                    window_ms=window_ms,
                    hop_ms=hop_ms,
                    diarize_live=diarize_live,
                    roster=roster,
                    auto_fuse_visual=auto_fuse_visual,
                    publish_agent_board=publish_agent_board,
                ),
            }
        )
    if act == "stop":
        return _json_out({"status": "ok", **mgr.stop(save_to_vault=save_to_vault)})
    if act == "rename_speaker":
        return _json_out(mgr.rename_live_speaker(subject_id, subject_label))
    if act == "ingest_chunk":
        if not pcm16_b64:
            return _json_out({"status": "error", "message": "pcm16_b64 is required for action='ingest_chunk'."})
        return _json_out(
            {
                "status": "ok",
                **mgr.ingest_pcm16_b64(
                    pcm16_b64,
                    sample_rate=sample_rate,
                    subject_id=subject_id,
                    subject_label=subject_label,
                    transcript_text=transcript_text,
                ),
            }
        )
    if act == "latest":
        return _json_out({"status": "ok", **mgr.latest(limit=limit)})
    return _json_out({"status": "error", "message": f"Unsupported action {action!r}. Use devices|status|start|stop|rename_speaker|ingest_chunk|latest."})


@mcp.tool()
def fuse_multimodal_sentiment(
    audio_envelope: dict[str, Any] | None = None,
    visual_envelope: dict[str, Any] | None = None,
    session_id: str = "",
    audio_weight: float = 0.52,
    publish_agent_board: bool = True,
) -> str:
    """Fuse `roshi.sentiment.v1` audio affect with sibling `roshi-visual-sentiment-mcp` (`https://roshi.visual-sentiment.local/`) visual affect into `sentiment.multimodal.fused`, detecting cross-modal congruence and masked emotions."""
    _, vault = _get_runtime()
    a_env = audio_envelope
    if a_env is None and session_id:
        sess = vault.get_session(session_id, include_segments=True)
        if sess and sess.get("segments"):
            a_env = sess["segments"][-1]
    res = fuse_live_with_visual_sibling(
        audio_env=a_env,
        visual_env=visual_envelope,
        audio_weight=audio_weight,
        publish_agent_board=publish_agent_board,
        vault=vault,
    )
    return _json_out(res)


@mcp.tool()
def export_sentiment_report(
    session_id: str,
    output_format: str = "markdown",
    output_path: str = "",
) -> str:
    """Export a vaulted sentiment diarization session to 'markdown', 'json' (roshi.sentiment.v1), 'csv', 'srt', or 'vtt'."""
    _, vault = _get_runtime()
    return _json_out(
        vault.export_session(
            session_id,
            output_format=output_format,
            output_path=output_path or None,
        )
    )


@mcp.tool()
def manage_engines(
    action: str = "status",
    default_engine_mode: str = "",
    diarization_mode: str = "",
    categorical_model: str = "",
    vad_model: str = "",
    enable_lexical_divergence: bool | None = None,
    enable_local_llm_lexical: bool | None = None,
    resource_profile: str = "",
) -> str:
    """Inspect or configure SER engine tiers, recommended local HuggingFace/FunASR models (coordinated via Roshi Model Manager), and default diarization settings.

    Actions: 'status', 'set_defaults'.
    """
    act = str(action or "status").strip().lower()
    if act == "set_defaults":
        updates: dict[str, Any] = {}
        if default_engine_mode:
            updates["default_engine_mode"] = default_engine_mode
        if diarization_mode:
            updates["diarization_mode"] = diarization_mode
        if categorical_model:
            updates["categorical_model"] = categorical_model
        if vad_model:
            updates["vad_model"] = vad_model
        if enable_lexical_divergence is not None:
            updates["enable_lexical_divergence"] = enable_lexical_divergence
        if enable_local_llm_lexical is not None:
            updates["enable_local_llm_lexical"] = enable_local_llm_lexical
        if resource_profile:
            updates["resource_profile"] = resource_profile
        saved = save_engine_settings(updates)
        return _json_out({"status": "updated", "settings": saved})
    return _json_out({"status": "ok", "settings": load_engine_settings(), "capabilities": detect_engine_capabilities()})


@mcp.tool()
def manage_alert_rules(
    action: str = "list",
    rule_id: str = "",
    name: str = "",
    target_emotion: str = "",
    min_confidence: float = 0.55,
    max_valence: float | None = None,
    min_arousal: float | None = None,
    min_divergence: float | None = None,
    cooldown_seconds: int = 30,
    notify_agent_board: bool = True,
    notify_speech: bool = False,
    enabled: bool = True,
) -> str:
    """Manage live emotional alert rules (emitting coalesced Agent Board `sentiment.audio.alert` or Speech alerts).

    Actions: 'list', 'add', 'toggle', 'delete'.
    """
    _, vault = _get_runtime()
    act = str(action or "list").strip().lower()
    if act == "list":
        rules = vault.list_alert_rules()
        return _json_out({"status": "ok", "count": len(rules), "rules": rules})
    if act == "add":
        rule = vault.add_alert_rule(
            name=name or f"Alert: {target_emotion or 'high arousal'}",
            target_emotion=target_emotion,
            min_confidence=min_confidence,
            max_valence=max_valence,
            min_arousal=min_arousal,
            min_divergence=min_divergence,
            cooldown_seconds=cooldown_seconds,
            notify_agent_board=notify_agent_board,
            notify_speech=notify_speech,
        )
        return _json_out({"status": "created", "rule": rule})
    if act == "toggle":
        return _json_out({"status": "updated", "rule": vault.toggle_alert_rule(rule_id, enabled)})
    if act == "delete":
        return _json_out({"status": "ok", **vault.delete_alert_rule(rule_id)})
    return _json_out({"status": "error", "message": f"Unsupported action {action!r}."})


@mcp.tool()
def manage_privacy_policy(
    action: str = "status",
    category: str = "",
    value: str = "",
    redaction_enabled: bool | None = None,
    redact_filenames: bool | None = None,
    add_terms: list[str] | None = None,
) -> str:
    """Inspect or tighten the local CLI-lockable privacy & redaction policy (`status`, `ignore`, `unignore`, `set_redaction`)."""
    policy, _ = _get_runtime()
    act = str(action or "status").strip().lower()
    if act == "status":
        return _json_out({"status": "ok", "policy": policy.summary()})
    if act == "ignore":
        return _json_out({"status": "ok", "policy": policy.add_ignore(category, value)})
    if act == "unignore":
        return _json_out({"status": "ok", "policy": policy.remove_ignore(category, value)})
    if act == "set_redaction":
        return _json_out(
            {
                "status": "ok",
                "policy": policy.set_redaction(
                    enabled=redaction_enabled,
                    redact_filenames=redact_filenames,
                    add_terms=add_terms,
                ),
            }
        )
    return _json_out({"status": "error", "message": f"Unsupported action {action!r}."})


@mcp.tool()
def manage_hosting(
    action: str = "status",
    mode: str = "",
    port: int | None = None,
    rotate_token: bool = False,
) -> str:
    """Manage local-only vs opt-in authenticated Intranet (LAN) hosting for Roshi's Audio Sentiment Studio (`https://roshi.audio-sentiment.local/`).

    Actions: 'status', 'start', 'stop', 'enable_intranet', 'disable_intranet', 'rotate_token', 'set'.
    """
    return _json_out(
        manage_hosting_action(
            action=action,
            mode=mode or None,
            port=port,
            rotate_token=rotate_token,
        )
    )


@mcp.tool()
def open_dashboard() -> str:
    """Start the local Audio Sentiment Studio daemon if needed and open `https://roshi.audio-sentiment.local/` as an installed PWA / chromeless desktop app."""
    manage_hosting_action("start")
    res = open_dashboard_window()
    return _json_out({"canonical_url": CANONICAL_URL, **res})


def main() -> None:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    register_async(port=DEFAULT_PORT, local_hostname=LOCAL_HOSTNAME)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
