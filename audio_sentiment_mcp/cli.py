"""Standalone CLI (`roshi-audio-sentiment-cli`) for Hermes, OpenClaw, scripts, and terminal use."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import CANONICAL_URL, SERVICE_ID, SERVICE_NAME, __version__
from .desktop_app import install_local_desktop_app, open_dashboard_window
from .diarizer import analyze_audio_file
from .engines import detect_engine_capabilities
from .fusion import fuse_live_with_visual_sibling
from .hosting import get_hosting_status, manage_hosting_action, start_hosting_server
from .live_stream import get_live_manager, list_audio_devices
from .policy import PrivacyPolicy
from .process_identity import apply_current_process_identity
from .roshi_ecosystem import ecosystem_status
from .vault import SentimentVault


def _print_json(data: Any) -> None:
    sys.stdout.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roshi-audio-sentiment", description=f"{SERVICE_NAME} CLI v{__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect engines, storage, FFmpeg, vault, and sibling MCPs")

    an = sub.add_parser("analyze", help="Analyze voice emotions & multi-speaker sentiment diarization")
    an.add_argument("audio_path", help="Path to audio/video file")
    an.add_argument("--title", default="", help="Optional session title")
    an.add_argument("--engine", default="hybrid", choices=["hybrid", "prosody", "neural"], help="SER engine mode")
    an.add_argument("--diarization", default="auto", choices=["auto", "standalone", "channels", "transcription_bridge"])
    an.add_argument("--speakers", type=int, default=None, help="Exact speaker count for standalone mode")
    an.add_argument("--roster", nargs="*", default=None, help="Known speaker names/roles")
    an.add_argument("--transcription-job", default="", help="Existing roshi-transcription-mcp job dir")
    an.add_argument("--run-transcription", action="store_true", help="Invoke roshi-transcription-mcp if installed")
    an.add_argument("--allow-download", action="store_true", help="Allow HuggingFace SER weight downloads")
    an.add_argument("--profile", default="balanced", choices=["gentle", "balanced", "max"])
    an.add_argument("--no-save", action="store_true", help="Do not persist to vault")

    ls = sub.add_parser("sessions", help="List vaulted sentiment sessions")
    ls.add_argument("--limit", type=int, default=30)
    ls.add_argument("--emotion", default="")

    se = sub.add_parser("search", help="Full-text FTS5 search across sentiment vault")
    se.add_argument("query")
    se.add_argument("--limit", type=int, default=20)

    sh = sub.add_parser("show", help="Show full session details")
    sh.add_argument("session_id")
    sh.add_argument("--no-segments", action="store_true")

    ex = sub.add_parser("export", help="Export a session report (markdown, json, csv, srt, vtt)")
    ex.add_argument("session_id")
    ex.add_argument("--format", default="markdown", choices=["markdown", "json", "csv", "srt", "vtt"])
    ex.add_argument("--output", default="")

    fu = sub.add_parser("fuse", help="Fuse live or session audio affect with sibling Visual Sentiment MCP")
    fu.add_argument("--session-id", default="")
    fu.add_argument("--audio-weight", type=float, default=0.52)

    lv = sub.add_parser("live", help="Real-time audio sentiment (list devices or stream live mic/system audio)")
    lv.add_argument("live_action", choices=["devices", "monitor"])
    lv.add_argument("--source", default="mic", choices=["mic", "system", "both"])
    lv.add_argument("--duration", type=float, default=15.0, help="Monitor duration in seconds (0 = until Ctrl+C)")
    lv.add_argument("--device-index", type=int, default=None)
    lv.add_argument("--auto-fuse", action="store_true", help="Live fuse with Roshi Visual Sentiment MCP")

    eng = sub.add_parser("engines", help="Show local SER engines and recommended models")
    eng.add_argument("--json", action="store_true")

    pol = sub.add_parser("policy", help="Manage local privacy & redaction policy")
    pol.add_argument("policy_action", choices=["status", "lock", "unlock", "ignore", "unignore"])
    pol.add_argument("--pin", default="")
    pol.add_argument("--category", default="")
    pol.add_argument("--value", default="")

    ho = sub.add_parser("hosting", help="Manage Studio dashboard server & local/intranet hosting")
    ho.add_argument(
        "hosting_action",
        choices=["status", "start", "run", "stop", "enable-intranet", "disable-intranet", "rotate-token", "open-dashboard", "install-app"],
    )
    ho.add_argument("--port", type=int, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    args = build_parser().parse_args(argv)
    policy = PrivacyPolicy()
    vault = SentimentVault(policy=policy)

    if args.cmd == "doctor":
        _print_json(
            {
                "status": "ok",
                "service_id": SERVICE_ID,
                "version": __version__,
                "canonical_url": CANONICAL_URL,
                "engines": detect_engine_capabilities(),
                "hosting": get_hosting_status(),
                "vault": vault.stats(),
                "ecosystem": ecosystem_status(),
            }
        )
        return 0

    if args.cmd == "analyze":
        res = analyze_audio_file(
            args.audio_path,
            title=args.title or None,
            engine_mode=args.engine,
            diarization_mode=args.diarization,
            num_speakers=args.speakers,
            roster=args.roster,
            transcription_job_dir=args.transcription_job or None,
            run_transcription_mcp=bool(args.run_transcription),
            allow_model_download=bool(args.allow_download),
            resource_profile=args.profile,
        )
        if not args.no_save:
            res = vault.save_session(res)
        _print_json(res)
        return 0

    if args.cmd == "sessions":
        _print_json({"sessions": vault.list_sessions(limit=args.limit, emotion=args.emotion or None)})
        return 0

    if args.cmd == "search":
        _print_json({"results": vault.search_sessions(args.query, limit=args.limit)})
        return 0

    if args.cmd == "show":
        sess = vault.get_session(args.session_id, include_segments=not args.no_segments)
        _print_json(sess or {"error": "Session not found"})
        return 0 if sess else 1

    if args.cmd == "export":
        _print_json(vault.export_session(args.session_id, output_format=args.format, output_path=args.output or None))
        return 0

    if args.cmd == "fuse":
        a_env = None
        if args.session_id:
            s = vault.get_session(args.session_id, include_segments=True)
            if s and s.get("segments"):
                a_env = s["segments"][-1]
        _print_json(fuse_live_with_visual_sibling(audio_env=a_env, audio_weight=args.audio_weight, vault=vault))
        return 0

    if args.cmd == "live":
        if args.live_action == "devices":
            _print_json(list_audio_devices())
            return 0
        import time as _time

        mgr = get_live_manager(vault)
        q = mgr.subscribe()
        st = mgr.start(source=args.source, device_index=args.device_index, auto_fuse_visual=bool(args.auto_fuse))
        sys.stderr.write(f"[live] {st.get('note', 'started')}\n")
        deadline = (_time.time() + args.duration) if args.duration > 0 else float("inf")
        try:
            while _time.time() < deadline:
                try:
                    ev = q.get(timeout=0.5)
                    if ev["event"] == "sentiment.audio.update":
                        d = ev["data"]
                        aff = d["affect"]
                        sys.stdout.write(
                            f"[{d['timestamp_utc'][11:19]}] {d['subject_label']:<16} "
                            f"{aff['dominant_emotion'].upper():<9} conf={aff['confidence']:.2f} "
                            f"V={aff['valence']:+.2f} A={aff['arousal']:.2f} ({d.get('vu_db', -90):.1f} dB)\n"
                        )
                        sys.stdout.flush()
                except Exception:
                    pass
        except KeyboardInterrupt:
            pass
        finally:
            mgr.unsubscribe(q)
            mgr.stop(save_to_vault=True)
        return 0

    if args.cmd == "engines":
        _print_json(detect_engine_capabilities())
        return 0

    if args.cmd == "policy":
        act = args.policy_action
        if act == "status":
            _print_json(policy.summary())
        elif act == "lock":
            _print_json(policy.lock(pin=args.pin))
        elif act == "unlock":
            _print_json(policy.unlock(pin=args.pin))
        elif act == "ignore":
            _print_json(policy.add_ignore(args.category, args.value))
        elif act == "unignore":
            _print_json(policy.remove_ignore(args.category, args.value))
        return 0

    if args.cmd == "hosting":
        ha = args.hosting_action
        if ha == "run":
            start_hosting_server(port=args.port, background=False)
            return 0
        if ha == "open-dashboard":
            manage_hosting_action("start", port=args.port)
            _print_json(open_dashboard_window())
            return 0
        if ha == "install-app":
            _print_json(install_local_desktop_app())
            return 0
        act_map = {
            "status": "status",
            "start": "start",
            "stop": "stop",
            "enable-intranet": "enable_intranet",
            "disable-intranet": "disable_intranet",
            "rotate-token": "rotate_token",
        }
        _print_json(manage_hosting_action(act_map[ha], port=args.port))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
