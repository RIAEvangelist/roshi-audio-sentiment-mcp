"""Local HTTP + SSE Server, Range Audio Streaming, Live Ingestion & Hosting Manager.

Serves `https://roshi.audio-sentiment.local/` (internal loopback `127.0.0.1:8815`):
  - Local-only (`127.0.0.1`) by default; opt-in `intranet` (`0.0.0.0`) requiring Bearer token auth
    + `lan_share.py` offline QR, single-label mDNS, and `#pair=` HttpOnly cookie exchange.
  - Exposes `/manifest.webmanifest`, pass-through `/sw.js`, allowlisted `/assets/*`,
    HTTP `206` range audio streaming, real-time SSE `/api/v1/stream/events`,
    live chunk ingestion (`POST /api/v1/live/ingest`), multimodal fusion (`/api/v1/fusion/fuse`),
    and full vault/alert/export APIs.
"""

from __future__ import annotations

import base64
import hmac
import json
import mimetypes
import os
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import CANONICAL_URL, DEFAULT_PORT, LOCAL_HOSTNAME, SENTIMENT_SCHEMA_VERSION, SERVICE_ID, SERVICE_NAME, __version__
from .config import get_exports_dir, get_state_dir, get_vault_dir, load_engine_settings, save_engine_settings
from .dashboard_studio import render_audio_sentiment_studio_html
from .desktop_app import (
    build_manifest_json,
    dismiss_app_install,
    find_installed_pwa_or_app,
    install_local_desktop_app,
    open_dashboard_window,
)
from .diarizer import analyze_audio_file, detect_emotional_shifts_in_timeline
from .engines import detect_engine_capabilities
from .fusion import fuse_live_with_visual_sibling
from .live_stream import get_live_manager, list_audio_devices
from .policy import PrivacyPolicy
from .process_identity import apply_current_process_identity, ensure_branded_launcher
from .roshi_ecosystem import ecosystem_status, register_async
from .sibling_bridge import analyze_from_sibling
from .vault import SentimentVault

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
ALLOWED_ASSETS = {
    "logo.png": "image/png",
    "roshi-audio-sentiment-mcp-header.png": "image/png",
    "mokugyo.png": "image/png",
    "mokugyo-mallet.png": "image/png",
}

_SERVER_LOCK = threading.Lock()
_RUNNING_SERVER: dict[str, Any] = {"httpd": None, "thread": None, "port": DEFAULT_PORT, "host": "127.0.0.1"}

_SW_JS = """\
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (ev) => ev.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (ev) => {
  const url = new URL(ev.request.url);
  if (url.pathname.startsWith('/api/')) return;
  ev.respondWith(fetch(ev.request));
});
"""


def _hosting_path(state_dir: Path | str | None = None) -> Path:
    return get_state_dir(state_dir) / "hosting.json"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    if sys.platform != "win32":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _detect_lan_ip() -> str | None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        return None
    finally:
        s.close()
    return None


def load_hosting_config(state_dir: Path | str | None = None) -> dict[str, Any]:
    path = _hosting_path(state_dir)
    base: dict[str, Any] = {
        "mode": "local_only",
        "host": "127.0.0.1",
        "port": DEFAULT_PORT,
        "bearer_token": "",
        "token_configured": False,
        "updated_at": "",
    }
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                base.update(raw)
        except Exception:
            pass
    mode = "intranet" if str(base.get("mode") or "").lower() == "intranet" else "local_only"
    base["mode"] = mode
    base["host"] = "0.0.0.0" if mode == "intranet" else "127.0.0.1"
    base["port"] = int(base.get("port") or DEFAULT_PORT)
    base["token_configured"] = bool(str(base.get("bearer_token") or ""))
    return base


def get_hosting_status(state_dir: Path | str | None = None) -> dict[str, Any]:
    cfg = load_hosting_config(state_dir)
    mode = cfg["mode"]
    lan_ip = _detect_lan_ip() if mode == "intranet" else None
    running = bool(_RUNNING_SERVER.get("httpd"))
    active_port = int(_RUNNING_SERVER["port"]) if (running and _RUNNING_SERVER.get("port")) else cfg["port"]
    return {
        "service_id": SERVICE_ID,
        "service_name": SERVICE_NAME,
        "mode": mode,
        "host": str(_RUNNING_SERVER.get("host") or cfg["host"]) if running else cfg["host"],
        "port": active_port,
        "canonical_url": CANONICAL_URL,
        "running": running,
        "token_configured": cfg["token_configured"],
        "token_preview": (cfg["bearer_token"][:6] + "…") if cfg["bearer_token"] else "",
        "lan_url": f"http://{lan_ip}:{active_port}/" if (lan_ip and mode == "intranet") else None,
        "config_path": str(_hosting_path(state_dir)),
    }


def set_hosting_mode(
    mode: str,
    *,
    port: int | None = None,
    rotate_token: bool = False,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    norm_mode = "intranet" if str(mode or "").strip().lower() == "intranet" else "local_only"
    cfg = load_hosting_config(state_dir)
    if norm_mode == "intranet" and (rotate_token or not cfg.get("bearer_token")):
        cfg["bearer_token"] = f"rsh_{secrets.token_urlsafe(24)}"
    cfg["mode"] = norm_mode
    cfg["host"] = "0.0.0.0" if norm_mode == "intranet" else "127.0.0.1"
    if port is not None:
        cfg["port"] = int(port)
    cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_write_json(_hosting_path(state_dir), cfg)
    res = get_hosting_status(state_dir)
    res["requires_restart"] = bool(_RUNNING_SERVER.get("httpd") and _RUNNING_SERVER.get("host") != cfg["host"])
    register_async(port=res["port"], bind_host=cfg["host"], expected_exposure=norm_mode)
    return res


def manage_hosting_action(
    action: str = "status",
    *,
    mode: str | None = None,
    port: int | None = None,
    rotate_token: bool = False,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    act = (action or "status").strip().lower()
    if act == "status":
        return get_hosting_status(state_dir)
    if act in ("local_only", "disable_intranet"):
        return set_hosting_mode("local_only", port=port, rotate_token=rotate_token, state_dir=state_dir)
    if act in ("intranet", "enable_intranet"):
        return set_hosting_mode("intranet", port=port, rotate_token=rotate_token, state_dir=state_dir)
    if act == "set":
        if not mode:
            raise ValueError("`mode` is required for action='set' ('local_only' or 'intranet').")
        return set_hosting_mode(mode, port=port, rotate_token=rotate_token, state_dir=state_dir)
    if act == "start":
        return start_hosting_server(port=port, state_dir=state_dir, background=True)
    if act == "stop":
        return stop_hosting_server()
    if act == "rotate_token":
        cfg = load_hosting_config(state_dir)
        return set_hosting_mode(cfg["mode"], port=port, rotate_token=True, state_dir=state_dir)
    raise ValueError(f"Unsupported hosting action: {action!r}")


class AudioSentimentHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], *, state_dir: Path | str | None = None) -> None:
        self.state_dir = get_state_dir(state_dir)
        self.policy = PrivacyPolicy(self.state_dir / "privacy_policy.json")
        self.vault = SentimentVault(policy=self.policy)
        self.live = get_live_manager(self.vault)
        from .lan_share import wrap_handler_with_lan_share

        def _lan_state(h: Any) -> dict[str, Any]:
            hc = load_hosting_config(self.state_dir)
            return {
                "intranet_enabled": str(hc.get("mode") or "local_only") == "intranet" or server_address[0] in ("0.0.0.0", "::"),
                "require_auth": True,
                "bearer_token": str(hc.get("bearer_token") or "").strip(),
                "port": int(self.server_address[1] if hasattr(self, "server_address") else (server_address[1] or DEFAULT_PORT)),
            }

        wrapped = wrap_handler_with_lan_share(
            _StudioRequestHandler,
            service_name=SERVICE_NAME,
            local_hostname=LOCAL_HOSTNAME,
            get_state_fn=_lan_state,
        )
        try:
            super().__init__(server_address, wrapped)
        except OSError as exc:
            import errno as _errno

            if int(server_address[1] or 0) == 0 or (
                exc.errno not in (_errno.EADDRINUSE, _errno.EACCES)
                and getattr(exc, "winerror", None) not in (10048, 10013)
            ):
                raise
            super().__init__((server_address[0], 0), wrapped)


class _StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: AudioSentimentHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Any) -> None:
        raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_text(self, code: int, body: str, content_type: str) -> None:
        raw = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file_range(self, file_path: Path, *, download_name: str | None = None, mime: str | None = None) -> None:
        if not file_path.is_file():
            self._send_json(404, {"error": "File not found."})
            return
        size = file_path.stat().st_size
        ctype = mime or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        range_hdr = self.headers.get("Range")
        start, end = 0, max(0, size - 1)
        status = 200
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",", 1)[0].strip()
            parts = spec.split("-", 1)
            try:
                if parts[0]:
                    start = int(parts[0])
                if parts[1]:
                    end = min(end, int(parts[1]))
                if start <= end < size:
                    status = 206
            except ValueError:
                start, end = 0, max(0, size - 1)
        length = max(0, end - start + 1) if size > 0 else 0
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            safe_dl = re.sub(r"[^A-Za-z0-9._ -]+", "_", download_name)
            self.send_header("Content-Disposition", f'attachment; filename="{safe_dl}"')
        self.end_headers()
        if length <= 0:
            return
        with file_path.open("rb") as fh:
            fh.seek(start)
            rem = length
            while rem > 0:
                chunk = fh.read(min(65536, rem))
                if not chunk:
                    break
                self.wfile.write(chunk)
                rem -= len(chunk)

    def _read_json_body(self) -> dict[str, Any]:
        ln = int(self.headers.get("Content-Length") or "0")
        if ln <= 0:
            return {}
        raw = self.rfile.read(min(ln, 64 * 1024 * 1024)).decode("utf-8", errors="replace")
        parsed = json.loads(raw) if raw.strip() else {}
        return parsed if isinstance(parsed, dict) else {}

    def _check_auth(self) -> bool:
        cfg = load_hosting_config(self.server.state_dir)
        client_ip = self.client_address[0] if self.client_address else ""
        if cfg["mode"] != "intranet" or client_ip in ("127.0.0.1", "::1"):
            return True
        tok = str(cfg.get("bearer_token") or "")
        auth = str(self.headers.get("Authorization") or "")
        if tok and auth.startswith("Bearer "):
            if hmac.compare_digest(auth[7:].strip(), tok):
                return True
        self._send_json(401, {"error": "Bearer authentication required for LAN intranet access."})
        return False

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = self.server.live.subscribe()
        try:
            init_payload = json.dumps(self.server.live.status(), ensure_ascii=False)
            self.wfile.write(f"event: status\ndata: {init_payload}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    ev = q.get(timeout=15.0)
                    data = json.dumps(ev["data"], ensure_ascii=False)
                    self.wfile.write(f"event: {ev['event']}\ndata: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except Exception:
            pass
        finally:
            self.server.live.unsubscribe(q)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_text(200, render_audio_sentiment_studio_html(), "text/html; charset=utf-8")
            return
        if path == "/manifest.webmanifest":
            self._send_json(200, build_manifest_json())
            return
        if path == "/sw.js":
            self._send_text(200, _SW_JS, "application/javascript; charset=utf-8")
            return
        if path.startswith("/assets/"):
            name = path[8:]
            if name in ALLOWED_ASSETS and (ASSETS_DIR / name).is_file():
                self._send_file_range(ASSETS_DIR / name, mime=ALLOWED_ASSETS[name])
                return
            self._send_json(404, {"error": "Asset not found."})
            return

        if not self._check_auth():
            return

        try:
            if path == "/api/v1/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service_id": SERVICE_ID,
                        "service_name": SERVICE_NAME,
                        "version": __version__,
                        "schema_version": SENTIMENT_SCHEMA_VERSION,
                        "canonical_url": CANONICAL_URL,
                        "hosting": get_hosting_status(self.server.state_dir),
                        "vault_stats": self.server.vault.stats(),
                        "live_active": self.server.live.status()["active"],
                    },
                )
            elif path == "/api/v1/hosting":
                self._send_json(200, get_hosting_status(self.server.state_dir))
            elif path == "/api/v1/ecosystem":
                self._send_json(200, ecosystem_status())
            elif path == "/api/v1/engines":
                self._send_json(200, {"status": "ok", "settings": load_engine_settings(self.server.state_dir), "capabilities": detect_engine_capabilities()})
            elif path == "/api/v1/app/status":
                self._send_json(200, find_installed_pwa_or_app(state_dir=self.server.state_dir))
            elif path == "/api/v1/policy":
                self._send_json(200, self.server.policy.summary())
            elif path == "/api/v1/sessions":
                limit = int((qs.get("limit") or ["100"])[0])
                emo = (qs.get("emotion") or [""])[0]
                items = self.server.vault.list_sessions(limit=limit, emotion=emo or None)
                self._send_json(200, {"status": "ok", "count": len(items), "sessions": items})
            elif path == "/api/v1/search":
                q_str = (qs.get("q") or [""])[0]
                hits = self.server.vault.search_sessions(q_str)
                self._send_json(200, {"status": "ok", "query": q_str, "count": len(hits), "results": hits})
            elif path.startswith("/api/v1/sessions/"):
                sid = urllib.parse.unquote(path[len("/api/v1/sessions/") :]).strip("/")
                sess = self.server.vault.get_session(sid, include_segments=True)
                if not sess:
                    self._send_json(404, {"error": f"Session {sid!r} not found."})
                    return
                self._send_json(200, {"status": "ok", "session": sess})
            elif path.startswith("/api/v1/vault/audio/"):
                sid = urllib.parse.unquote(path[len("/api/v1/vault/audio/") :]).strip("/")
                ap = self.server.vault.get_session_raw_audio_path(sid)
                if not ap:
                    self._send_json(404, {"error": "Audio file not available on disk for this session."})
                    return
                self._send_file_range(ap)
            elif path.startswith("/api/v1/export/"):
                rest = path[len("/api/v1/export/") :].strip("/")
                sid_raw, fmt = rest.split("/", 1)
                sid = urllib.parse.unquote(sid_raw)
                exp = self.server.vault.export_session(sid, output_format=fmt)
                self._send_file_range(Path(exp["output_path"]), download_name=Path(exp["output_path"]).name)
            elif path == "/api/v1/live/status":
                self._send_json(200, {"status": "ok", **self.server.live.status()})
            elif path == "/api/v1/live/devices":
                self._send_json(200, {"status": "ok", **list_audio_devices()})
            elif path == "/api/v1/live/latest":
                limit = int((qs.get("limit") or ["30"])[0])
                self._send_json(200, {"status": "ok", **self.server.live.latest(limit=limit)})
            elif path == "/api/v1/stream/events":
                self._handle_sse()
            elif path == "/api/v1/fusion/list":
                self._send_json(200, {"status": "ok", "fusions": self.server.vault.list_fusions()})
            elif path == "/api/v1/alerts":
                self._send_json(200, {"status": "ok", "rules": self.server.vault.list_alert_rules()})
            else:
                self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})
        except PermissionError as exc:
            self._send_json(403, {"error": str(exc)})
        except LookupError as exc:
            self._send_json(404, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not self._check_auth():
            return
        try:
            body = self._read_json_body()
            if path == "/api/v1/hosting":
                mode = str(body.get("mode") or "local_only")
                self._send_json(200, set_hosting_mode(mode, rotate_token=bool(body.get("rotate_token", False)), state_dir=self.server.state_dir))
            elif path == "/api/v1/app/install":
                self._send_json(200, install_local_desktop_app(state_dir=self.server.state_dir, create_desktop_shortcut=bool(body.get("create_desktop_shortcut", True))))
            elif path == "/api/v1/app/dismiss-install":
                self._send_json(200, dismiss_app_install(state_dir=self.server.state_dir))
            elif path == "/api/v1/app/open":
                self._send_json(200, open_dashboard_window(state_dir=self.server.state_dir, allow_delegate=bool(body.get("allow_delegate", True))))
            elif path == "/api/v1/analyze":
                src = str(body.get("audio_path") or "").strip()
                if not src and body.get("audio_b64"):
                    uploads = get_vault_dir() / "uploads"
                    uploads.mkdir(parents=True, exist_ok=True)
                    orig_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(body.get("filename") or "upload.wav"))
                    dest = uploads / f"{int(time.time())}_{secrets.token_hex(4)}_{orig_name}"
                    dest.write_bytes(base64.b64decode(str(body["audio_b64"])))
                    src = str(dest)
                if not src:
                    self._send_json(400, {"error": "audio_path or audio_b64 is required."})
                    return
                res = analyze_audio_file(
                    src,
                    title=body.get("title") or None,
                    engine_mode=str(body.get("engine_mode") or "hybrid"),
                    diarization_mode=str(body.get("diarization_mode") or "auto"),
                    num_speakers=int(body["num_speakers"]) if body.get("num_speakers") else None,
                    roster=body.get("roster"),
                    transcript_turns=body.get("transcript_turns"),
                    transcription_job_dir=body.get("transcription_job_dir") or None,
                    run_transcription_mcp=bool(body.get("run_transcription_mcp", False)),
                    allow_model_download=bool(body.get("allow_model_download", False)),
                    enable_local_llm=bool(body.get("enable_local_llm", False)),
                    resource_profile=str(body.get("resource_profile") or "balanced"),
                )
                saved = self.server.vault.save_session(res, notes=str(body.get("notes") or ""))
                self._send_json(200, {"status": "ok", "session": saved})
            elif path == "/api/v1/analyze/sibling":
                out = analyze_from_sibling(
                    sibling=str(body.get("sibling") or ""),
                    item_id=str(body.get("item_id") or ""),
                    vault=self.server.vault,
                    engine_mode=str(body.get("engine_mode") or "hybrid"),
                )
                self._send_json(200, out)
            elif path == "/api/v1/live/start":
                out = self.server.live.start(
                    source=str(body.get("source") or "mic"),
                    device_index=body.get("device_index"),
                    loopback_device_index=body.get("loopback_device_index"),
                    engine_mode=str(body.get("engine_mode") or "hybrid"),
                    window_ms=int(body.get("window_ms") or 1600),
                    hop_ms=int(body.get("hop_ms") or 450),
                    diarize_live=bool(body.get("diarize_live", True)),
                    roster=body.get("roster"),
                    auto_fuse_visual=bool(body.get("auto_fuse_visual", False)),
                    publish_agent_board=bool(body.get("publish_agent_board", True)),
                )
                self._send_json(200, {"status": "ok", **out})
            elif path == "/api/v1/live/rename-speaker":
                out = self.server.live.rename_live_speaker(
                    str(body.get("subject_id") or ""),
                    str(body.get("label") or ""),
                )
                self._send_json(200, out)
            elif path == "/api/v1/live/stop":
                out = self.server.live.stop(save_to_vault=bool(body.get("save_to_vault", True)))
                self._send_json(200, {"status": "ok", **out})
            elif path == "/api/v1/live/ingest":
                pcm_b64 = str(body.get("pcm16_b64") or "")
                if not pcm_b64:
                    self._send_json(400, {"error": "pcm16_b64 is required."})
                    return
                out = self.server.live.ingest_pcm16_b64(
                    pcm_b64,
                    sample_rate=int(body.get("sample_rate") or 16000),
                    subject_id=str(body.get("subject_id") or "speaker-1"),
                    subject_label=str(body.get("subject_label") or "Live Speaker"),
                    transcript_text=str(body.get("transcript_text") or ""),
                )
                self._send_json(200, {"status": "ok", **out})
            elif path == "/api/v1/fusion/fuse":
                a_env = body.get("audio_envelope")
                if a_env is None and body.get("session_id"):
                    s = self.server.vault.get_session(str(body["session_id"]), include_segments=True)
                    if s and s.get("segments"):
                        a_env = s["segments"][-1]
                out = fuse_live_with_visual_sibling(
                    audio_env=a_env,
                    visual_env=body.get("visual_envelope"),
                    audio_weight=float(body.get("audio_weight") or 0.52),
                    publish_agent_board=bool(body.get("publish_agent_board", True)),
                    vault=self.server.vault,
                )
                self._send_json(200, out)
            elif path == "/api/v1/alerts":
                rule = self.server.vault.add_alert_rule(
                    name=str(body.get("name") or "Sentiment Alert"),
                    target_emotion=str(body.get("target_emotion") or ""),
                    min_confidence=float(body.get("min_confidence") or 0.55),
                    max_valence=body.get("max_valence"),
                    min_arousal=body.get("min_arousal"),
                    min_divergence=body.get("min_divergence"),
                    cooldown_seconds=int(body.get("cooldown_seconds") or 30),
                    notify_agent_board=bool(body.get("notify_agent_board", True)),
                    notify_speech=bool(body.get("notify_speech", False)),
                )
                self._send_json(200, {"status": "created", "rule": rule})
            elif path == "/api/v1/engines":
                saved = save_engine_settings(body, state_dir=self.server.state_dir)
                self._send_json(200, {"status": "updated", "settings": saved})
            else:
                self._send_json(404, {"error": f"Unknown POST endpoint: {path}"})
        except PermissionError as exc:
            self._send_json(403, {"error": str(exc)})
        except LookupError as exc:
            self._send_json(404, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not self._check_auth():
            return
        if path.startswith("/api/v1/alerts/"):
            rid = urllib.parse.unquote(path[len("/api/v1/alerts/") :]).strip("/")
            self._send_json(200, self.server.vault.delete_alert_rule(rid))
            return
        self._send_json(404, {"error": f"Unknown DELETE endpoint: {path}"})


def start_hosting_server(
    *,
    port: int | None = None,
    state_dir: Path | str | None = None,
    background: bool = True,
) -> dict[str, Any]:
    """Start the local Audio Sentiment Studio HTTP/SSE daemon."""
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    with _SERVER_LOCK:
        if _RUNNING_SERVER.get("httpd") is not None:
            return get_hosting_status(state_dir)

        cfg = load_hosting_config(state_dir)
        bind_host = cfg["host"]
        bind_port = int(port or cfg["port"] or DEFAULT_PORT)
        httpd = AudioSentimentHTTPServer((bind_host, bind_port), state_dir=state_dir)
        actual_port = int(httpd.server_address[1])
        _RUNNING_SERVER["httpd"] = httpd
        _RUNNING_SERVER["host"] = bind_host
        _RUNNING_SERVER["port"] = actual_port

        venv_dir = Path.home() / ".cache" / SERVICE_ID / "venv"
        logo = REPO_ROOT / "assets" / "logo.png"
        try:
            branded_exe, _ = ensure_branded_launcher(
                plugin_id=SERVICE_ID,
                display_name=SERVICE_NAME,
                venv_dir=venv_dir,
                logo_png_path=logo if logo.is_file() else None,
                version=__version__,
            )
            cmd = [str(branded_exe), "-m", "audio_sentiment_mcp.cli", "hosting", "run"] if branded_exe.is_file() else [sys.executable, "-m", "audio_sentiment_mcp.cli", "hosting", "run"]
        except Exception:
            cmd = [sys.executable, "-m", "audio_sentiment_mcp.cli", "hosting", "run"]

        register_async(
            port=actual_port,
            bind_host=bind_host,
            expected_exposure=cfg["mode"],
            pid=os.getpid(),
            command=cmd,
        )

        if background:
            t = threading.Thread(target=httpd.serve_forever, daemon=True, name="roshi-audio-sentiment-http")
            t.start()
            _RUNNING_SERVER["thread"] = t
            return get_hosting_status(state_dir)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_hosting_server()
    return get_hosting_status(state_dir)


def stop_hosting_server() -> dict[str, Any]:
    with _SERVER_LOCK:
        httpd = _RUNNING_SERVER.get("httpd")
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
            _RUNNING_SERVER["httpd"] = None
            _RUNNING_SERVER["thread"] = None
    return get_hosting_status()
