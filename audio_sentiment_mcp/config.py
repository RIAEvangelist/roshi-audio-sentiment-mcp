"""Unified OS-native TWiN/Roshi storage configuration for Roshi's Audio Sentiment MCP.

Storage Standard (`TWiN/Roshi-MCP`):
  - Windows: `%LOCALAPPDATA%\\TWiN\\Roshi-MCP\\audio-sentiment\\` (`state/`, `vault/`, `exports/`, `logs/`)
  - macOS:   `~/Library/Application Support/TWiN/Roshi-MCP/audio-sentiment/`
  - Linux:   `${XDG_DATA_HOME:-~/.local/share}/TWiN/Roshi-MCP/audio-sentiment/`
  - Shared:  `<TWiN/Roshi-MCP>/shared/` (`speaker_rosters.json`, `privacy_patterns.json`, `hf_auth.json`)
  - Overrides: `TWIN_ROSHI_HOME`, `ROSHI_AUDIO_SENTIMENT_HOME`, `ROSHI_AUDIO_SENTIMENT_STATE_DIR`,
               `ROSHI_AUDIO_SENTIMENT_VAULT_DIR`, `ROSHI_AUDIO_SENTIMENT_EXPORTS_DIR`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def get_twin_roshi_root() -> Path:
    """Return the unified OS-native TWiN/Roshi-MCP shared storage root."""
    override = os.environ.get("TWIN_ROSHI_HOME", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(local_app) / "TWiN" / "Roshi-MCP").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "TWiN" / "Roshi-MCP").resolve()
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return (Path(xdg) / "TWiN" / "Roshi-MCP").resolve()


def get_shared_dir() -> Path:
    """Return `<TWiN/Roshi-MCP>/shared/` for cross-MCP user configs and rosters."""
    return get_twin_roshi_root() / "shared"


def get_service_root() -> Path:
    """Return `<TWiN/Roshi-MCP>/audio-sentiment/` (overridable via `ROSHI_AUDIO_SENTIMENT_HOME`)."""
    override = os.environ.get("ROSHI_AUDIO_SENTIMENT_HOME", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_twin_roshi_root() / "audio-sentiment"


def get_state_dir(state_dir: Path | str | None = None) -> Path:
    """Return private state directory (`<root>/audio-sentiment/state/`)."""
    if state_dir is not None:
        return Path(state_dir).expanduser().resolve()
    env_val = os.environ.get("ROSHI_AUDIO_SENTIMENT_STATE_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (get_service_root() / "state").resolve()


def get_vault_dir(vault_dir: Path | str | None = None) -> Path:
    """Return local SHA-256 audio sentiment vault directory (`<root>/audio-sentiment/vault/`)."""
    if vault_dir is not None:
        return Path(vault_dir).expanduser().resolve()
    env_val = os.environ.get("ROSHI_AUDIO_SENTIMENT_VAULT_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (get_service_root() / "vault").resolve()


def get_exports_dir(exports_dir: Path | str | None = None) -> Path:
    """Return default report/subtitle exports directory (`<root>/audio-sentiment/exports/`)."""
    if exports_dir is not None:
        return Path(exports_dir).expanduser().resolve()
    env_val = os.environ.get("ROSHI_AUDIO_SENTIMENT_EXPORTS_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (get_service_root() / "exports").resolve()


def get_logs_dir() -> Path:
    """Return logs directory (`<root>/audio-sentiment/logs/`)."""
    return (get_service_root() / "logs").resolve()


def load_shared_speaker_rosters() -> list[str]:
    """Load optional user-supplied speaker names/roles from `<TWiN/Roshi-MCP>/shared/speaker_rosters.json`."""
    p = get_shared_dir() / "speaker_rosters.json"
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        out: list[str] = []
        if isinstance(data, list):
            out = [str(x).strip() for x in data if str(x).strip()]
        elif isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list):
                    out.extend(str(x).strip() for x in v if str(x).strip())
                elif isinstance(v, str) and v.strip():
                    out.append(v.strip())
        return out
    except Exception:
        return []


def load_engine_settings(state_dir: Path | str | None = None) -> dict[str, Any]:
    """Load persistent engine & alert preferences."""
    path = get_state_dir(state_dir) / "engine_settings.json"
    defaults: dict[str, Any] = {
        "default_engine_mode": "hybrid",
        "diarization_mode": "auto",
        "categorical_model": "emotion2vec/emotion2vec_plus_large",
        "fallback_categorical_model": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        "vad_model": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
        "enable_lexical_divergence": True,
        "enable_local_llm_lexical": True,
        "publish_agent_board_events": True,
        "resource_profile": "balanced",
        "shift_valence_delta": 0.42,
        "shift_arousal_delta": 0.35,
    }
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                defaults.update(raw)
        except Exception:
            pass
    return defaults


def save_engine_settings(updates: dict[str, Any], state_dir: Path | str | None = None) -> dict[str, Any]:
    """Persist updated engine preferences atomically."""
    path = get_state_dir(state_dir) / "engine_settings.json"
    merged = load_engine_settings(state_dir)
    merged.update({k: v for k, v in updates.items() if v is not None})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return merged
