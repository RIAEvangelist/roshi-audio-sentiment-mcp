"""CLI-lockable local privacy policy (ignore lists + PII redaction) for Roshi's Audio Sentiment MCP."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .config import get_shared_dir, get_state_dir

DEFAULT_REDACTION_PATTERNS: dict[str, tuple[str, str]] = {
    "ssn": (r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED-SSN]"),
    "credit_card": (r"\b(?:\d[ -]*?){13,16}\b", "[REDACTED-CARD]"),
    "email": (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED-EMAIL]"),
    "phone": (r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)", "[REDACTED-PHONE]"),
    "secrets": (r"\b(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,}|rsh_[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{25,})\b", "[REDACTED-SECRET]"),
}


class PolicyLockedError(PermissionError):
    """Raised when an AI or caller tries to weaken a CLI-locked privacy policy."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _default_policy_data() -> dict[str, Any]:
    return {
        "version": 1,
        "locked": False,
        "locked_at": "",
        "lock_pin_sha256": "",
        "ignore": {
            "session_ids": [],
            "speakers": [],
            "keywords": [],
            "paths": [],
        },
        "redaction": {
            "enabled": False,
            "redact_filenames": False,
            "builtin_rules": {k: False for k in DEFAULT_REDACTION_PATTERNS},
            "custom_terms": [],
            "custom_regexes": [],
        },
    }


def _load_shared_privacy_terms() -> list[str]:
    p = get_shared_dir() / "privacy_patterns.json"
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        terms = data.get("custom_terms") if isinstance(data, dict) else []
        return [str(x).strip() for x in (terms or []) if str(x).strip()]
    except Exception:
        return []


class PrivacyPolicy:
    """Persistent, CLI-lockable local privacy & redaction policy."""

    def __init__(self, policy_path: Path | str | None = None) -> None:
        self.path = Path(policy_path).expanduser().resolve() if policy_path else (get_state_dir() / "privacy_policy.json")
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        base = _default_policy_data()
        if not self.path.is_file():
            return base
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return base
            for k in ("locked", "locked_at", "lock_pin_sha256"):
                if k in raw:
                    base[k] = raw[k]
            if isinstance(raw.get("ignore"), dict):
                for ik in base["ignore"]:
                    vals = raw["ignore"].get(ik)
                    if isinstance(vals, list):
                        base["ignore"][ik] = [str(x).strip() for x in vals if str(x).strip()]
            if isinstance(raw.get("redaction"), dict):
                r = raw["redaction"]
                base["redaction"]["enabled"] = bool(r.get("enabled", False))
                base["redaction"]["redact_filenames"] = bool(r.get("redact_filenames", False))
                if isinstance(r.get("builtin_rules"), dict):
                    for bk in base["redaction"]["builtin_rules"]:
                        base["redaction"]["builtin_rules"][bk] = bool(r["builtin_rules"].get(bk, False))
                for lk in ("custom_terms", "custom_regexes"):
                    if isinstance(r.get(lk), list):
                        base["redaction"][lk] = [str(x) for x in r[lk] if str(x)]
            return base
        except Exception:
            return base

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)
        if os.name != "nt":
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass

    @property
    def is_locked(self) -> bool:
        return bool(self._data.get("locked", False))

    def _require_unlocked(self, action_desc: str) -> None:
        if self.is_locked:
            raise PolicyLockedError(
                f"Privacy policy is CLI-locked; refusing to {action_desc}. Unlock via local CLI if authorized."
            )

    def lock(self, pin: str = "") -> dict[str, Any]:
        self._data["locked"] = True
        self._data["locked_at"] = _utc_now_iso()
        self._data["lock_pin_sha256"] = hashlib.sha256(pin.encode("utf-8")).hexdigest() if pin else ""
        self._save()
        return self.summary()

    def unlock(self, pin: str = "") -> dict[str, Any]:
        expected = str(self._data.get("lock_pin_sha256") or "")
        if expected:
            actual = hashlib.sha256(pin.encode("utf-8")).hexdigest()
            if actual != expected:
                raise PermissionError("Invalid privacy policy unlock PIN.")
        self._data["locked"] = False
        self._data["locked_at"] = ""
        self._data["lock_pin_sha256"] = ""
        self._save()
        return self.summary()

    def add_ignore(self, category: str, value: str) -> dict[str, Any]:
        if category not in self._data["ignore"]:
            raise ValueError(f"Unknown ignore category: {category!r}. Valid: {sorted(self._data['ignore'])}")
        val = str(value or "").strip()
        if val and val not in self._data["ignore"][category]:
            self._data["ignore"][category].append(val)
            self._save()
        return self.summary()

    def remove_ignore(self, category: str, value: str) -> dict[str, Any]:
        self._require_unlocked(f"remove ignore item {value!r}")
        if category not in self._data["ignore"]:
            raise ValueError(f"Unknown ignore category: {category!r}")
        val = str(value or "").strip()
        self._data["ignore"][category] = [x for x in self._data["ignore"][category] if x.lower() != val.lower()]
        self._save()
        return self.summary()

    def set_redaction(
        self,
        *,
        enabled: bool | None = None,
        redact_filenames: bool | None = None,
        builtin_rules: dict[str, bool] | None = None,
        add_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        r = self._data["redaction"]
        if enabled is False and r.get("enabled"):
            self._require_unlocked("disable redaction")
        if enabled is not None:
            r["enabled"] = bool(enabled)
        if redact_filenames is False and r.get("redact_filenames"):
            self._require_unlocked("disable filename redaction")
        if redact_filenames is not None:
            r["redact_filenames"] = bool(redact_filenames)
        if builtin_rules:
            for k, v in builtin_rules.items():
                if k in r["builtin_rules"]:
                    if not v and r["builtin_rules"][k]:
                        self._require_unlocked(f"disable builtin redaction rule {k}")
                    r["builtin_rules"][k] = bool(v)
        if add_terms:
            for t in add_terms:
                clean = str(t or "").strip()
                if clean and clean not in r["custom_terms"]:
                    r["custom_terms"].append(clean)
        self._save()
        return self.summary()

    def is_blocked(
        self,
        *,
        session_id: str = "",
        source_path: str = "",
        speakers: list[str] | None = None,
        text: str = "",
    ) -> tuple[bool, str]:
        ig = self._data["ignore"]
        if session_id and session_id in ig["session_ids"]:
            return True, f"session_id:{session_id}"
        sp_low = str(source_path or "").lower()
        for p in ig["paths"]:
            if p.lower() in sp_low:
                return True, f"path:{p}"
        for spk in speakers or []:
            low = str(spk or "").lower()
            for blocked_spk in ig["speakers"]:
                if blocked_spk.lower() in low:
                    return True, f"speaker:{blocked_spk}"
        txt_low = str(text or "").lower()
        for kw in ig["keywords"]:
            if kw.lower() in txt_low:
                return True, f"keyword:{kw}"
        return False, ""

    def redact_text(self, text: str) -> str:
        if not text:
            return text
        r = self._data["redaction"]
        if not r.get("enabled"):
            return text
        out = str(text)
        for rule_name, is_on in r.get("builtin_rules", {}).items():
            if is_on and rule_name in DEFAULT_REDACTION_PATTERNS:
                pat, repl = DEFAULT_REDACTION_PATTERNS[rule_name]
                out = re.sub(pat, repl, out)
        for term in list(r.get("custom_terms") or []) + _load_shared_privacy_terms():
            if term:
                out = re.sub(re.escape(term), "[REDACTED]", out, flags=re.IGNORECASE)
        for rx in r.get("custom_regexes") or []:
            try:
                out = re.sub(rx, "[REDACTED]", out)
            except re.error:
                continue
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "policy_path": str(self.path),
            "locked": self.is_locked,
            "locked_at": self._data.get("locked_at", ""),
            "ignore": {k: list(v) for k, v in self._data["ignore"].items()},
            "redaction": {
                "enabled": bool(self._data["redaction"]["enabled"]),
                "redact_filenames": bool(self._data["redaction"]["redact_filenames"]),
                "builtin_rules": dict(self._data["redaction"]["builtin_rules"]),
                "custom_term_count": len(self._data["redaction"]["custom_terms"]),
                "custom_regex_count": len(self._data["redaction"]["custom_regexes"]),
            },
        }
