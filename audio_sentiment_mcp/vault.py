"""Local SHA-256 SQLite FTS5 Vault & Multi-Format Report Exporter for Roshi's Audio Sentiment MCP."""

from __future__ import annotations

import csv
import io
import json
import secrets
import sqlite3
from pathlib import Path
from typing import Any

from .audio_io import format_ts_ms
from .config import get_exports_dir, get_vault_dir
from .policy import PrivacyPolicy
from .schema import utc_now_iso


class SentimentVault:
    """SQLite FTS5 vault storing analyzed sessions, diarized turns, shifts, fusions, and alert rules."""

    def __init__(self, vault_dir: Path | str | None = None, policy: PrivacyPolicy | None = None) -> None:
        self.vault_dir = get_vault_dir(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.vault_dir / "sentiment_vault.db"
        self.policy = policy or PrivacyPolicy()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA foreign_keys=ON;")
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL DEFAULT '',
                    filename TEXT NOT NULL DEFAULT '',
                    sha256 TEXT NOT NULL DEFAULT '',
                    source_kind TEXT NOT NULL DEFAULT 'file',
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    channels_original INTEGER NOT NULL DEFAULT 1,
                    diarization_method TEXT NOT NULL DEFAULT '',
                    engine_mode TEXT NOT NULL DEFAULT 'hybrid',
                    engines_used_json TEXT NOT NULL DEFAULT '[]',
                    dominant_emotion TEXT NOT NULL DEFAULT 'neutral',
                    valence_mean REAL NOT NULL DEFAULT 0.0,
                    arousal_mean REAL NOT NULL DEFAULT 0.0,
                    dominance_mean REAL NOT NULL DEFAULT 0.5,
                    speaker_count INTEGER NOT NULL DEFAULT 0,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    shift_count INTEGER NOT NULL DEFAULT 0,
                    overall_affect_json TEXT NOT NULL DEFAULT '{}',
                    dynamics_json TEXT NOT NULL DEFAULT '{}',
                    speakers_json TEXT NOT NULL DEFAULT '[]',
                    shifts_json TEXT NOT NULL DEFAULT '[]',
                    segments_json TEXT NOT NULL DEFAULT '[]',
                    waveform_json TEXT NOT NULL DEFAULT '[]',
                    fallback_notes_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
                    session_id UNINDEXED,
                    title,
                    speakers_text,
                    emotions_text,
                    transcript_text,
                    notes
                );

                CREATE TABLE IF NOT EXISTS fusions (
                    fusion_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    audio_source TEXT NOT NULL DEFAULT '',
                    visual_source TEXT NOT NULL DEFAULT '',
                    congruence_score REAL NOT NULL DEFAULT 1.0,
                    masked_emotion_flag TEXT NOT NULL DEFAULT '',
                    envelope_json TEXT NOT NULL DEFAULT '{}',
                    details_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS alert_rules (
                    rule_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    target_emotion TEXT NOT NULL DEFAULT '',
                    min_confidence REAL NOT NULL DEFAULT 0.55,
                    max_valence REAL,
                    min_arousal REAL,
                    min_divergence REAL,
                    cooldown_seconds INTEGER NOT NULL DEFAULT 30,
                    notify_agent_board INTEGER NOT NULL DEFAULT 1,
                    notify_speech INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_session(self, result: dict[str, Any], *, source_kind: str = "file", notes: str = "") -> dict[str, Any]:
        sid = str(result["session_id"])
        now = utc_now_iso()
        overall = result.get("overall_affect") or {}
        dynamics = result.get("dynamics") or {}
        speakers = result.get("speakers") or []
        shifts = result.get("shifts") or []
        segments = result.get("segments") or []

        speakers_text = " ".join(str(s.get("subject_label") or s.get("subject_id") or "") for s in speakers)
        emotions_text = " ".join(
            sorted({str((seg.get("affect") or {}).get("dominant_emotion") or "") for seg in segments})
        )
        transcript_text = " ".join(
            str((seg.get("modality_signals") or {}).get("transcript_snippet") or "") for seg in segments
        ).strip()

        with self._connect() as con:
            con.execute(
                """
                INSERT INTO sessions (
                    session_id, title, source_path, filename, sha256, source_kind,
                    duration_seconds, channels_original, diarization_method, engine_mode,
                    engines_used_json, dominant_emotion, valence_mean, arousal_mean, dominance_mean,
                    speaker_count, turn_count, shift_count, overall_affect_json, dynamics_json,
                    speakers_json, shifts_json, segments_json, waveform_json, fallback_notes_json,
                    notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    title=excluded.title,
                    duration_seconds=excluded.duration_seconds,
                    dominant_emotion=excluded.dominant_emotion,
                    valence_mean=excluded.valence_mean,
                    arousal_mean=excluded.arousal_mean,
                    dominance_mean=excluded.dominance_mean,
                    speaker_count=excluded.speaker_count,
                    turn_count=excluded.turn_count,
                    shift_count=excluded.shift_count,
                    overall_affect_json=excluded.overall_affect_json,
                    dynamics_json=excluded.dynamics_json,
                    speakers_json=excluded.speakers_json,
                    shifts_json=excluded.shifts_json,
                    segments_json=excluded.segments_json,
                    waveform_json=excluded.waveform_json,
                    fallback_notes_json=excluded.fallback_notes_json,
                    notes=excluded.notes,
                    updated_at=excluded.updated_at
                """,
                (
                    sid,
                    str(result.get("title") or sid),
                    str(result.get("source_path") or ""),
                    str(result.get("filename") or ""),
                    str(result.get("sha256") or ""),
                    source_kind,
                    float(result.get("duration_seconds") or 0.0),
                    int(result.get("channels_original") or 1),
                    str(result.get("diarization_method") or ""),
                    str(result.get("engine_mode") or "hybrid"),
                    json.dumps(result.get("engines_used") or []),
                    str(overall.get("dominant_emotion") or "neutral"),
                    float(overall.get("valence") or 0.0),
                    float(overall.get("arousal") or 0.0),
                    float(overall.get("dominance") or 0.5),
                    len(speakers),
                    len(segments),
                    len(shifts),
                    json.dumps(overall),
                    json.dumps(dynamics),
                    json.dumps(speakers),
                    json.dumps(shifts),
                    json.dumps(segments),
                    json.dumps(result.get("waveform_peaks") or []),
                    json.dumps(result.get("fallback_notes") or []),
                    notes,
                    now,
                    now,
                ),
            )
            con.execute("DELETE FROM sessions_fts WHERE session_id = ?", (sid,))
            con.execute(
                "INSERT INTO sessions_fts (session_id, title, speakers_text, emotions_text, transcript_text, notes) VALUES (?, ?, ?, ?, ?, ?)",
                (sid, str(result.get("title") or sid), speakers_text, emotions_text, transcript_text, notes),
            )
        return self.get_session(sid) or result

    def _row_to_summary(self, row: sqlite3.Row) -> dict[str, Any]:
        title = self.policy.redact_text(str(row["title"]))
        fname = "[REDACTED-FILE]" if self.policy.summary()["redaction"]["redact_filenames"] else str(row["filename"])
        return {
            "session_id": row["session_id"],
            "title": title,
            "filename": fname,
            "sha256": row["sha256"],
            "source_kind": row["source_kind"],
            "duration_seconds": row["duration_seconds"],
            "channels_original": row["channels_original"],
            "diarization_method": row["diarization_method"],
            "engine_mode": row["engine_mode"],
            "engines_used": json.loads(row["engines_used_json"] or "[]"),
            "dominant_emotion": row["dominant_emotion"],
            "valence_mean": row["valence_mean"],
            "arousal_mean": row["arousal_mean"],
            "dominance_mean": row["dominance_mean"],
            "speaker_count": row["speaker_count"],
            "turn_count": row["turn_count"],
            "shift_count": row["shift_count"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _check_row_visible(self, row: sqlite3.Row) -> bool:
        spks = [str(s.get("subject_label") or s.get("subject_id") or "") for s in json.loads(row["speakers_json"] or "[]")]
        blocked, _ = self.policy.is_blocked(
            session_id=str(row["session_id"]),
            source_path=str(row["source_path"]),
            speakers=spks,
            text=str(row["title"]) + " " + str(row["notes"]),
        )
        return not blocked

    def list_sessions(self, *, limit: int = 100, emotion: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as con:
            if emotion:
                rows = con.execute(
                    "SELECT * FROM sessions WHERE dominant_emotion = ? ORDER BY updated_at DESC LIMIT ?",
                    (emotion.strip().lower(), max(1, int(limit))),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        return [self._row_to_summary(r) for r in rows if self._check_row_visible(r)]

    def search_sessions(self, query: str, *, limit: int = 50) -> list[dict[str, Any]]:
        q = str(query or "").strip()
        if not q:
            return self.list_sessions(limit=limit)
        safe_q = " ".join(f'"{tok}"' for tok in q.replace('"', "").split() if tok)
        with self._connect() as con:
            try:
                rows = con.execute(
                    """
                    SELECT s.* FROM sessions s
                    JOIN sessions_fts f ON f.session_id = s.session_id
                    WHERE sessions_fts MATCH ?
                    ORDER BY s.updated_at DESC LIMIT ?
                    """,
                    (safe_q, max(1, int(limit))),
                ).fetchall()
            except sqlite3.OperationalError:
                like = f"%{q}%"
                rows = con.execute(
                    "SELECT * FROM sessions WHERE title LIKE ? OR dominant_emotion LIKE ? OR speakers_json LIKE ? ORDER BY updated_at DESC LIMIT ?",
                    (like, like, like, max(1, int(limit))),
                ).fetchall()
        return [self._row_to_summary(r) for r in rows if self._check_row_visible(r)]

    def get_session(self, session_id: str, *, include_segments: bool = True) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            return None
        if not self._check_row_visible(row):
            raise PermissionError(f"Session {session_id!r} is blocked by local privacy policy.")
        summary = self._row_to_summary(row)
        segments = json.loads(row["segments_json"] or "[]") if include_segments else []
        if include_segments and self.policy.summary()["redaction"]["enabled"]:
            for seg in segments:
                ms = seg.get("modality_signals") or {}
                if ms.get("transcript_snippet"):
                    ms["transcript_snippet"] = self.policy.redact_text(str(ms["transcript_snippet"]))
        return {
            **summary,
            "source_path": "" if self.policy.summary()["redaction"]["redact_filenames"] else row["source_path"],
            "overall_affect": json.loads(row["overall_affect_json"] or "{}"),
            "dynamics": json.loads(row["dynamics_json"] or "{}"),
            "speakers": json.loads(row["speakers_json"] or "[]"),
            "shifts": json.loads(row["shifts_json"] or "[]"),
            "segments": segments,
            "waveform_peaks": json.loads(row["waveform_json"] or "[]"),
            "fallback_notes": json.loads(row["fallback_notes_json"] or "[]"),
            "notes": self.policy.redact_text(str(row["notes"] or "")),
        }

    def get_session_raw_audio_path(self, session_id: str) -> Path | None:
        with self._connect() as con:
            row = con.execute("SELECT session_id, source_path, title, notes, speakers_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row or not self._check_row_visible(row):
            return None
        p = Path(str(row["source_path"] or ""))
        return p if p.is_file() else None

    def save_fusion(self, fusion: dict[str, Any]) -> dict[str, Any]:
        fid = str(fusion.get("fusion_id") or f"fuse_{secrets.token_hex(6)}")
        now = utc_now_iso()
        with self._connect() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO fusions (
                    fusion_id, session_id, created_at, audio_source, visual_source,
                    congruence_score, masked_emotion_flag, envelope_json, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fid,
                    str(fusion.get("session_id") or ""),
                    now,
                    str(fusion.get("audio_source") or "roshi-audio-sentiment-mcp"),
                    str(fusion.get("visual_source") or "roshi-visual-sentiment-mcp"),
                    float(fusion.get("congruence_score") or 1.0),
                    str(fusion.get("masked_emotion_flag") or ""),
                    json.dumps(fusion.get("fused_envelope") or {}),
                    json.dumps(fusion),
                ),
            )
        return {"fusion_id": fid, "created_at": now, **fusion}

    def list_fusions(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM fusions ORDER BY created_at DESC LIMIT ?", (max(1, int(limit)),)).fetchall()
        return [
            {
                "fusion_id": r["fusion_id"],
                "session_id": r["session_id"],
                "created_at": r["created_at"],
                "congruence_score": r["congruence_score"],
                "masked_emotion_flag": r["masked_emotion_flag"],
                "fused_envelope": json.loads(r["envelope_json"] or "{}"),
            }
            for r in rows
        ]

    # Alert Rules CRUD
    def list_alert_rules(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM alert_rules ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def add_alert_rule(
        self,
        *,
        name: str,
        target_emotion: str = "",
        min_confidence: float = 0.55,
        max_valence: float | None = None,
        min_arousal: float | None = None,
        min_divergence: float | None = None,
        cooldown_seconds: int = 30,
        notify_agent_board: bool = True,
        notify_speech: bool = False,
    ) -> dict[str, Any]:
        rid = f"rule_{secrets.token_hex(5)}"
        now = utc_now_iso()
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO alert_rules (
                    rule_id, name, enabled, target_emotion, min_confidence, max_valence,
                    min_arousal, min_divergence, cooldown_seconds, notify_agent_board, notify_speech, created_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    str(name or "Sentiment Alert"),
                    str(target_emotion or "").strip().lower(),
                    float(min_confidence),
                    float(max_valence) if max_valence is not None else None,
                    float(min_arousal) if min_arousal is not None else None,
                    float(min_divergence) if min_divergence is not None else None,
                    max(5, int(cooldown_seconds)),
                    1 if notify_agent_board else 0,
                    1 if notify_speech else 0,
                    now,
                ),
            )
        return [r for r in self.list_alert_rules() if r["rule_id"] == rid][0]

    def toggle_alert_rule(self, rule_id: str, enabled: bool) -> dict[str, Any]:
        with self._connect() as con:
            con.execute("UPDATE alert_rules SET enabled = ? WHERE rule_id = ?", (1 if enabled else 0, rule_id))
        matches = [r for r in self.list_alert_rules() if r["rule_id"] == rule_id]
        if not matches:
            raise LookupError(f"Alert rule {rule_id!r} not found.")
        return matches[0]

    def delete_alert_rule(self, rule_id: str) -> dict[str, Any]:
        with self._connect() as con:
            cur = con.execute("DELETE FROM alert_rules WHERE rule_id = ?", (rule_id,))
        return {"deleted": cur.rowcount > 0, "rule_id": rule_id}

    def stats(self) -> dict[str, Any]:
        with self._connect() as con:
            s_cnt = con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            f_cnt = con.execute("SELECT COUNT(*) FROM fusions").fetchone()[0]
            r_cnt = con.execute("SELECT COUNT(*) FROM alert_rules WHERE enabled = 1").fetchone()[0]
            tot_turns = con.execute("SELECT COALESCE(SUM(turn_count), 0) FROM sessions").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "sessions": int(s_cnt),
            "total_diarized_turns": int(tot_turns),
            "multimodal_fusions": int(f_cnt),
            "active_alert_rules": int(r_cnt),
        }

    def export_session(
        self,
        session_id: str,
        *,
        output_format: str = "markdown",
        output_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Export a vaulted session as `json` (`roshi.sentiment.v1`), `csv`, `markdown`, `srt`, or `vtt`."""
        sess = self.get_session(session_id, include_segments=True)
        if not sess:
            raise LookupError(f"Session {session_id!r} not found.")
        fmt = str(output_format or "markdown").strip().lower().lstrip(".")
        ext_map = {"json": ".json", "csv": ".csv", "markdown": ".md", "md": ".md", "srt": ".srt", "vtt": ".vtt"}
        if fmt not in ext_map:
            raise ValueError(f"Unsupported export format {output_format!r}. Choose json, csv, markdown, srt, or vtt.")

        out_dir = get_exports_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        target = Path(output_path).expanduser().resolve() if output_path else (out_dir / f"{session_id}_sentiment{ext_map[fmt]}")
        target.parent.mkdir(parents=True, exist_ok=True)

        segs = sess.get("segments") or []
        if fmt == "json":
            content = json.dumps(sess, indent=2, ensure_ascii=False) + "\n"
        elif fmt == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(
                [
                    "turn_index", "start_ms", "end_ms", "speaker_id", "speaker_label",
                    "dominant_emotion", "confidence", "valence", "arousal", "dominance",
                    "polarity", "stressed", "pitch_hz_mean", "rms_db", "speech_rate_sps",
                    "vocal_events", "divergence_score", "transcript",
                ]
            )
            for i, seg in enumerate(segs):
                aff = seg.get("affect") or {}
                ms = seg.get("modality_signals") or {}
                pr = ms.get("prosody") or {}
                div = ms.get("divergence") or {}
                w.writerow(
                    [
                        i,
                        seg.get("start_ms", 0),
                        seg.get("end_ms", 0),
                        seg.get("subject_id", ""),
                        seg.get("subject_label", ""),
                        aff.get("dominant_emotion", ""),
                        aff.get("confidence", 0.0),
                        aff.get("valence", 0.0),
                        aff.get("arousal", 0.0),
                        aff.get("dominance", 0.5),
                        aff.get("sentiment_polarity", "neutral"),
                        (aff.get("derived_states") or {}).get("stressed", 0.0),
                        pr.get("pitch_hz_mean", 0.0),
                        pr.get("rms_db", -90.0),
                        pr.get("speech_rate_sps", 0.0),
                        ";".join(pr.get("vocal_events") or []),
                        div.get("divergence_score", 0.0),
                        ms.get("transcript_snippet", ""),
                    ]
                )
            content = buf.getvalue()
        elif fmt in ("srt", "vtt"):
            lines: list[str] = ["WEBVTT", ""] if fmt == "vtt" else []
            for idx, seg in enumerate(segs, start=1):
                s_ts = format_ts_ms(int(seg.get("start_ms") or 0))
                e_ts = format_ts_ms(int(seg.get("end_ms") or 0))
                if fmt == "srt":
                    s_ts = s_ts.replace(".", ",")
                    e_ts = e_ts.replace(".", ",")
                    lines.append(str(idx))
                aff = seg.get("affect") or {}
                ms = seg.get("modality_signals") or {}
                tag = f"[{seg.get('subject_label') or seg.get('subject_id')} | {str(aff.get('dominant_emotion','neutral')).upper()} V:{float(aff.get('valence',0)):+.2f} A:{float(aff.get('arousal',0)):.2f}]"
                txt = str(ms.get("transcript_snippet") or "").strip()
                lines.append(f"{s_ts} --> {e_ts}")
                lines.append(f"{tag} {txt}".strip())
                lines.append("")
            content = "\n".join(lines)
        else:
            # Markdown Emotional Intelligence Report
            dyn = sess.get("dynamics") or {}
            ov = sess.get("overall_affect") or {}
            md: list[str] = [
                f"# Audio Sentiment Diarization Report: {sess['title']}",
                "",
                f"- **Session ID**: `{sess['session_id']}`",
                f"- **SHA-256**: `{sess['sha256']}`",
                f"- **Duration**: {sess['duration_seconds']}s | **Speakers**: {sess['speaker_count']} | **Turns**: {sess['turn_count']}",
                f"- **Diarization**: `{sess['diarization_method']}` | **Engines**: `{', '.join(sess.get('engines_used') or [])}`",
                f"- **Overall Affect**: **{ov.get('dominant_emotion', 'neutral').upper()}** (Valence `{ov.get('valence', 0):+.2f}`, Arousal `{ov.get('arousal', 0):.2f}`, Dominance `{ov.get('dominance', 0.5):.2f}`)",
                f"- **Tension Arc**: `{dyn.get('tension_direction', 'steady')}` (slope `{dyn.get('tension_escalation_slope', 0):+.4f}`) | **Emotional Contagion Corr**: `{dyn.get('emotional_contagion_corr', 0):+.2f}`",
                "",
                "## Per-Speaker Emotional Profiles",
                "",
                "| Speaker | Turns | Talk Time | Dominant Emotion | Mean Valence | Mean Arousal | Stress | Shifts |",
                "|---|---:|---:|---|---:|---:|---:|---:|",
            ]
            for sp in sess.get("speakers") or []:
                md.append(
                    f"| {sp['subject_label']} | {sp['turn_count']} | {sp['talk_seconds']}s | **{sp['dominant_emotion']}** | "
                    f"{sp['valence_mean']:+.2f} | {sp['arousal_mean']:.2f} | {sp['stress_mean']:.2f} | {sp['shift_count']} |"
                )
            if sess.get("shifts"):
                md.extend(["", "## Notable Emotional Shifts", ""])
                for sh in sess["shifts"]:
                    md.append(f"- **{sh['timestamp_display']}** ({sh['severity'].upper()}): {sh['summary']}")
            md.extend(["", "## Diarized Turn-by-Turn Timeline", ""])
            for seg in segs:
                aff = seg.get("affect") or {}
                ms = seg.get("modality_signals") or {}
                pr = ms.get("prosody") or {}
                div = ms.get("divergence") or {}
                div_note = f" *(Divergence: {div['flag']})*" if div.get("flag") else ""
                cues = f" `cues:{','.join(pr.get('vocal_events') or [])}`" if pr.get("vocal_events") else ""
                md.append(
                    f"- **[{ms.get('start_display', '00:00:00.000')}] {seg.get('subject_label')}** — "
                    f"**{aff.get('dominant_emotion', 'neutral')}** (`conf={aff.get('confidence', 0):.2f}`, "
                    f"`V={aff.get('valence', 0):+.2f}`, `A={aff.get('arousal', 0):.2f}`){cues}{div_note}"
                )
                if ms.get("transcript_snippet"):
                    md.append(f"  > {ms['transcript_snippet']}")
            content = "\n".join(md) + "\n"

        target.write_text(content, encoding="utf-8")
        return {
            "status": "exported",
            "session_id": session_id,
            "format": fmt,
            "output_path": str(target),
            "bytes": target.stat().st_size,
        }
