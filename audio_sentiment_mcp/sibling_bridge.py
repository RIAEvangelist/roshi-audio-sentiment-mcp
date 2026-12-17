"""Sibling MCP recording & transcript bridges (Recorder MCP, FTR MCP, Transcription MCP).

Allows `analyze_sibling_recording()` to pull audio + existing speaker-diarized transcripts
directly from local sibling Roshi MCP vaults without duplicating files or re-running ASR.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .diarizer import analyze_audio_file, load_transcription_job_turns
from .roshi_ecosystem import FTR_URL, RECORDER_URL, http_json
from .vault import SentimentVault


def analyze_from_sibling(
    *,
    sibling: str,
    item_id: str,
    vault: SentimentVault,
    engine_mode: str = "hybrid",
    allow_model_download: bool = False,
    enable_local_llm: bool = False,
    resource_profile: str = "balanced",
) -> dict[str, Any]:
    """Analyze a recording/hearing/job from `transcription`, `ftr`, or `recorder` MCP."""
    sib = str(sibling or "").strip().lower()
    if sib in ("transcription", "roshi-transcription-mcp", "diarization"):
        job_dir = Path(item_id).expanduser()
        if not job_dir.is_dir():
            cand = Path.home() / "RoshiTranscripts" / item_id
            if cand.is_dir():
                job_dir = cand
        if not job_dir.is_dir():
            return {"status": "not_found", "message": f"Transcription job directory not found: {item_id}"}

        audio_cands = [
            p
            for p in job_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".mp4")
        ]
        # Also inspect job.json for original source audio path
        job_meta = job_dir / "job.json"
        audio_path: Path | None = audio_cands[0] if audio_cands else None
        title = job_dir.name
        if job_meta.is_file():
            try:
                jm = json.loads(job_meta.read_text(encoding="utf-8"))
                src = str(jm.get("input_path") or jm.get("audio_path") or "")
                if src and Path(src).is_file():
                    audio_path = Path(src)
                title = str(jm.get("title") or title)
            except Exception:
                pass
        if not audio_path:
            return {"status": "audio_missing", "message": f"No source audio file found for transcription job {job_dir}"}

        turns = load_transcription_job_turns(job_dir)
        res = analyze_audio_file(
            audio_path,
            title=title,
            engine_mode=engine_mode,
            diarization_mode="provided_transcript" if turns else "auto",
            transcript_turns=turns or None,
            allow_model_download=allow_model_download,
            enable_local_llm=enable_local_llm,
            resource_profile=resource_profile,
        )
        return {"status": "ok", "sibling": "roshi-transcription-mcp", "session": vault.save_session(res, source_kind="transcription_mcp")}

    if sib in ("ftr", "roshi-ftr-mcp"):
        payload = http_json("GET", f"{FTR_URL}/api/v1/vault/hearing/{item_id}", timeout=2.0)
        if not payload:
            return {
                "status": "sibling_offline",
                "message": "Roshi's FTR MCP (https://roshi.ftr.local/) is offline or hearing ID was not found.",
            }
        hearing = payload.get("hearing") or payload
        audio_path_str = str(hearing.get("audio_path") or "")
        if not audio_path_str or not Path(audio_path_str).is_file():
            return {"status": "audio_missing", "message": f"FTR hearing {item_id} has no local audio_path available."}
        transcript = payload.get("transcript") or {}
        turns = transcript.get("turns") if isinstance(transcript, dict) else None
        res = analyze_audio_file(
            audio_path_str,
            title=str(hearing.get("title") or f"FTR Hearing {item_id}"),
            engine_mode=engine_mode,
            diarization_mode="provided_transcript" if turns else "auto",
            transcript_turns=turns,
            allow_model_download=allow_model_download,
            enable_local_llm=enable_local_llm,
            resource_profile=resource_profile,
        )
        return {"status": "ok", "sibling": "roshi-ftr-mcp", "session": vault.save_session(res, source_kind="ftr_mcp")}

    if sib in ("recorder", "roshi-recorder-mcp"):
        payload = http_json("GET", f"{RECORDER_URL}/api/v1/recordings/{item_id}", timeout=2.0)
        if not payload:
            return {
                "status": "sibling_offline",
                "message": "Roshi's Recorder MCP (https://roshi.recorder.local/) is offline or recording ID was not found.",
            }
        rec = payload.get("recording") or payload
        audio_path_str = str(rec.get("local_audio_path") or rec.get("audio_path") or "")
        if not audio_path_str or not Path(audio_path_str).is_file():
            return {"status": "audio_missing", "message": f"Recorder item {item_id} has not been downloaded locally yet."}
        turns = rec.get("turns") or (rec.get("transcript") or {}).get("turns")
        res = analyze_audio_file(
            audio_path_str,
            title=str(rec.get("title") or f"Recording {item_id}"),
            engine_mode=engine_mode,
            diarization_mode="provided_transcript" if turns else "auto",
            transcript_turns=turns,
            allow_model_download=allow_model_download,
            enable_local_llm=enable_local_llm,
            resource_profile=resource_profile,
        )
        return {"status": "ok", "sibling": "roshi-recorder-mcp", "session": vault.save_session(res, source_kind="recorder_mcp")}

    return {
        "status": "invalid_sibling",
        "message": f"Unsupported sibling {sibling!r}. Choose 'transcription', 'ftr', or 'recorder'.",
    }
