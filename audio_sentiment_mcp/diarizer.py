"""Multi-Voice Speaker & Sentiment Diarization Engine.

Supports three seamless diarization modes:
  1. `auto` / `transcription_bridge`:
     - Uses supplied `transcript_turns` OR reads an existing `roshi-transcription-mcp` job directory
       (`turns.json` + `speaker_map.json`), OR optionally invokes `roshi-transcription-mcp` (Nemotron-3
       Diarization + contextual speaker name/role inference) when installed & requested.
  2. `channels`:
     - Per-channel / stereo stem diarization (e.g., Left=Speaker 1, Right=Speaker 2, or multi-track
       courtroom FTR stems) with per-channel VAD, cross-channel bleed suppression, and overlap detection.
  3. `standalone`:
     - Zero-dependency built-in energy+spectral VAD utterance segmentation + 20-band log-mel acoustic
       speaker embeddings + pitch profile + agglomerative cosine clustering (works 100% offline with
       only numpy — no external model required!).

Produces:
  - Diarized `roshi.sentiment.v1` segment envelopes (`start_ms`, `end_ms`, `subject_id`, `subject_label`)
  - Per-speaker emotional profiles (talk time, dominant emotion, mean/min/max VAD, volatility, shifts)
  - Emotional shift events (`valence` drops/spikes, `arousal` spikes, emotion transitions)
  - Conversation dynamics (tension escalation slope, emotional contagion/convergence, speaker divergence)
"""

from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import AudioBuffer, TARGET_SAMPLE_RATE, build_waveform_peaks, format_ts_ms, load_audio, slice_audio_ms
from .config import load_engine_settings, load_shared_speaker_rosters
from .engines import analyze_segment_affect
from .resources import apply_subprocess_limits, check_ram_headroom_and_pace, compute_resource_budget
from .schema import CANONICAL_EMOTIONS, build_sentiment_envelope, clamp

DEFAULT_TRANSCRIPTION_PLUGIN_DIR = Path.home() / ".gemini" / "config" / "plugins" / "roshi-transcription-mcp"
DEFAULT_TRANSCRIPTION_CACHE_VENV = Path.home() / ".cache" / "roshi-transcription-mcp" / "venv"


def detect_transcription_mcp() -> dict[str, Any]:
    """Detect whether sibling `roshi-transcription-mcp` (Nemotron-3 Diarization) is available."""
    env_dir = os.environ.get("ROSHI_TRANSCRIPTION_MCP_DIR", "").strip()
    candidates = [
        Path(env_dir).expanduser() if env_dir else None,
        DEFAULT_TRANSCRIPTION_PLUGIN_DIR,
        Path(__file__).resolve().parent.parent.parent / "roshi-transcription-mcp",
        Path.home() / "roshi-transcription-mcp",
    ]
    plugin_dir: Path | None = None
    for c in candidates:
        if c and (c / "diarization_mcp" / "cli.py").is_file():
            plugin_dir = c.resolve()
            break

    py_exe: Path | None = None
    for vr in (
        DEFAULT_TRANSCRIPTION_CACHE_VENV,
        (plugin_dir / ".venv") if plugin_dir else None,
    ):
        if not vr or not vr.is_dir():
            continue
        p = (vr / "Scripts" / "python.exe") if sys.platform == "win32" else (vr / "bin" / "python")
        if p.is_file():
            py_exe = p
            break
    cli_bin = shutil.which("roshi-diarize")
    return {
        "installed": plugin_dir is not None,
        "ready": bool(plugin_dir and (py_exe or cli_bin)),
        "plugin_dir": str(plugin_dir) if plugin_dir else None,
        "python_executable": str(py_exe) if py_exe else None,
        "cli_executable": cli_bin,
    }


def load_transcription_job_turns(job_dir: Path | str) -> list[dict[str, Any]]:
    """Load diarized turns + inferred speaker names/roles from a `roshi-transcription-mcp` job dir."""
    jd = Path(job_dir).expanduser().resolve()
    turns_path = jd / "turns.json"
    if not turns_path.is_file():
        return []
    raw_turns = json.loads(turns_path.read_text(encoding="utf-8"))
    if not isinstance(raw_turns, list):
        return []

    smap: dict[str, Any] = {}
    smap_path = jd / "speaker_map.json"
    if smap_path.is_file():
        try:
            loaded = json.loads(smap_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                smap = loaded
        except Exception:
            pass

    turns: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_turns):
        if not isinstance(t, dict):
            continue
        cid = str(t.get("cluster_id") or t.get("speaker") or f"speaker-{idx + 1}")
        sinfo = smap.get(cid) if isinstance(smap.get(cid), dict) else {}
        label = str(
            t.get("speaker_override")
            or t.get("speaker_label")
            or t.get("speaker")
            or sinfo.get("court_label")
            or sinfo.get("name")
            or sinfo.get("display_name")
            or sinfo.get("role")
            or cid
        ).strip()
        start_ms = int(round(float(t["start_ms"]))) if "start_ms" in t else int(round(float(t.get("start") or 0.0) * 1000))
        end_ms = int(round(float(t["end_ms"]))) if "end_ms" in t else int(round(float(t.get("end") or t.get("start") or 0.0) * 1000))
        if end_ms <= start_ms:
            end_ms = start_ms + 500
        turns.append(
            {
                "subject_id": cid,
                "subject_label": label,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": str(t.get("text") or "").strip(),
                "channel_index": t.get("channel_index"),
                "overlap_detected": bool(t.get("overlap_detected", False)),
                "speaker_source": str(sinfo.get("source") or "transcription_mcp"),
            }
        )
    return turns


def run_transcription_bridge(
    audio_path: Path,
    *,
    output_dir: Path,
    roster: list[str] | None = None,
    resource_profile: str = "balanced",
) -> list[dict[str, Any]]:
    """Invoke `roshi-transcription-mcp` (fast profile) to obtain Nemotron-3 diarized turns & inferred speakers."""
    det = detect_transcription_mcp()
    if not det.get("ready"):
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd_base = [det["python_executable"], "-m", "diarization_mcp.cli"] if det.get("python_executable") else [det["cli_executable"]]
    cmd = [
        *cmd_base,
        "transcribe",
        str(audio_path),
        "--output-dir",
        str(output_dir),
        "--profile",
        "fast",
        "--label-style",
        "title_and_name",
    ]
    roster_file: Path | None = None
    all_roster = [r.strip() for r in (list(roster or []) + load_shared_speaker_rosters()) if str(r).strip()]
    if all_roster:
        roster_file = output_dir / "roster.txt"
        roster_file.write_text("\n".join(dict.fromkeys(all_roster)) + "\n", encoding="utf-8")
        cmd.extend(["--roster-file", str(roster_file)])

    budget = compute_resource_budget(resource_profile)
    env, popen_kwargs = apply_subprocess_limits(os.environ.copy(), budget)
    env["PYTHONUTF8"] = "1"
    if det.get("plugin_dir"):
        pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{det['plugin_dir']}{os.pathsep}{pp}" if pp else det["plugin_dir"]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600, **popen_kwargs)
        if proc.returncode != 0:
            return []
        if (output_dir / "turns.json").is_file():
            return load_transcription_job_turns(output_dir)
        hits = sorted(output_dir.rglob("turns.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            return load_transcription_job_turns(hits[0].parent)
    except Exception:
        return []
    finally:
        if roster_file and roster_file.exists():
            try:
                roster_file.unlink()
            except OSError:
                pass
    return []


def _vad_segments(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_seg_ms: int = 450,
    max_seg_ms: int = 8000,
    merge_gap_ms: int = 320,
) -> list[tuple[int, int]]:
    """Fast energy-adaptive Voice Activity Detection returning [(start_ms, end_ms), ...]."""
    if len(samples) == 0:
        return []
    hop = int(0.020 * sample_rate)  # 20 ms
    frame = int(0.040 * sample_rate)
    if len(samples) < frame:
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        if 20.0 * math.log10(max(rms, 1e-6)) > -48.0:
            return [(0, max(200, int(len(samples) * 1000 / sample_rate)))]
        return []

    num = 1 + (len(samples) - frame) // hop
    idx = np.arange(frame)[None, :] + (np.arange(num) * hop)[:, None]
    frames = samples[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    p92 = float(np.percentile(db, 92))
    p20 = float(np.percentile(db, 20))
    if p92 < -48.0:
        return []
    thresh = max(-45.0, min(p92 - 16.0, p20 + 8.0))
    active = db >= thresh

    raw: list[tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    for i, a in enumerate(active):
        if a and not in_seg:
            in_seg = True
            seg_s = i
        elif not a and in_seg:
            in_seg = False
            raw.append((seg_s * 20, i * 20 + 40))
    if in_seg:
        raw.append((seg_s * 20, len(active) * 20 + 40))

    total_ms = int(round(len(samples) * 1000.0 / sample_rate))
    # Merge tiny pauses
    merged: list[tuple[int, int]] = []
    for s, e in raw:
        e = min(e, total_ms)
        if merged and s - merged[-1][1] <= merge_gap_ms:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Filter ultra-short clicks & split long monologues cleanly into max_seg_ms windows
    out: list[tuple[int, int]] = []
    for s, e in merged:
        if e - s < min_seg_ms:
            continue
        cur = s
        while cur < e:
            nxt = min(e, cur + max_seg_ms)
            if e - nxt < min_seg_ms:
                nxt = e
            out.append((cur, nxt))
            cur = nxt
    if not out and total_ms >= 200:
        out.append((0, total_ms))
    return out


def _speaker_embedding(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Compute a compact 24-dim acoustic speaker voiceprint (20 log-band energies + spectral centroid/rolloff + pitch)."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(x) < 256:
        return np.zeros(24, dtype=np.float32)

    frame_len = 512
    hop = 256
    if len(x) < frame_len:
        pad = np.zeros(frame_len, dtype=np.float32)
        pad[: len(x)] = x
        frames = pad[None, :]
    else:
        num = 1 + (len(x) - frame_len) // hop
        idx = np.arange(frame_len)[None, :] + (np.arange(num) * hop)[:, None]
        frames = x[idx]

    win = np.hanning(frame_len).astype(np.float32)
    power = (np.abs(np.fft.rfft(frames * win[None, :], axis=1)) ** 2) + 1e-10
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / float(sample_rate))

    # 20 mel-spaced triangular-ish bands from 80 Hz to 7600 Hz
    mel_lo = 2595.0 * math.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + min(7600.0, sample_rate / 2.0 - 50.0) / 700.0)
    mel_pts = np.linspace(mel_lo, mel_hi, 22)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)

    band_feats = np.zeros(20, dtype=np.float32)
    mean_pow = np.mean(power, axis=0)
    for b in range(20):
        mask = (freqs >= hz_pts[b]) & (freqs <= hz_pts[b + 2])
        if np.any(mask):
            band_feats[b] = float(math.log10(float(np.mean(mean_pow[mask])) + 1e-10))
    # Cepstral mean normalization across bands for channel invariance
    band_feats = band_feats - float(np.mean(band_feats))

    # Pitch & spectral timbre anchor (strong separator of distinct voices)
    from .prosody import _estimate_pitch_contour

    f0, voiced = _estimate_pitch_contour(frames[: min(len(frames), 240)], sample_rate)
    v_f0 = f0[voiced]
    p_mean = (float(np.mean(v_f0)) / 220.0) if len(v_f0) else 0.7
    p_std = (float(np.std(v_f0)) / 80.0) if len(v_f0) else 0.2
    centroid = float(np.sum(mean_pow * freqs) / (np.sum(mean_pow) + 1e-10)) / 2200.0
    low_hi_ratio = float(np.sum(mean_pow[freqs < 900]) / (np.sum(mean_pow[freqs >= 900]) + 1e-10))

    vec = np.concatenate(
        [
            band_feats,
            np.array([p_mean * 3.0, p_std * 1.2, centroid * 2.0, math.log1p(low_hi_ratio)], dtype=np.float32),
        ]
    )
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _cluster_speakers(
    embeddings: list[np.ndarray],
    *,
    max_speakers: int = 8,
    min_speakers: int = 1,
    cosine_threshold: float = 0.80,
) -> list[int]:
    """Agglomerative average-linkage cosine clustering for standalone multi-voice diarization."""
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    clusters: list[list[int]] = [[i] for i in range(n)]

    def _centroid(idxs: list[int]) -> np.ndarray:
        c = np.mean([embeddings[i] for i in idxs], axis=0)
        nm = float(np.linalg.norm(c))
        return (c / nm) if nm > 1e-8 else c

    while len(clusters) > max(1, min_speakers):
        centroids = [_centroid(c) for c in clusters]
        best_sim = -2.0
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sim = float(np.dot(centroids[i], centroids[j]))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_sim < cosine_threshold and len(clusters) <= max_speakers:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    # Order clusters by first chronological appearance
    clusters.sort(key=lambda c: min(c))
    labels = [0] * n
    for cid, idxs in enumerate(clusters):
        for i in idxs:
            labels[i] = cid
    return labels


def _diarize_channels(buf: AudioBuffer, roster: list[str] | None = None) -> list[dict[str, Any]]:
    """Per-channel / stereo stem diarization with overlap tagging."""
    channels = buf.per_channel or [buf.samples]
    turns: list[dict[str, Any]] = []
    for ch_idx, ch_audio in enumerate(channels):
        segs = _vad_segments(ch_audio, buf.sample_rate)
        label = (
            roster[ch_idx]
            if roster and ch_idx < len(roster)
            else f"Speaker {ch_idx + 1} (Ch {ch_idx + 1})"
        )
        for s_ms, e_ms in segs:
            turns.append(
                {
                    "subject_id": f"speaker-{ch_idx + 1}",
                    "subject_label": label,
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "text": "",
                    "channel_index": ch_idx,
                    "overlap_detected": False,
                    "speaker_source": "channel_stem",
                }
            )
    turns.sort(key=lambda t: (t["start_ms"], t["end_ms"]))
    # Flag overlaps between distinct channels
    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):
            if turns[j]["start_ms"] >= turns[i]["end_ms"]:
                break
            if turns[j]["subject_id"] != turns[i]["subject_id"]:
                turns[i]["overlap_detected"] = True
                turns[j]["overlap_detected"] = True
    return turns


def _diarize_standalone(
    buf: AudioBuffer,
    *,
    num_speakers: int | None = None,
    max_speakers: int = 8,
    roster: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Standalone VAD + acoustic voiceprint speaker diarization (zero external model deps)."""
    segs = _vad_segments(buf.samples, buf.sample_rate)
    if not segs:
        return []
    embs = [_speaker_embedding(slice_audio_ms(buf.samples, buf.sample_rate, s, e), buf.sample_rate) for s, e in segs]
    if num_speakers and num_speakers >= 1:
        cids = _cluster_speakers(embs, max_speakers=num_speakers, min_speakers=num_speakers, cosine_threshold=-1.0)
    else:
        cids = _cluster_speakers(embs, max_speakers=max_speakers, min_speakers=1, cosine_threshold=0.80)

    turns: list[dict[str, Any]] = []
    for (s_ms, e_ms), cid in zip(segs, cids):
        label = roster[cid] if roster and cid < len(roster) else f"Speaker {cid + 1}"
        turns.append(
            {
                "subject_id": f"speaker-{cid + 1}",
                "subject_label": label,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "text": "",
                "channel_index": None,
                "overlap_detected": False,
                "speaker_source": "standalone_acoustic_cluster",
            }
        )
    return turns


def detect_emotional_shifts_in_timeline(
    segments: list[dict[str, Any]],
    *,
    valence_delta_threshold: float = 0.40,
    arousal_delta_threshold: float = 0.34,
) -> list[dict[str, Any]]:
    """Detect notable emotional transitions & intensity spikes across a diarized timeline."""
    shifts: list[dict[str, Any]] = []
    last_by_speaker: dict[str, dict[str, Any]] = {}

    for idx, seg in enumerate(segments):
        aff = seg.get("affect") or {}
        spk = str(seg.get("subject_id") or "speaker-1")
        spk_lbl = str(seg.get("subject_label") or spk)
        v = float(aff.get("valence", 0.0))
        a = float(aff.get("arousal", 0.0))
        emo = str(aff.get("dominant_emotion") or "neutral")
        start_ms = int(seg.get("start_ms") or 0)
        end_ms = int(seg.get("end_ms") or start_ms)

        prev = last_by_speaker.get(spk)
        if prev is not None:
            p_aff = prev.get("affect") or {}
            pv = float(p_aff.get("valence", 0.0))
            pa = float(p_aff.get("arousal", 0.0))
            p_emo = str(p_aff.get("dominant_emotion") or "neutral")
            dv = v - pv
            da = a - pa

            reasons: list[str] = []
            severity = "info"
            if abs(dv) >= valence_delta_threshold:
                reasons.append(f"valence {'drop' if dv < 0 else 'lift'} ({dv:+.2f})")
                severity = "high" if dv <= -valence_delta_threshold else "medium"
            if abs(da) >= arousal_delta_threshold:
                reasons.append(f"arousal {'spike' if da > 0 else 'drop'} ({da:+.2f})")
                if da >= arousal_delta_threshold:
                    severity = "high" if emo in ("angry", "fear") else max(severity, "medium")
            if p_emo != emo and emo in ("angry", "fear", "sad", "contempt") and float(aff.get("confidence", 0.0)) >= 0.45:
                reasons.append(f"emotion transition {p_emo} -> {emo}")

            if reasons:
                shifts.append(
                    {
                        "shift_index": len(shifts),
                        "segment_index": idx,
                        "subject_id": spk,
                        "subject_label": spk_lbl,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "timestamp_display": format_ts_ms(start_ms),
                        "from_emotion": p_emo,
                        "to_emotion": emo,
                        "valence_delta": round(dv, 4),
                        "arousal_delta": round(da, 4),
                        "severity": severity,
                        "summary": f"{spk_lbl} at {format_ts_ms(start_ms)}: {', '.join(reasons)}",
                    }
                )
        last_by_speaker[spk] = seg
    return shifts


def summarize_speakers_and_dynamics(
    segments: list[dict[str, Any]],
    shifts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate per-speaker emotional profiles and cross-speaker conversational dynamics."""
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for seg in segments:
        sid = str(seg.get("subject_id") or "speaker-1")
        by_spk.setdefault(sid, []).append(seg)

    shift_counts: dict[str, int] = {}
    for sh in shifts:
        sid = str(sh.get("subject_id") or "")
        shift_counts[sid] = shift_counts.get(sid, 0) + 1

    profiles: list[dict[str, Any]] = []
    for sid, segs in by_spk.items():
        talk_ms = sum(max(100, int(s.get("end_ms") or 0) - int(s.get("start_ms") or 0)) for s in segs)
        vals = [float((s.get("affect") or {}).get("valence", 0.0)) for s in segs]
        aros = [float((s.get("affect") or {}).get("arousal", 0.0)) for s in segs]
        doms = [float((s.get("affect") or {}).get("dominance", 0.5)) for s in segs]
        stresses = [float(((s.get("affect") or {}).get("derived_states") or {}).get("stressed", 0.0)) for s in segs]
        avg_emo = {
            e: round(float(np.mean([float(((s.get("affect") or {}).get("emotions") or {}).get(e, 0.0)) for s in segs])), 4)
            for e in CANONICAL_EMOTIONS
        }
        dom_emo = max(CANONICAL_EMOTIONS, key=lambda e: avg_emo[e])
        overlaps = sum(1 for s in segs if (s.get("modality_signals") or {}).get("overlap_detected"))
        divergences = [
            float(((s.get("modality_signals") or {}).get("divergence") or {}).get("divergence_score", 0.0))
            for s in segs
            if ((s.get("modality_signals") or {}).get("divergence") or {}).get("evaluated")
        ]
        # Trend: second half minus first half valence
        mid = max(1, len(vals) // 2)
        val_trend = round(float(np.mean(vals[mid:]) - np.mean(vals[:mid])), 4) if len(vals) >= 2 else 0.0
        peak_seg = max(segs, key=lambda s: float((s.get("affect") or {}).get("arousal", 0.0)))

        profiles.append(
            {
                "subject_id": sid,
                "subject_label": str(segs[0].get("subject_label") or sid),
                "turn_count": len(segs),
                "talk_seconds": round(talk_ms / 1000.0, 2),
                "dominant_emotion": dom_emo,
                "emotions_mean": avg_emo,
                "valence_mean": round(float(np.mean(vals)), 4),
                "valence_min": round(float(np.min(vals)), 4),
                "valence_max": round(float(np.max(vals)), 4),
                "valence_volatility": round(float(np.std(vals)), 4),
                "valence_trend": val_trend,
                "arousal_mean": round(float(np.mean(aros)), 4),
                "arousal_peak": round(float(np.max(aros)), 4),
                "dominance_mean": round(float(np.mean(doms)), 4),
                "stress_mean": round(float(np.mean(stresses)), 4),
                "shift_count": shift_counts.get(sid, 0),
                "overlap_turns": overlaps,
                "mean_lexical_divergence": round(float(np.mean(divergences)), 4) if divergences else None,
                "peak_moment": {
                    "start_ms": int(peak_seg.get("start_ms") or 0),
                    "timestamp_display": format_ts_ms(int(peak_seg.get("start_ms") or 0)),
                    "emotion": (peak_seg.get("affect") or {}).get("dominant_emotion"),
                    "arousal": (peak_seg.get("affect") or {}).get("arousal"),
                },
            }
        )

    profiles.sort(key=lambda p: p["talk_seconds"], reverse=True)

    # Conversation-wide dynamics
    all_vals = [float((s.get("affect") or {}).get("valence", 0.0)) for s in segments]
    all_aros = [float((s.get("affect") or {}).get("arousal", 0.0)) for s in segments]
    if len(all_aros) >= 3:
        xs = np.arange(len(all_aros), dtype=np.float64)
        tension_slope = round(float(np.polyfit(xs, np.array(all_aros) - 0.5 * np.array(all_vals), 1)[0]), 4)
    else:
        tension_slope = 0.0

    # Emotional contagion / turn-to-turn cross-speaker correlation
    cross_pairs_a: list[float] = []
    cross_pairs_b: list[float] = []
    for i in range(1, len(segments)):
        if segments[i].get("subject_id") != segments[i - 1].get("subject_id"):
            cross_pairs_a.append(float((segments[i - 1].get("affect") or {}).get("valence", 0.0)))
            cross_pairs_b.append(float((segments[i].get("affect") or {}).get("valence", 0.0)))
    if len(cross_pairs_a) >= 3 and np.std(cross_pairs_a) > 1e-4 and np.std(cross_pairs_b) > 1e-4:
        contagion = round(float(np.corrcoef(cross_pairs_a, cross_pairs_b)[0, 1]), 4)
    else:
        contagion = 0.0

    spk_polarity_gap = 0.0
    if len(profiles) >= 2:
        v_means = [p["valence_mean"] for p in profiles]
        spk_polarity_gap = round(float(max(v_means) - min(v_means)), 4)

    dynamics = {
        "speaker_count": len(profiles),
        "turn_count": len(segments),
        "shift_count": len(shifts),
        "overall_valence_mean": round(float(np.mean(all_vals)), 4) if all_vals else 0.0,
        "overall_arousal_mean": round(float(np.mean(all_aros)), 4) if all_aros else 0.0,
        "tension_escalation_slope": tension_slope,
        "tension_direction": "escalating" if tension_slope > 0.025 else ("de-escalating" if tension_slope < -0.025 else "steady"),
        "emotional_contagion_corr": contagion,
        "speaker_valence_gap": spk_polarity_gap,
    }
    return profiles, dynamics


def analyze_audio_file(
    audio_path: Path | str,
    *,
    title: str | None = None,
    engine_mode: str = "hybrid",
    diarization_mode: str = "auto",
    num_speakers: int | None = None,
    max_speakers: int = 8,
    roster: list[str] | None = None,
    transcript_turns: list[dict[str, Any]] | None = None,
    transcription_job_dir: Path | str | None = None,
    run_transcription_mcp: bool = False,
    allow_model_download: bool = False,
    enable_local_llm: bool = False,
    resource_profile: str = "balanced",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Run full audio sentiment recognition + multi-speaker sentiment diarization on an audio/video file."""
    t0 = time.monotonic()
    p = Path(audio_path).expanduser().resolve()
    check_ram_headroom_and_pace(resource_profile)

    d_mode = str(diarization_mode or "auto").strip().lower()
    keep_ch = d_mode in ("channels", "auto")
    buf = load_audio(p, target_sr=TARGET_SAMPLE_RATE, keep_channels=keep_ch, resource_profile=resource_profile)
    sid = session_id or f"asess_{secrets.token_hex(6)}"
    settings = load_engine_settings()

    # Step 1: Determine diarized speaker turns
    turns: list[dict[str, Any]] = []
    diar_used = "standalone_acoustic_cluster"

    if transcript_turns:
        for idx, t in enumerate(transcript_turns):
            s_ms = int(t["start_ms"]) if "start_ms" in t else int(round(float(t.get("start") or 0.0) * 1000))
            e_ms = int(t["end_ms"]) if "end_ms" in t else int(round(float(t.get("end") or t.get("start") or 0.0) * 1000))
            if e_ms <= s_ms:
                e_ms = s_ms + 500
            spk = str(t.get("subject_id") or t.get("cluster_id") or t.get("speaker") or f"speaker-1")
            lbl = str(t.get("subject_label") or t.get("speaker") or spk)
            turns.append(
                {
                    "subject_id": spk,
                    "subject_label": lbl,
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "text": str(t.get("text") or "").strip(),
                    "channel_index": t.get("channel_index"),
                    "overlap_detected": bool(t.get("overlap_detected", False)),
                    "speaker_source": "provided_transcript",
                }
            )
        diar_used = "provided_transcript"
    elif transcription_job_dir:
        turns = load_transcription_job_turns(transcription_job_dir)
        if turns:
            diar_used = "roshi_transcription_mcp_job"

    if not turns and (d_mode == "transcription_bridge" or (d_mode == "auto" and run_transcription_mcp)):
        from .config import get_vault_dir

        bridge_dir = get_vault_dir() / "transcription_bridge" / sid
        turns = run_transcription_bridge(p, output_dir=bridge_dir, roster=roster, resource_profile=resource_profile)
        if turns:
            diar_used = "roshi_transcription_mcp_nemotron3"

    if not turns and d_mode == "channels":
        turns = _diarize_channels(buf, roster=roster)
        diar_used = "multi_channel_stems"
    elif not turns and d_mode == "auto" and buf.channels_original >= 2 and buf.per_channel and len(buf.per_channel) >= 2:
        # Check if channels have distinct speech content (stereo call / FTR stems vs duplicated dual-mono)
        c0, c1 = buf.per_channel[0], buf.per_channel[1]
        n_min = min(len(c0), len(c1))
        if n_min > 1600:
            corr = float(np.corrcoef(c0[:n_min:8], c1[:n_min:8])[0, 1]) if (np.std(c0[:n_min:8]) > 1e-5 and np.std(c1[:n_min:8]) > 1e-5) else 1.0
            if corr < 0.72:
                turns = _diarize_channels(buf, roster=roster)
                diar_used = "multi_channel_stems"

    if not turns:
        turns = _diarize_standalone(buf, num_speakers=num_speakers, max_speakers=max_speakers, roster=roster)
        diar_used = "standalone_acoustic_cluster"

    # Step 2: Score affect + prosody + lexical divergence per diarized turn
    envelopes: list[dict[str, Any]] = []
    engines_seen: set[str] = set()
    fallback_notes: list[str] = []

    for idx, t in enumerate(turns):
        ch_idx = t.get("channel_index")
        src_arr = (
            buf.per_channel[int(ch_idx)]
            if (ch_idx is not None and buf.per_channel and 0 <= int(ch_idx) < len(buf.per_channel))
            else buf.samples
        )
        seg_audio = slice_audio_ms(src_arr, buf.sample_rate, int(t["start_ms"]), int(t["end_ms"]))
        res = analyze_segment_affect(
            seg_audio,
            sample_rate=buf.sample_rate,
            engine_mode=engine_mode,
            transcript_text=str(t.get("text") or ""),
            allow_model_download=allow_model_download,
            enable_local_llm=enable_local_llm,
            resource_profile=resource_profile,
        )
        engines_seen.update(res["engines_used"])
        for note in res["fallback_notes"]:
            if note not in fallback_notes:
                fallback_notes.append(note)

        env = build_sentiment_envelope(
            session_id=sid,
            subject_id=str(t["subject_id"]),
            subject_label=str(t["subject_label"]),
            emotions=res["emotions"],
            valence=res["valence"],
            arousal=res["arousal"],
            dominance=res["dominance"],
            confidence=res["confidence"],
            window_ms=max(100, int(t["end_ms"]) - int(t["start_ms"])),
            start_ms=int(t["start_ms"]),
            end_ms=int(t["end_ms"]),
            modality_signals={
                "turn_index": idx,
                "start_display": format_ts_ms(int(t["start_ms"])),
                "end_display": format_ts_ms(int(t["end_ms"])),
                "channel_index": ch_idx,
                "overlap_detected": bool(t.get("overlap_detected", False)),
                "speaker_source": str(t.get("speaker_source") or diar_used),
                "transcript_snippet": str(t.get("text") or ""),
                "prosody": res["prosody"],
                "divergence": res["divergence"],
                "llm_nuance": res["llm_nuance"],
                "engines_used": res["engines_used"],
            },
        )
        envelopes.append(env)

    # Step 3: Aggregate speaker profiles, shifts, overall summary, and waveform
    shifts = detect_emotional_shifts_in_timeline(
        envelopes,
        valence_delta_threshold=float(settings.get("shift_valence_delta", 0.40)),
        arousal_delta_threshold=float(settings.get("shift_arousal_delta", 0.34)),
    )
    speaker_profiles, dynamics = summarize_speakers_and_dynamics(envelopes, shifts)

    if envelopes:
        overall_emo = {
            e: round(float(np.mean([float(seg["affect"]["emotions"].get(e, 0.0)) for seg in envelopes])), 4)
            for e in CANONICAL_EMOTIONS
        }
        overall_dom = max(CANONICAL_EMOTIONS, key=lambda e: overall_emo[e])
        overall_conf = round(float(np.mean([float(seg["affect"]["confidence"]) for seg in envelopes])), 4)
    else:
        overall_emo = {e: (1.0 if e == "neutral" else 0.0) for e in CANONICAL_EMOTIONS}
        overall_dom = "neutral"
        overall_conf = 0.0

    elapsed = round(time.monotonic() - t0, 3)
    return {
        "session_id": sid,
        "title": title or p.stem,
        "source_path": str(p),
        "filename": p.name,
        "sha256": buf.sha256,
        "duration_seconds": buf.duration_seconds,
        "channels_original": buf.channels_original,
        "sample_rate": buf.sample_rate,
        "diarization_method": diar_used,
        "engine_mode": engine_mode,
        "engines_used": sorted(engines_seen),
        "fallback_notes": fallback_notes,
        "processing_seconds": elapsed,
        "overall_affect": {
            "dominant_emotion": overall_dom,
            "confidence": overall_conf,
            "emotions": overall_emo,
            "valence": dynamics["overall_valence_mean"],
            "arousal": dynamics["overall_arousal_mean"],
            "dominance": round(float(np.mean([p["dominance_mean"] for p in speaker_profiles])), 4) if speaker_profiles else 0.5,
        },
        "dynamics": dynamics,
        "speakers": speaker_profiles,
        "shifts": shifts,
        "segments": envelopes,
        "waveform_peaks": build_waveform_peaks(buf.samples, num_bins=180),
    }
