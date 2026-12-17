"""Comprehensive test suite for Roshi's Audio Sentiment MCP (`roshi-audio-sentiment-mcp`)."""

from __future__ import annotations

import base64
import json
import math
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_sentiment_mcp import SENTIMENT_SCHEMA_VERSION
from audio_sentiment_mcp.diarizer import analyze_audio_file, detect_emotional_shifts_in_timeline
from audio_sentiment_mcp.engines import analyze_segment_affect, compute_acoustic_lexical_divergence
from audio_sentiment_mcp.fusion import fuse_envelopes
from audio_sentiment_mcp.hosting import AudioSentimentHTTPServer
from audio_sentiment_mcp.live_stream import LiveSentimentManager, OnlineSpeakerTracker, list_audio_devices
from audio_sentiment_mcp.policy import PolicyLockedError, PrivacyPolicy
from audio_sentiment_mcp.prosody import extract_prosody_features, predict_prosody_affect
from audio_sentiment_mcp.schema import CANONICAL_EMOTIONS, build_sentiment_envelope, normalize_emotion_scores
from audio_sentiment_mcp.vault import SentimentVault


def _synth_voice(
    dur_s: float,
    f0_hz: float,
    *,
    amp: float = 0.25,
    sr: int = 16000,
    vibrato_hz: float = 0.0,
    vibrato_depth: float = 0.0,
    noise: float = 0.01,
    mod_rate: float = 3.5,
) -> np.ndarray:
    t = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)
    inst_f = f0_hz + vibrato_depth * np.sin(2.0 * np.pi * vibrato_hz * t)
    phase = 2.0 * np.pi * np.cumsum(inst_f) / float(sr)
    # Rich harmonic voice-like wave + syllable amplitude modulation
    sig = (
        0.55 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase)
        + 0.14 * np.sin(3.0 * phase)
        + 0.06 * np.sin(4.0 * phase)
    )
    env = 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * mod_rate * t))
    rng = np.random.default_rng(42)
    out = amp * sig * env + noise * rng.standard_normal(len(t)).astype(np.float32)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def _write_wav(path: Path, samples: np.ndarray, *, sr: int = 16000, channels: int = 1) -> Path:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_schema_canonical_normalization():
    norm = normalize_emotion_scores({"开心/happy": 0.7, "生气/angry": 0.2, "calm": 0.1})
    assert set(norm.keys()) == set(CANONICAL_EMOTIONS)
    assert abs(sum(norm.values()) - 1.0) < 0.01
    assert norm["happy"] > norm["angry"] > norm["neutral"]

    env = build_sentiment_envelope(
        session_id="sess_test",
        subject_id="speaker-1",
        subject_label="Alex",
        emotions=norm,
        valence=0.65,
        arousal=0.58,
        dominance=0.62,
        confidence=0.84,
        start_ms=1000,
        end_ms=3500,
    )
    assert env["schema_version"] == SENTIMENT_SCHEMA_VERSION
    assert env["modality"] == "audio"
    assert env["affect"]["dominant_emotion"] == "happy"
    assert env["affect"]["sentiment_polarity"] == "positive"
    assert set(env["affect"]["derived_states"].keys()) == {"engaged", "focused", "stressed", "fatigued", "confused"}
    assert env["start_ms"] == 1000 and env["end_ms"] == 3500


def test_prosody_differentiates_quiet_calm_vs_loud_tense():
    calm = _synth_voice(2.0, f0_hz=125.0, amp=0.05, noise=0.003, mod_rate=2.0)
    loud_tense = _synth_voice(2.0, f0_hz=235.0, amp=0.72, vibrato_hz=9.0, vibrato_depth=35.0, noise=0.08, mod_rate=5.8)

    p_calm = extract_prosody_features(calm)
    p_loud = extract_prosody_features(loud_tense)
    assert p_loud["rms_db"] > p_calm["rms_db"] + 12.0
    assert p_loud["pitch_hz_mean"] > p_calm["pitch_hz_mean"] + 60.0
    assert "raised_voice" in p_loud["vocal_events"]

    a_calm = predict_prosody_affect(p_calm)
    a_loud = predict_prosody_affect(p_loud)
    assert a_loud["arousal"] > a_calm["arousal"] + 0.20


def test_acoustic_vs_lexical_divergence_flags_sarcasm():
    div = compute_acoustic_lexical_divergence(
        acoustic_valence=-0.52,
        acoustic_arousal=0.81,
        dominant_emotion="angry",
        text="Oh great, thanks so much, this is just wonderful and perfect.",
    )
    assert div["evaluated"] is True
    assert div["divergence_score"] > 0.55
    assert div["flag"] == "possible_sarcasm_or_masked_frustration"


def test_standalone_multi_speaker_sentiment_diarization(tmp_path: Path):
    sr = 16000
    gap = np.zeros(int(0.6 * sr), dtype=np.float32)
    spk1_a = _synth_voice(1.8, f0_hz=112.0, amp=0.14, mod_rate=2.4)
    spk2_a = _synth_voice(1.8, f0_hz=285.0, amp=0.62, vibrato_hz=6.0, vibrato_depth=28.0, noise=0.05, mod_rate=5.2)
    spk1_b = _synth_voice(1.8, f0_hz=116.0, amp=0.16, mod_rate=2.6)
    spk2_b = _synth_voice(1.8, f0_hz=290.0, amp=0.58, vibrato_hz=6.0, vibrato_depth=24.0, noise=0.05, mod_rate=5.0)
    full = np.concatenate([spk1_a, gap, spk2_a, gap, spk1_b, gap, spk2_b])
    wav_path = _write_wav(tmp_path / "two_speakers.wav", full, sr=sr)

    res = analyze_audio_file(
        wav_path,
        title="Two Speaker Test",
        engine_mode="prosody",
        diarization_mode="standalone",
        num_speakers=2,
        roster=["Jordan (Low)", "Taylor (High)"],
    )
    assert res["diarization_method"] == "standalone_acoustic_cluster"
    assert len(res["speakers"]) == 2
    assert len(res["segments"]) >= 4
    labels = {s["subject_label"] for s in res["speakers"]}
    assert "Jordan (Low)" in labels and "Taylor (High)" in labels
    assert len(res["waveform_peaks"]) > 20


def test_stereo_channel_diarization_with_overlap(tmp_path: Path):
    sr = 16000
    n = int(4.0 * sr)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    # Left talks 0.2s..2.6s, Right talks 1.6s..3.8s -> overlap between 1.6s..2.6s
    left[int(0.2 * sr) : int(2.6 * sr)] = _synth_voice(2.4, f0_hz=130.0, amp=0.30)
    right[int(1.6 * sr) : int(3.8 * sr)] = _synth_voice(2.2, f0_hz=240.0, amp=0.45)
    stereo = np.stack([left, right], axis=1).reshape(-1)
    wav_path = _write_wav(tmp_path / "stereo_call.wav", stereo, sr=sr, channels=2)

    res = analyze_audio_file(
        wav_path,
        engine_mode="prosody",
        diarization_mode="channels",
        roster=["Agent", "Caller"],
    )
    assert res["diarization_method"] == "multi_channel_stems"
    assert len(res["speakers"]) == 2
    assert any(seg["modality_signals"]["overlap_detected"] for seg in res["segments"])


def test_transcription_job_bridge_and_vault_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TWIN_ROSHI_HOME", str(tmp_path / "twin_home"))
    sr = 16000
    audio = np.concatenate([_synth_voice(1.5, 140.0, amp=0.12), _synth_voice(1.5, 250.0, amp=0.68, noise=0.07)])
    wav_path = _write_wav(tmp_path / "meeting.wav", audio, sr=sr)

    job_dir = tmp_path / "tx_job"
    job_dir.mkdir()
    (job_dir / "turns.json").write_text(
        json.dumps(
            [
                {"start": 0.0, "end": 1.5, "cluster_id": "SPK_0", "text": "Good morning everyone, glad to be here."},
                {"start": 1.5, "end": 3.0, "cluster_id": "SPK_1", "text": "Oh great, thanks so much for the awful delay!"},
            ]
        ),
        encoding="utf-8",
    )
    (job_dir / "speaker_map.json").write_text(
        json.dumps({"SPK_0": {"name": "Dr. Morgan"}, "SPK_1": {"name": "Sam Patel"}}),
        encoding="utf-8",
    )

    res = analyze_audio_file(wav_path, engine_mode="prosody", transcription_job_dir=job_dir)
    assert res["diarization_method"] == "roshi_transcription_mcp_job"
    assert {s["subject_label"] for s in res["speakers"]} == {"Dr. Morgan", "Sam Patel"}

    policy = PrivacyPolicy(tmp_path / "policy.json")
    vault = SentimentVault(vault_dir=tmp_path / "vault", policy=policy)
    saved = vault.save_session(res, notes="quarterly check-in")
    sid = saved["session_id"]

    hits = vault.search_sessions("Morgan")
    assert any(h["session_id"] == sid for h in hits)

    for fmt in ("markdown", "json", "csv", "srt", "vtt"):
        exp = vault.export_session(sid, output_format=fmt)
        assert Path(exp["output_path"]).is_file()
        assert exp["bytes"] > 40

    # Privacy policy lock enforcement
    policy.add_ignore("session_ids", sid)
    policy.lock(pin="1234")
    with pytest.raises(PolicyLockedError):
        policy.remove_ignore("session_ids", sid)
    with pytest.raises(PermissionError):
        vault.get_session(sid)
    policy.unlock(pin="1234")
    policy.remove_ignore("session_ids", sid)
    assert vault.get_session(sid) is not None


def test_live_stream_and_alert_rules(tmp_path: Path):
    vault = SentimentVault(vault_dir=tmp_path / "vault", policy=PrivacyPolicy(tmp_path / "policy.json"))
    vault.add_alert_rule(name="High Arousal Watch", min_arousal=0.35, min_confidence=0.30, cooldown_seconds=60, notify_agent_board=False)

    mgr = LiveSentimentManager(vault=vault)
    mgr.start(source="push", engine_mode="prosody", publish_agent_board=False)

    loud = _synth_voice(1.2, f0_hz=260.0, amp=0.75, vibrato_hz=7.0, vibrato_depth=30.0, noise=0.07, mod_rate=5.5)
    pcm_b64 = base64.b64encode((loud * 32767.0).astype(np.int16).tobytes()).decode("ascii")
    out = mgr.ingest_pcm16_b64(pcm_b64, subject_id="live-1", subject_label="Roshi")
    assert out["envelope"]["schema_version"] == SENTIMENT_SCHEMA_VERSION
    assert len(out["alerts"]) == 1

    stopped = mgr.stop(save_to_vault=True)
    assert stopped["events_captured"] == 1
    assert stopped["saved_session"] is not None


def test_multimodal_fusion_congruent_and_masked(tmp_path: Path):
    vault = SentimentVault(vault_dir=tmp_path / "vault", policy=PrivacyPolicy(tmp_path / "policy.json"))

    audio_angry = build_sentiment_envelope(
        session_id="s1",
        subject_id="speaker-1",
        subject_label="Alex",
        emotions={"angry": 0.78, "contempt": 0.12, "neutral": 0.10},
        valence=-0.65,
        arousal=0.84,
        dominance=0.74,
        confidence=0.86,
    )
    visual_smiling = build_sentiment_envelope(
        session_id="s1",
        subject_id="face-1",
        subject_label="Alex",
        modality="visual",
        source="roshi-visual-sentiment-mcp",
        emotions={"happy": 0.82, "neutral": 0.12, "surprise": 0.06},
        valence=0.72,
        arousal=0.52,
        dominance=0.60,
        confidence=0.88,
    )
    fused = fuse_envelopes(audio_angry, visual_smiling, publish_agent_board=False, vault=vault)
    assert fused["masked_emotion_flag"] == "smiling_face_tense_or_negative_voice"
    assert fused["congruence_score"] < 0.50
    assert fused["fused_envelope"]["modality"] == "multimodal"
    assert len(vault.list_fusions()) == 1


def test_http_studio_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TWIN_ROSHI_HOME", str(tmp_path / "twin_home"))
    srv = AudioSentimentHTTPServer(("127.0.0.1", 0), state_dir=tmp_path / "state")
    port = srv.server_address[1]
    import threading

    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/v1/health", timeout=3) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["schema_version"] == SENTIMENT_SCHEMA_VERSION

        with urllib.request.urlopen(f"{base}/", timeout=3) as r:
            html = r.read().decode("utf-8")
        assert "Roshi's Audio Sentiment Studio" in html
        assert "Real-Time Live Monitor" in html
        assert "Start Hardware Mic" in html
        assert "Start System Audio (Calls/Video)" in html
        assert "mokugyo.png" in html
        assert "Theater (T)" in html

        with urllib.request.urlopen(f"{base}/api/v1/live/devices", timeout=3) as r:
            devs = json.loads(r.read().decode("utf-8"))
        assert devs["status"] == "ok"
        assert "microphones" in devs and "system_loopbacks" in devs

        with urllib.request.urlopen(f"{base}/manifest.webmanifest", timeout=3) as r:
            mf = json.loads(r.read().decode("utf-8"))
        assert "Audio Sentiment" in mf["name"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_realtime_online_multi_speaker_diarization(tmp_path: Path):
    vault = SentimentVault(vault_dir=tmp_path / "vault", policy=PrivacyPolicy(tmp_path / "policy.json"))
    mgr = LiveSentimentManager(vault=vault)
    mgr.start(source="push", engine_mode="prosody", diarize_live=True, roster=["Alice", "Bob"], publish_agent_board=False)

    v1 = _synth_voice(1.2, f0_hz=115.0, amp=0.22, mod_rate=2.5)
    v2 = _synth_voice(1.2, f0_hz=280.0, amp=0.60, vibrato_hz=6.5, vibrato_depth=28.0, noise=0.05, mod_rate=5.0)
    r1 = mgr.ingest_float32(v1, auto_diarize=True)
    r2 = mgr.ingest_float32(v2, auto_diarize=True)
    assert r1["envelope"]["subject_id"] != r2["envelope"]["subject_id"]
    assert len(r2["live_speakers"]) == 2
    renamed = mgr.rename_live_speaker(r1["envelope"]["subject_id"], "Dr. Alice")
    assert any(s["subject_label"] == "Dr. Alice" for s in renamed["live_speakers"])
    mgr.stop(save_to_vault=False)
