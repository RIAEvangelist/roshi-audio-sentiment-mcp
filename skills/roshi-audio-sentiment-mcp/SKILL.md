---
name: roshi-audio-sentiment-mcp
description: 100% local voice emotion recognition, continuous Valence/Arousal/Dominance (VAD), prosody analysis, multi-speaker sentiment diarization, live mic/call streaming, and multimodal fusion with roshi-visual-sentiment-mcp (`https://roshi.audio-sentiment.local/`). Use when detecting emotion in a single voice or multiple speakers, tracking emotional shifts across calls/hearings/recordings, streaming live vocal affect, or fusing audio + visual sentiment.
---

# Roshi's Audio Sentiment MCP

100% local Speech Emotion Recognition (SER) and **multi-speaker sentiment diarization** MCP with a zero-Node 3-column Studio dashboard at `https://roshi.audio-sentiment.local/` (Port `8815`, `local_only` by default).

## Core Capabilities

1. **Hybrid 3-Tier Local Voice Emotion Engine**:
   - **Prosody DSP (Instant Baseline)**: Pitch `F0` contour/slope, RMS dB loudness, dynamic range, speech rate, pause ratio, jitter/shimmer, spectral brightness, and vocal cues (`raised_voice`, `whisper_soft`, `rapid_speech`, `hesitation_pauses`, `high_pitch_excitement`, `monotone_flat`, `laughter_burst_candidate`, `sigh_exhale_candidate`).
   - **Neural SER (Optional Local Weights)**: `emotion2vec/emotion2vec_plus_large` (8-class categorical), `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`, and `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (continuous Valence/Arousal/Dominance), VRAM-coordinated via `roshi-model-manager-mcp` (`https://roshi.models.local/`) & `roshi-environment-mcp` (`https://roshi.env.local/`).
   - **Acoustic-vs-Lexical Divergence**: Compares how something was *said* vs *what words* were spoken to flag possible sarcasm, masked frustration, or neutral words with high vocal intensity.
2. **Multi-Speaker Sentiment Diarization**:
   - Auto-bridges `roshi-transcription-mcp` (Nemotron-3 Diarization + contextual speaker names/roles) when installed, supports stereo/multi-channel stem splitting (e.g. FTR courtroom mics), and includes built-in standalone VAD + acoustic speaker clustering so multi-voice analysis works out of the box.
   - Outputs per-speaker emotional profiles, emotional shift markers, tension escalation arc, and emotional contagion correlation.
3. **Live Streaming & Multimodal Fusion (`roshi.sentiment.v1`)**:
   - Stream from local mic, Studio browser WebAudio mic, `roshi-google-meet-mcp`, or `roshi-emissary-mcp` via `live_sentiment_stream` / `POST /api/v1/live/ingest`, emitting SSE and coalesced Agent Board events (`sentiment.audio.update`, `sentiment.audio.shift`, `sentiment.audio.alert`).
   - Fuse seamlessly with sibling `roshi-visual-sentiment-mcp` (`https://roshi.visual-sentiment.local/`, Port `8814`) via `fuse_multimodal_sentiment` into `sentiment.multimodal.fused` with cross-modal congruence and masked-emotion detection.

## Quick Tool Recipes

- **Health & Engines**: `sentiment_doctor()` / `manage_engines(action="status")`
- **Analyze File / Multi-Voice Diarization**: `analyze_audio_sentiment(audio_path="...", diarization_mode="auto", engine_mode="hybrid", roster=["Speaker A", "Speaker B"])`
- **Bridge Sibling Recording**: `analyze_sibling_recording(sibling="transcription"|"ftr"|"recorder", item_id="...")`
- **Inspect Speakers & Shifts**: `get_speaker_emotional_profile(session_id="...")`, `detect_emotional_shifts(session_id="...")`
- **Real-Time Live Streaming (Mic, System Audio, Dual & Online Diarization)**: `live_sentiment_stream(action="devices")`, `live_sentiment_stream(action="start", source="mic"|"system"|"both"|"browser_mic"|"push", diarize_live=True, auto_fuse_visual=True)`, `live_sentiment_stream(action="latest")`, `live_sentiment_stream(action="rename_speaker", subject_id="speaker-1", subject_label="...")`, `live_sentiment_stream(action="stop")`
- **Multimodal Fusion**: `fuse_multimodal_sentiment(session_id="...")`
- **Export Reports**: `export_sentiment_report(session_id="...", output_format="markdown"|"json"|"csv"|"srt"|"vtt")`
- **Open Studio**: `open_dashboard()` (`https://roshi.audio-sentiment.local/`)

## Ecosystem Integration

- Canonical URL: `https://roshi.audio-sentiment.local/` (prefers `roshi-server-manager-mcp` at `https://roshi.servers.local/`, `auto_start=False`).
- First-class support across **Hermes**, **OpenClaw**, **goose**, **Cline**, **Continue**, **VS Code**, **Antigravity**, **Codex**, and **Claude Code** via stdio MCP, standalone CLI (`roshi-audio-sentiment-cli`), and localhost REST + SSE API.
