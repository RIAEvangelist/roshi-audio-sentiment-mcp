<!-- mcp-name: io.github.RIAEvangelist/roshi-audio-sentiment-mcp -->

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-audio-sentiment-mcp/">
    <img src="assets/roshi-audio-sentiment-mcp-header.png" alt="Roshi's Audio Sentiment MCP" width="100%" />
  </a>
</p>

<h1 align="center">Roshi's Audio Sentiment MCP</h1>
<p align="center">
  <strong>100% Local Voice Emotion Recognition, Continuous Valence/Arousal/Dominance (VAD), Prosody Analysis, Multi-Speaker Sentiment Diarization, Live Streaming &amp; Multimodal Fusion</strong>
</p>

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-audio-sentiment-mcp/">Documentation Site</a> ·
  <a href="https://riaevangelist.github.io/roshi-audio-sentiment-mcp/diarization.html">Sentiment Diarization</a> ·
  <a href="https://riaevangelist.github.io/roshi-audio-sentiment-mcp/tools.html">MCP Tools &amp; Schema</a> ·
  <a href="https://riaevangelist.github.io/roshi-audio-sentiment-mcp/setup.html">Install &amp; Hermes / Multi-AI Setup</a> ·
  <a href="https://github.com/RIAEvangelist/roshi-audio-sentiment-mcp">GitHub Repository</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.1.0-d4a853?style=flat-square" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-38bdf8?style=flat-square" alt="Python >= 3.10" />
  <img src="https://img.shields.io/badge/MCP-stdio%20%7C%20CLI%20%7C%20HTTP%2FSSE-08101c?style=flat-square" alt="MCP" />
  <img src="https://img.shields.io/badge/hosts-Hermes%20%7C%20Antigravity%20%7C%20Codex%20%7C%20Claude%20%7C%20OpenClaw%20%7C%20VS%20Code-d4a853?style=flat-square" alt="Multi-AI Hosts" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-38bdf8?style=flat-square" alt="Cross-Platform" />
  <img src="https://img.shields.io/badge/license-MIT-34d399?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  <strong>Available On:</strong>
  <a href="https://pypi.org/project/roshi-audio-sentiment-mcp/">PyPI</a> ·
  <a href="https://registry.modelcontextprotocol.io/">Official MCP Registry</a> ·
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-audio-sentiment-mcp">Glama Directory</a>
</p>

> **Local-First Hardware Guarantee:** Roshi's Audio Sentiment MCP is designed to be **installed and run 100% locally on your own machine, device, or private server** — never a cloud SaaS. Your voice recordings, speaker profiles, emotional timelines, and SHA-256 SQLite FTS5 vault stay strictly on hardware you control (`local_only` by default; optional Bearer-authenticated Intranet/LAN sharing is opt-in only).

---

## Why Roshi's Audio Sentiment MCP?

Detecting *what* someone said is only half the story. **Roshi's Audio Sentiment MCP** analyzes *how* one or multiple voices sound — separating speakers, tracking every turn's emotion and continuous **Valence / Arousal / Dominance (VAD)**, measuring acoustic prosody, detecting **acoustic-vs-lexical divergence** (sarcasm, masked frustration, forced politeness), and fusing seamlessly with sibling **Roshi's Visual Sentiment MCP** (`roshi.sentiment.v1`).

### Key Highlights

- **Multi-Speaker Sentiment Diarization**
  - **Auto-bridges `roshi-transcription-mcp`** (NVIDIA Nemotron-3 Diarization + contextual speaker names/roles) whenever installed or given a transcription job directory.
  - **Stereo & Multi-Channel Stem Mode** for call recordings (Left/Right) and multi-mic courtroom `.trm` stems (`roshi-ftr-mcp`) with overlap detection.
  - **Zero-Dependency Standalone Clustering**: Built-in VAD + 24-dim acoustic voiceprint (log-mel + pitch) clustering works immediately out of the box with only `numpy`.
  - Computes **per-speaker emotional profiles**, **emotional shift alerts**, **tension escalation arc**, and **emotional contagion correlation**.
- **Hybrid 3-Tier Local Voice Emotion Engine**
  - **Tier 1 — Prosody DSP (Instant, 0 VRAM)**: Pitch (`F0`) contour & slope, RMS loudness dB, dynamic range, speech rate, pause ratio, jitter/shimmer, spectral brightness, and vocal cues (`raised_voice`, `whisper_soft`, `rapid_speech`, `hesitation_pauses`, `high_pitch_excitement`, `monotone_flat`, `laughter_burst_candidate`, `sigh_exhale_candidate`).
  - **Tier 2 — Local Neural SER (Optional GPU/CPU)**: `emotion2vec/emotion2vec_plus_large` (8-class categorical), `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`, and `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (continuous MSP-Podcast VAD), coordinated via **Roshi's Model Manager** (`https://roshi.models.local/`) & **Roshi's Environment** (`https://roshi.env.local/`).
  - **Tier 3 — Acoustic vs. Lexical Divergence**: Compares vocal tone against transcript wording (built-in lexicon + optional local LLM nuance check) to surface sarcasm or masked tension.
- **Real-Time Live Streaming & Agent Board Pub/Sub**
  - Stream from local microphones (`sounddevice`), the Studio's built-in **Browser WebAudio Mic**, **Roshi's Google Meet MCP**, or **Roshi's Emissary MCP** via `POST /api/v1/live/ingest` and live SSE (`/api/v1/stream/events`).
  - Publishes coalesced `roshi.sentiment.v1` events to **Roshi's Agent Board** (`sentiment.audio.update`, `sentiment.audio.shift`, `sentiment.audio.alert`).
- **Multimodal Audio + Visual Fusion (`roshi.sentiment.v1`)**
  - Shares the exact canonical 8-class emotion taxonomy (`neutral`, `happy`, `sad`, `angry`, `fear`, `disgust`, `surprise`, `contempt`) and VAD ranges with sibling **Roshi's Visual Sentiment MCP** (`https://roshi.visual-sentiment.local/`, Port `8814`).
  - Computes confidence-weighted bimodal fusion, **cross-modal congruence**, and **masked-emotion flags** (e.g., smiling face + angry/stressed voice), emitting `sentiment.multimodal.fused`.
- **3-Column Sanctuary Studio (`https://roshi.audio-sentiment.local/`)**
  - Resizable & independently collapsible side panels, **Theater Mode (`T`)**, **Immersive Fullscreen (`F`)**, animated **Zen Mokugyo & Mallet loader**, click-to-seek waveform & speaker swimlanes, VAD circumplex radar, offline QR LAN sharing, and installable chromeless PWA Desktop App.
- **First-Class Multi-AI & Open-Source Host Support**
  - Works natively across **Hermes**, **OpenClaw**, **goose**, **Cline**, **Continue**, **VS Code / GitHub Copilot**, **Antigravity**, **Codex**, **Claude Code**, and custom CLI/HTTP/SSE pipelines on Windows, macOS, and Linux.

---

## Quick Start

### Windows (PowerShell)
```powershell
git clone https://github.com/RIAEvangelist/roshi-audio-sentiment-mcp.git
cd roshi-audio-sentiment-mcp
.\setup.ps1 -InstallPlugin
```

### macOS / Linux
```bash
git clone https://github.com/RIAEvangelist/roshi-audio-sentiment-mcp.git
cd roshi-audio-sentiment-mcp
./setup.sh --install-plugin
```

### Standalone CLI (Hermes, OpenClaw, Scripts, Terminal)
```bash
python bootstrap_mcp.py --cli doctor
python bootstrap_mcp.py --cli analyze path/to/recording.wav --diarization auto --engine hybrid
python bootstrap_mcp.py --cli export <session_id> --format markdown
python bootstrap_mcp.py --cli hosting open-dashboard
```

### Connect to Hermes / Claude / Codex / Antigravity / VS Code
Point any MCP host at `python bootstrap_mcp.py` (self-bootstrapping isolated venv in `~/.cache/roshi-audio-sentiment-mcp/venv`) or install as a plugin via **Roshi's Environment MCP** (`https://roshi.env.local/`).

---

## Storage, Privacy & Safety

- All runtime state, SQLite FTS5 vault (`sentiment_vault.db`), exports, and logs live outside source repositories in `%LOCALAPPDATA%\TWiN\Roshi-MCP\audio-sentiment\` (Windows), `~/Library/Application Support/TWiN/Roshi-MCP/audio-sentiment/` (macOS), or `${XDG_DATA_HOME:-~/.local/share}/TWiN/Roshi-MCP/audio-sentiment/` (Linux).
- Includes a CLI-lockable local privacy & PII redaction policy (`policy.py`) and bounded CPU/RAM guardrails (`balanced` <= 50% cores by default).
- Probabilistic emotion predictions always carry explicit confidence and engine provenance — designed for reflection, accessibility, communication analytics, and multimodal AI awareness, never clinical diagnosis or deception detection.

---

## License

MIT — see [LICENSE](LICENSE).
