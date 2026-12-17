"""Roshi's Audio Sentiment Studio — Zero-Node 3-Column Sanctuary Web Dashboard.

Implements:
  - Roshi midnight-navy (`#08101c`), metallic gold (`#d4a853`), sky-cyan (`#38bdf8`) theme
  - Resizable & independently collapsible left/right side panels (draggable splitters, double-click
    reset, `localStorage` persistence)
  - Theater Mode (`T`) & Immersive Fullscreen Mode (`F`, Fullscreen API + Escape restore)
  - Animated Zen Mokugyo & Mallet Loader (`/assets/mokugyo.png` + `/assets/mokugyo-mallet.png`)
  - Drag-and-drop / local path audio analysis + Live Browser Microphone streaming (WebAudio -> PCM16)
  - Multi-Speaker Sentiment Diarization Swimlanes + Click-to-Seek Waveform + VAD Circumplex Radar
  - Per-Speaker Emotional Profiles, Emotional Shifts, Acoustic-vs-Lexical Divergence flags
  - Multimodal Fusion Hub (`roshi-visual-sentiment-mcp` at `https://roshi.visual-sentiment.local/`)
  - Origin-guarded Local Desktop App / PWA Install popup + Local-Only / Intranet LAN Share QR modal
"""

from __future__ import annotations

from . import CANONICAL_URL, LOCAL_HOSTNAME, SERVICE_NAME, __version__


def render_audio_sentiment_studio_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{SERVICE_NAME} — Studio</title>
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" type="image/png" href="/assets/logo.png">
<meta name="theme-color" content="#08101c">
<style>
  :root {{
    --bg: #08101c;
    --bg2: #0d1729;
    --panel: #0f1b2e;
    --panel2: #14233b;
    --border: rgba(212, 168, 83, 0.22);
    --border-soft: rgba(148, 163, 184, 0.16);
    --gold: #d4a853;
    --gold-hi: #f0ca75;
    --cyan: #38bdf8;
    --text: #e8eef8;
    --muted: #93a4be;
    --ok: #34d399;
    --warn: #facc15;
    --danger: #f87171;
    --left-w: 300px;
    --right-w: 340px;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; height: 100%; width: 100%; overflow: hidden;
    background: radial-gradient(circle at 18% 0%, #12233d 0%, var(--bg) 55%);
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 13.5px;
  }}
  a {{ color: var(--cyan); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}

  /* Top Command Bar */
  .topbar {{
    height: 54px; display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; background: rgba(8, 16, 28, 0.94);
    border-bottom: 1px solid var(--border); gap: 10px; flex-shrink: 0;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; min-width: 0; }}
  .brand img {{ width: 32px; height: 32px; object-fit: contain; }}
  .brand-title {{ font-weight: 700; color: var(--gold-hi); font-size: 15px; white-space: nowrap; }}
  .brand-sub {{ font-size: 11px; color: var(--muted); white-space: nowrap; }}
  .top-actions {{ display: flex; align-items: center; gap: 7px; flex-wrap: nowrap; }}

  .btn {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border-soft);
    border-radius: 7px; padding: 6px 10px; font-size: 12px; cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px; transition: all 0.15s ease;
    white-space: nowrap;
  }}
  .btn:hover {{ border-color: var(--gold); color: var(--gold-hi); background: #192c4a; }}
  .btn.active {{ border-color: var(--cyan); color: var(--cyan); background: rgba(56, 189, 248, 0.12); }}
  .btn.primary {{
    background: linear-gradient(135deg, #c99a3f, #e8bf68); color: #08101c;
    border-color: transparent; font-weight: 700;
  }}
  .btn.primary:hover {{ filter: brightness(1.08); color: #08101c; }}
  .btn.live-on {{
    background: rgba(248, 113, 113, 0.18); border-color: var(--danger); color: #fecaca;
    animation: pulseLive 1.6s infinite;
  }}
  @keyframes pulseLive {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(248,113,113,0.45); }} 50% {{ box-shadow: 0 0 0 6px rgba(248,113,113,0); }} }}

  .badge {{
    padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid var(--border-soft); background: rgba(255,255,255,0.04);
  }}
  .badge.local {{ border-color: rgba(52,211,153,0.45); color: var(--ok); }}
  .badge.intranet {{ border-color: rgba(56,189,248,0.55); color: var(--cyan); }}

  /* 3-Column Resizable Shell */
  .shell {{
    display: flex; width: 100%; height: calc(100vh - 54px); overflow: hidden;
  }}
  .pane {{
    display: flex; flex-direction: column; height: 100%; overflow: hidden;
    background: rgba(15, 27, 46, 0.72);
  }}
  .pane-left {{ width: var(--left-w); min-width: 210px; max-width: 520px; border-right: 1px solid var(--border-soft); flex-shrink: 0; }}
  .pane-right {{ width: var(--right-w); min-width: 240px; max-width: 560px; border-left: 1px solid var(--border-soft); flex-shrink: 0; }}
  .pane-center {{ flex: 1; min-width: 320px; background: rgba(8, 16, 28, 0.45); }}
  .pane.collapsed {{ display: none !important; }}

  .splitter {{
    width: 5px; cursor: col-resize; background: transparent; flex-shrink: 0;
    transition: background 0.15s;
  }}
  .splitter:hover, .splitter.dragging {{ background: rgba(212, 168, 83, 0.55); }}
  .splitter.hidden {{ display: none !important; }}

  .pane-head {{
    padding: 10px 12px; border-bottom: 1px solid var(--border-soft);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-weight: 700; color: var(--gold); font-size: 12px; letter-spacing: 0.4px; text-transform: uppercase;
    flex-shrink: 0;
  }}
  .pane-scroll {{ flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 12px; }}

  .card {{
    background: var(--panel); border: 1px solid var(--border-soft); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 8px;
  }}
  .card-title {{ font-size: 12px; font-weight: 700; color: var(--gold-hi); display: flex; align-items: center; justify-content: space-between; }}

  input[type="text"], select {{
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border-soft);
    border-radius: 7px; padding: 7px 9px; font-size: 12.5px; outline: none;
  }}
  input[type="text"]:focus, select:focus {{ border-color: var(--cyan); }}

  /* Dropzone */
  .dropzone {{
    border: 1.5px dashed rgba(212, 168, 83, 0.45); border-radius: 9px; padding: 12px;
    text-align: center; cursor: pointer; background: rgba(212, 168, 83, 0.04);
    transition: all 0.15s; font-size: 12px; color: var(--muted);
  }}
  .dropzone:hover, .dropzone.dragover {{
    border-color: var(--cyan); background: rgba(56, 189, 248, 0.08); color: var(--text);
  }}

  /* Session list */
  .sess-item {{
    padding: 9px 10px; border-radius: 8px; border: 1px solid var(--border-soft);
    background: rgba(20, 35, 59, 0.55); cursor: pointer; transition: all 0.14s;
  }}
  .sess-item:hover {{ border-color: var(--gold); }}
  .sess-item.active {{ border-color: var(--cyan); background: rgba(56, 189, 248, 0.12); }}
  .sess-name {{ font-weight: 600; font-size: 13px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .sess-meta {{ font-size: 11px; color: var(--muted); margin-top: 3px; display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}

  /* Emotion pills */
  .emo-pill {{
    display: inline-flex; align-items: center; gap: 4px; padding: 2px 7px;
    border-radius: 999px; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.3px;
  }}
  .emo-neutral {{ background: rgba(148,163,184,0.18); color: #cbd5e1; }}
  .emo-happy {{ background: rgba(52,211,153,0.18); color: #6ee7b7; }}
  .emo-sad {{ background: rgba(96,165,250,0.2); color: #93c5fd; }}
  .emo-angry {{ background: rgba(248,113,113,0.22); color: #fca5a5; }}
  .emo-fear {{ background: rgba(192,132,252,0.22); color: #d8b4fe; }}
  .emo-disgust {{ background: rgba(163,230,53,0.2); color: #bef264; }}
  .emo-surprise {{ background: rgba(250,204,21,0.2); color: #fde047; }}
  .emo-contempt {{ background: rgba(251,146,60,0.22); color: #fdba74; }}

  /* KPI Grid */
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border-soft); border-radius: 9px; padding: 9px 11px;
  }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: var(--gold-hi); margin-top: 2px; }}

  /* Waveform & Swimlanes */
  .timeline-box {{
    background: #070e19; border: 1px solid var(--border-soft); border-radius: 9px; padding: 10px;
  }}
  canvas#waveCanvas {{ width: 100%; height: 96px; display: block; cursor: pointer; }}
  .swimlane {{ display: flex; align-items: center; gap: 8px; margin-top: 6px; }}
  .swim-lbl {{ width: 110px; font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex-shrink: 0; }}
  .swim-track {{ position: relative; flex: 1; height: 22px; background: rgba(255,255,255,0.04); border-radius: 5px; overflow: hidden; }}
  .swim-seg {{
    position: absolute; top: 2px; bottom: 2px; border-radius: 4px; cursor: pointer;
    opacity: 0.88; transition: opacity 0.12s, transform 0.12s;
  }}
  .swim-seg:hover {{ opacity: 1; transform: scaleY(1.1); z-index: 2; }}

  /* Emotion bars */
  .bar-row {{ display: flex; align-items: center; gap: 8px; font-size: 12px; }}
  .bar-lbl {{ width: 74px; text-transform: capitalize; color: var(--muted); }}
  .bar-track {{ flex: 1; height: 8px; background: rgba(255,255,255,0.06); border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; transition: width 0.25s ease; }}
  .bar-pct {{ width: 38px; text-align: right; font-variant-numeric: tabular-nums; color: var(--text); font-size: 11px; }}

  /* Turns feed */
  .turn-card {{
    background: rgba(20, 35, 59, 0.62); border: 1px solid var(--border-soft); border-radius: 9px;
    padding: 9px 11px; cursor: pointer; transition: border-color 0.14s;
  }}
  .turn-card:hover {{ border-color: var(--gold); }}
  .turn-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .turn-spk {{ font-weight: 700; color: var(--cyan); font-size: 12.5px; }}
  .turn-ts {{ font-family: ui-monospace, Consolas, monospace; font-size: 11px; color: var(--muted); }}
  .turn-meta {{ font-size: 11.5px; color: var(--muted); margin-top: 5px; display: flex; gap: 8px; flex-wrap: wrap; }}
  .turn-txt {{ margin-top: 6px; font-size: 12.5px; color: var(--text); border-left: 2px solid var(--gold); padding-left: 8px; }}
  .div-alert {{
    margin-top: 5px; font-size: 11.5px; color: #fde047; background: rgba(250, 204, 21, 0.1);
    border: 1px solid rgba(250, 204, 21, 0.3); border-radius: 6px; padding: 4px 8px;
  }}

  /* Zen Mokugyo & Mallet Loader */
  .mokugyo-overlay {{
    position: fixed; inset: 0; background: rgba(8, 16, 28, 0.82); backdrop-filter: blur(5px);
    display: none; align-items: center; justify-content: center; z-index: 999; flex-direction: column; gap: 14px;
  }}
  .mokugyo-overlay.show {{ display: flex; }}
  .mokugyo-stage {{ position: relative; width: 148px; height: 128px; display: flex; align-items: center; justify-content: center; }}
  .mokugyo-body {{
    width: 108px; height: auto; filter: drop-shadow(0 8px 22px rgba(212, 168, 83, 0.35));
    animation: mokugyoPulse 1.15s ease-in-out infinite;
  }}
  .mokugyo-mallet {{
    position: absolute; width: 78px; top: -6px; right: 2px; transform-origin: 85% 78%;
    animation: malletTap 1.15s ease-in-out infinite;
  }}
  .mokugyo-ring {{
    position: absolute; width: 96px; height: 96px; border-radius: 50%;
    border: 2px solid rgba(212, 168, 83, 0.55); animation: rippleOut 1.15s ease-out infinite;
    pointer-events: none;
  }}
  .mokugyo-ring.r2 {{ border-color: rgba(56, 189, 248, 0.45); animation-delay: 0.25s; }}
  @keyframes malletTap {{
    0%, 100% {{ transform: rotate(18deg); }}
    42% {{ transform: rotate(-16deg); }}
    52% {{ transform: rotate(-19deg); }}
  }}
  @keyframes mokugyoPulse {{
    0%, 40%, 100% {{ transform: scale(1); }}
    48% {{ transform: scale(1.045, 0.965); }}
  }}
  @keyframes rippleOut {{
    0% {{ transform: scale(0.7); opacity: 0.8; }}
    100% {{ transform: scale(1.65); opacity: 0; }}
  }}
  .mokugyo-text {{ font-size: 14px; color: var(--gold-hi); font-weight: 600; letter-spacing: 0.3px; }}

  /* Modal */
  .modal-bg {{
    position: fixed; inset: 0; background: rgba(5, 10, 20, 0.78); backdrop-filter: blur(4px);
    display: none; align-items: center; justify-content: center; z-index: 950;
  }}
  .modal-bg.show {{ display: flex; }}
  .modal {{
    width: 460px; max-width: 94vw; background: var(--panel); border: 1px solid var(--gold);
    border-radius: 13px; padding: 18px; display: flex; flex-direction: column; gap: 12px;
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.65);
  }}
  .exit-fs-pill {{
    position: fixed; top: 10px; right: 14px; z-index: 980; display: none;
  }}
  .exit-fs-pill.show {{ display: inline-flex; }}

  audio {{ width: 100%; height: 34px; margin-top: 8px; filter: invert(0.9) hue-rotate(180deg); }}
</style>
</head>
<body>

<div class="topbar" id="topbar">
  <div class="brand">
    <img src="/assets/logo.png" alt="Roshi Audio Sentiment Logo">
    <div>
      <div class="brand-title">Roshi's Audio Sentiment Studio</div>
      <div class="brand-sub">Voice Emotion Recognition · Multi-Speaker Sentiment Diarization · roshi.sentiment.v1 (v{__version__})</div>
    </div>
  </div>
  <div class="top-actions">
    <button class="btn" id="btnToggleLeft" title="Toggle Sessions Rail">[</button>
    <button class="btn" id="btnToggleRight" title="Toggle Inspector Rail">]</button>
    <button class="btn" id="btnTheater" title="Theater Mode (T)">Theater (T)</button>
    <button class="btn" id="btnFullscreen" title="Immersive Fullscreen (F)">Fullscreen (F)</button>
    <button class="btn" id="btnLiveMic">🎙 Live Mic</button>
    <span class="badge local" id="hostBadge">LOCAL ONLY</span>
    <button class="btn" id="btnShare">Share / LAN</button>
    <button class="btn primary" id="btnInstallApp" style="display:none;">Install App</button>
  </div>
</div>

<button class="btn primary exit-fs-pill" id="btnExitFs">Exit Fullscreen (Esc)</button>

<div class="shell" id="shell">
  <!-- LEFT RAIL: Vault & Upload -->
  <aside class="pane pane-left" id="leftPane">
    <div class="pane-head">
      <span>Audio Vault & Live</span>
      <button class="btn" style="padding:2px 7px;" onclick="loadSessions()">↻</button>
    </div>
    <div class="pane-scroll">
      <div class="card">
        <div class="card-title"><span>Analyze Audio / Video</span><span style="font-size:11px;color:var(--muted);">Multi-Voice</span></div>
        <div class="dropzone" id="dropzone">
          Drop WAV / MP3 / M4A / MP4 here<br><strong>or click to browse</strong>
          <input type="file" id="fileInput" accept="audio/*,video/*" style="display:none;">
        </div>
        <input type="text" id="localPathInput" placeholder="Or paste local file path (e.g. C:\\audio\\call.wav)">
        <div style="display:flex;gap:6px;">
          <select id="diarMode">
            <option value="auto">Diarization: Auto</option>
            <option value="standalone">Standalone Acoustic</option>
            <option value="channels">Stereo / Multi-Channel</option>
            <option value="transcription_bridge">Transcription MCP (Nemotron-3)</option>
          </select>
          <select id="engineMode">
            <option value="hybrid">Engine: Hybrid</option>
            <option value="prosody">Prosody DSP</option>
            <option value="neural">Neural SER</option>
          </select>
        </div>
        <button class="btn primary" onclick="analyzePathInput()">Analyze Sentiment Diarization</button>
      </div>

      <div class="card" style="flex:1;min-height:180px;">
        <div class="card-title"><span>Vault Sessions</span><span id="sessCount" style="color:var(--muted);">0</span></div>
        <input type="text" id="searchInput" placeholder="FTS5 search speakers, emotion, words..." oninput="searchSessions()">
        <div id="sessionList" style="display:flex;flex-direction:column;gap:7px;margin-top:4px;"></div>
      </div>
    </div>
  </aside>

  <div class="splitter" id="leftSplitter" title="Drag to resize · Double-click to reset"></div>

  <!-- CENTER WORKSPACE -->
  <main class="pane pane-center" id="centerPane">
    <div class="pane-head">
      <span id="activeTitle">Sanctuary Sentiment Workspace</span>
      <div style="display:flex;gap:6px;" id="exportBtns"></div>
    </div>
    <div class="pane-scroll" id="centerScroll">
      <!-- Live Meter Banner (shown when live active) -->
      <div class="card" id="liveCard" style="display:none;border-color:rgba(56,189,248,0.5);">
        <div class="card-title">
          <span>🎙 Live Voice Sentiment Stream</span>
          <span id="liveEmoBadge" class="emo-pill emo-neutral">NEUTRAL</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center;">
          <div id="liveBars"></div>
          <div style="text-align:center;">
            <svg id="liveRadar" width="190" height="190" viewBox="-100 -100 200 200"></svg>
            <div id="liveVadText" style="font-size:11.5px;color:var(--muted);margin-top:4px;">V: 0.00 · A: 0.00 · D: 0.50</div>
          </div>
        </div>
      </div>

      <!-- KPIs -->
      <div class="kpi-grid" id="kpiGrid">
        <div class="kpi"><div class="kpi-lbl">Dominant Emotion</div><div class="kpi-val" id="kpiEmo">—</div></div>
        <div class="kpi"><div class="kpi-lbl">Valence / Arousal</div><div class="kpi-val" id="kpiVad">—</div></div>
        <div class="kpi"><div class="kpi-lbl">Speakers / Turns</div><div class="kpi-val" id="kpiSpk">—</div></div>
        <div class="kpi"><div class="kpi-lbl">Tension / Shifts</div><div class="kpi-val" id="kpiShift">—</div></div>
      </div>

      <!-- Waveform + Diarization Swimlanes -->
      <div class="timeline-box">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <strong style="color:var(--gold-hi);font-size:12px;">MULTI-SPEAKER SENTIMENT DIARIZATION TIMELINE</strong>
          <span id="metaLine" style="font-size:11px;color:var(--muted);">Select or drop an audio file to inspect voice emotions</span>
        </div>
        <canvas id="waveCanvas" width="900" height="96"></canvas>
        <div id="swimlanes"></div>
        <audio id="audioPlayer" controls style="display:none;"></audio>
      </div>

      <!-- Emotion Distribution + VAD Circumplex -->
      <div style="display:grid;grid-template-columns:1.25fr 1fr;gap:12px;">
        <div class="card">
          <div class="card-title"><span>8-Class Canonical Emotion Mix (roshi.sentiment.v1)</span></div>
          <div id="emotionBars" style="display:flex;flex-direction:column;gap:6px;"></div>
        </div>
        <div class="card" style="align-items:center;">
          <div class="card-title" style="width:100%;"><span>Valence–Arousal Affect Map</span><span style="font-size:11px;color:var(--muted);">VAD</span></div>
          <svg id="vadSvg" width="210" height="190" viewBox="-105 -95 210 190"></svg>
        </div>
      </div>

      <!-- Diarized Turns -->
      <div class="card">
        <div class="card-title"><span>Diarized Voice Turns & Prosodic Cues</span><span id="turnCountLbl" style="color:var(--muted);">0 turns</span></div>
        <div id="turnsList" style="display:flex;flex-direction:column;gap:8px;"></div>
      </div>
    </div>
  </main>

  <div class="splitter" id="rightSplitter" title="Drag to resize · Double-click to reset"></div>

  <!-- RIGHT INSPECTOR RAIL -->
  <aside class="pane pane-right" id="rightPane">
    <div class="pane-head">
      <span>Speakers · Fusion · Ecosystem</span>
    </div>
    <div class="pane-scroll">
      <div class="card">
        <div class="card-title"><span>Per-Speaker Emotional Profiles</span></div>
        <div id="speakersPanel" style="display:flex;flex-direction:column;gap:8px;font-size:12px;color:var(--muted);">No session selected.</div>
      </div>

      <div class="card">
        <div class="card-title"><span>Emotional Shifts & Escalations</span></div>
        <div id="shiftsPanel" style="display:flex;flex-direction:column;gap:6px;font-size:12px;color:var(--muted);">None detected.</div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Multimodal Fusion Hub</span>
          <button class="btn" style="padding:3px 8px;" onclick="triggerMultimodalFuse()">Fuse Now</button>
        </div>
        <div id="fusionPanel" style="font-size:12px;color:var(--muted);">
          Ready to fuse audio affect with sibling <a href="https://roshi.visual-sentiment.local/" target="_blank">Roshi Visual Sentiment MCP</a> (<code>roshi.sentiment.v1</code>).
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>SER Engines & Sibling Bridges</span></div>
        <div id="ecosystemPanel" style="font-size:12px;color:var(--muted);">Loading ecosystem status...</div>
      </div>
    </div>
  </aside>
</div>

<!-- Animated Zen Mokugyo Loader -->
<div class="mokugyo-overlay" id="mokugyoLoader">
  <div class="mokugyo-stage">
    <div class="mokugyo-ring"></div>
    <div class="mokugyo-ring r2"></div>
    <img class="mokugyo-body" src="/assets/mokugyo.png" alt="Zen Mokugyo">
    <img class="mokugyo-mallet" src="/assets/mokugyo-mallet.png" alt="Mallet">
  </div>
  <div class="mokugyo-text" id="mokugyoText">Analyzing voice prosody & sentiment diarization...</div>
</div>

<!-- LAN Share / Hosting Modal -->
<div class="modal-bg" id="shareModal">
  <div class="modal">
    <div class="card-title"><span style="font-size:14px;">Hosting & Intranet (LAN) Sharing</span><button class="btn" onclick="closeModal('shareModal')">✕</button></div>
    <div id="shareBody" style="font-size:12.5px;color:var(--muted);">Loading hosting status...</div>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button class="btn" onclick="toggleIntranet('local_only')">Local Only</button>
      <button class="btn primary" onclick="toggleIntranet('intranet')">Enable Intranet (LAN)</button>
    </div>
  </div>
</div>

<!-- Origin-Guarded Desktop App Install Popup -->
<div class="modal-bg" id="installModal">
  <div class="modal">
    <div style="display:flex;align-items:center;gap:12px;">
      <img src="/assets/logo.png" width="44" height="44" alt="Logo">
      <div>
        <div style="font-weight:700;color:var(--gold-hi);font-size:15px;">Install Roshi's Audio Sentiment Studio</div>
        <div style="font-size:12px;color:var(--muted);">Launch as a standalone chromeless local desktop app on <code>{CANONICAL_URL}</code></div>
      </div>
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button class="btn" onclick="dismissInstall()">Not now</button>
      <button class="btn primary" onclick="installDesktopApp()">Install Local Desktop App</button>
    </div>
  </div>
</div>

<script>
const EMO_COLORS = {{
  neutral: '#94a3b8', happy: '#34d399', sad: '#60a5fa', angry: '#f87171',
  fear: '#c084fc', disgust: '#a3e635', surprise: '#facc15', contempt: '#fb923c'
}};
const CANON_EMOS = ['neutral','happy','sad','angry','fear','disgust','surprise','contempt'];
let activeSession = null;
let liveStream = null, audioCtx = null, scriptNode = null, livePcmBuf = [], liveActive = false;
let deferredPrompt = null;
let preTheaterState = null;

function showLoader(msg) {{
  document.getElementById('mokugyoText').textContent = msg || 'Analyzing voice emotions...';
  document.getElementById('mokugyoLoader').classList.add('show');
}}
function hideLoader() {{ document.getElementById('mokugyoLoader').classList.remove('show'); }}
function closeModal(id) {{ document.getElementById(id).classList.remove('show'); }}

// Resizable + Collapsible Sidebars & Theater / Fullscreen
const leftPane = document.getElementById('leftPane');
const rightPane = document.getElementById('rightPane');
const leftSpl = document.getElementById('leftSplitter');
const rightSpl = document.getElementById('rightSplitter');

function applyLayoutPrefs() {{
  const lw = localStorage.getItem('ras_left_w');
  const rw = localStorage.getItem('ras_right_w');
  if (lw) document.documentElement.style.setProperty('--left-w', lw + 'px');
  if (rw) document.documentElement.style.setProperty('--right-w', rw + 'px');
  setCollapsed('left', localStorage.getItem('ras_left_c') === '1');
  setCollapsed('right', localStorage.getItem('ras_right_c') === '1');
}}
function setCollapsed(side, isCol) {{
  const p = side === 'left' ? leftPane : rightPane;
  const s = side === 'left' ? leftSpl : rightSpl;
  const btn = document.getElementById(side === 'left' ? 'btnToggleLeft' : 'btnToggleRight');
  p.classList.toggle('collapsed', isCol);
  s.classList.toggle('hidden', isCol);
  btn.classList.toggle('active', !isCol);
  localStorage.setItem('ras_' + side + '_c', isCol ? '1' : '0');
}}
document.getElementById('btnToggleLeft').onclick = () => setCollapsed('left', !leftPane.classList.contains('collapsed'));
document.getElementById('btnToggleRight').onclick = () => setCollapsed('right', !rightPane.classList.contains('collapsed'));

function wireSplitter(spl, side, defW) {{
  let dragging = false;
  spl.addEventListener('mousedown', (e) => {{ dragging = true; spl.classList.add('dragging'); e.preventDefault(); }});
  spl.addEventListener('dblclick', () => {{
    document.documentElement.style.setProperty('--' + side + '-w', defW + 'px');
    localStorage.setItem('ras_' + side + '_w', String(defW));
  }});
  window.addEventListener('mousemove', (e) => {{
    if (!dragging) return;
    const w = side === 'left' ? Math.max(210, Math.min(520, e.clientX)) : Math.max(240, Math.min(560, window.innerWidth - e.clientX));
    document.documentElement.style.setProperty('--' + side + '-w', w + 'px');
    localStorage.setItem('ras_' + side + '_w', String(w));
  }});
  window.addEventListener('mouseup', () => {{ if (dragging) {{ dragging = false; spl.classList.remove('dragging'); }} }});
}}
wireSplitter(leftSpl, 'left', 300);
wireSplitter(rightSpl, 'right', 340);

function toggleTheater(forceOn) {{
  const isNowTheater = forceOn !== undefined ? forceOn : !(leftPane.classList.contains('collapsed') && rightPane.classList.contains('collapsed'));
  if (isNowTheater) {{
    preTheaterState = {{ l: leftPane.classList.contains('collapsed'), r: rightPane.classList.contains('collapsed') }};
    setCollapsed('left', true); setCollapsed('right', true);
    document.getElementById('btnTheater').classList.add('active');
  }} else {{
    setCollapsed('left', preTheaterState ? preTheaterState.l : false);
    setCollapsed('right', preTheaterState ? preTheaterState.r : false);
    document.getElementById('btnTheater').classList.remove('active');
  }}
}}
document.getElementById('btnTheater').onclick = () => toggleTheater();

async function toggleFullscreen() {{
  if (!document.fullscreenElement) {{
    toggleTheater(true);
    try {{ await document.documentElement.requestFullscreen(); }} catch (e) {{}}
  }} else {{
    try {{ await document.exitFullscreen(); }} catch (e) {{}}
  }}
}}
document.getElementById('btnFullscreen').onclick = toggleFullscreen;
document.getElementById('btnExitFs').onclick = () => {{ if (document.fullscreenElement) document.exitFullscreen(); }};
document.addEventListener('fullscreenchange', () => {{
  const inFs = !!document.fullscreenElement;
  document.getElementById('btnExitFs').classList.toggle('show', inFs);
  document.getElementById('btnFullscreen').classList.toggle('active', inFs);
  if (!inFs && preTheaterState) toggleTheater(false);
}});
document.addEventListener('keydown', (e) => {{
  const tag = (e.target && e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 't' || e.key === 'T') toggleTheater();
  if (e.key === 'f' || e.key === 'F') toggleFullscreen();
}});

// Vault & Analysis
async function loadSessions() {{
  const r = await fetch('/api/v1/sessions');
  const d = await r.json();
  renderSessionList(d.sessions || []);
  if (!activeSession && d.sessions && d.sessions.length) selectSession(d.sessions[0].session_id);
}}
async function searchSessions() {{
  const q = document.getElementById('searchInput').value.trim();
  const r = await fetch(q ? '/api/v1/search?q=' + encodeURIComponent(q) : '/api/v1/sessions');
  const d = await r.json();
  renderSessionList(d.results || d.sessions || []);
}}
function renderSessionList(items) {{
  document.getElementById('sessCount').textContent = items.length;
  const el = document.getElementById('sessionList');
  if (!items.length) {{
    el.innerHTML = '<div style="color:var(--muted);font-size:12px;">No analyzed audio sessions yet. Drop an audio file above or start Live Mic!</div>';
    return;
  }}
  el.innerHTML = items.map(s => `
    <div class="sess-item ${{activeSession && activeSession.session_id === s.session_id ? 'active' : ''}}" onclick="selectSession('${{s.session_id}}')">
      <div class="sess-name">${{escapeHtml(s.title)}}</div>
      <div class="sess-meta">
        <span class="emo-pill emo-${{s.dominant_emotion}}">${{s.dominant_emotion}}</span>
        <span>${{s.speaker_count}} spk · ${{s.duration_seconds}}s</span>
      </div>
    </div>`).join('');
}}
function escapeHtml(t) {{
  return String(t || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

async function selectSession(sid) {{
  const r = await fetch('/api/v1/sessions/' + encodeURIComponent(sid));
  const d = await r.json();
  if (!d.session) return;
  activeSession = d.session;
  renderActiveSession(activeSession);
  loadSessions();
}}

function renderActiveSession(s) {{
  document.getElementById('activeTitle').textContent = s.title + ' — ' + s.session_id;
  document.getElementById('exportBtns').innerHTML = ['markdown','json','csv','srt'].map(fmt =>
    `<a class="btn" href="/api/v1/export/${{encodeURIComponent(s.session_id)}}/${{fmt}}" target="_blank">⬇ ${{fmt.toUpperCase()}}</a>`
  ).join('');

  const ov = s.overall_affect || {{}};
  const dyn = s.dynamics || {{}};
  document.getElementById('kpiEmo').innerHTML = `<span class="emo-pill emo-${{ov.dominant_emotion || 'neutral'}}" style="font-size:13px;">${{(ov.dominant_emotion || 'neutral').toUpperCase()}}</span>`;
  document.getElementById('kpiVad').textContent = `${{Number(ov.valence||0).toFixed(2)}} / ${{Number(ov.arousal||0).toFixed(2)}}`;
  document.getElementById('kpiSpk').textContent = `${{s.speaker_count}} / ${{s.turn_count}}`;
  document.getElementById('kpiShift').textContent = `${{dyn.tension_direction || 'steady'}} (${{s.shift_count}})`;
  document.getElementById('metaLine').textContent = `${{s.duration_seconds}}s · ${{s.diarization_method}} · engines: ${{(s.engines_used||[]).join(', ')}}`;

  // Audio player
  const player = document.getElementById('audioPlayer');
  if (s.source_path) {{
    player.src = '/api/v1/vault/audio/' + encodeURIComponent(s.session_id);
    player.style.display = 'block';
  }} else {{
    player.style.display = 'none';
  }}

  drawWaveform(s.waveform_peaks || [], s.segments || [], s.duration_seconds || 1);
  renderSwimlanes(s.speakers || [], s.segments || [], s.duration_seconds || 1);
  renderEmotionBars('emotionBars', ov.emotions || {{}});
  drawVadMap('vadSvg', s.segments || []);
  renderTurns(s.segments || []);
  renderSpeakers(s.speakers || [], dyn);
  renderShifts(s.shifts || []);
}}

function drawWaveform(peaks, segments, durSec) {{
  const c = document.getElementById('waveCanvas');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  // Subtle segment emotion backdrop
  const durMs = Math.max(1000, durSec * 1000);
  segments.forEach(seg => {{
    const x0 = ((seg.start_ms || 0) / durMs) * W;
    const x1 = ((seg.end_ms || 0) / durMs) * W;
    const col = EMO_COLORS[(seg.affect||{{}}).dominant_emotion] || '#94a3b8';
    ctx.fillStyle = col + '26';
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), H);
  }});
  if (!peaks.length) return;
  const barW = W / peaks.length;
  peaks.forEach((pk, i) => {{
    const bh = Math.max(3, pk * (H - 12));
    const grad = ctx.createLinearGradient(0, (H - bh)/2, 0, (H + bh)/2);
    grad.addColorStop(0, '#38bdf8');
    grad.addColorStop(0.5, '#d4a853');
    grad.addColorStop(1, '#38bdf8');
    ctx.fillStyle = grad;
    ctx.fillRect(i * barW, (H - bh)/2, Math.max(1.5, barW - 1), bh);
  }});
  c.onclick = (ev) => {{
    const rect = c.getBoundingClientRect();
    const frac = (ev.clientX - rect.left) / rect.width;
    const pl = document.getElementById('audioPlayer');
    if (pl && pl.duration) {{ pl.currentTime = frac * pl.duration; pl.play().catch(()=>{{}}); }}
  }};
}}

function renderSwimlanes(speakers, segments, durSec) {{
  const durMs = Math.max(1000, durSec * 1000);
  const el = document.getElementById('swimlanes');
  el.innerHTML = speakers.map(sp => {{
    const mySegs = segments.filter(sg => sg.subject_id === sp.subject_id);
    const blocks = mySegs.map(sg => {{
      const l = ((sg.start_ms || 0) / durMs) * 100;
      const w = Math.max(0.8, (((sg.end_ms || 0) - (sg.start_ms || 0)) / durMs) * 100);
      const emo = (sg.affect||{{}}).dominant_emotion || 'neutral';
      const col = EMO_COLORS[emo] || '#94a3b8';
      return `<div class="swim-seg" style="left:${{l}}%;width:${{w}}%;background:${{col}};" title="${{escapeHtml(sp.subject_label)}} · ${{emo}} (V:${{sg.affect.valence}} A:${{sg.affect.arousal}})" onclick="seekToMs(${{sg.start_ms||0}})"></div>`;
    }}).join('');
    return `<div class="swimlane"><div class="swim-lbl" title="${{escapeHtml(sp.subject_label)}}">${{escapeHtml(sp.subject_label)}}</div><div class="swim-track">${{blocks}}</div></div>`;
  }}).join('');
}}
function seekToMs(ms) {{
  const pl = document.getElementById('audioPlayer');
  if (pl && pl.src) {{ pl.currentTime = ms / 1000; pl.play().catch(()=>{{}}); }}
}}

function renderEmotionBars(targetId, emos) {{
  document.getElementById(targetId).innerHTML = CANON_EMOS.map(e => {{
    const v = Math.round((Number(emos[e] || 0)) * 100);
    return `<div class="bar-row"><span class="bar-lbl">${{e}}</span><div class="bar-track"><div class="bar-fill" style="width:${{v}}%;background:${{EMO_COLORS[e]}};"></div></div><span class="bar-pct">${{v}}%</span></div>`;
  }}).join('');
}}

function drawVadMap(svgId, segments) {{
  const svg = document.getElementById(svgId);
  let h = `
    <rect x="-90" y="-80" width="180" height="160" rx="8" fill="#070e19" stroke="rgba(212,168,83,0.28)"/>
    <line x1="-90" y1="0" x2="90" y2="0" stroke="rgba(148,163,184,0.25)" stroke-dasharray="3,3"/>
    <line x1="0" y1="-80" x2="0" y2="80" stroke="rgba(148,163,184,0.25)" stroke-dasharray="3,3"/>
    <text x="-85" y="-66" fill="#f87171" font-size="8">Angry/Fear</text>
    <text x="36" y="-66" fill="#34d399" font-size="8">Excited/Joy</text>
    <text x="-85" y="74" fill="#60a5fa" font-size="8">Sad/Fatigued</text>
    <text x="40" y="74" fill="#94a3b8" font-size="8">Calm/Warm</text>`;
  segments.slice(-80).forEach((seg, idx) => {{
    const aff = seg.affect || {{}};
    const x = Math.max(-84, Math.min(84, (Number(aff.valence || 0)) * 82));
    const y = Math.max(-74, Math.min(74, (0.5 - Number(aff.arousal || 0.5)) * 148));
    const col = EMO_COLORS[aff.dominant_emotion] || '#38bdf8';
    const r = idx === segments.length - 1 ? 5.5 : 3.5;
    h += `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{r}}" fill="${{col}}" fill-opacity="0.82"/>`;
  }});
  svg.innerHTML = h;
}}

function renderTurns(segments) {{
  document.getElementById('turnCountLbl').textContent = segments.length + ' turns';
  document.getElementById('turnsList').innerHTML = segments.map(sg => {{
    const aff = sg.affect || {{}};
    const ms = sg.modality_signals || {{}};
    const pr = ms.prosody || {{}};
    const div = ms.divergence || {{}};
    const cues = (pr.vocal_events || []).map(c => `<span class="badge">${{c}}</span>`).join('');
    return `
      <div class="turn-card" onclick="seekToMs(${{sg.start_ms || 0}})">
        <div class="turn-head">
          <div><span class="turn-spk">${{escapeHtml(sg.subject_label || sg.subject_id)}}</span> <span class="turn-ts">${{ms.start_display || ''}} – ${{ms.end_display || ''}}</span></div>
          <span class="emo-pill emo-${{aff.dominant_emotion}}">${{aff.dominant_emotion}} (${{Math.round((aff.confidence||0)*100)}}%)</span>
        </div>
        <div class="turn-meta">
          <span>V: <strong>${{Number(aff.valence||0).toFixed(2)}}</strong></span>
          <span>A: <strong>${{Number(aff.arousal||0).toFixed(2)}}</strong></span>
          <span>D: <strong>${{Number(aff.dominance||0.5).toFixed(2)}}</strong></span>
          <span>F0: ${{pr.pitch_hz_mean || 0}} Hz</span>
          <span>${{pr.rms_db || -90}} dB</span>
          <span>${{pr.speech_rate_sps || 0}} syl/s</span>
          ${{cues}}
        </div>
        ${{ms.transcript_snippet ? `<div class="turn-txt">${{escapeHtml(ms.transcript_snippet)}}</div>` : ''}}
        ${{div.flag ? `<div class="div-alert">⚠ Acoustic vs Words Divergence (${{div.flag}}): ${{escapeHtml(div.explanation)}}</div>` : ''}}
      </div>`;
  }}).join('');
}}

function renderSpeakers(speakers, dyn) {{
  const el = document.getElementById('speakersPanel');
  if (!speakers.length) {{ el.textContent = 'No speaker profiles.'; return; }}
  el.innerHTML = speakers.map(sp => `
    <div style="padding:8px;border-radius:8px;border:1px solid var(--border-soft);background:rgba(20,35,59,0.5);">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="color:var(--text);">${{escapeHtml(sp.subject_label)}}</strong>
        <span class="emo-pill emo-${{sp.dominant_emotion}}">${{sp.dominant_emotion}}</span>
      </div>
      <div style="font-size:11.5px;color:var(--muted);margin-top:4px;">
        ${{sp.turn_count}} turns · ${{sp.talk_seconds}}s · V:${{sp.valence_mean}} (trend ${{sp.valence_trend >= 0 ? '+' : ''}}${{sp.valence_trend}}) · Stress:${{sp.stress_mean}}
      </div>
    </div>`).join('') + `<div style="font-size:11.5px;color:var(--gold);margin-top:4px;">Contagion corr: ${{dyn.emotional_contagion_corr || 0}} · Polarity gap: ${{dyn.speaker_valence_gap || 0}}</div>`;
}}

function renderShifts(shifts) {{
  const el = document.getElementById('shiftsPanel');
  if (!shifts.length) {{ el.textContent = 'No sharp emotional shifts detected.'; return; }}
  el.innerHTML = shifts.map(sh => `
    <div style="padding:7px;border-radius:7px;border:1px solid rgba(248,113,113,0.3);background:rgba(248,113,113,0.08);cursor:pointer;" onclick="seekToMs(${{sh.start_ms||0}})">
      <strong style="color:#fca5a5;">${{sh.timestamp_display}}</strong> · ${{escapeHtml(sh.summary)}}
    </div>`).join('');
}}

// Drag & drop + Local path analysis
const dz = document.getElementById('dropzone');
const fi = document.getElementById('fileInput');
dz.onclick = () => fi.click();
dz.ondragover = (e) => {{ e.preventDefault(); dz.classList.add('dragover'); }};
dz.ondragleave = () => dz.classList.remove('dragover');
dz.ondrop = (e) => {{ e.preventDefault(); dz.classList.remove('dragover'); if (e.dataTransfer.files[0]) uploadAndAnalyze(e.dataTransfer.files[0]); }};
fi.onchange = () => {{ if (fi.files[0]) uploadAndAnalyze(fi.files[0]); }};

async function uploadAndAnalyze(file) {{
  showLoader('Uploading & running sentiment diarization on ' + file.name + '...');
  try {{
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
    const r = await fetch('/api/v1/analyze', {{
      method: 'POST', headers: {{'Content-Type':'application/json'}},
      body: JSON.stringify({{
        audio_b64: btoa(bin), filename: file.name, title: file.name.replace(/\\.[^.]+$/, ''),
        diarization_mode: document.getElementById('diarMode').value,
        engine_mode: document.getElementById('engineMode').value
      }})
    }});
    const d = await r.json();
    if (d.session) {{ activeSession = d.session; renderActiveSession(activeSession); loadSessions(); }}
    else alert(d.error || 'Analysis failed');
  }} finally {{ hideLoader(); }}
}}

async function analyzePathInput() {{
  const p = document.getElementById('localPathInput').value.trim();
  if (!p) return;
  showLoader('Analyzing voice sentiment & diarizing speakers...');
  try {{
    const r = await fetch('/api/v1/analyze', {{
      method: 'POST', headers: {{'Content-Type':'application/json'}},
      body: JSON.stringify({{
        audio_path: p,
        diarization_mode: document.getElementById('diarMode').value,
        engine_mode: document.getElementById('engineMode').value
      }})
    }});
    const d = await r.json();
    if (d.session) {{ activeSession = d.session; renderActiveSession(activeSession); loadSessions(); }}
    else alert(d.error || 'Analysis failed');
  }} finally {{ hideLoader(); }}
}}

// Live Browser Microphone -> /api/v1/live/ingest + SSE
document.getElementById('btnLiveMic').onclick = async () => {{
  if (liveActive) {{
    liveActive = false;
    document.getElementById('btnLiveMic').classList.remove('live-on');
    document.getElementById('btnLiveMic').textContent = '🎙 Live Mic';
    if (scriptNode) scriptNode.disconnect();
    if (audioCtx) audioCtx.close();
    if (liveStream) liveStream.getTracks().forEach(t => t.stop());
    await fetch('/api/v1/live/stop', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify({{save_to_vault:true}})}});
    loadSessions();
    return;
  }}
  try {{
    liveStream = await navigator.mediaDevices.getUserMedia({{audio: true}});
    await fetch('/api/v1/live/start', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify({{source:'browser_mic', engine_mode: document.getElementById('engineMode').value}})}});
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({{sampleRate: 16000}});
    const src = audioCtx.createMediaStreamSource(liveStream);
    scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
    livePcmBuf = [];
    let samplesAcc = 0;
    scriptNode.onaudioprocess = (ev) => {{
      if (!liveActive) return;
      const ch = ev.inputBuffer.getChannelData(0);
      livePcmBuf.push(new Float32Array(ch));
      samplesAcc += ch.length;
      if (samplesAcc >= 24000) {{
        const merged = new Int16Array(samplesAcc);
        let off = 0;
        for (const c of livePcmBuf) {{
          for (let i = 0; i < c.length; i++) merged[off++] = Math.max(-32768, Math.min(32767, c[i] * 32767));
        }}
        livePcmBuf = []; samplesAcc = 0;
        const u8 = new Uint8Array(merged.buffer);
        let bin = '';
        for (let i = 0; i < u8.length; i += 8192) bin += String.fromCharCode(...u8.subarray(i, i + 8192));
        fetch('/api/v1/live/ingest', {{
          method:'POST', headers:{{'Content-Type':'application/json'}},
          body: JSON.stringify({{pcm16_b64: btoa(bin), sample_rate: audioCtx.sampleRate, subject_id:'browser-mic', subject_label:'Live Mic'}})
        }}).catch(()=>{{}});
      }}
    }};
    src.connect(scriptNode); scriptNode.connect(audioCtx.destination);
    liveActive = true;
    document.getElementById('btnLiveMic').classList.add('live-on');
    document.getElementById('btnLiveMic').textContent = '⏹ Stop Live Mic';
    document.getElementById('liveCard').style.display = 'flex';
  }} catch (e) {{
    alert('Microphone permission denied or unavailable: ' + e.message);
  }}
}};

function connectSSE() {{
  const es = new EventSource('/api/v1/stream/events');
  es.addEventListener('sentiment.audio.update', (ev) => {{
    const env = JSON.parse(ev.data);
    document.getElementById('liveCard').style.display = 'flex';
    const aff = env.affect || {{}};
    const badge = document.getElementById('liveEmoBadge');
    badge.className = 'emo-pill emo-' + (aff.dominant_emotion || 'neutral');
    badge.textContent = `${{(aff.dominant_emotion||'neutral').toUpperCase()}} (${{Math.round((aff.confidence||0)*100)}}%)`;
    renderEmotionBars('liveBars', aff.emotions || {{}});
    drawVadMap('liveRadar', [env]);
    document.getElementById('liveVadText').textContent = `V: ${{Number(aff.valence||0).toFixed(2)}} · A: ${{Number(aff.arousal||0).toFixed(2)}} · D: ${{Number(aff.dominance||0.5).toFixed(2)}}`;
  }});
}}

async function triggerMultimodalFuse() {{
  const r = await fetch('/api/v1/fusion/fuse', {{
    method:'POST', headers:{{'Content-Type':'application/json'}},
    body: JSON.stringify({{session_id: activeSession ? activeSession.session_id : ''}})
  }});
  const d = await r.json();
  const fp = document.getElementById('fusionPanel');
  if (d.status === 'fused') {{
    const f = d.fused_envelope.affect;
    fp.innerHTML = `<strong style="color:var(--ok);">Fused: ${{f.dominant_emotion.toUpperCase()}}</strong> (congruence: ${{d.congruence_score}})<br>V:${{f.valence}} A:${{f.arousal}} D:${{f.dominance}}${{d.masked_emotion_flag ? `<div class="div-alert">⚠ ${{d.masked_emotion_flag}}: ${{escapeHtml(d.masked_emotion_note)}}</div>` : ''}}`;
  }} else {{
    fp.innerHTML = `<span style="color:var(--warn);">${{escapeHtml(d.message || d.status)}}</span>`;
  }}
}}

async function loadEcosystem() {{
  const [ecoR, engR, hostR] = await Promise.all([
    fetch('/api/v1/ecosystem').then(r=>r.json()),
    fetch('/api/v1/engines').then(r=>r.json()),
    fetch('/api/v1/hosting').then(r=>r.json())
  ]);
  const hb = document.getElementById('hostBadge');
  hb.textContent = hostR.mode === 'intranet' ? 'INTRANET (LAN)' : 'LOCAL ONLY';
  hb.className = 'badge ' + (hostR.mode === 'intranet' ? 'intranet' : 'local');

  const rows = [
    ['Visual Sentiment Sibling', ecoR.visual_sentiment_mcp?.running, 'https://roshi.visual-sentiment.local/'],
    ['Transcription (Nemotron-3)', ecoR.transcription_mcp?.ready, 'https://roshi.transcription.local/'],
    ['Model Manager', ecoR.model_manager?.running, 'https://roshi.models.local/'],
    ['Agent Board', ecoR.agent_board?.running, 'https://roshi.board.local/'],
    ['Server Manager', ecoR.server_manager?.running, 'https://roshi.servers.local/'],
    ['Google Meet MCP', ecoR.google_meet_mcp?.running, 'https://roshi.meet.local/'],
  ];
  document.getElementById('ecosystemPanel').innerHTML = rows.map(([n, ok, u]) =>
    `<div style="display:flex;justify-content:space-between;padding:3px 0;"><a href="${{u}}" target="_blank">${{n}}</a><span style="color:${{ok?'var(--ok)':'var(--muted)'}};">${{ok?'● Online':'○ Standby'}}</span></div>`
  ).join('') + `<div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border-soft);font-size:11px;">Neural VAD: ${{engR.capabilities?.tiers?.neural_vad?.available ? 'Ready' : 'Prosody DSP'}} · CUDA: ${{engR.capabilities?.hardware?.cuda_available ? 'Yes' : 'CPU'}}</div>`;
}}

// Hosting & LAN Share Modal
document.getElementById('btnShare').onclick = async () => {{
  document.getElementById('shareModal').classList.add('show');
  const h = await fetch('/api/v1/hosting').then(r=>r.json());
  let qrHtml = '';
  try {{
    const sh = await fetch('/api/v1/hosting/share').then(r=>r.json());
    if (sh.qr_svg) qrHtml = `<div style="text-align:center;margin:8px 0;">${{sh.qr_svg}}</div><div style="font-size:11px;word-break:break-all;">mDNS: <code>${{sh.mdns_url || ''}}</code></div>`;
  }} catch (e) {{}}
  document.getElementById('shareBody').innerHTML = `
    <div>Mode: <strong>${{h.mode.toUpperCase()}}</strong> · Canonical: <a href="${{h.canonical_url}}">${{h.canonical_url}}</a></div>
    <div style="margin-top:4px;">Auth Token: <code>${{h.token_configured ? h.token_preview : 'Local only (no LAN exposure)'}}</code></div>
    ${{qrHtml}}`;
}};
async function toggleIntranet(mode) {{
  await fetch('/api/v1/hosting', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify({{mode}})}});
  closeModal('shareModal');
  loadEcosystem();
}}

// Origin-Guarded PWA Desktop App Install
const isCanonicalOrigin = window.location.protocol === 'https:' && window.location.hostname.toLowerCase() === '{LOCAL_HOSTNAME}';
window.addEventListener('beforeinstallprompt', (e) => {{
  e.preventDefault();
  if (isCanonicalOrigin) {{ deferredPrompt = e; document.getElementById('btnInstallApp').style.display = 'inline-flex'; }}
}});
async function checkAppInstall() {{
  if (!isCanonicalOrigin) return;
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(()=>{{}});
  const st = await fetch('/api/v1/app/status').then(r=>r.json()).catch(()=>({{}}));
  if (!st.installed) {{
    document.getElementById('btnInstallApp').style.display = 'inline-flex';
    if (!st.dismissed) document.getElementById('installModal').classList.add('show');
  }}
}}
document.getElementById('btnInstallApp').onclick = () => document.getElementById('installModal').classList.add('show');
async function dismissInstall() {{
  closeModal('installModal');
  await fetch('/api/v1/app/dismiss-install', {{method:'POST'}});
}}
async function installDesktopApp() {{
  if (deferredPrompt) {{ deferredPrompt.prompt(); deferredPrompt = null; }}
  await fetch('/api/v1/app/install', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify({{create_desktop_shortcut:true}})}});
  closeModal('installModal');
  document.getElementById('btnInstallApp').style.display = 'none';
}}

applyLayoutPrefs();
loadSessions();
loadEcosystem();
connectSSE();
checkAppInstall();
</script>
</body>
</html>"""
