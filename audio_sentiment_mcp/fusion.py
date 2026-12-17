"""Multimodal Audio + Visual Sentiment Fusion Hub (`roshi.sentiment.v1` -> `sentiment.multimodal.fused`).

Combines voice affect envelopes from `roshi-audio-sentiment-mcp` (Port 8815) with facial/visual
affect envelopes from sibling `roshi-visual-sentiment-mcp` (Port 8814, `https://roshi.visual-sentiment.local/`)
using confidence-weighted bimodal fusion, cross-modal congruence scoring, and masked-emotion detection.
"""

from __future__ import annotations

import secrets
from typing import Any

from . import SERVICE_ID
from .roshi_ecosystem import fetch_visual_sentiment_latest, publish_agent_board_sentiment
from .schema import (
    CANONICAL_EMOTIONS,
    build_sentiment_envelope,
    clamp,
    normalize_emotion_scores,
)
from .vault import SentimentVault


def fuse_envelopes(
    audio_env: dict[str, Any],
    visual_env: dict[str, Any],
    *,
    audio_weight: float = 0.52,
    publish_agent_board: bool = True,
    vault: SentimentVault | None = None,
) -> dict[str, Any]:
    """Fuse one `roshi.sentiment.v1` audio envelope with one visual envelope."""
    a_aff = audio_env.get("affect") or {}
    v_aff = visual_env.get("affect") or {}

    a_conf = clamp(float(a_aff.get("confidence", 0.55)), 0.1, 1.0)
    v_conf = clamp(float(v_aff.get("confidence", 0.55)), 0.1, 1.0)

    w_base = clamp(float(audio_weight), 0.05, 0.95)
    w_a_raw = w_base * a_conf
    w_v_raw = (1.0 - w_base) * v_conf
    denom = max(1e-6, w_a_raw + w_v_raw)
    w_a = w_a_raw / denom
    w_v = w_v_raw / denom

    a_emos = normalize_emotion_scores(a_aff.get("emotions") or {})
    v_emos = normalize_emotion_scores(v_aff.get("emotions") or {})
    fused_emos = normalize_emotion_scores({e: w_a * a_emos[e] + w_v * v_emos[e] for e in CANONICAL_EMOTIONS})

    a_val, v_val = float(a_aff.get("valence", 0.0)), float(v_aff.get("valence", 0.0))
    a_aro, v_aro = float(a_aff.get("arousal", 0.4)), float(v_aff.get("arousal", 0.4))
    a_dom, v_dom = float(a_aff.get("dominance", 0.5)), float(v_aff.get("dominance", 0.5))

    fused_val = w_a * a_val + w_v * v_val
    fused_aro = w_a * a_aro + w_v * v_aro
    fused_dom = w_a * a_dom + w_v * v_dom

    # Cross-modal congruence: cosine similarity on 8-class emotions + VAD agreement
    dot = sum(a_emos[e] * v_emos[e] for e in CANONICAL_EMOTIONS)
    na = sum(a_emos[e] ** 2 for e in CANONICAL_EMOTIONS) ** 0.5
    nv = sum(v_emos[e] ** 2 for e in CANONICAL_EMOTIONS) ** 0.5
    emo_sim = dot / max(1e-6, na * nv)
    vad_dist = (abs(a_val - v_val) * 0.5 + abs(a_aro - v_aro) * 0.35 + abs(a_dom - v_dom) * 0.15)
    congruence = round(clamp(0.60 * emo_sim + 0.40 * (1.0 - vad_dist), 0.0, 1.0), 4)

    a_dom_emo = str(a_aff.get("dominant_emotion") or "neutral")
    v_dom_emo = str(v_aff.get("dominant_emotion") or "neutral")
    masked_flag = ""
    masked_note = ""
    if v_val >= 0.22 and (a_val <= -0.18 or a_dom_emo in ("angry", "sad", "fear", "contempt")):
        masked_flag = "smiling_face_tense_or_negative_voice"
        masked_note = (
            f"Visual expression looks positive ({v_dom_emo}, V={v_val:+.2f}) while voice carries "
            f"negative/stressed affect ({a_dom_emo}, V={a_val:+.2f}, A={a_aro:.2f})."
        )
    elif a_val >= 0.22 and (v_val <= -0.18 or v_dom_emo in ("angry", "sad", "fear", "contempt", "disgust")):
        masked_flag = "upbeat_voice_distressed_face"
        masked_note = (
            f"Voice sounds upbeat ({a_dom_emo}, V={a_val:+.2f}) while visual expression shows "
            f"{v_dom_emo} (V={v_val:+.2f})."
        )
    elif congruence < 0.45:
        masked_flag = "cross_modal_incongruence"
        masked_note = f"Audio ({a_dom_emo}) and visual ({v_dom_emo}) channels diverge (congruence={congruence:.2f})."

    # Boost confidence when modalities agree, dampen slightly when incongruent
    fused_conf = clamp((w_a * a_conf + w_v * v_conf) * (0.85 + 0.25 * congruence), 0.1, 0.99)
    session_id = str(audio_env.get("session_id") or visual_env.get("session_id") or f"mfuse_{secrets.token_hex(5)}")
    subject_id = str(audio_env.get("subject_id") or visual_env.get("subject_id") or "subject-1")
    subject_label = str(audio_env.get("subject_label") or visual_env.get("subject_label") or subject_id)

    fused_env = build_sentiment_envelope(
        session_id=session_id,
        subject_id=subject_id,
        subject_label=subject_label,
        emotions=fused_emos,
        valence=fused_val,
        arousal=fused_aro,
        dominance=fused_dom,
        confidence=fused_conf,
        window_ms=max(int(audio_env.get("window_ms") or 1000), int(visual_env.get("window_ms") or 1000)),
        start_ms=audio_env.get("start_ms"),
        end_ms=audio_env.get("end_ms"),
        modality="multimodal",
        source=f"{SERVICE_ID}+roshi-visual-sentiment-mcp",
        modality_signals={
            "audio_weight_effective": round(w_a, 4),
            "visual_weight_effective": round(w_v, 4),
            "congruence_score": congruence,
            "masked_emotion_flag": masked_flag,
            "masked_emotion_note": masked_note,
            "audio_dominant": a_dom_emo,
            "visual_dominant": v_dom_emo,
            "audio_valence": a_val,
            "visual_valence": v_val,
        },
    )

    result = {
        "fusion_id": f"fuse_{secrets.token_hex(6)}",
        "session_id": session_id,
        "audio_source": str(audio_env.get("source") or SERVICE_ID),
        "visual_source": str(visual_env.get("source") or "roshi-visual-sentiment-mcp"),
        "congruence_score": congruence,
        "masked_emotion_flag": masked_flag,
        "masked_emotion_note": masked_note,
        "fused_envelope": fused_env,
    }
    if vault is not None:
        result = vault.save_fusion(result)

    if publish_agent_board:
        publish_agent_board_sentiment(
            topic="sentiment.multimodal.fused",
            subject=f"Multimodal sentiment: {fused_env['affect']['dominant_emotion']} ({subject_label})",
            envelope=fused_env,
            summary=masked_note or (
                f"Fused audio ({a_dom_emo}) + visual ({v_dom_emo}) -> {fused_env['affect']['dominant_emotion']} "
                f"(congruence={congruence:.2f}, V={fused_env['affect']['valence']:+.2f}, A={fused_env['affect']['arousal']:.2f})"
            ),
            priority="high" if masked_flag else "normal",
        )
    return result


def fuse_live_with_visual_sibling(
    audio_env: dict[str, Any] | None = None,
    visual_env: dict[str, Any] | None = None,
    *,
    audio_weight: float = 0.52,
    publish_agent_board: bool = True,
    vault: SentimentVault | None = None,
) -> dict[str, Any]:
    """Fuse latest live audio sentiment with sibling `roshi-visual-sentiment-mcp` (or supplied envelopes)."""
    if audio_env is None:
        from .live_stream import get_live_manager

        audio_env = get_live_manager(vault).latest(limit=1).get("latest")
    if audio_env is None:
        return {
            "status": "no_audio_envelope",
            "message": "No live or supplied audio sentiment envelope available. Analyze an audio file or ingest live audio first.",
        }

    if visual_env is None:
        fetched = fetch_visual_sentiment_latest()
        if isinstance(fetched, dict):
            if "affect" in fetched:
                visual_env = fetched
            elif isinstance(fetched.get("latest"), dict) and "affect" in fetched["latest"]:
                visual_env = fetched["latest"]
            elif isinstance(fetched.get("envelope"), dict) and "affect" in fetched["envelope"]:
                visual_env = fetched["envelope"]

    if visual_env is None:
        return {
            "status": "visual_sibling_unavailable",
            "message": (
                "No visual envelope supplied and sibling `roshi-visual-sentiment-mcp` "
                "(https://roshi.visual-sentiment.local/) did not return a live visual frame. "
                "Start Roshi's Visual Sentiment MCP or pass `visual_envelope` explicitly."
            ),
            "audio_envelope": audio_env,
        }

    return {
        "status": "fused",
        **fuse_envelopes(
            audio_env,
            visual_env,
            audio_weight=audio_weight,
            publish_agent_board=publish_agent_board,
            vault=vault,
        ),
    }
