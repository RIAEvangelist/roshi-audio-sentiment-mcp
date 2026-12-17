"""Hybrid 3-Tier Speech Emotion Recognition (SER) & Lexical Divergence Engine.

Tiers:
  1. `prosody_dsp`: Zero-download acoustic/prosodic baseline (always available, ~2-5ms/segment).
  2. `neural_ser`: Optional local neural speech emotion models:
       - Dimensional VAD: `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (transformers)
       - Categorical SER: `emotion2vec/emotion2vec_plus_large` (funasr) OR
         `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` / `superb/wav2vec2-base-superb-er` (transformers)
     Coordinates GPU VRAM & local LLMs through `roshi-model-manager-mcp` (`https://roshi.models.local/`)
     and `roshi-environment-mcp` (`https://roshi.env.local/`), never forcing OOM and degrading cleanly.
  3. `lexical_divergence`: Compares vocal acoustic affect against transcript text sentiment
     (built-in lexicon + optional local LLM via Roshi Model Manager) to surface sarcasm,
     masked frustration, forced politeness, or incongruent emotional tone.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from typing import Any

import numpy as np

from .config import load_engine_settings
from .prosody import extract_prosody_features, predict_prosody_affect
from .resources import apply_in_process_thread_caps
from .schema import CANONICAL_EMOTIONS, clamp, normalize_emotion_scores, vad_from_emotions

_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, Any] = {}

RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "id": "emotion2vec/emotion2vec_plus_large",
        "role": "categorical_ser",
        "runtime": "funasr",
        "vram_mb": 1400,
        "summary": "State-of-the-art universal 9-class categorical speech emotion foundation model (multilingual & noise-robust).",
    },
    {
        "id": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
        "role": "dimensional_vad",
        "runtime": "transformers",
        "vram_mb": 900,
        "summary": "Industry-standard MSP-Podcast continuous Valence, Arousal, and Dominance (VAD) speech emotion regressor.",
    },
    {
        "id": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        "role": "categorical_ser_fallback",
        "runtime": "transformers",
        "vram_mb": 1200,
        "summary": "Pure HuggingFace transformers 8-class English speech emotion classifier (RAVDESS-aligned).",
    },
    {
        "id": "superb/wav2vec2-base-superb-er",
        "role": "categorical_ser_lite",
        "runtime": "transformers",
        "vram_mb": 420,
        "summary": "Lightweight 4-class wav2vec2-base SER model fast on CPU or low-VRAM GPUs.",
    },
]

_POS_WORDS = {
    "great", "good", "happy", "glad", "love", "awesome", "wonderful", "excited", "thank", "thanks",
    "appreciate", "amazing", "fantastic", "yes", "agree", "perfect", "helpful", "proud", "smile",
    "delighted", "excellent", "nice", "pleased", "relieved", "grateful", "calm", "better", "win",
}
_NEG_WORDS = {
    "bad", "angry", "mad", "furious", "hate", "terrible", "awful", "horrible", "sad", "sorry",
    "upset", "frustrated", "annoyed", "worried", "afraid", "scared", "nervous", "stressed",
    "disgusted", "unacceptable", "wrong", "never", "fail", "failed", "problem", "issue", "hurt",
    "pain", "tired", "exhausted", "confused", "unfair", "refuse", "stop", "impossible", "worst",
}
_NEGATORS = {"not", "no", "never", "dont", "don't", "cant", "can't", "wont", "won't", "isnt", "isn't"}


def _module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def detect_engine_capabilities() -> dict[str, Any]:
    """Inspect available Python ML runtimes, GPU CUDA availability, and cached HuggingFace models."""
    has_torch = _module_available("torch")
    has_transformers = _module_available("transformers")
    has_funasr = _module_available("funasr")
    has_onnx = _module_available("onnxruntime")
    has_sd = _module_available("sounddevice")

    cuda_available = False
    cuda_device = None
    if has_torch:
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                cuda_device = torch.cuda.get_device_name(0)
        except Exception:
            pass

    settings = load_engine_settings()
    return {
        "default_engine_mode": settings.get("default_engine_mode", "hybrid"),
        "tiers": {
            "prosody_dsp": {"available": True, "ready": True, "runtime": "numpy"},
            "neural_vad": {
                "available": has_torch and has_transformers,
                "model_id": settings.get("vad_model"),
                "runtime": "transformers+torch",
            },
            "neural_categorical": {
                "available": has_funasr or (has_torch and has_transformers),
                "primary_model": settings.get("categorical_model"),
                "fallback_model": settings.get("fallback_categorical_model"),
                "funasr_installed": has_funasr,
                "transformers_installed": has_transformers,
            },
            "lexical_divergence": {
                "available": True,
                "ready": True,
                "local_llm_enabled": bool(settings.get("enable_local_llm_lexical", True)),
            },
        },
        "hardware": {
            "torch_installed": has_torch,
            "cuda_available": cuda_available,
            "cuda_device": cuda_device,
            "onnxruntime_installed": has_onnx,
            "sounddevice_installed": has_sd,
        },
        "recommended_models": RECOMMENDED_MODELS,
    }


def analyze_lexical_sentiment(text: str) -> dict[str, Any]:
    """Fast zero-dependency lexical valence estimator for transcript turns."""
    clean = str(text or "").strip()
    if not clean:
        return {"has_text": False, "lexical_valence": 0.0, "polarity": "neutral", "method": "none"}

    tokens = re.findall(r"[a-z']+", clean.lower())
    if not tokens:
        return {"has_text": False, "lexical_valence": 0.0, "polarity": "neutral", "method": "none"}

    score = 0.0
    hits = 0
    for i, tok in enumerate(tokens):
        negated = i > 0 and tokens[i - 1] in _NEGATORS
        if tok in _POS_WORDS:
            score += -0.8 if negated else 1.0
            hits += 1
        elif tok in _NEG_WORDS:
            score += 0.6 if negated else -1.0
            hits += 1

    # Punctuation cues
    excl = clean.count("!")
    qmark = clean.count("?")
    if hits > 0:
        val = clamp(score / max(1.5, hits + 0.8), -1.0, 1.0)
    else:
        val = 0.0

    pol = "positive" if val >= 0.18 else ("negative" if val <= -0.18 else "neutral")
    return {
        "has_text": True,
        "lexical_valence": round(val, 4),
        "polarity": pol,
        "matched_terms": hits,
        "exclamation_count": excl,
        "question_count": qmark,
        "method": "lexicon_v1",
    }


def compute_acoustic_lexical_divergence(
    *,
    acoustic_valence: float,
    acoustic_arousal: float,
    dominant_emotion: str,
    text: str,
) -> dict[str, Any]:
    """Measure discrepancy between what was said (words) and how it sounded (voice)."""
    lex = analyze_lexical_sentiment(text)
    if not lex.get("has_text"):
        return {
            "evaluated": False,
            "divergence_score": 0.0,
            "flag": None,
            "explanation": "",
            "lexical": lex,
        }

    lex_v = float(lex["lexical_valence"])
    diff = abs(acoustic_valence - lex_v)
    opposite_signs = (acoustic_valence > 0.18 and lex_v < -0.18) or (acoustic_valence < -0.18 and lex_v > 0.18)
    div = clamp((diff / 1.45) + (0.22 if opposite_signs else 0.0), 0.0, 1.0)

    flag: str | None = None
    explanation = ""
    if lex_v >= 0.22 and (acoustic_valence <= -0.18 or dominant_emotion in ("angry", "contempt", "disgust", "sad")):
        flag = "possible_sarcasm_or_masked_frustration"
        explanation = (
            f"Positive wording (lexical valence {lex_v:+.2f}) paired with negative/tense vocal tone "
            f"({dominant_emotion}, acoustic valence {acoustic_valence:+.2f}, arousal {acoustic_arousal:.2f})."
        )
    elif lex_v <= -0.22 and (acoustic_valence >= 0.25 or dominant_emotion == "happy"):
        flag = "upbeat_delivery_of_negative_words"
        explanation = (
            f"Negative wording (lexical valence {lex_v:+.2f}) delivered with upbeat/light vocal tone "
            f"({dominant_emotion}, acoustic valence {acoustic_valence:+.2f})."
        )
    elif abs(lex_v) < 0.15 and acoustic_arousal >= 0.72 and dominant_emotion in ("angry", "fear", "sad"):
        flag = "neutral_words_high_vocal_emotion"
        explanation = (
            f"Neutral wording carrying strong vocal {dominant_emotion} intensity (arousal {acoustic_arousal:.2f})."
        )

    return {
        "evaluated": True,
        "divergence_score": round(div, 4),
        "flag": flag,
        "explanation": explanation,
        "lexical": lex,
    }


def _try_load_hf_pipeline(model_id: str, *, allow_download: bool) -> Any | None:
    """Lazy-load a HuggingFace audio classification / VAD model cleanly without hanging offline."""
    key = f"hf:{model_id}"
    with _MODEL_LOCK:
        if key in _LOADED_MODELS:
            return _LOADED_MODELS[key]
        try:
            import torch  # type: ignore
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification  # type: ignore

            local_only = not allow_download
            feat = AutoFeatureExtractor.from_pretrained(model_id, local_files_only=local_only)
            mdl = AutoModelForAudioClassification.from_pretrained(model_id, local_files_only=local_only)
            mdl.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            mdl.to(device)
            bundle = {"feature_extractor": feat, "model": mdl, "device": device}
            _LOADED_MODELS[key] = bundle
            return bundle
        except Exception:
            return None


def _run_hf_categorical(samples: np.ndarray, sample_rate: int, model_id: str, *, allow_download: bool) -> dict[str, Any] | None:
    bundle = _try_load_hf_pipeline(model_id, allow_download=allow_download)
    if not bundle:
        return None
    try:
        import torch  # type: ignore

        feat = bundle["feature_extractor"]
        mdl = bundle["model"]
        device = bundle["device"]
        # Bound utterance length to 18s to avoid VRAM spikes
        clipped = samples[: sample_rate * 18]
        inputs = feat(clipped, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = mdl(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        id2label = getattr(mdl.config, "id2label", {}) or {}
        raw_scores = {str(id2label.get(i, f"cls_{i}")): float(p) for i, p in enumerate(probs)}
        emotions = normalize_emotion_scores(raw_scores)
        v, a, d = vad_from_emotions(emotions)
        return {
            "emotions": emotions,
            "valence": v,
            "arousal": a,
            "dominance": d,
            "confidence": round(float(max(emotions.values())), 4),
            "engine": f"hf:{model_id}",
            "raw_labels": raw_scores,
        }
    except Exception:
        return None


def _run_funasr_emotion2vec(samples: np.ndarray, sample_rate: int, model_id: str, *, allow_download: bool) -> dict[str, Any] | None:
    if not _module_available("funasr"):
        return None
    key = f"funasr:{model_id}"
    with _MODEL_LOCK:
        mdl = _LOADED_MODELS.get(key)
        if mdl is None:
            if not allow_download:
                return None
            try:
                from funasr import AutoModel  # type: ignore

                mdl = AutoModel(model=model_id, disable_update=True)
                _LOADED_MODELS[key] = mdl
            except Exception:
                return None
    try:
        res = mdl.generate(samples[: sample_rate * 18], granularity="utterance", extract_embedding=False)
        if not res:
            return None
        item = res[0]
        labels = item.get("labels") or []
        scores = item.get("scores") or []
        raw_scores = {str(lbl): float(sc) for lbl, sc in zip(labels, scores)}
        emotions = normalize_emotion_scores(raw_scores)
        v, a, d = vad_from_emotions(emotions)
        return {
            "emotions": emotions,
            "valence": v,
            "arousal": a,
            "dominance": d,
            "confidence": round(float(max(emotions.values())), 4),
            "engine": f"funasr:{model_id}",
            "raw_labels": raw_scores,
        }
    except Exception:
        return None


def _run_audeering_vad(samples: np.ndarray, sample_rate: int, model_id: str, *, allow_download: bool) -> dict[str, Any] | None:
    """Run `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` if cached/download-allowed."""
    key = f"vad:{model_id}"
    with _MODEL_LOCK:
        bundle = _LOADED_MODELS.get(key)
        if bundle is None:
            try:
                import torch  # type: ignore
                from transformers import AutoConfig, AutoFeatureExtractor, AutoModel  # type: ignore

                local_only = not allow_download
                feat = AutoFeatureExtractor.from_pretrained(model_id, local_files_only=local_only)
                cfg = AutoConfig.from_pretrained(model_id, local_files_only=local_only)
                mdl = AutoModel.from_pretrained(model_id, config=cfg, local_files_only=local_only, trust_remote_code=False)
                mdl.eval()
                device = "cuda" if torch.cuda.is_available() else "cpu"
                mdl.to(device)
                bundle = {"feature_extractor": feat, "model": mdl, "device": device}
                _LOADED_MODELS[key] = bundle
            except Exception:
                return None
    try:
        import torch  # type: ignore

        clipped = samples[: sample_rate * 18]
        inputs = bundle["feature_extractor"](clipped, sampling_rate=sample_rate, return_tensors="pt")
        x = inputs["input_values"].to(bundle["device"])
        with torch.no_grad():
            out = bundle["model"](x)
            # Some checkpoints return logits [arousal, dominance, valence] in [0, 1]
            logits = getattr(out, "logits", None)
            if logits is None:
                return None
            vec = logits[0].detach().cpu().numpy().tolist()
            if len(vec) < 3:
                return None
            arousal = clamp(float(vec[0]), 0.0, 1.0)
            dominance = clamp(float(vec[1]), 0.0, 1.0)
            valence = clamp(float(vec[2]) * 2.0 - 1.0, -1.0, 1.0)
            return {
                "valence": round(valence, 4),
                "arousal": round(arousal, 4),
                "dominance": round(dominance, 4),
                "engine": f"vad:{model_id}",
            }
    except Exception:
        return None


def query_local_llm_tone_check(
    *,
    text: str,
    dominant_emotion: str,
    valence: float,
    arousal: float,
    prosody_events: list[str],
) -> dict[str, Any] | None:
    """Optional Tier-3 check against an already-running local LLM discovered via Roshi Model Manager."""
    if not text or len(text.split()) < 4:
        return None
    try:
        from .roshi_ecosystem import find_running_local_llm_endpoint

        ep = find_running_local_llm_endpoint()
        if not ep:
            return None
        prompt = (
            "Given a spoken utterance and its measured vocal prosody, return ONLY compact JSON with keys "
            "`tone_summary` (<=15 words), `sarcasm_likelihood` (0.0-1.0), and `nuance_tag` (one short label).\n"
            f"Text: {text[:320]}\n"
            f"Vocal emotion: {dominant_emotion}, valence={valence:+.2f}, arousal={arousal:.2f}, cues={prosody_events}\n"
        )
        payload = {
            "model": ep.get("model_name") or "default",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 96,
        }
        req = urllib.request.Request(
            f"{ep['base_url'].rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = str(((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        s = content.find("{")
        e = content.rfind("}")
        if s != -1 and e > s:
            parsed = json.loads(content[s : e + 1])
            if isinstance(parsed, dict):
                return {"llm_model": ep.get("model_name"), **parsed}
    except Exception:
        return None
    return None


def analyze_segment_affect(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    engine_mode: str = "hybrid",
    transcript_text: str = "",
    allow_model_download: bool = False,
    enable_local_llm: bool = False,
    resource_profile: str = "balanced",
) -> dict[str, Any]:
    """Analyze one audio utterance/window across configured tiers and return fused affect + prosody."""
    apply_in_process_thread_caps(resource_profile)
    mode = str(engine_mode or "hybrid").strip().lower()
    settings = load_engine_settings()

    prosody = extract_prosody_features(samples, sample_rate=sample_rate)
    dsp_pred = predict_prosody_affect(prosody)

    neural_cat: dict[str, Any] | None = None
    neural_vad: dict[str, Any] | None = None
    fallback_notes: list[str] = []

    if mode in ("hybrid", "neural", "neural_ser") and not prosody.get("is_silent"):
        cat_primary = str(settings.get("categorical_model") or "")
        cat_fb = str(settings.get("fallback_categorical_model") or "")
        vad_id = str(settings.get("vad_model") or "")

        if cat_primary.startswith("emotion2vec/"):
            neural_cat = _run_funasr_emotion2vec(samples, sample_rate, cat_primary, allow_download=allow_model_download)
        if neural_cat is None and cat_fb:
            neural_cat = _run_hf_categorical(samples, sample_rate, cat_fb, allow_download=allow_model_download)
        if vad_id:
            neural_vad = _run_audeering_vad(samples, sample_rate, vad_id, allow_download=allow_model_download)

        if neural_cat is None and neural_vad is None:
            fallback_notes.append(
                "Neural SER weights not cached locally (pass allow_model_download=True or pull via Roshi Model Manager); "
                "using calibrated prosody_dsp tier."
            )

    # Fuse active tiers cleanly
    engines_used: list[str] = ["prosody_dsp"]
    if neural_cat:
        engines_used.append(str(neural_cat["engine"]))
        emotions = normalize_emotion_scores(
            {e: 0.78 * neural_cat["emotions"].get(e, 0.0) + 0.22 * dsp_pred["emotions"].get(e, 0.0) for e in CANONICAL_EMOTIONS}
        )
        valence = 0.75 * float(neural_cat["valence"]) + 0.25 * float(dsp_pred["valence"])
        arousal = 0.72 * float(neural_cat["arousal"]) + 0.28 * float(dsp_pred["arousal"])
        dominance = 0.70 * float(neural_cat["dominance"]) + 0.30 * float(dsp_pred["dominance"])
        confidence = max(float(neural_cat["confidence"]), float(dsp_pred["confidence"]))
    else:
        emotions = dict(dsp_pred["emotions"])
        valence = float(dsp_pred["valence"])
        arousal = float(dsp_pred["arousal"])
        dominance = float(dsp_pred["dominance"])
        confidence = float(dsp_pred["confidence"])

    if neural_vad:
        engines_used.append(str(neural_vad["engine"]))
        valence = 0.75 * float(neural_vad["valence"]) + 0.25 * valence
        arousal = 0.75 * float(neural_vad["arousal"]) + 0.25 * arousal
        dominance = 0.75 * float(neural_vad["dominance"]) + 0.25 * dominance
        confidence = min(0.96, confidence + 0.12)

    dominant = max(CANONICAL_EMOTIONS, key=lambda e: emotions[e])
    divergence = compute_acoustic_lexical_divergence(
        acoustic_valence=valence,
        acoustic_arousal=arousal,
        dominant_emotion=dominant,
        text=transcript_text,
    )
    llm_nuance: dict[str, Any] | None = None
    if enable_local_llm and transcript_text:
        llm_nuance = query_local_llm_tone_check(
            text=transcript_text,
            dominant_emotion=dominant,
            valence=valence,
            arousal=arousal,
            prosody_events=list(prosody.get("vocal_events") or []),
        )
        if llm_nuance:
            engines_used.append(f"llm:{llm_nuance.get('llm_model', 'local')}")

    return {
        "emotions": emotions,
        "dominant_emotion": dominant,
        "valence": round(clamp(valence, -1.0, 1.0), 4),
        "arousal": round(clamp(arousal, 0.0, 1.0), 4),
        "dominance": round(clamp(dominance, 0.0, 1.0), 4),
        "confidence": round(clamp(confidence, 0.0, 1.0), 4),
        "prosody": prosody,
        "divergence": divergence,
        "llm_nuance": llm_nuance,
        "engines_used": engines_used,
        "fallback_notes": fallback_notes,
    }
