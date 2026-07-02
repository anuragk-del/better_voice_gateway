import asyncio
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger

from .call_details import get_call_by_id, store_complete_transcript


def _is_truthy(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _enabled() -> bool:
    return _is_truthy(os.getenv("ENABLE_TRANSCRIPT_REGENERATION", "true"))


def _format_ts(ts: Optional[float]) -> str:
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()


def _pick_regen_recording_url(details: Dict[str, Any]) -> str:
    """
    Recording priority for transcript regeneration:
    1) AudioSocket-generated recording URL (recording_urls.mixed if present)
    2) Deterministic AudioSocket URL from session_id (for inbound/Ozonetel)
    3) Provider recording URL from webhook path (recording_url fallback)
    """
    recording_urls = details.get("recording_urls", {}) or {}
    mixed = str(recording_urls.get("mixed") or "").strip()
    if mixed:
        return mixed

    session_id = str(details.get("session_id") or "").strip()
    if session_id:
        base_url = (
            os.getenv("RECORDING_BASE_URL")
            or os.getenv("AUDIOSOCKET_RECORDING_BASE_URL")
            or "https://aivoice.tryunleashx.com/recordings"
        ).rstrip("/")
        return f"{base_url}/{session_id}.wav"

    provider_url = str(details.get("recording_url") or "").strip()
    return provider_url


def _build_transcript_from_deepgram(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    results = payload.get("results", {}) if isinstance(payload, dict) else {}
    utterances = results.get("utterances", []) if isinstance(results, dict) else []
    transcript: List[Dict[str, Any]] = []

    # Preferred: utterance-level diarization output
    if isinstance(utterances, list) and utterances:
        for utt in utterances:
            if not isinstance(utt, dict):
                continue
            text = str(utt.get("transcript") or "").strip()
            if not text:
                continue
            speaker_idx = utt.get("speaker")
            speaker = f"speaker_{speaker_idx}" if speaker_idx is not None else "speaker"
            transcript.append(
                {
                    "timestamp": _format_ts(utt.get("start")),
                    "speaker": speaker,
                    "text": text,
                }
            )
        if transcript:
            return transcript

    # Fallback: word-level diarization
    channels = results.get("channels", []) if isinstance(results, dict) else []
    alt = {}
    if isinstance(channels, list) and channels:
        ch0 = channels[0] if isinstance(channels[0], dict) else {}
        alts = ch0.get("alternatives", []) if isinstance(ch0, dict) else []
        if isinstance(alts, list) and alts:
            alt = alts[0] if isinstance(alts[0], dict) else {}
    words = alt.get("words", []) if isinstance(alt, dict) else []

    current_speaker: Optional[str] = None
    current_tokens: List[str] = []
    current_start: Optional[float] = None

    def flush() -> None:
        nonlocal current_speaker, current_tokens, current_start
        text = " ".join(current_tokens).strip()
        if text:
            transcript.append(
                {
                    "timestamp": _format_ts(current_start),
                    "speaker": current_speaker or "speaker",
                    "text": text,
                }
            )
        current_speaker = None
        current_tokens = []
        current_start = None

    for w in words if isinstance(words, list) else []:
        if not isinstance(w, dict):
            continue
        token = str(w.get("punctuated_word") or w.get("word") or "").strip()
        if not token:
            continue
        speaker_idx = w.get("speaker")
        speaker = f"speaker_{speaker_idx}" if speaker_idx is not None else "speaker"
        start = w.get("start")
        if current_speaker is None:
            current_speaker = speaker
            current_start = float(start) if start is not None else None
        elif speaker != current_speaker:
            flush()
            current_speaker = speaker
            current_start = float(start) if start is not None else None
        current_tokens.append(token)
    flush()
    return transcript


def _build_chat(transcript: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chat: List[Dict[str, Any]] = []
    current_speaker = None
    for entry in transcript:
        speaker = entry.get("speaker", "")
        text = (entry.get("text") or "").strip()
        if not text:
            continue
        if chat and speaker == current_speaker:
            chat[-1]["text"] = f"{chat[-1]['text']} {text}".strip()
        else:
            chat.append(
                {
                    "timestamp": entry.get("timestamp"),
                    "speaker": speaker,
                    "text": text,
                }
            )
            current_speaker = speaker
    return chat


async def regenerate_transcript_if_missing(call_id: str, call_details: Optional[Dict[str, Any]] = None) -> bool:
    """
    Regenerate transcript via Deepgram diarization when transcript is missing.
    Recording priority: AudioSocket recording first, provider recording second.
    """
    if not _enabled():
        return False

    try:
        details = call_details or await get_call_by_id(call_id)
        if not details:
            return False

        existing = details.get("transcript", [])
        if isinstance(existing, list) and len(existing) > 0:
            return True

        recording_url = _pick_regen_recording_url(details)
        if not recording_url:
            logger.warning(f"⚠️ Transcript regen skipped for {call_id}: no recording URL available")
            return False

        api_key = (
            os.getenv("DEEPGRAM_API_KEY")
            or os.getenv("DEEPGRAM_STT_API_KEY")
            or os.getenv("STT_API_KEY")
            or ""
        ).strip()
        if not api_key:
            logger.warning(f"⚠️ Transcript regen skipped for {call_id}: Deepgram API key missing")
            return False

        model = os.getenv("DEEPGRAM_REGEN_MODEL", "nova-3")
        language = os.getenv("DEEPGRAM_REGEN_LANGUAGE", "").strip()
        timeout_seconds = float(os.getenv("DEEPGRAM_REGEN_TIMEOUT_SECONDS", "120"))
        utt_split = float(os.getenv("DEEPGRAM_REGEN_UTT_SPLIT", "1.1"))

        params: Dict[str, Any] = {
            "model": model,
            "diarize": "true",
            "utterances": "true",
            "punctuate": "true",
            "smart_format": "true",
            "utt_split": str(utt_split),
        }
        if language:
            params["language"] = language

        headers = {
            "Authorization": f"Token {api_key}",
            "Content-Type": "application/json",
        }
        body = {"url": recording_url}

        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(
                "https://api.deepgram.com/v1/listen",
                headers=headers,
                params=params,
                json=body,
            )
            if response.status_code >= 400:
                logger.warning(
                    f"⚠️ Deepgram transcript regen failed for {call_id}: "
                    f"status={response.status_code}, body={response.text[:300]}"
                )
                return False
            payload = response.json()

        transcript = _build_transcript_from_deepgram(payload)
        if not transcript:
            logger.warning(f"⚠️ Deepgram transcript regen produced empty transcript for {call_id}")
            return False

        chat = _build_chat(transcript)
        chars_used = sum(len((x.get("text") or "")) for x in transcript)
        stored = await store_complete_transcript(call_id, transcript, chat=chat, chars_used=chars_used)
        if not stored:
            return False

        logger.info(
            f"✅ Regenerated transcript via Deepgram for {call_id} "
            f"({len(transcript)} entries, source={recording_url})"
        )
        return True
    except Exception as exc:
        logger.warning(f"⚠️ Transcript regeneration error for {call_id}: {exc}")
        return False
