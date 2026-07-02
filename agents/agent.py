import os
import sys
import base64
import time
import asyncio
import re
from datetime import datetime
from time import perf_counter
from typing import Optional, Any, Dict, List, Callable
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - fallback for Python < 3.9
    try:
        from backports.zoneinfo import ZoneInfo  # type: ignore
    except ImportError:  # pragma: no cover - if backport is unavailable
        ZoneInfo = None  # type: ignore
from dotenv import load_dotenv
from loguru import logger

# Add the unleashx directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Load environment variables first (needed for Langfuse config)
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

langfuse_enabled = os.getenv("ENABLE_LANGFUSE", "false").lower() in ["true", "1", "yes"]
otel_tracing_enabled = os.getenv("ENABLE_OTEL_TRACING", "true").lower() in ["true", "1", "yes"]

if otel_tracing_enabled:
    try:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        from unleashx.utils.tracing.setup import setup_tracing

        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otel-collector:4317")
        otel_exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
        setup_ok = setup_tracing(service_name="unleashx-voice", exporter=otel_exporter)
        if setup_ok:
            logger.info(f"📈 OpenTelemetry tracing enabled (OTLP endpoint: {otlp_endpoint})")
        else:
            logger.warning("⚠️ OpenTelemetry requested but setup returned False")
    except Exception as e:
        logger.warning(f"⚠️ Failed to initialize OpenTelemetry tracing: {e}")
        otel_tracing_enabled = False

if langfuse_enabled:
    logger.info("📊 Langfuse tracking enabled (using direct SDK)")

logger.info("Loading pipeline components...")
from unleashx.pipeline.pipeline import Pipeline
from unleashx.pipeline.runner import PipelineRunner
from unleashx.pipeline.task import PipelineParams, PipelineTask
from unleashx.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from unleashx.observers.langfuse_observer import LangfuseObserver
from unleashx.observers.base_observer import BaseObserver, FramePushed
from unleashx.processors.filters.stt_mute_filter import STTMuteConfig, STTMuteFilter, STTMuteStrategy
from unleashx.frames.frames import (
    ErrorFrame,
    LLMSetToolsFrame,
    MetricsFrame,
    TTSSpeakFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
)
from unleashx.processors.frame_processor import FrameProcessor, FrameDirection
from unleashx.metrics.metrics import TTFBMetricsData
from unleashx.audio.interruptions.filler_word_filter_strategy import FillerWordFilterStrategy
from unleashx.audio.interruptions.min_words_interruption_strategy import MinWordsInterruptionStrategy
from agents.detailed_latency_observer import DetailedLatencyObserver
from agents.interruption_recovery_observer import InterruptionRecoveryObserver
from unleashx.extensions.voicemail.voicemail_detector import VoicemailDetector

# Import service factories
from services.stt_service_factory import create_stt_service
from services.tts_service_factory import create_tts_service
from services.llm_service_factory import (
    create_llm_service,
    create_llm_context_and_aggregator,
    get_llm_tools,
    rewrite_query_for_kb_with_bedrock_qwen,
)
from services.recording_service import create_recording_service
from services.call_logger import CallLogger
from agents.services.alerting import fire_alert
from services.call_details import store_complete_transcript
from services.agent_config import agent_configs
from unleashx.audio.hecttor_enhancer import extract_hecttor_overrides

# Import user idle utility
from utils.user_idle import create_user_idle_processor

# Import cost tracker
from utils.cost import CostTracker

# Import call context for log correlation
from utils.call_context import set_call_id, get_call_id, clear_call_id
from utils.knowledge_base import knowledge_base
from unleashx.processors.aggregators.openai_llm_context import OpenAILLMContextFrame

logger.info("✅ Pipeline components loaded")

# SimpleTranscriptLogger removed - using CallLogger from services instead

# --- TTS INJECTOR CLASS ---
class TTSInjector(FrameProcessor):
    """Simple pass-through processor to allow injecting frames after LLM"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._processed_tts_frames = set()  # Track processed TTSSpeakFrames to prevent duplication
    
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        
        # For TTSSpeakFrame, check for duplicates before pushing
        if isinstance(frame, TTSSpeakFrame):
            frame_text = getattr(frame, 'text', '')
            frame_id = id(frame)
            frame_key = f"{frame_text}_{frame_id}"
            
            # If we've already processed this frame, skip it
            if frame_key in self._processed_tts_frames:
                logger.debug(f"🔄 Duplicate TTSSpeakFrame in TTSInjector blocked: '{frame_text[:50]}...'")
                return
            
            # Mark this frame as processed
            self._processed_tts_frames.add(frame_key)
            
            # Clean up old frame keys to prevent memory leak (keep last 100)
            if len(self._processed_tts_frames) > 100:
                old_keys = list(self._processed_tts_frames)
                self._processed_tts_frames = set(old_keys[-50:])
        
        await self.push_frame(frame, direction)


def _normalize_user_query_for_kb_gate(query: str) -> str:
    """Lowercase, strip edges, drop duplicated internal spaces and light punctuation for matching."""
    q = query.strip().lower().replace("’", "'")
    q = re.sub(r"[`\"]+", "", q)
    q = re.sub(r"[!?.…,;:]+", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


# Exact-match only (after normalization) — avoids skipping real questions that merely contain "thanks".
_GENERIC_KB_SKIP_PHRASES = frozenset(
    {
        "thank you",
        "thank you so much",
        "thank you very much",
        "thanks",
        "thanks a lot",
        "many thanks",
        "thx",
        "ty",
        "thanx",
        "ok thank you",
        "okay thank you",
        "ok thanks",
        "okay thanks",
        "bye",
        "bye bye",
        "bye-bye",
        "goodbye",
        "good bye",
        "see you",
        "see ya",
        "see you later",
        "take care",
        "have a good day",
        "have a nice day",
        "okay",
        "ok",
        "k",
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "nah",
        "sure",
        "alright",
        "all right",
        "got it",
        "understood",
        "cool",
        "great",
        "fine",
        "sounds good",
        "that's fine",
        "that is fine",
        "perfect",
        "namaste",
        "dhanyawad",
        "dhanyavaad",
        "shukriya",
        "haan ji",
        "han ji",
        "ji",
        "theek hai",
        "thik hai",
        "acha",
        "accha",
        "achha",
    }
)


class KBPrefetchProcessor(FrameProcessor):
    """Prefetch KB results after transcription and inject before LLM call."""
    _KB_SYSTEM_PREFIX = "Knowledge base context for the latest user query. "
    _KB_USER_PREFIX = "Knowledge base context for this turn — prefer these facts when relevant "

    def __init__(
        self,
        *,
        enabled: bool,
        context: Any,
        agent_id: Optional[str],
        top_k: int = 3,
        min_words: int = 2,
        query_rewriter: Optional[Callable[[str], str]] = None,
        kb_inject_prepend_into_user: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._enabled = enabled
        self._context = context
        self._agent_id = str(agent_id).strip() if agent_id else None
        self._top_k = max(1, int(top_k))
        self._min_words = max(1, int(min_words))
        self._query_rewriter = query_rewriter
        # Bedrock Converse forbids role=system inside messages[]; OpenAI-style APIs accept it.
        self._kb_inject_prepend_into_user = bool(kb_inject_prepend_into_user)
        self._pending_kb_task: Optional[asyncio.Task] = None
        self._pending_query: Optional[str] = None
        self._pending_started_at: Optional[float] = None
        self._last_injected_query: Optional[str] = None
        self._lookup_seq: int = 0
        # Serialize KB start + inject so another frame cannot cancel/replace the task
        # while we are awaiting KB results (fixes empty payload / results=0 mismatch).
        self._kb_lock = asyncio.Lock()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if (
            self._enabled
            and isinstance(frame, OpenAILLMContextFrame)
            and self._agent_id
        ):
            async with self._kb_lock:
                query = self._extract_latest_user_query(frame)
                if query and self._should_lookup(query):
                    if query != self._pending_query:
                        self._start_lookup(query)

                    if (
                        self._pending_kb_task
                        and self._pending_query
                        and self._pending_query != self._last_injected_query
                    ):
                        await self._inject_kb_context(frame)
                else:
                    if not query:
                        logger.debug("📚 KB prefetch skipped (empty user query)")
                    elif len(query.split()) < self._min_words:
                        logger.debug(
                            "📚 KB prefetch skipped (fewer than min_words={}): '{}'",
                            self._min_words,
                            query[:80],
                        )
                    elif self._is_generic_ack_or_closing(query):
                        logger.debug(
                            "📚 KB prefetch skipped (generic ack/closing): '{}'",
                            query[:80],
                        )
                    else:
                        logger.debug(
                            "📚 KB prefetch skipped: '{}'",
                            query[:80],
                        )

        await self.push_frame(frame, direction)

    def _is_generic_ack_or_closing(self, query: str) -> bool:
        """True if utterance is only a thanks / bye / short ack (no KB). Exact match after normalize."""
        key = _normalize_user_query_for_kb_gate(query)
        if not key:
            return True
        return key in _GENERIC_KB_SKIP_PHRASES

    def _should_lookup(self, query: str) -> bool:
        # Fast pre-check: skip one-word or empty turns, and generic acks/closings.
        if len(query.split()) < self._min_words:
            return False
        if self._is_generic_ack_or_closing(query):
            return False
        return True

    def _start_lookup(self, query: str) -> None:
        if self._pending_kb_task and not self._pending_kb_task.done():
            self._pending_kb_task.cancel()
        self._lookup_seq += 1
        lookup_id = self._lookup_seq
        self._pending_query = query
        self._pending_started_at = perf_counter()
        # IMPORTANT: Do not use FrameProcessor.create_task() here — TaskManager wraps
        # coroutines in run_coroutine() that does `await coroutine` without returning
        # the result, so await task always yields None and KB snippets never inject.
        self._pending_kb_task = asyncio.create_task(
            self._safe_kb_lookup(query, lookup_id),
            name=f"kb_prefetch_lookup_{lookup_id}",
        )
        logger.debug(
            "📚 KB prefetch started lookup_id={} agent_id='{}' top_k={} query='{}'",
            lookup_id,
            self._agent_id,
            self._top_k,
            query[:80] + ("..." if len(query) > 80 else ""),
        )

    async def _safe_kb_lookup(self, query: str, lookup_id: int) -> Dict[str, Any]:
        # Strict mode: run KB lookup only with rewritten English query.
        if not self._query_rewriter:
            logger.warning(
                "⚠️ KB prefetch strict mode: query rewriter unavailable; skipping KB lookup. lookup_id={}",
                lookup_id,
            )
            return {"lookup_id": lookup_id, "original_query": query, "kb_query": "", "results": []}

        kb_query = ""
        try:
            rewritten = await asyncio.to_thread(self._query_rewriter, query)
            rewritten_clean = str(rewritten).strip() if rewritten is not None else ""
            if rewritten_clean:
                kb_query = rewritten_clean
        except Exception as exc:
            logger.warning(
                "⚠️ KB query rewrite failed in strict mode; skipping KB lookup. lookup_id={} error='{}'",
                lookup_id,
                str(exc),
            )
            return {"lookup_id": lookup_id, "original_query": query, "kb_query": "", "results": []}

        if not kb_query:
            logger.warning(
                "⚠️ KB prefetch strict mode: empty rewritten query; skipping KB lookup. lookup_id={}",
                lookup_id,
            )
            return {"lookup_id": lookup_id, "original_query": query, "kb_query": "", "results": []}

        # Enforce English-only lookup query.
        has_latin = bool(re.search(r"[A-Za-z]", kb_query))
        has_devanagari = bool(re.search(r"[\u0900-\u097F]", kb_query))
        if not has_latin or has_devanagari:
            logger.warning(
                "⚠️ KB prefetch strict mode: rewritten query is not English-only; skipping KB lookup. lookup_id={} rewritten='{}'",
                lookup_id,
                kb_query[:120],
            )
            return {"lookup_id": lookup_id, "original_query": query, "kb_query": kb_query, "results": []}

        logger.info(
            "📚 KB prefetch using rewritten English query | original='{}' rewritten='{}'",
            query[:120],
            kb_query[:120],
        )
        try:
            results = await asyncio.to_thread(
                knowledge_base,
                kb_query,
                self._agent_id,
                self._top_k,
            )
            return {
                "lookup_id": lookup_id,
                "original_query": query,
                "kb_query": kb_query,
                "results": results if isinstance(results, list) else [],
            }
        except Exception as exc:
            logger.warning(
                "⚠️ KB prefetch lookup failed; continuing without KB context. lookup_id={} query='{}' error='{}'",
                lookup_id,
                query[:80] + ("..." if len(query) > 80 else ""),
                str(exc),
            )
            return {"lookup_id": lookup_id, "original_query": query, "kb_query": kb_query, "results": []}

    def _extract_latest_user_query(self, frame: OpenAILLMContextFrame) -> str:
        # Context may be OpenAI (dict with str/list content), Google (Content with
        # .parts), or Anthropic/Bedrock (dict with list-of-blocks content). Walk
        # back to the most recent real user text turn, skipping tool/function
        # call+response messages (Gemini stores those as role="user" too).
        messages = getattr(frame.context, "messages", []) or []
        for message in reversed(messages):
            if self._message_role(message) != "user":
                continue
            text = self._extract_user_text(message)
            if text:
                return text
        return ""

    @staticmethod
    def _message_role(message: Any) -> Optional[str]:
        if isinstance(message, dict):
            return message.get("role")
        return getattr(message, "role", None)

    def _extract_user_text(self, message: Any) -> str:
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return self._join_text_blocks(content)
            # Dict-shaped Gemini message: {"role": "user", "parts": [...]}
            parts = message.get("parts")
            if isinstance(parts, list):
                return self._extract_text_from_parts(parts)
            return ""

        # Provider-native object (e.g., google.genai Content) with .parts
        parts = getattr(message, "parts", None)
        if parts:
            return self._extract_text_from_parts(parts)
        return ""

    @staticmethod
    def _join_text_blocks(blocks: List[Any]) -> str:
        # Anthropic/Bedrock content is a list of typed blocks; keep only "text".
        chunks: List[str] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype and btype != "text":
                continue
            text = block.get("text")
            if isinstance(text, str) and text:
                chunks.append(text)
        return " ".join(chunks).strip()

    @staticmethod
    def _extract_text_from_parts(parts: List[Any]) -> str:
        # Gemini Part: may carry text, function_call, or function_response.
        # Skip any part tied to a function call/response — we only want spoken text.
        chunks: List[str] = []
        for part in parts:
            if isinstance(part, dict):
                if "function_call" in part or "function_response" in part:
                    continue
                text = part.get("text")
                if isinstance(text, str) and text:
                    chunks.append(text)
                continue
            if getattr(part, "function_call", None) or getattr(part, "function_response", None):
                continue
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                chunks.append(text)
        return " ".join(chunks).strip()

    def _normalize_kb_lookup_payload(
        self, lookup_payload: Any, fallback_query: str
    ) -> Dict[str, Any]:
        """Accept dict payloads or legacy list-of-results from KB."""
        if isinstance(lookup_payload, dict):
            return lookup_payload
        if isinstance(lookup_payload, list):
            return {
                "lookup_id": "legacy-list",
                "original_query": fallback_query,
                "kb_query": "",
                "results": lookup_payload,
            }
        return {
            "lookup_id": "invalid",
            "original_query": fallback_query,
            "kb_query": "",
            "results": [],
        }

    async def _inject_kb_context(self, frame: OpenAILLMContextFrame) -> None:
        assert self._pending_kb_task is not None
        assert self._pending_query is not None

        query = self._pending_query
        pending_task = self._pending_kb_task
        try:
            raw_payload = await pending_task
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("⚠️ KB prefetch failed for query='{}': {}", query, exc)
            self._last_injected_query = query
            return

        duration = (
            perf_counter() - self._pending_started_at
            if self._pending_started_at is not None
            else 0.0
        )
        if pending_task is not self._pending_kb_task:
            logger.info("📚 KB prefetch injection skipped for stale lookup task")
            return

        lookup_payload = self._normalize_kb_lookup_payload(raw_payload, query)
        lookup_id = lookup_payload.get("lookup_id", "n/a")
        original_query = str(lookup_payload.get("original_query", query))
        kb_query = str(lookup_payload.get("kb_query", ""))
        results = lookup_payload.get("results", [])
        if not isinstance(results, list):
            results = []

        logger.info(
            "📚 KB prefetch completed lookup_id={} in {:.3f}s results={} original_query='{}' kb_query='{}'",
            lookup_id,
            duration,
            len(results),
            original_query[:80] + ("..." if len(original_query) > 80 else ""),
            kb_query[:80] + ("..." if len(kb_query) > 80 else ""),
        )

        snippets = self._compact_results(results)
        self._remove_previous_kb_context(frame)
        if snippets:
            if self._kb_inject_prepend_into_user:
                injected = self._inject_kb_snippets_into_user_turn(frame, snippets)
                if injected:
                    logger.info(
                        "📚 KB context prepended to latest user message lookup_id={} snippets_chars={}",
                        lookup_id,
                        len(snippets),
                    )
                else:
                    logger.warning(
                        "📚 KB snippets available but could not inject (no string user message to prepend) lookup_id={}",
                        lookup_id,
                    )
            else:
                frame.context.add_message(
                    {
                        "role": "system",
                        "content": (
                            self._KB_SYSTEM_PREFIX
                            + "Prefer these facts when relevant:\n"
                            + snippets
                        ),
                    }
                )
                logger.info(
                    "📚 KB context injected as system message lookup_id={} snippets_chars={}",
                    lookup_id,
                    len(snippets),
                )
        else:
            logger.info("📚 KB context not injected (no usable snippets) lookup_id={}", lookup_id)
        self._last_injected_query = query

    def _remove_previous_kb_context(self, frame: OpenAILLMContextFrame) -> None:
        """Remove previously injected KB context so only latest turn context remains."""
        messages = getattr(frame.context, "messages", None) or []
        if not messages:
            return

        cleaned_messages: List[Dict[str, Any]] = []
        removed_system = 0
        stripped_user = 0

        for msg in messages:
            if not isinstance(msg, dict):
                cleaned_messages.append(msg)
                continue

            role = msg.get("role")
            content = msg.get("content")

            if (
                role == "system"
                and isinstance(content, str)
                and content.startswith(self._KB_SYSTEM_PREFIX)
            ):
                removed_system += 1
                continue

            if role == "user":
                if isinstance(content, str) and content.startswith(self._KB_USER_PREFIX):
                    split_token = "\n\n"
                    if split_token in content:
                        msg["content"] = content.split(split_token, 1)[1]
                        stripped_user += 1
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict) or part.get("type") != "text":
                            continue
                        part_text = str(part.get("text", ""))
                        if part_text.startswith(self._KB_USER_PREFIX):
                            split_token = "\n\n"
                            if split_token in part_text:
                                part["text"] = part_text.split(split_token, 1)[1]
                                stripped_user += 1
                                break

            cleaned_messages.append(msg)

        if removed_system or stripped_user:
            frame.context.set_messages(cleaned_messages)
            logger.debug(
                "📚 Cleared previous KB context entries: removed_system={} stripped_user={}",
                removed_system,
                stripped_user,
            )

    def _inject_kb_snippets_into_user_turn(
        self, frame: OpenAILLMContextFrame, snippets: str
    ) -> bool:
        """Attach KB text to the latest user utterance.

        Bedrock Converse only allows roles user/assistant in ``messages`` — not system.
        Prepending into the user string keeps one user turn and satisfies the API.
        """
        messages = getattr(frame.context, "messages", None) or []
        kb_prefix = (
            self._KB_USER_PREFIX
            + "(do not read source links aloud):\n"
            + snippets
            + "\n\n"
        )
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = kb_prefix + content
                return True
            if isinstance(content, list) and content:
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        part["text"] = kb_prefix + str(part.get("text", ""))
                        return True
                break
        return False

    def _compact_results(self, results: Any) -> str:
        if not isinstance(results, list) or not results:
            return ""
        lines: List[str] = []
        for idx, item in enumerate(results[: self._top_k], start=1):
            if not isinstance(item, dict):
                continue
            payload = item.get("payload", {}) or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                continue
            text = " ".join(text.split())
            score = item.get("score")
            score_str = f"{float(score):.3f}" if isinstance(score, (int, float)) else "n/a"
            # Keep full KB text so the model receives complete retrieved context.
            lines.append(f"{idx}. score={score_str} | {text}")
        return "\n".join(lines)

async def run_bot(call_id: str = None, custom_transport=None, enable_interruptions: bool = None, agent_config: dict = None, call_info: dict = None, unique_call_key: str = None):
    """Run the voice bot with dynamic configuration.
    
    Args:
        call_id: Unique identifier for the call
        custom_transport: Custom transport to use (required)
        enable_interruptions: If None, reads from config or env. If True/False, overrides.
        agent_config: Agent configuration dictionary from API
    """
    # Set call context for log correlation (if not already set by parent caller)
    context_token = None
    if not get_call_id():
        # Extract metadata call_id from agent_config if available
        log_call_id = call_id
        if agent_config and isinstance(agent_config.get("callData"), dict):
            metadata = agent_config["callData"].get("metadata", {})
            if isinstance(metadata, dict) and metadata.get("call_id"):
                log_call_id = str(metadata["call_id"])
        elif call_info and isinstance(call_info.get("full_agent_config"), dict):
            call_data = call_info["full_agent_config"].get("callData", {})
            if isinstance(call_data, dict):
                metadata = call_data.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("call_id"):
                    log_call_id = str(metadata["call_id"])
        
        if log_call_id:
            context_token = set_call_id(log_call_id)
    
    # Interruptions are always enabled
    enable_interruptions = True
    
    logger.info(f"🤖 Starting voice bot for call: {call_id}")
    logger.info(f"🎙️ Interruptions ENABLED")

    # Get the full config from call_info if available (needed for CostTracker)
    full_agent_config = None
    if call_info and call_info.get("full_agent_config"):
        full_agent_config = call_info["full_agent_config"]
        logger.debug(f"📊 Found full config in call_info")
    
    # Create dynamic call logger with call information using agent config
    if agent_config:
        logger.debug(f"📊 Received agent_config: {agent_config}")
        logger.debug(f"📊 Unique call key: {unique_call_key}")
        
        # Get the full config from call_info if not already set
        if not full_agent_config:
            # CRITICAL: Use proper locking to prevent race conditions with concurrent calls
            # Multiple calls accessing agent_configs simultaneously can cause interference
            from agents.services.agent_config import _config_matching_lock
            import copy
            
            # Use lock to ensure atomic read (prevents reading while another call is deleting)
            async with _config_matching_lock:
                # Fallback: try to find in agent_configs using unique_call_key
                logger.debug(f"📊 Available stored configs: {list(agent_configs.keys())}")
                if unique_call_key and unique_call_key in agent_configs:
                    # Create deep copy to prevent shared state between calls
                    full_agent_config = copy.deepcopy(agent_configs[unique_call_key])
                    logger.debug(f"📊 Found matching full config using unique_call_key: {unique_call_key} (isolated copy for call {call_id})")
                else:
                    # Fallback: try to find by matching agent_details (old method)
                    logger.debug("📊 Trying fallback matching by agent_details")
                    for stored_config in agent_configs.values():
                        if stored_config.get("callData", {}).get("agent_details") == agent_config:
                            # Create deep copy to prevent shared state between calls
                            full_agent_config = copy.deepcopy(stored_config)
                            logger.debug(f"📊 Found matching full config by agent_details (isolated copy for call {call_id})")
                            break
        
        if full_agent_config:
            call_logger = CallLogger.from_agent_config(
                agent_config=full_agent_config,
                call_id=call_id
            )
        else:
            # CRITICAL: If we don't have full_agent_config, we cannot create CallLogger
            # This should never happen if handle_asterisk_websocket properly found the config
            # Extract phone numbers from call_info.callData or full_agent_config if available
            from_phone = ""
            to_phone = ""
            if call_info:
                # Try callData first (most reliable)
                call_data = call_info.get("callData", {})
                if isinstance(call_data, dict):
                    from_phone = call_data.get("from_phone", "")
                    to_phone = call_data.get("to_phone", "")
                # If not found, try top-level (for backward compatibility)
                if not from_phone:
                    from_phone = call_info.get("from_phone", "")
                if not to_phone:
                    to_phone = call_info.get("to_phone", "")
            
            # Validate: If both phone numbers are missing, we cannot create CallLogger
            if not from_phone and not to_phone:
                error_msg = (
                    f"❌ Cannot create CallLogger: both from_phone and to_phone are missing. "
                    f"call_id={call_id}, agent_config exists={agent_config is not None}, "
                    f"call_info exists={call_info is not None}, "
                    f"call_info has callData={call_info.get('callData') is not None if call_info else False}, "
                    f"full_agent_config was not found in any lookup method."
                )
                logger.error(error_msg)
                raise ValueError(
                    "Cannot create CallLogger: missing both from_phone and to_phone. "
                    "This indicates full_agent_config was not properly retrieved. "
                    "Check if call was triggered correctly and config was stored."
                )
            
            # Create fallback config with extracted phone numbers
            logger.warning(
                f"⚠️ Full agent config not found, creating minimal config structure. "
                f"call_id={call_id}, from_phone={from_phone}, to_phone={to_phone}"
            )
            fallback_config = {
                "callData": {
                    "agent_id": "unknown",
                    "from_phone": from_phone,
                    "to_phone": to_phone,
                    "agent_details": agent_config
                }
            }
            call_logger = CallLogger.from_agent_config(
                agent_config=fallback_config,
                call_id=call_id
            )
    else:
        # Fallback to basic constructor if no agent config
        call_logger = CallLogger(
            call_id=call_id,
            from_number=call_info.get("from_phone", "") if call_info else "",
            to_number=call_info.get("to_phone", "") if call_info else "",
            stream_id=call_id,
            assistant_id="unleashx-agent",
            organization_id="unleashx"
        )
    logger.info(f"📝 Created dynamic call logger for call: {call_id}")
    if custom_transport:
        setattr(custom_transport, "_call_logger", call_logger)

    # Lifecycle: transition this call to the canonical "running" stage.
    # connection.py pipeline-entry already wrote status="running" into
    # self.active_calls[key] when the WebSocket was accepted; here we mirror
    # that into CallLogger.status and MongoDB call_status so all three views
    # (in-memory dict, CallLogger attribute, MongoDB) agree. Running means
    # audio is flowing and the pipeline is live.
    try:
        from agents.utils.lifecycle import mark_running as _lifecycle_mark_running
        await _lifecycle_mark_running(call_logger)
    except Exception as _mark_running_err:
        logger.debug(f"⚠️ lifecycle mark_running failed (non-fatal) for {call_id}: {_mark_running_err}")

    # Check if call_status is provided in call_info and update CallLogger accordingly
    if call_info and call_info.get("call_status"):
        call_status = call_info.get("call_status")
        if call_status.upper() == "ANSWER":
            call_logger.set_status("ANSWER")
            logger.info(f"📞 Call status set to ANSWER from call_info for call {call_id}")
        else:
            call_logger.set_status(call_status)
            logger.info(f"📞 Call status set to {call_status} from call_info for call {call_id}")
    
    # Initialize services from configuration
    if agent_config and "assistant" in agent_config:
        assistant_config = agent_config["assistant"]
        timezone_name = assistant_config.get("timezone")
        if not timezone_name:
            timezone_name = "Asia/Kolkata"
            assistant_config["timezone"] = timezone_name
            logger.info("🕒 No timezone provided; defaulting to Asia/Kolkata")
        current_time_info = None
        if timezone_name:
            if ZoneInfo is None:
                logger.warning(
                    "⚠️ ZoneInfo module not available; cannot augment prompt with current time. "
                    "Install 'backports.zoneinfo' or use Python 3.9+ for timezone support."
                )
            else:
                try:
                    from datetime import datetime as dt_now  # Use alias to avoid scoping issues
                    tz = ZoneInfo(timezone_name)
                    current_time = dt_now.now(tz)
                    current_time_info = {
                        "timezone": timezone_name,
                        "formatted": current_time.strftime("%A, %d %B %Y %I:%M %p"),
                    }
                    logger.info(
                        f"🕒 Resolved current time for timezone {timezone_name}: {current_time_info['formatted']}"
                    )
                except Exception as exc:
                    logger.error(f"⚠️ Failed to resolve timezone '{timezone_name}': {exc}")
                    import traceback
                    logger.error(traceback.format_exc())
        else:
            logger.debug("🕒 No timezone provided in assistant config; skipping time augmentation")
        
        # Extract provider information early for STT service configuration
        provider = None
        if call_info:
            call_data_block = call_info.get("callData", {})
            if isinstance(call_data_block, dict):
                provider = call_data_block.get("provider")
        
        # Also check full_agent_config if available
        if provider is None and call_info and call_info.get("full_agent_config"):
            full_agent_config = call_info.get("full_agent_config")
            if isinstance(full_agent_config, dict):
                call_data_block = full_agent_config.get("callData", {})
                if isinstance(call_data_block, dict):
                    provider = call_data_block.get("provider")
        
        # Also check agent_config
        if provider is None and agent_config and "callData" in agent_config:
            call_data_from_agent = agent_config["callData"]
            if isinstance(call_data_from_agent, dict):
                provider = call_data_from_agent.get("provider")
        
        # Create STT service with provider-specific sample rate
        stt_config = assistant_config.get("stt", {})
        stt = create_stt_service(stt_config, provider=provider)
        inbound_hecttor_overrides = extract_hecttor_overrides(agent_config, "inbound")
        if hasattr(stt, "set_hecttor_overrides"):
            stt.set_hecttor_overrides(inbound_hecttor_overrides)
        logger.info(f"🎤 STT Service created: {stt_config.get('service')}")
        
        # Create TTS service (provider used for Asterisk 8kHz output to avoid resampling glitches)
        tts_config = assistant_config.get("tts", {})
        tts = create_tts_service(tts_config, provider=provider)
        logger.info(f"🔊 TTS Service created: {tts_config.get('service')}")
        
        # Always keep tool-calling enabled for runtime flow/function safety.
        call_settings = assistant_config.get("call_settings", {}) or {}
        configured_tool_calling = bool(call_settings.get("tool_calling", True))
        tool_calling_enabled = True
        if not configured_tool_calling:
            logger.warning(
                "🛠️ assistant.call_settings.tool_calling=false was provided, "
                "but tool calling is force-enabled by runtime policy"
            )

        # KB prefetch feature flag for this call.
        kb_prefetch_enabled = bool(assistant_config.get("is_knowledgebase", False))

        # Get system prompt first (needed for Google LLM service initialization)
        system_message = assistant_config.get("prompt", "You are a helpful AI assistant.")
        # If KB prefetch is enabled, remove hard requirements that force explicit KB function calls.
        # We now retrieve KB context internally before LLM.
        if kb_prefetch_enabled and system_message:
            system_message = re.sub(
                r"(?i)always\s+must\s+call\s+the\s+function\s+[“\"]knowledge_base[”\"]\s+to\s+answer\s+any\s+question\s+related\s+to\s+the\s+project\s+and\s+vida\s+realty\.",
                "",
                system_message,
            )
            system_message = re.sub(
                r"(?i)using\s+ONLY\s+the\s+knowledge\s+base\s+call\s+the\s+function\s+[“\"]knowledge_base[”\"]\.",
                "using ONLY the knowledge base.",
                system_message,
            )
            logger.info("📚 KB prefetch enabled: removed explicit knowledge_base function-call prompt constraints")
        if current_time_info:
            time_context = (
                f"\n\nCurrent local time for the caller in "
                f"{current_time_info['timezone']} is {current_time_info['formatted']}. "
                "Use this as the reference time for the conversation when discussing time-sensitive information."
            )
            system_message = f"{system_message.rstrip()}{time_context}"
            logger.info(f"✅ Added current time to system prompt: {current_time_info['formatted']}")
        else:
            logger.warning("⚠️ No current_time_info available - time context NOT added to prompt")
        logger.info(f"💬 System prompt length: {len(system_message)} chars, first 100: {system_message[:100]}...")
        
        # Create LLM service (pass system_prompt for services that need it)
        llm_config = assistant_config.get("llm", {})
        llm_config["system_prompt"] = system_message

        # Speech-to-speech LLMs (e.g. Gemini Live) produce the bot's voice
        # themselves and have no separate TTS service, so they take the voice
        # and language from the TTS section of the config (where a cascade agent
        # configures its voice). Inject them into the llm config so the factory
        # picks them up. Any explicit llm-level voice_id/language still wins.
        _llm_service_name = str(llm_config.get("service", "")).strip().lower()
        if _llm_service_name in (
            "gemini_live", "gemini-live", "google_live", "google-live", "gemini_speech_to_speech",
        ):
            _tts_cfg = assistant_config.get("tts", {}) or {}
            _tts_voice = str(_tts_cfg.get("voice_name", "") or "").strip()
            _tts_language = str(_tts_cfg.get("language", "") or "").strip()
            if _tts_voice and not str(llm_config.get("voice_id", "") or "").strip():
                llm_config["voice_id"] = _tts_voice
                logger.info(f"🎙️ Gemini Live voice from TTS config: {_tts_voice}")
            if _tts_language and not str(llm_config.get("language", "") or "").strip():
                llm_config["language"] = _tts_language
                logger.info(f"🌐 Gemini Live language from TTS config: {_tts_language}")

        llm = create_llm_service(llm_config)
        llm._tool_calling_enabled = tool_calling_enabled
        logger.info(f"🤖 LLM Service created: {llm_config.get('service')}")
        logger.info(
            f"🛠️ Tool calling enabled (runtime-enforced): {tool_calling_enabled} "
            f"(config requested: {configured_tool_calling})"
        )
        llm_service_name = str(llm_config.get("service", "")).strip().lower()
        is_bedrock_llm = llm_service_name in {"aws", "bedrock"}
        is_anthropic_llm = llm_service_name in {"anthropic", "claude"}
        # Speech-to-speech services (e.g. Gemini Live) consume raw input audio
        # and emit output audio directly, replacing both STT and TTS. The
        # pipeline is built without separate STT/TTS for these.
        is_speech_to_speech = bool(getattr(llm, "is_speech_to_speech", False))
        if is_speech_to_speech:
            logger.info(
                f"🎤🔊 Speech-to-speech LLM detected ({llm_service_name}); "
                "pipeline will omit separate STT/TTS and let the LLM handle audio directly"
            )
        
        # Get initial message (try snake_case then camelCase) so we don't silently miss it
        # This is synchronous data extraction, can be done in parallel with async tasks
        initial_message = (
            assistant_config.get("initial_message")
            or assistant_config.get("initialMessage")
        )
        if not initial_message and call_info:
            # Fallback: try to pull from full_agent_config if agent_config lacked it
            full_cfg = call_info.get("full_agent_config", {})
            if isinstance(full_cfg, dict):
                details = full_cfg.get("callData", {}).get("agent_details", {})
                if isinstance(details, dict):
                    assistant_block = details.get("assistant", {})
                    if isinstance(assistant_block, dict):
                        initial_message = (
                            assistant_block.get("initial_message")
                            or assistant_block.get("initialMessage")
                        )
        
        # Create recording service (synchronous creation)
        recording_config = assistant_config.get("recording", {})
        recording_service = create_recording_service(
            sample_rate=16000,  # Use phone rate for recording
            num_channels=1,
            recording_config=recording_config,
            local_recording_dir="recordings"
        )
        logger.info(f"🎙️ Recording Service created: {'enabled' if recording_config.get('is_recording', True) else 'disabled'}")
        
        # Warm up LLM client in parallel with other initialization tasks
        # This runs asynchronously and doesn't block other initialization
        async def warmup_llm():
            if hasattr(llm, 'warmup'):
                try:
                    await llm.warmup()
                except Exception as e:
                    logger.warning(f"⚠️ LLM warmup failed (non-critical): {e}")
        
        # Start LLM warmup as background task (non-blocking)
        # It will complete in the background while pipeline setup continues
        asyncio.create_task(warmup_llm())
        
        # User idle processor will be created after transport is available
        
    else:
        # Fallback to environment variables if no config provided
        logger.warning("⚠️ No agent config provided, using environment variables")
        from unleashx.services.deepgram.stt import DeepgramSTTService
        from unleashx.services.elevenlabs.tts import ElevenLabsTTSService
        from unleashx.services.openai.llm import OpenAILLMService
        
        stt = DeepgramSTTService(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            sample_rate=16000, channels=1, encoding="linear16"
        )
        tts = ElevenLabsTTSService(
            api_key=os.getenv("ELEVENLABS_API_KEY"),
            voice_id="KYiVPerWcenyBTIvWbfY",
            model="eleven_flash_v2_5",
            sample_rate=16000,
        )
        llm = OpenAILLMService(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="gpt-4o-mini"
        )
        is_bedrock_llm = False
        is_anthropic_llm = False
        system_message = "You are a helpful AI assistant."
        initial_message = None
        
        # Create recording service for fallback case
        recording_service = create_recording_service(
            sample_rate=16000,  # Use phone rate for recording
            num_channels=1,
            recording_config={"is_recording": True, "recording_cloud": "s3"},
            local_recording_dir="recordings"
        )
        logger.info("🎙️ Recording Service created (fallback mode)")
        
        # User idle processor will be created after transport is available
    
    # RTVI (Real-Time Voice Interruption) processor for proper interruption handling
    # This is essential for detecting when user starts speaking and interrupting the bot
    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))
    logger.info("🎙️ RTVI processor configured for interruption handling")
    
    # STT mute filter to mute STT until initial bot message is complete
    # Can be disabled for browser testing via call_settings.disable_stt_mute
    # Also auto-disabled when user_starts_first or enable_screen_call is on:
    #   - user_starts_first: agent must wait for user, so STT must be live from frame 0
    #   - enable_screen_call: a screening bot may speak during the greeting, so STT
    #     must be live so its voice flows to the gatekeeper / LLM
    disable_stt_mute = False
    call_settings: Dict[str, Any] = {}
    if agent_config and "assistant" in agent_config:
        call_settings = agent_config["assistant"].get("call_settings", {}) or {}
        disable_stt_mute = call_settings.get("disable_stt_mute", False)

    def _flag(setting_key: str, env_key: str) -> bool:
        cfg_val = call_settings.get(setting_key) if call_settings else None
        if cfg_val is None or cfg_val == "":
            return os.getenv(env_key, "false").strip().lower() in ("true", "1", "yes", "on")
        if isinstance(cfg_val, bool):
            return cfg_val
        if isinstance(cfg_val, int):
            return bool(cfg_val)
        if isinstance(cfg_val, str):
            return cfg_val.strip().lower() in ("true", "1", "yes", "on")
        return bool(cfg_val)

    user_starts_first = _flag("user_starts_first", "USER_STARTS_FIRST")
    enable_screen_call = _flag("enable_screen_call", "ENABLE_SCREEN_CALL")
    enable_ivr = _flag("enable_ivr", "ENABLE_IVR")
    ivr_goal_override: Optional[str] = (call_settings.get("ivr_goal") or None) if call_settings else None

    # The gatekeeper is also installed when only user_starts_first is on.
    # It runs a minimal "conversation only" classifier prompt that fires
    # on_conversation_detected on the first user utterance, giving a
    # unified deferred-greeting mechanism for all three flags.
    gatekeeper_enabled = enable_screen_call or enable_ivr or user_starts_first
    if user_starts_first:
        logger.info("👤 user_starts_first ENABLED — STT will be live from call start; greeting deferred until first user utterance")
    if enable_screen_call:
        logger.info("📞 enable_screen_call ENABLED — call-start gatekeeper will classify and answer screening bots")
    if enable_ivr:
        logger.info(f"📟 enable_ivr ENABLED — call-start gatekeeper will navigate IVR (goal: {ivr_goal_override or 'default'})")

    if disable_stt_mute or user_starts_first or enable_screen_call:
        stt_mute_filter = None
        if disable_stt_mute:
            logger.info("🔓 STT mute filter DISABLED for browser testing")
        else:
            logger.info("🔓 STT mute filter DISABLED (user_starts_first or enable_screen_call is on)")
    else:
        stt_mute_filter = STTMuteFilter(
            config=STTMuteConfig(
                strategies={STTMuteStrategy.MUTE_UNTIL_FIRST_BOT_COMPLETE},
                blocked_transcription_callback=lambda text: call_logger.add_unused_transcript(
                    text,
                    reason="stt_muted",
                ),
            )
        )
        logger.info("🔇 STT mute filter configured to mute until first bot message complete")
    
    # Start transcript capture task with health monitoring
    def _prepare_chat_from_transcript(transcript):
        """Helper function to prepare chat array from transcript with smart merging.
        
        Only merges consecutive entries from same speaker if they're within 2 seconds.
        This prevents mixing separate utterances that happen to have the same speaker.
        
        Args:
            transcript: List of transcript entries with speaker, text, and timestamp
            
        Returns:
            List of chat entries with merged text where appropriate
        """
        from datetime import datetime
        MERGE_TIME_THRESHOLD_SECONDS = 2.0  # Don't merge if entries are more than 2 seconds apart
        
        chat = []
        if not transcript:
            return chat
        
        current_speaker = None
        current_text_parts = []
        last_timestamp = None
        
        for entry in transcript:
            speaker = entry.get("speaker", "")
            text = entry.get("text", "").strip()
            timestamp_str = entry.get("timestamp", "")
            
            # Skip empty text
            if not text:
                continue
            
            speaker_lower = speaker.lower()
            
            # Parse timestamp to calculate time difference
            try:
                if timestamp_str:
                    # Handle both ISO format and other formats
                    if 'T' in timestamp_str:
                        current_timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                    else:
                        # Fallback parsing if needed
                        current_timestamp = datetime.now()
                else:
                    current_timestamp = datetime.now()
            except Exception:
                current_timestamp = datetime.now()
            
            # Determine if we should merge with previous entry
            should_merge = False
            if (speaker_lower == current_speaker and current_speaker is not None and last_timestamp):
                try:
                    time_diff = abs((current_timestamp - last_timestamp).total_seconds())
                    # Only merge if within time threshold (indicating same utterance/streaming chunk)
                    should_merge = time_diff <= MERGE_TIME_THRESHOLD_SECONDS
                except Exception:
                    # If timestamp parsing fails, don't merge to be safe
                    should_merge = False
            
            if should_merge:
                # Same speaker and within time threshold - merge text
                current_text_parts.append(text)
                chat[-1]["text"] = " ".join(current_text_parts)
            else:
                # Different speaker, first entry, or time gap too large - start new entry
                current_speaker = speaker_lower
                current_text_parts = [text]
                last_timestamp = current_timestamp
                chat.append({
                    "timestamp": timestamp_str,
                    "speaker": speaker,
                    "text": text
                })
        
        return chat

    def _normalize_transcript_message_content(content) -> str:
        """Convert provider-specific message content into plain text for transcripts."""
        def _strip_flow_transition_payloads(text: Any) -> str:
            value = str(text or "").strip()
            if not value:
                return ""
            if not is_bedrock_llm:
                return value

            def _replace_payload(match: re.Match) -> str:
                chunk = match.group(0)
                chunk_lower = chunk.lower()
                is_flow_control = (
                    ("transitioned to node" in chunk_lower or "invalid transition" in chunk_lower)
                    and (
                        "success" in chunk_lower
                        or "error" in chunk_lower
                        or "current_node" in chunk_lower
                        or "available" in chunk_lower
                    )
                )
                return "" if is_flow_control else chunk

            # Remove flow-control payloads even when embedded inline in transcript text.
            value = re.sub(r"\{\{[^{}]*\}\}|\{[^{}]*\}", _replace_payload, value)
            return re.sub(r"\s+", " ", value).strip()

        if content is None:
            return ""

        if isinstance(content, str):
            return _strip_flow_transition_payloads(content)

        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    stripped_item = item.strip()
                    if stripped_item:
                        text_parts.append(stripped_item)
                    continue

                if not isinstance(item, dict):
                    stripped_item = str(item).strip()
                    if stripped_item:
                        text_parts.append(stripped_item)
                    continue

                item_type = item.get("type")
                # OpenAI-style text blocks use {"type":"text","text":"..."} while
                # Bedrock often uses {"text":"..."} without a "type" field.
                if item_type == "text" or ("text" in item and item_type is None):
                    text_value = _strip_flow_transition_payloads(item.get("text", ""))
                    if text_value and text_value != "(empty)":
                        text_parts.append(text_value)
                # Bedrock tool result blocks can arrive as {"toolResult": {...}}.
                elif is_bedrock_llm and "toolResult" in item:
                    tool_result = item.get("toolResult", {})
                    for result_item in tool_result.get("content", []) if isinstance(tool_result, dict) else []:
                        if isinstance(result_item, dict):
                            text_value = _strip_flow_transition_payloads(result_item.get("text", ""))
                            if text_value and text_value != "IN_PROGRESS":
                                text_parts.append(text_value)
                elif item_type == "tool_result":
                    for result_item in item.get("content", []):
                        if isinstance(result_item, dict) and result_item.get("type") == "text":
                            text_value = _strip_flow_transition_payloads(result_item.get("text", ""))
                            if text_value and text_value != "IN_PROGRESS":
                                text_parts.append(text_value)

            return " ".join(text_parts).strip()

        if isinstance(content, dict):
            text_value = content.get("text")
            if text_value is not None:
                return _strip_flow_transition_payloads(text_value)

        return _strip_flow_transition_payloads(content)
    
    # Websocket-front transcript event bridge:
    # keep emitting the legacy transcript events while using shared run_bot pipeline.
    last_agent_transcript_sent = None
    async def _send_transcript_event(speaker: str, text: str, timestamp: Optional[str] = None):
        nonlocal last_agent_transcript_sent
        try:
            from datetime import datetime as _dt
            if not custom_transport or not hasattr(custom_transport, "send_trigger"):
                return
            content = (text or "").strip()
            if not content:
                return
            speaker_norm = "assistant" if speaker == "assistant" else "user"
            if speaker_norm == "assistant" and content == last_agent_transcript_sent:
                logger.debug("📝 Skipping duplicate assistant transcript websocket event")
                return
            event_data = {
                "event": "agent_transcript" if speaker_norm == "assistant" else "user_transcript",
                "message_content": content,
                "sender_type": "agent" if speaker_norm == "assistant" else "user",
                "timestamp": timestamp or _dt.now().isoformat(timespec="microseconds"),
            }
            await custom_transport.send_trigger(event_data)
            if speaker_norm == "assistant":
                last_agent_transcript_sent = content
        except Exception as event_err:
            logger.debug(f"⚠️ Failed sending transcript websocket event: {event_err}")
    
    # Emit user transcript websocket events from the canonical transcript source.
    # Assistant events are emitted from raw LLM frames to preserve full LLM output
    # (including content that may later be filtered before TTS).
    original_add_transcript = call_logger.add_transcript
    def _add_transcript_and_emit(speaker, text, *args, **kwargs):
        result = original_add_transcript(speaker, text, *args, **kwargs)
        try:
            speaker_norm = (speaker or "").lower()
            if speaker_norm == "user":
                asyncio.create_task(_send_transcript_event(speaker_norm, text))
        except Exception as hook_err:
            logger.debug(f"⚠️ Transcript event hook failed: {hook_err}")
        return result
    call_logger.add_transcript = _add_transcript_and_emit

    class LLMTranscriptEventProcessor(FrameProcessor):
        """Emit assistant transcript events from raw LLM response frames."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._collecting = False
            self._chunks = []

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)

            if isinstance(frame, LLMFullResponseStartFrame):
                self._collecting = True
                self._chunks = []
            elif isinstance(frame, LLMTextFrame) and self._collecting:
                text_chunk = getattr(frame, "text", "")
                if text_chunk:
                    self._chunks.append(text_chunk)
            elif isinstance(frame, LLMFullResponseEndFrame) and self._collecting:
                self._collecting = False
                full_text = "".join(self._chunks).strip()
                self._chunks = []
                if full_text:
                    await _send_transcript_event("assistant", full_text)

            await self.push_frame(frame, direction)

    async def capture_transcript_updates():
        """Monitor context messages and add them to transcript with health checks"""
        from datetime import datetime, timezone

        def _extract_role_and_content(message):
            """Extract role/content from dict messages and provider-specific objects (e.g. Gemini Content)."""
            if isinstance(message, dict):
                return message.get("role", ""), message.get("content", "")

            role = getattr(message, "role", "")
            if not role:
                return "", ""

            # Gemini uses role='model' for assistant turns.
            if role == "model":
                role = "assistant"

            parts = getattr(message, "parts", None)
            if isinstance(parts, list):
                text_parts = []
                for part in parts:
                    text_value = getattr(part, "text", None)
                    if text_value:
                        text_parts.append(str(text_value).strip())
                return role, " ".join(p for p in text_parts if p).strip()

            return role, ""
        
        task_start_time = datetime.now(timezone.utc)
        
        # Track last speaker to detect incorrect role transitions during interruptions
        last_speaker = None
        # Detect in-place assistant content updates when message count stays constant.
        last_assistant_signature = None
        
        try:
            current_length = len(context.messages)
            logger.info(f"📝 Starting transcript capture for context with {current_length} initial messages")
            
            # Health check variables
            health_check_counter = 0
            last_activity_time = datetime.now(timezone.utc)
            last_transcript_count = 0
            health_check_interval = 50  # Log health every 50 iterations (5 seconds)
            stall_warning_threshold = 300  # Warn if no transcript updates for 30 seconds
            max_stall_time = 600  # Stop warning after 10 minutes of no activity (call likely ended)
            max_task_lifetime = 7200  # Exit task after 2 hours (safety limit to prevent runaway tasks)
            stall_warnings_logged = 0
            max_stall_warnings = 5  # Only log first 5 stall warnings to avoid log spam
            
            while True:
                try:
                    health_check_counter += 1
                    current_time = datetime.now(timezone.utc)
                    
                    # Safety check: Exit task if running for more than max_task_lifetime
                    task_lifetime = (current_time - task_start_time).total_seconds()
                    if task_lifetime > max_task_lifetime:
                        logger.warning(
                            f"⚠️ Transcript capture task exceeded maximum lifetime ({max_task_lifetime}s / {max_task_lifetime/3600:.1f}h). "
                            f"Exiting gracefully to prevent runaway task. "
                            f"Captured {len(call_logger.transcript) if hasattr(call_logger, 'transcript') else 0} transcript entries."
                        )
                        break  # Exit the while loop gracefully
                    
                    # Periodic health check logging
                    if health_check_counter % health_check_interval == 0:
                        current_transcript_count = len(call_logger.transcript) if hasattr(call_logger, 'transcript') else 0
                        time_since_activity = (current_time - last_activity_time).total_seconds()
                        
                        # Only log health checks if call is still active (activity within last 10 minutes)
                        if time_since_activity < max_stall_time:
                            logger.info(
                                f"📝 Transcript capture health check #{health_check_counter}: "
                                f"context_messages={len(context.messages)}, "
                                f"transcript_entries={current_transcript_count}, "
                                f"last_activity={time_since_activity:.1f}s ago"
                            )
                        
                        # CRITICAL: Warn if transcript hasn't grown in a while but context has messages
                        # Only warn for first 5 occurrences and only if stall time < max_stall_time
                        if (len(context.messages) > 5 and 
                            current_transcript_count == last_transcript_count and
                            time_since_activity > stall_warning_threshold and
                            time_since_activity < max_stall_time and
                            stall_warnings_logged < max_stall_warnings):
                            
                            logger.error(
                                f"❌ CRITICAL: Transcript capture STALLED! "
                                f"No new transcript entries for {time_since_activity:.1f}s "
                                f"despite {len(context.messages)} context messages. "
                                f"Current transcript: {current_transcript_count} entries. "
                                f"This indicates a problem with context.messages not being updated!"
                            )
                            stall_warnings_logged += 1
                            
                            if stall_warnings_logged >= max_stall_warnings:
                                logger.warning(
                                    f"⚠️ Stall warning limit reached ({max_stall_warnings}), "
                                    f"suppressing further stall warnings for this call to prevent log spam"
                                )
                        
                        # If call has been inactive for more than max_stall_time * 2 (20 minutes), exit gracefully
                        # This prevents the task from running forever on calls that never properly cleaned up
                        if time_since_activity > (max_stall_time * 2):
                            logger.info(
                                f"📝 Transcript capture task exiting: inactive for {time_since_activity:.1f}s ({time_since_activity/60:.1f} min). "
                                f"Call likely ended but task was not cancelled. "
                                f"Captured {current_transcript_count} transcript entries total."
                            )
                            break  # Exit the while loop gracefully
                        elif time_since_activity > max_stall_time:
                            if health_check_counter % (health_check_interval * 10) == 0:  # Log every 50 seconds instead of 5
                                logger.debug(
                                    f"📝 Transcript capture task still running but inactive for {time_since_activity:.1f}s "
                                    f"(call likely ended, waiting for cleanup)"
                                )
                        
                        last_transcript_count = current_transcript_count
                    
                    if len(context.messages) > current_length:
                        # Process all new messages
                        for i in range(current_length, len(context.messages)):
                            new_message = context.messages[i]

                            role, content = _extract_role_and_content(new_message)
                            
                            # Skip messages without content (like function calls)
                            if not content:
                                logger.debug(f"📝 Skipping message without content: role={role}")
                                continue
                            
                            content = _normalize_transcript_message_content(content)
                            if content:
                                # Only include actual user and assistant messages in transcript
                                # Skip tool status messages, function calls, and other system messages
                                if role.lower() in ["user", "assistant"]:
                                    # Map role to speaker for transcript
                                    speaker = "user" if role.lower() == "user" else "assistant"
                                    
                                    # Validate role transitions to prevent misattribution during interruptions
                                    # If we see assistant -> user -> assistant in quick succession, it might indicate
                                    # an interruption where messages arrived out of order
                                    if last_speaker and last_speaker != speaker:
                                        # Role transition detected - log for debugging
                                        logger.debug(f"📝 Role transition: {last_speaker} -> {speaker} (content: {content[:50]}...)")
                                    
                                    # Add transcript entry. add_transcript() already
                                    # calls log_transcript_entry() which emits a
                                    # readable INFO line with speaker + text, so
                                    # this audit line is duplicated noise — keep
                                    # at DEBUG for grep-ability without re-emit.
                                    call_logger.add_transcript(speaker, content)
                                    logger.debug(f"📝 ✅ Added transcript: {speaker} - {content[:50]}...")
                                    
                                    # Update last speaker for next iteration
                                    last_speaker = speaker
                                    
                                    # Update activity time
                                    last_activity_time = datetime.now(timezone.utc)
                                    
                                    # Add small delay after assistant messages to prevent mixing consecutive responses
                                    if speaker == "assistant":
                                        await asyncio.sleep(0.05)  # 50ms delay to prevent rapid consecutive assistant messages from mixing
                                else:
                                    logger.debug(f"📝 Skipping non-transcript message: role={role}, content={content[:50]}...")
                        
                        current_length = len(context.messages)
                        logger.debug(f"📝 Updated current_length to {current_length}")
                    elif context.messages:
                        # Some providers update the latest assistant message in place.
                        latest = context.messages[-1]
                        latest_role, latest_content = _extract_role_and_content(latest)
                        if (latest_role or "").lower() == "assistant":
                            latest_signature = repr(latest_content)
                            if latest_signature != last_assistant_signature and latest_content:
                                last_assistant_signature = latest_signature
                                normalized = _normalize_transcript_message_content(latest_content)
                                if normalized:
                                    call_logger.add_transcript("assistant", normalized)
                                    # In-place update path — same reasoning as
                                    # the audit line above; demote to DEBUG.
                                    logger.debug(
                                        f"📝 ✅ Added transcript (assistant in-place update): assistant - {normalized[:50]}..."
                                    )
                                    last_speaker = "assistant"
                                    last_activity_time = datetime.now(timezone.utc)
                    
                    await asyncio.sleep(0.1)
                except Exception as e:
                    logger.error(f"❌ Error in transcript capture loop: {e}")
                    import traceback
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    # Don't crash - keep trying
                    await asyncio.sleep(1)
        except Exception as e:
            logger.critical(f"❌ CRITICAL: Transcript capture task crashed completely: {e}")
            import traceback
            logger.critical(f"Traceback: {traceback.format_exc()}")

    async def ensure_call_logging():
        """Ensure call logging happens even if call doesn't end properly."""
        try:
            # Wait long enough to avoid prematurely finalizing active calls.
            # This is only a safety fallback for truly stuck sessions.
            fallback_timeout_seconds = int(os.getenv("CALL_LOGGING_FALLBACK_TIMEOUT_SECONDS", "7200"))
            await asyncio.sleep(fallback_timeout_seconds)
            
            # If we reach here, the call has exceeded fallback timeout
            # Check if the transcript capture task is still running
            if not transcript_task.done():
                logger.warning(
                    f"⏰ Call {call_id} exceeded fallback timeout "
                    f"({fallback_timeout_seconds}s), ensuring call logging..."
                )
                # Check transport for ANSWER status (transport is available at runtime via closure)
                if custom_transport and hasattr(custom_transport, '_call_status') and custom_transport._call_status == "ANSWER":
                    call_logger.set_status("ANSWER")
                    logger.info(f"📞 Updated call status to ANSWER from transport for call {call_id}")
                
                # CRITICAL: Store transcript/convo before sending final log
                if call_logger and hasattr(call_logger, 'transcript') and call_logger.transcript:
                    try:
                        # Prepare chat array from transcript (matching webhook format)
                        chat = _prepare_chat_from_transcript(call_logger.transcript)
                        
                        # Calculate chars_used
                        chars_used = sum(len(entry.get("text", "")) for entry in call_logger.transcript)
                        
                        # Use metadata_call_id or call_id for MongoDB lookup
                        mongo_call_id = call_logger.metadata_call_id if hasattr(call_logger, 'metadata_call_id') and call_logger.metadata_call_id else call_logger.call_id
                        
                        # Store transcript immediately before sending logs
                        transcript_stored = await store_complete_transcript(
                            mongo_call_id,
                            call_logger.transcript,
                            chat=chat,
                            chars_used=chars_used
                        )
                        if transcript_stored:
                            logger.info(f"✅ Transcript/convo stored before send_final_log in timeout task for call {call_id} ({len(call_logger.transcript)} entries)")
                        else:
                            logger.warning(f"⚠️ Failed to store transcript/convo before send_final_log in timeout task for call {call_id}")
                    except Exception as transcript_err:
                        logger.warning(f"⚠️ Failed to store transcript/convo before send_final_log in timeout task for call {call_id}: {transcript_err}")
                
                fallback = context.messages if (context and hasattr(context, "messages") and context.messages) else None
                call_logger.ensure_end_time("timeout_fallback")
                # Timeout fallback can fire while media is still flowing in edge/race cases
                # (for example transient transport issues). Sending cost from this path can
                # emit partial/zero usage snapshots before final metrics settle. Keep cost
                # webhook delivery restricted to true finalization paths (disconnect/error/finally).
                logger.info(
                    f"💰 Skipping cost webhook send from timeout fallback for call {call_id}; "
                    "will send during finalization flow"
                )
                await call_logger.send_final_log(fallback_messages=fallback, defer_active_call_release=True)
                
        except Exception as e:
            logger.error(f"❌ Error in call logging timeout: {e}")
    
    # Start the timeout task
    timeout_task = asyncio.create_task(ensure_call_logging())

    # Transport must be provided by caller (from connection.py)
    # The transport is created in connection.py with SAN-optimized settings
    if not custom_transport:
        logger.error("❌ No transport provided! Transport must be created by caller.")
        raise ValueError("custom_transport is required")
    
    transport = custom_transport

    # Define helper function to check and update call status from transport
    def check_and_update_call_status():
        """Check transport for ANSWER status and update call_logger if needed."""
        if transport and hasattr(transport, '_call_status') and transport._call_status == "ANSWER":
            call_logger.set_status("ANSWER")
            logger.info(f"📞 Updated call status to ANSWER from transport for call {call_id}")

    async def _send_cost_webhooks_safely(source: str) -> None:
        """Best-effort cost sending that tolerates teardown cancellation."""
        try:
            # Keep finalized cost snapshot on call_logger independent of webhook status.
            call_logger.set_final_cost_data(cost_tracker.get_final_cost_data())
        except Exception as snapshot_err:
            logger.debug(f"⚠️ Failed to set cost snapshot before webhook send for call {call_id}: {snapshot_err}")
        try:
            cost_tracker.log_totals()
            # Keep cost sending alive even if outer teardown task is being cancelled.
            await asyncio.shield(cost_tracker.send_cost_webhooks())
            call_logger.set_final_cost_data(cost_tracker.get_final_cost_data())
            logger.debug(f"💰 Cost webhook send completed from {source} for call {call_id}")
        except asyncio.CancelledError:
            logger.warning(f"⚠️ Cost webhook send cancelled in {source} for call {call_id} - attempting direct retry")
            try:
                await cost_tracker.send_cost_webhooks()
                call_logger.set_final_cost_data(cost_tracker.get_final_cost_data())
            except Exception:
                logger.warning(f"⚠️ Cost webhook retry also failed in {source} for call {call_id}")
        except Exception as e:
            logger.warning(f"⚠️ Error sending cost webhooks in {source} for call {call_id}: {e}")

    # Set transport reference for function calls 
    llm._transport = transport
    llm._session_id = call_id
    
    # Get provider and agent identifiers from config
    provider = 3  # Default to provider 3
    agent_identifier: Optional[str] = None
    metadata_block: Optional[dict] = None
    call_data_block: dict = {}
    full_agent_config = None

    if call_info:
        full_agent_config = call_info.get("full_agent_config")
        agent_identifier = call_info.get("agent_id") or call_info.get("agentId")
        metadata_block = call_info.get("metadata") if isinstance(call_info.get("metadata"), dict) else None
        call_data_block = call_info.get("callData", {}) if isinstance(call_info.get("callData"), dict) else {}

    if full_agent_config and isinstance(full_agent_config, dict):
        call_data_block = full_agent_config.get("callData", {}) or call_data_block

    if call_data_block:
        provider = call_data_block.get("provider", provider)
        metadata_block = call_data_block.get("metadata") if isinstance(call_data_block.get("metadata"), dict) else metadata_block
        agent_identifier = (
            agent_identifier
            or call_data_block.get("agent_id")
            or (metadata_block.get("agent_id") if metadata_block else None)
        )

    if agent_config and "callData" in agent_config and isinstance(agent_config["callData"], dict):
        call_data_from_agent = agent_config["callData"]
        provider = call_data_from_agent.get("provider", provider)
        if not agent_identifier:
            agent_identifier = call_data_from_agent.get("agent_id")
            if not agent_identifier and isinstance(call_data_from_agent.get("metadata"), dict):
                agent_identifier = call_data_from_agent["metadata"].get("agent_id")

    if agent_identifier is not None:
        agent_identifier = str(agent_identifier).strip() or None

    # Store call details on the transport for function handlers.
    # Preserve any provider-specific values (e.g. Twilio credentials/call_sid)
    # that may already be attached by telephony adapters before run_bot().
    existing_call_info = getattr(transport, "_call_info", {})
    if not isinstance(existing_call_info, dict):
        existing_call_info = {}
    transport._call_info = dict(existing_call_info)
    transport._call_info.update({
        "callId": call_id,
        "provider": provider,
    })
    if agent_identifier:
        transport._call_info["agent_id"] = agent_identifier
    if metadata_block:
        transport._call_info["metadata"] = metadata_block
    if call_data_block:
        transport._call_info["callData"] = call_data_block

    # Store agent configuration references on the transport
    if agent_config:
        transport._agent_config = agent_config
    if full_agent_config:
        transport._full_agent_config = full_agent_config

    # Propagate agent identifier to the LLM for function fallback
    if agent_identifier:
        llm._agent_id = agent_identifier
        if not getattr(llm, "_initial_agent_id", None):
            llm._initial_agent_id = agent_identifier
    
    # Register functions after transport is set up 
    from services.function_registry import register_dynamic_functions
    llm._disable_knowledge_base_function = kb_prefetch_enabled
    
    # Get functions config from agent config
    functions_config = []
    if agent_config and "assistant" in agent_config:
        functions_config = agent_config["assistant"].get("functions", [])
    
    # Register functions (internal functions are always registered)
    register_dynamic_functions(llm, functions_config)
    logger.info(f"✅ Registered {len(functions_config)} dynamic functions and internal functions")
    
    # Register MCP tools if available for this call
    try:
        from core.mcp_calling import register_mcp_tools_for_call, _mcp_responses
        # Try to get metadata call_id from call_info or agent_config
        metadata_call_id = None
        if metadata_block and isinstance(metadata_block, dict):
            metadata_call_id = metadata_block.get("call_id")
        if not metadata_call_id and call_data_block:
            metadata_call_id = call_data_block.get("metadata", {}).get("call_id") if isinstance(call_data_block.get("metadata"), dict) else None

        # First, attempt immediate registration (cheap no-op if MCP not ready yet)
        register_mcp_tools_for_call(llm, call_id, metadata_call_id=metadata_call_id)

        # Lookup keys for MCP response: only OUR call/session identifiers (never MCP response body's session_id).
        # Common key: run_bot's call_id. Connect/callers store under this so we find by call_id first.
        mcp_lookup_keys = [call_id]
        if metadata_call_id and metadata_call_id not in mcp_lookup_keys:
            mcp_lookup_keys.append(metadata_call_id)
        if call_data_block and isinstance(call_data_block, dict):
            for key in ("call_session_id", "session_id"):
                sid = call_data_block.get(key)  # our telephony session id (e.g. Ozonetel), not MCP's session_id
                if sid and str(sid) not in mcp_lookup_keys:
                    mcp_lookup_keys.append(str(sid))

        # Then, schedule a background task to retry registration once MCP initialize finishes
        async def _register_mcp_tools_background():
            """Retry MCP tool registration after MCP initialize completes (non-blocking).
            When registration succeeds, push LLMSetToolsFrame so the pipeline context uses updated tools.
            """
            try:
                # Poll for MCP response (Asterisk MCP init can take 4+ seconds; poll up to ~12s)
                for _ in range(40):
                    found_key = next((k for k in mcp_lookup_keys if k in _mcp_responses), None)
                    if found_key is not None:
                        # Use found key so lookup succeeds (response may be stored under session_id)
                        register_mcp_tools_for_call(
                            llm,
                            found_key,
                            metadata_call_id=call_id if call_id != found_key else metadata_call_id,
                        )
                        logger.info(f"✅ MCP tools registered in background for call_id={call_id} (found_key={found_key})")
                        # Update pipeline context with new tools so next LLM request uses MCP tools (Option 2)
                        new_schema = None
                        try:
                            if hasattr(llm, "get_function_tools"):
                                new_schema = llm.get_function_tools()
                            if not new_schema:
                                new_schema = get_llm_tools(llm)
                        except Exception as schema_err:
                            logger.warning(f"⚠️ Failed to get updated tools schema after MCP registration: {schema_err}")
                        if new_schema is not None:
                            # Wait for pipeline task to be set (it is created after this background task starts)
                            for _ in range(20):
                                pipeline_task = getattr(transport, "_task", None)
                                if pipeline_task is not None:
                                    try:
                                        await pipeline_task.queue_frame(LLMSetToolsFrame(tools=new_schema))
                                        logger.info(f"✅ Pushed LLMSetToolsFrame for call_id={call_id} (context updated with MCP tools)")
                                    except Exception as push_err:
                                        logger.warning(f"⚠️ Failed to push LLMSetToolsFrame: {push_err}")
                                    break
                                await asyncio.sleep(0.2)
                            else:
                                logger.debug(f"⚠️ Pipeline task not available to push LLMSetToolsFrame for call_id={call_id}")
                        break
                    await asyncio.sleep(0.3)
            except Exception as bg_err:
                logger.warning(f"⚠️ Background MCP tool registration failed: {bg_err}")

        asyncio.create_task(_register_mcp_tools_background())
    except Exception as mcp_tools_err:
        logger.warning(f"⚠️ Failed to register MCP tools: {mcp_tools_err}")
    
    # Check if flow builder is enabled - only if prompt_type == 2
    prompt_type = None
    flow_config = None
    if agent_config and "assistant" in agent_config:
        assistant_config = agent_config["assistant"]
        prompt_type = assistant_config.get("prompt_type")
        flow_config = assistant_config.get("flow")
    
    # Only use FlowBuilder if prompt_type is 2 and flow_config is present
    use_flow_builder = (prompt_type == 2) and flow_config is not None
    
    if use_flow_builder:
        # Register placeholder function that will be replaced by FlowBuilder
        async def placeholder_transition_to_node(params):
            """Placeholder - will be replaced by FlowBuilder"""
            await params.result_callback({
                "success": False,
                "error": "FlowBuilder not yet initialized"
            })
        llm.register_function("transition_to_node", placeholder_transition_to_node)
        logger.info("✅ Registered placeholder transition_to_node function (will be replaced by FlowBuilder)")
    elif flow_config and prompt_type != 2:
        logger.info(f"📝 Flow config present but prompt_type is {prompt_type} (not 2) - using normal flow without FlowBuilder")

    # Create LLM context and aggregator with tools (after function registration)
    config_dict = {"system_prompt": system_message}
    
    # Get tools from LLM service
    tools_schema = None
    if hasattr(llm, 'get_function_tools'):
        try:
            tools_schema = llm.get_function_tools()
        except Exception as e:
            logger.warning(f"Failed to get function tools from LLM service: {e}")
    
    if not tools_schema:
        # Fallback: use our custom get_llm_tools function
        try:
            tools_schema = get_llm_tools(llm)
        except Exception as e:
            logger.warning(f"Failed to get function tools using fallback: {e}")
    
    context, context_aggregator = create_llm_context_and_aggregator(llm, config_dict, tools_schema)

    # Start transcript capture task (context must exist first)
    if context is None:
        logger.critical(f"❌ CRITICAL: Cannot start transcript capture - context is None for call {call_id}")
    elif not hasattr(context, 'messages'):
        logger.critical(f"❌ CRITICAL: Cannot start transcript capture - context has no 'messages' attribute for call {call_id}")
    else:
        logger.info(f"📝 Context validated: {len(context.messages)} initial messages for call {call_id}")
    transcript_task = asyncio.create_task(capture_transcript_updates())
    logger.info("📝 Started transcript capture task")
    def transcript_task_done_callback(task):
        try:
            if task.cancelled():
                logger.warning(f"⚠️ Transcript capture task was cancelled for call {call_id}")
            elif task.exception():
                exception = task.exception()
                logger.critical(
                    f"❌ CRITICAL: Transcript capture task died with exception for call {call_id}: {exception}\n"
                    f"This means NO TRANSCRIPT will be captured! Check logs for root cause."
                )
                import traceback
                logger.critical(f"Traceback: {traceback.format_exc()}")
            else:
                logger.warning(f"⚠️ Transcript capture task completed unexpectedly for call {call_id} (shouldn't happen - it should run forever)")
        except Exception as e:
            logger.error(f"Error in transcript task callback for call {call_id}: {e}")
    transcript_task.add_done_callback(transcript_task_done_callback)
    async def verify_transcript_task_started():
        await asyncio.sleep(0.5)
        if transcript_task.done():
            if transcript_task.cancelled():
                logger.critical(f"❌ CRITICAL: Transcript capture task was cancelled immediately after start for call {call_id}")
            elif transcript_task.exception():
                logger.critical(f"❌ CRITICAL: Transcript capture task crashed immediately after start for call {call_id}: {transcript_task.exception()}")
            else:
                logger.warning(f"⚠️ Transcript capture task completed immediately after start for call {call_id}")
        else:
            logger.debug(f"✅ Transcript capture task verified running for call {call_id}")
    asyncio.create_task(verify_transcript_task_started())

    # ===== Flow Builder Integration (Optional) =====
    # Create TTS Injector ONLY if FlowBuilder is enabled (used by FlowBuilder for speak nodes)
    tts_injector = None
    
    if use_flow_builder:
        logger.info("🎯 Flow builder enabled (prompt_type=2) - using graph-based conversation flow")
        from agents.processors.flow_builder import FlowBuilder
        
        # Create TTS Injector for FlowBuilder speak nodes
        tts_injector = TTSInjector()
        logger.info("✅ TTS Injector created for FlowBuilder speak nodes")
        
        # Extract call_id from transport or call_info for hangup functionality
        flow_call_id = call_id
        if not flow_call_id and hasattr(transport, '_call_info'):
            call_info = getattr(transport, '_call_info', {})
            flow_call_id = call_info.get("callId") or call_info.get("call_id")
        
        # Wrap context aggregator with flow builder
        # FlowBuilder will intercept frames and dynamically update prompts per node
        context_aggregator = FlowBuilder(
            context=context,
            context_aggregator=context_aggregator,
            global_prompt=system_message,
            flow_config=flow_config,
            llm_service=llm,  # Pass LLM service to register function tool (replaces placeholder)
            tts_injector=tts_injector,  # Pass TTS injector for speak nodes
            transport=transport,  # Pass transport for hangup functionality
            call_id=flow_call_id  # Pass call_id for hangup functionality
        )
        logger.info(f"✅ Flow builder initialized with {len(flow_config.get('nodes', {}))} nodes")
    else:
        if prompt_type == 1:
            logger.info("📝 Normal flow mode (prompt_type=1) - using standard single-prompt mode")
        elif prompt_type is None:
            logger.info("📝 Flow builder not configured (no prompt_type specified) - using standard single-prompt mode")
        else:
            logger.info(f"📝 Flow builder not enabled (prompt_type={prompt_type}, requires 2) - using standard single-prompt mode")
    # ===== End Flow Builder Integration =====

    # Store context and task on transport for function handlers (e.g., hangup_call)
    transport._context = context
    # task will be stored after it's created below

    # Create voicemail detector if enabled in config
    voicemail_config = None
    voicemail_detector = None
    if agent_config:
        assistant_config = agent_config.get("assistant", {}) or {}
        voicemail_settings = assistant_config.get("voicemail") or {}
        if voicemail_settings.get("enabled", True):
            from unleashx.extensions.voicemail.voicemail_detector import VoicemailDetectionConfig
            voicemail_message = voicemail_settings.get("message", "I am ending the call as it is going to the voicemail.")
            voicemail_config = VoicemailDetectionConfig(
                enabled=True,
                message=voicemail_message,
            )
            voicemail_detector = VoicemailDetector(
                llm=llm,
                config=voicemail_config,
                call_logger=call_logger,
                transport=transport,
                call_id=call_id
            )
            logger.info("📞 Voicemail detector initialized and enabled")
        else:
            logger.info("📞 Voicemail detection disabled in config")
    else:
        logger.info("📞 Voicemail detection skipped (no agent config)")

    # Create user idle processor if ideal_case is configured (now that transport is available)
    user_idle = None
    if agent_config and agent_config.get("assistant", {}).get("ideal_case"):
        user_idle = create_user_idle_processor(agent_config["assistant"], llm, transport, call_logger)
        logger.info("⏰ User idle processor created from ideal_case configuration")
    else:
        logger.info("⏰ No ideal_case configuration found, skipping user idle processor")

    # KB prefetch configuration: when enabled, prefetch KB on every user turn
    # (subject to a fast min-word pre-check) and inject context before LLM.
    assistant_config = agent_config.get("assistant", {}) if agent_config else {}
    kb_prefetch_enabled = bool(assistant_config.get("is_knowledgebase", False))
    kb_llm_config = assistant_config.get("llm", {}) if isinstance(assistant_config.get("llm", {}), dict) else {}
    _main_llm_service = str(kb_llm_config.get("service", "") or "").strip().lower()
    # AWS Bedrock chat uses Converse: messages may only be user/assistant (no role=system in messages[]).
    kb_inject_prepend_into_user = _main_llm_service in {"aws", "bedrock"}
    kb_prefetch_processor = KBPrefetchProcessor(
        enabled=kb_prefetch_enabled,
        context=context,
        agent_id=getattr(llm, "_initial_agent_id", None) or getattr(llm, "_agent_id", None),
        top_k=3,
        min_words=2,
        kb_inject_prepend_into_user=kb_inject_prepend_into_user,
        query_rewriter=(
            lambda user_text: rewrite_query_for_kb_with_bedrock_qwen(user_text, llm_config=kb_llm_config)
        ),
    )
    if kb_prefetch_enabled:
        logger.info(
            "📚 KB prefetch enabled via assistant.is_knowledgebase=true "
            "(min_words=2, top_k=3, main_llm_service='{}', kb_inject={})",
            _main_llm_service or "(default)",
            "prepend_user" if kb_inject_prepend_into_user else "system_message",
        )
    else:
        logger.info("📚 KB prefetch disabled (assistant.is_knowledgebase=false)")

    # Set up audio queue status callback for STT mute filter
    # Prefer SAN audio handler; then Asterisk/Ozontel audio pipeline; fall back to TTS audio queue; default to empty
    def get_audio_queue_status() -> tuple[bool, float]:
        """Return (queue_is_empty, estimated_remaining_seconds)."""
        return (True, 0.0)

    if hasattr(transport, '_san_audio_handler') and transport._san_audio_handler:
        san_audio_handler = transport._san_audio_handler

        def get_audio_queue_status() -> tuple[bool, float]:  # type: ignore[redefined-outer-name]
            """Get audio queue status from SAN audio handler."""
            try:
                is_empty = san_audio_handler.is_audio_queue_empty()
                remaining_time = san_audio_handler.get_remaining_queue_time()
                return (is_empty, remaining_time)
            except Exception as e:
                logger.debug(f"Error getting SAN audio queue status: {e}")
                return (True, 0.0)
    elif hasattr(transport, '_audio_pipeline') and transport._audio_pipeline:
        # Use Asterisk/Ozontel audio pipeline (same interface as SAN audio handler)
        audio_pipeline = transport._audio_pipeline

        def get_audio_queue_status() -> tuple[bool, float]:  # type: ignore[redefined-outer-name]
            """Get audio queue status from Asterisk/Ozontel audio pipeline."""
            try:
                is_empty = audio_pipeline.is_audio_queue_empty()
                remaining_time = audio_pipeline.get_remaining_queue_time()
                return (is_empty, remaining_time)
            except Exception as e:
                logger.debug(f"Error getting Asterisk/Ozontel audio queue status: {e}")
                return (True, 0.0)
    elif hasattr(tts, "_audio_queue"):
        # Use TTS audio queue as a fallback when SAN/Asterisk queue is unavailable
        def get_audio_queue_status() -> tuple[bool, float]:  # type: ignore[redefined-outer-name]
            try:
                queue = getattr(tts, "_audio_queue", None)
                if queue:
                    queue_size = queue.qsize()
                    is_empty = queue_size == 0
                    # Rough estimate: assume ~20ms per audio chunk if unknown
                    remaining_time = queue_size * 0.02
                    return (is_empty, remaining_time)
            except Exception as e:
                logger.debug(f"Error getting TTS audio queue status: {e}")
            return (True, 0.0)

    if stt_mute_filter:
        stt_mute_filter.set_audio_queue_status_callback(get_audio_queue_status)
        # Determine which queue is being used for logging
        if hasattr(transport, '_san_audio_handler') and transport._san_audio_handler:
            queue_source = "SAN audio handler"
        elif hasattr(transport, '_audio_pipeline') and transport._audio_pipeline:
            queue_source = "Asterisk/Ozontel audio pipeline"
        elif hasattr(tts, "_audio_queue"):
            queue_source = "TTS audio queue (fallback)"
        else:
            queue_source = "default (no queue)"
        logger.info(f"🔇 STT mute filter configured with audio queue status callback ({queue_source}) for accurate unmute timing")
    
    # Pipeline optimized for telephony
    # Note: Pipeline order is critical for voicemail detection during STT mute:
    # 1. STT is placed FIRST so it always generates transcriptions (even when muted)
    # 2. voicemail_detector is placed AFTER STT (before mute filter) so it receives all transcriptions
    # 3. stt_mute_filter is placed AFTER voicemail_detector to block transcriptions from main pipeline/LLM when muted
    #    This allows voicemail detection to work during assistant speech while preventing user transcriptions
    #    from reaching the LLM until after the first bot message completes.
    # 4. transcription_block_filter is placed AFTER stt_mute_filter but BEFORE aggregator to block transcriptions
    #    that don't meet interruption strategy requirements
    # Expose the speech-to-speech flag on the transport so downstream helpers
    # (e.g. the hangup routine) can adapt — there's no separate TTS to route a
    # goodbye through, and the model won't "start speaking" again on hangup.
    try:
        transport._is_speech_to_speech = is_speech_to_speech
    except Exception:
        pass

    pipeline_components = [
        transport.input(),
        rtvi,
    ]
    # Speech-to-speech LLMs (e.g. Gemini Live) ingest raw audio directly and do
    # their own transcription, so STT and all STT-dependent processors are
    # skipped. Audio flows straight from transport.input() to the LLM.
    if not is_speech_to_speech:
        # Add STT first so it always generates transcriptions (even when muted)
        pipeline_components.append(stt)

        # Add voicemail detector right after STT (before mute filter) so it receives all transcriptions
        if voicemail_detector and voicemail_detector.detector():
            pipeline_components.append(voicemail_detector.detector())
            logger.info("📞 Voicemail detector added to pipeline after STT (receives all transcriptions)")

        # Add STT mute filter AFTER STT and voicemail detector to block transcriptions from main pipeline when muted
        # This way: STT always generates text -> voicemail detector always receives text -> mute filter blocks text from LLM when muted
        if stt_mute_filter:
            pipeline_components.append(stt_mute_filter)
            logger.info("🔇 STT mute filter added after STT and voicemail detector (blocks transcriptions from main pipeline when muted)")

        # Add transcription block filter if it exists (created in connection.py for SAN audio)
        if hasattr(transport, '_transcription_block_filter') and transport._transcription_block_filter:
            pipeline_components.append(transport._transcription_block_filter)
            logger.info("🚫 Transcription block filter added to pipeline (blocks transcriptions that don't meet strategy requirements)")
    else:
        logger.info("🎤 Speech-to-speech: skipping STT, voicemail detector, and STT mute filter")
    
    # Conditionally install the call-start gatekeeper. Two processors:
    # CallStartRouter sits BEFORE the LLM and uses phrase matching to
    # decide the initial mode (so there's no classifier LLM round-trip
    # — the first turn pays for at most one LLM call, just like a
    # normal call). GatekeeperProcessor sits AFTER the LLM and watches
    # for bot-completion control tags. FlowBuilder has its own
    # scripted opening, so both processors are skipped when FlowBuilder
    # is active.
    # Mutable cell holding "has the initial greeting been delivered yet"
    # — used both by the pre-LLM router (to decide whether to block the
    # LLM call so the host can deliver the greeting) and by
    # _deliver_initial_greeting() to avoid double-delivery.
    _greeting_delivered = {"value": False}

    call_start_gatekeeper = None
    call_start_router = None
    if gatekeeper_enabled and is_speech_to_speech:
        logger.warning(
            "⚠️ gatekeeper (screen_call/ivr/user_starts_first) is set but the LLM is "
            "speech-to-speech; gatekeeper is skipped (it blocks the discrete LLM turn "
            "that S2S streaming doesn't have)."
        )
    elif gatekeeper_enabled and use_flow_builder:
        logger.warning(
            "⚠️ enable_screen_call / enable_ivr / user_starts_first is set but "
            "FlowBuilder is active; gatekeeper is skipped for FlowBuilder calls."
        )
    elif gatekeeper_enabled:
        from unleashx.processors.call_start_gatekeeper import (
            CallStartRouter,
            GatekeeperProcessor,
        )
        call_start_gatekeeper = GatekeeperProcessor(
            agent_system_prompt=system_message,
            ivr_enabled=enable_ivr,
            screen_call_enabled=enable_screen_call,
            ivr_goal=ivr_goal_override,
            context_provider=lambda: context,
        )
        # Block the LLM call only when the host needs to take over the
        # turn (deliver greeting first time, or replay greeting after a
        # bot exchange). Otherwise let the LLM respond to the user
        # naturally — that's the common path.
        def _should_block_on_conversation() -> bool:
            return not _greeting_delivered["value"]

        call_start_router = CallStartRouter(
            gatekeeper=call_start_gatekeeper,
            context_provider=lambda: context,
            block_on_conversation=_should_block_on_conversation,
        )
        logger.info(
            f"🚪 CallStartRouter (pre-LLM) + GatekeeperProcessor (post-LLM) installed "
            f"(user_first={user_starts_first}, ivr={enable_ivr}, screen_call={enable_screen_call})"
        )

    pipeline_components.append(context_aggregator.user())
    pipeline_components.append(kb_prefetch_processor)
    if call_start_router is not None:
        pipeline_components.append(call_start_router)
    pipeline_components.append(llm)
    if call_start_gatekeeper is not None:
        pipeline_components.append(call_start_gatekeeper)
    llm_transcript_event_processor = LLMTranscriptEventProcessor(name="llm_transcript_event_processor")
    pipeline_components.append(llm_transcript_event_processor)
    
    # Speech-to-speech LLMs emit output audio (TTSAudioRawFrame) themselves, so
    # there is no separate TTS service (and no TTS injector / voicemail gate,
    # which both depend on TTS). The LLM connects directly to transport.output().
    if not is_speech_to_speech:
        # Only add TTS injector if FlowBuilder is enabled (it needs it for speak nodes)
        if tts_injector:
            pipeline_components.append(tts_injector)
            logger.info("✅ TTS Injector added to pipeline (required for FlowBuilder speak nodes)")

        pipeline_components.extend([
            tts,
            transport.output(),
        ])
        if getattr(recording_service, "processor", None):
            pipeline_components.append(recording_service.processor)
        else:
            logger.info("🎙️ Recording processor not added to pipeline (service disabled)")
        pipeline_components.append(context_aggregator.assistant())

        # Add voicemail gate if enabled
        if voicemail_detector and voicemail_detector.gate():
            # Insert gate after TTS and before transport.output()
            tts_index = pipeline_components.index(tts)
            pipeline_components.insert(tts_index + 1, voicemail_detector.gate())
            logger.info("📞 Voicemail gate added to pipeline after TTS")

        logger.info("📞 Pipeline: STT -> (Voicemail detector if enabled) -> STT mute filter -> Context aggregator -> LLM -> TTS -> (Voicemail gate if enabled) -> Transport")
    else:
        # Speech-to-speech: LLM → transport.output() directly.
        pipeline_components.append(transport.output())
        if getattr(recording_service, "processor", None):
            pipeline_components.append(recording_service.processor)
        else:
            logger.info("🎙️ Recording processor not added to pipeline (service disabled)")
        pipeline_components.append(context_aggregator.assistant())
        logger.info("📞 Pipeline (S2S): Transport.input -> Context aggregator -> LLM (Gemini Live) -> Transport.output")
    
    # Add user idle processor if available (should be early in pipeline)
    if user_idle:
        pipeline_components.insert(1, user_idle)  # Insert after input, before rtvi
        logger.info("⏰ User idle processor added to pipeline")
    
    # Get min_words from interruption_value in agent config
    min_words = 1  # Default value
    if agent_config and "assistant" in agent_config:
        interruption_settings = agent_config["assistant"].get("interruption", {})
        interruption_value = interruption_settings.get("interruption_value")
        if interruption_value is not None and interruption_value != "":
            try:
                # Convert to int (handles both string and int)
                parsed_value = int(interruption_value)
                # If value is 0, negative, or invalid, use default
                if parsed_value > 0:
                    min_words = parsed_value
                    logger.info(f"🎯 Using interruption_value from config: {min_words} min words")
                else:
                    logger.warning(f"⚠️ interruption_value is {parsed_value} (must be > 0), using default: 1")
                    min_words = 1
            except (ValueError, TypeError):
                logger.warning(f"⚠️ Invalid interruption_value '{interruption_value}', using default: 1")
                min_words = 1
        else:
            logger.info(f"📝 No interruption_value in config (null/empty), using default: {min_words} min words")
    else:
        logger.info(f"📝 No agent config available, using default: {min_words} min words")
    
    if is_speech_to_speech:
        # Speech-to-speech barge-in is driven by the model's own real-time
        # `interrupted` signal, which the service wires directly to the
        # telephony queue stop (sub-second). The local min-words interruption
        # is transcription-gated and Gemini's transcript lags ~1-3s, so it
        # would otherwise either stop the bot seconds late OR fire after the
        # fresh reply started and cut it. NeverInterruptStrategy keeps the
        # lagged observer/aggregator from firing; the model drives the stop.
        # The service needs a transport handle to reach the audio queue.
        from unleashx.audio.interruptions.never_interrupt_strategy import (
            NeverInterruptStrategy,
        )
        interruption_strategies = [NeverInterruptStrategy()]
        try:
            llm._transport = transport
        except Exception:
            pass
        logger.info(
            "🎤 Speech-to-speech: barge-in driven by model's real-time interrupt "
            "(local transcription-gated interruption disabled)"
        )
    else:
        # The local min-words interruption is what actually clears the telephony
        # audio queue (via AudioPipelineInterruptionObserver) and stops the bot.
        interruption_strategies = [
            MinWordsInterruptionStrategy(min_words=min_words)
        ]

    pipeline = Pipeline(pipeline_components)

    # Event used to gate the initial greeting until the pipeline is ready.
    # This helps avoid a race where TTSSpeakFrame is queued before all processors
    # have received their StartFrame, which can cause the greeting to be dropped.
    pipeline_ready_event = asyncio.Event()
    
    # TTFB Metrics Observer - captures TTFB metrics and records them in call_logger
    class TTFBObserver(BaseObserver):
        """Observer that captures TTFB metrics and records them in call_logger."""
        
        def __init__(self, call_logger):
            super().__init__()
            self.call_logger = call_logger
        
        async def on_push_frame(self, data: FramePushed):
            """Capture TTFB metrics from MetricsFrame."""
            try:
                frame = data.frame
                if isinstance(frame, MetricsFrame):
                    for metric in frame.data:
                        if isinstance(metric, TTFBMetricsData):
                            processor_name = metric.processor
                            ttfb_value = metric.value
                            self.call_logger.record_ttfb(processor_name, ttfb_value)
            except Exception as e:
                logger.debug(f"⚠️ Error in TTFB observer: {e}")

    # Error Alert Observer - watches every ErrorFrame that flows upstream from
    # the STT/TTS/LLM services and fires a Google Chat alert (with call_id +
    # context). This is non-intrusive: services already push_error() upstream,
    # so a single observer covers every provider with no per-service changes.
    class ErrorAlertObserver(BaseObserver):
        """Observe ErrorFrames in the pipeline and alert to Google Chat."""

        def __init__(self, call_logger):
            super().__init__()
            self.call_logger = call_logger
            # ErrorFrames are pushed upstream through many processors, so the
            # same frame is observed multiple times; dedup by object id.
            self._seen_frame_ids: set[int] = set()

        @staticmethod
        def _classify(processor) -> tuple[str, str]:
            """Return (component, provider_label) for the erroring processor."""
            if processor is None:
                return "Pipeline", "unknown"
            cls = type(processor)
            base_names = {b.__name__ for b in cls.__mro__}
            if "STTService" in base_names:
                component = "STT"
            elif "TTSService" in base_names:
                component = "TTS"
            elif "LLMService" in base_names:
                component = "LLM"
            else:
                component = "Pipeline"
            # Prefer the service's own name attribute, fall back to class name.
            provider = getattr(processor, "name", None) or cls.__name__
            return component, str(provider)

        async def on_push_frame(self, data: FramePushed):
            try:
                frame = data.frame
                if not isinstance(frame, ErrorFrame):
                    return
                fid = id(frame)
                if fid in self._seen_frame_ids:
                    return
                self._seen_frame_ids.add(fid)
                if len(self._seen_frame_ids) > 4096:
                    self._seen_frame_ids.clear()

                processor = getattr(frame, "processor", None) or data.source
                component, provider = self._classify(processor)
                cl = self.call_logger
                fire_alert(
                    component=component,
                    provider=provider,
                    severity="FATAL" if getattr(frame, "fatal", False) else "ERROR",
                    error=str(getattr(frame, "error", frame)),
                    call_id=getattr(cl, "call_id", "") or "",
                    from_number=getattr(cl, "from_number", "") or "",
                    to_number=getattr(cl, "to_number", "") or "",
                    assistant_id=getattr(cl, "assistant_id", "") or "",
                    organization_id=getattr(cl, "organization_id", "") or "",
                )
            except Exception as e:
                logger.debug(f"⚠️ Error in ErrorAlert observer: {e}")

    # Build observers list
    # Add DetailedLatencyObserver to track complete latency breakdown (VAD→Turn→STT→LLM→TTS).
    # Pass call_logger so the observer can feed the per-turn STT pipeline latency
    # (Turn Decision → Transcript) into the webhook payload's ``average_ttfb.stt``
    # field — the MetricsFrame-based STT TTFB from streaming STT services like
    # Deepgram reports near-zero values that aren't user-meaningful.
    detailed_latency_observer = DetailedLatencyObserver(call_logger=call_logger)
    # Add CostTracker to track and log cost metrics
    # Use full_agent_config (with callData) if available, otherwise fall back to agent_config
    cost_tracker_config = full_agent_config if full_agent_config else agent_config
    cost_tracker = CostTracker(agent_config=cost_tracker_config, call_id=call_id)
    observers = [RTVIObserver(rtvi), TTFBObserver(call_logger), ErrorAlertObserver(call_logger), detailed_latency_observer, cost_tracker]
    logger.info("⏱️ DetailedLatencyObserver added to track complete latency breakdown")
    logger.info("💰 CostTracker added to track call cost metrics")
    
    # Initialize Langfuse observer (will be None if disabled)
    langfuse_observer = None
    
    # Add Langfuse observer if enabled
    if langfuse_enabled:
        langfuse_observer = LangfuseObserver(
            conversation_id=call_id,
            session_id=call_id,  # Use call_id for both conversation and session
            metadata={
                "enable_interruptions": enable_interruptions,
                "agent_config": agent_config.get("assistant", {}).get("name", "unknown") if agent_config else "unknown"
            }
        )
        observers.append(langfuse_observer)
        logger.info(f"📊 Langfuse observer added for conversation: {call_id}")
    
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
            allow_interruptions=enable_interruptions,  # Use actual interruptions config; STTMuteFilter handles greeting protection
            interruption_strategies=interruption_strategies,
        ),
        observers=observers,
        enable_tracing=otel_tracing_enabled,
        idle_timeout_secs=None,  # Disable idle timeout to prevent premature cancellation when STT is muted
    )

    # Gate initial greeting on the real pipeline lifecycle event.
    # `on_pipeline_started` fires only after StartFrame has traversed the pipeline,
    # meaning every processor has had a chance to initialize.
    @task.event_handler("on_pipeline_started")
    async def on_pipeline_started(task, frame):  # noqa: F841
        if not pipeline_ready_event.is_set():
            pipeline_ready_event.set()
            logger.info("✅ Pipeline started (StartFrame processed) - initial greeting may be sent")
    
    # Store task on transport for function handlers (e.g., hangup_call)
    transport._task = task
    
    # Store interruption strategies on transport for SAN audio handler to evaluate
    transport._interruption_strategies = interruption_strategies
    
    # Add SAN interruption observer if it exists (created in connection.py)
    if hasattr(transport, '_san_interruption_observer') and transport._san_interruption_observer:
        task.add_observer(transport._san_interruption_observer)
        logger.info("🎯 SAN interruption observer added to task for real-time strategy evaluation")
    
    # Add Asterisk interruption observer if it exists (created in asterisk_audiosocket/connect.py)
    if hasattr(transport, '_asterisk_interruption_observer') and transport._asterisk_interruption_observer:
        task.add_observer(transport._asterisk_interruption_observer)
        logger.info("🎯 Asterisk interruption observer added to task for real-time strategy evaluation")
    
    # Add interruption recovery observer after task is created (needs task reference)
    # Check if interruption recovery is enabled via environment variable (default: true for backward compatibility)
    enable_interruption_recovery = os.getenv("ENABLE_INTERRUPTION_RECOVERY", "true").lower() in ["true", "1", "yes"]
    
    if enable_interruption_recovery:
        recovery_messages = [
            "माफ़ करें, मैं आपकी बात ठीक से समझ नहीं पाई. Please दोबारा repeat करेंगे?",
            "Sorry, मैं properly सुन नहीं पाई. थोड़ा तेज़ बोल सकते हैं?",
            "मुझे खेद है, लेकिन मैं आपकी बात को पूरी तरह से समझ नहीं पाई।",
            "लगता है कुछ मिस हो गया है, Please एक बार फिर repeat करेंगे?"
        ]
        # Get timeout from environment variable, default to 3 seconds
        recovery_timeout = float(os.getenv("INTERRUPTION_RECOVERY_TIMEOUT_SECONDS", "3"))
        interruption_recovery_observer = InterruptionRecoveryObserver(
            task=task,
            timeout_seconds=recovery_timeout,
            recovery_message=recovery_messages
        )
        # Add observer to task using the add_observer method
        task.add_observer(interruption_recovery_observer)
        logger.info("🔄 InterruptionRecoveryObserver added to handle STT failures after interruptions")
    else:
        logger.info("🔄 InterruptionRecoveryObserver disabled via ENABLE_INTERRUPTION_RECOVERY flag")
    
    logger.info(f"🎙️ Pipeline configured with interruptions: {'ENABLED' if enable_interruptions else 'DISABLED'}")

    async def _deliver_initial_greeting(force_replay: bool = False) -> None:
        from unleashx.frames.frames import TTSSpeakFrame, LLMMessagesAppendFrame
        if _greeting_delivered["value"] and not force_replay:
            logger.debug("📢 Initial greeting already delivered; skipping")
            return
        if force_replay and _greeting_delivered["value"]:
            logger.info("📢 Replaying initial greeting after gatekeeper handoff")
        _greeting_delivered["value"] = True

        # Speech-to-speech LLMs (e.g. Gemini Live) generate and speak their own
        # opening greeting when the context is first set (driven by the system
        # instruction via inference_on_context_initialization). There is no TTS
        # path to inject a scripted greeting through, so we let the model greet
        # and capture its actual spoken text as the transcript.
        if is_speech_to_speech:
            # No TTS path to inject a scripted greeting. Instead, push the
            # initial context frame so the speech-to-speech LLM seeds its
            # session and generates a spoken opening greeting (driven by its
            # system instruction via inference_on_context_initialization). The
            # model's actual spoken text is captured as the transcript.
            logger.info(
                "📢 Speech-to-speech LLM: pushing initial context frame so the model "
                "greets from its system instruction"
            )
            try:
                await task.queue_frame(context_aggregator.user().get_context_frame())
            except Exception as e:
                logger.warning(f"⚠️ Failed to push initial S2S context frame: {e}")
            return

        if initial_message and initial_message.strip():
            logger.info(f"📢 Sending initial greeting via TTS: {initial_message}")
            await task.queue_frame(TTSSpeakFrame(text=initial_message))
            await _send_transcript_event("assistant", initial_message)
            call_logger.add_transcript("assistant", initial_message, is_initial_message=True)
            logger.info(f"📝 Added initial message to transcript: {initial_message[:100]}...")

            if is_anthropic_llm:
                logger.info(
                    "Skipping initial assistant greeting injection into Anthropic context to avoid assistant-prefill errors"
                )
            else:
                context.add_message({
                    "role": "assistant",
                    "content": initial_message
                })
        else:
            greeting_prompt = (
                "Check the context for a greeting message and use it to generate the initial greeting. "
                "If no greeting message is found, generate a default greeting."
            )
            greeting_role = "user" if is_anthropic_llm else "system"
            greeting_messages = [
                {"role": greeting_role, "content": greeting_prompt}
            ]
            logger.info(f"📢 Triggering LLM to generate initial greeting")
            await task.queue_frame(LLMMessagesAppendFrame(
                messages=greeting_messages,
                run_llm=True
            ))
            logger.info("✅ Initial greeting request sent to LLM (will generate LLMTextFrame)")

    # The pre-LLM CallStartRouter blocks the LLM call only when the
    # host needs to take over the turn (deliver greeting first time, or
    # replay greeting after a screening / IVR exchange). In those
    # cases this handler runs and delivers the greeting via TTS. When
    # the router does NOT block, the LLM has already responded
    # naturally to the user's message and there is nothing for the host
    # to do here.
    if call_start_gatekeeper is not None:
        from unleashx.processors.call_start_gatekeeper import GatekeeperMode

        async def _on_conversation_detected(_processor, prev_mode, latest_user_msg=None):
            post_bot = prev_mode in (
                GatekeeperMode.SCREEN_CALL,
                GatekeeperMode.IVR,
                GatekeeperMode.WAITING_FOR_HUMAN,
            )
            if not _greeting_delivered["value"] or post_bot:
                logger.info(
                    f"🚪 gatekeeper handoff (from {prev_mode}); "
                    f"delivering greeting (force_replay={post_bot})"
                )
                await _deliver_initial_greeting(force_replay=post_bot)
            else:
                logger.debug(
                    f"🚪 gatekeeper handoff (from {prev_mode}); "
                    f"LLM responding naturally — no host action"
                )

        async def _on_screening_turn(_processor, role: str, text: str):
            # Record the screening Q&A in the call transcript (and emit
            # a websocket transcript event) but NOT into the LLM context.
            try:
                call_logger.add_transcript(role, text)
            except Exception as e:
                logger.debug(f"⚠️ failed to record screening turn: {e}")
            try:
                await _send_transcript_event(role, text)
            except Exception as e:
                logger.debug(f"⚠️ failed to emit screening transcript event: {e}")

        async def _on_screen_call_unavailable(_processor):
            # Screening bot reported the recipient is not available
            # (falling to voicemail). Say a brief goodbye and hang up.
            from unleashx.frames.frames import TTSSpeakFrame
            from agents.utils.hangup_call import (
                hangup_call as _hangup_call,
                wait_for_bot_to_finish_speaking as _wait_for_bot,
            )
            goodbye = "Okay, no problem. I'll call back another time. Thank you, goodbye."
            logger.info(
                f"🚪 screening unavailable — speaking goodbye and hanging up: {goodbye!r}"
            )
            try:
                call_logger.add_transcript("assistant", goodbye)
                await _send_transcript_event("assistant", goodbye)
            except Exception as e:
                logger.debug(f"⚠️ failed to record goodbye transcript: {e}")
            try:
                await task.queue_frame(TTSSpeakFrame(text=goodbye))
            except Exception as e:
                logger.error(f"❌ failed to queue goodbye TTS: {e}")
            # Wait for the goodbye TTS to finish playing, then hang up.
            try:
                await _wait_for_bot(
                    transport=transport,
                    timeout=8.0,
                    confirmation_silence=0.5,
                    telephony_playback_buffer=1.0,
                )
            except Exception as e:
                logger.debug(f"⚠️ wait_for_bot_to_finish_speaking failed: {e}")
            try:
                result = await _hangup_call(
                    call_id=call_id,
                    transport=transport,
                    wait_for_bot=False,
                )
                logger.info(f"📞 hangup after screening-unavailable: {result}")
            except Exception as e:
                logger.error(f"❌ hangup after screening-unavailable failed: {e}")

        call_start_gatekeeper.add_event_handler("on_conversation_detected", _on_conversation_detected)
        call_start_gatekeeper.add_event_handler("on_screening_turn", _on_screening_turn)
        call_start_gatekeeper.add_event_handler(
            "on_screen_call_unavailable", _on_screen_call_unavailable
        )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"📞 Telephony client connected for call: {call_id}")

        # AudioSocket/WS providers (Ozonetel 8/9, Twilio WS 10) have no SAN ANSWER
        # event, so answer_time would otherwise never be set. The WS connecting IS
        # the answer — Asterisk only bridges audio after the callee picks up. Record
        # it now (and persist it) so duration can be computed locally if the Ozonetel
        # disposition webhook never arrives. Only for these providers; SAN sets its own.
        try:
            if call_logger and not getattr(call_logger, "answer_time", None):
                if call_logger._is_ozonetel_call() or call_logger._is_twilio_ws_call():
                    from datetime import datetime as _dt, timezone as _tz
                    call_logger.set_answer_time(_dt.now(_tz.utc))
                    logger.info(f"🕒 answer_time set on client connect for {call_id}")
        except Exception as _ans_err:
            logger.debug(f"⚠️ Failed to set answer_time on connect for {call_id}: {_ans_err}")

        # No need to send StartFrame manually - PipelineTask sends it automatically!
        # The pipeline will send StartFrame with params from PipelineParams
        from unleashx.frames.frames import TTSSpeakFrame, LLMMessagesAppendFrame
        logger.info(f"✅ Client connected. Pipeline will auto-send StartFrame. STTMuteFilter will block user audio until greeting completes.")

        # Start recording (enable audio input) - no delay needed, pipeline is already initialized
        await recording_service.start()
        logger.info("🎙️ Recording started")

        # Wait for pipeline_ready_event so that all processors have had a chance to
        # receive their StartFrame before we queue the initial TTSSpeakFrame.
        # This avoids a race where the greeting is dropped by processors that
        # aren't started yet.
        try:
            await asyncio.wait_for(pipeline_ready_event.wait(), timeout=10.0)
            logger.info("✅ Pipeline ready event set - sending initial greeting")
        except asyncio.TimeoutError:
            logger.warning("⚠️ Pipeline ready event timeout; sending initial greeting anyway")

        if use_flow_builder:
            logger.info("🎯 FlowBuilder enabled - greeting will be handled by FlowBuilderUserWrapper")
        elif user_starts_first:
            logger.info(
                "👤 user_starts_first=True - greeting deferred until first user utterance and gatekeeper handoff"
            )
        else:
            # Greet immediately. When the gatekeeper is active (e.g.
            # enable_screen_call=True), the greeting may be interrupted
            # by a screening bot; the gatekeeper will then drive the
            # screening exchange and trigger _on_conversation_detected
            # to replay the greeting after handoff.
            await _deliver_initial_greeting()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):  # noqa: F841
        logger.info(f"📞 Telephony client disconnected for call: {call_id}")
        
        # CRITICAL: For Ozonetel (8) and Twilio WS (10) calls, set end_time and trigger send_final_log immediately
        # These providers don't send SAN stop events, so we process call ending on websocket disconnect
        # NOTE: Check if already sent to prevent duplicates with webhook handler
        is_ozonetel = call_logger._is_ozonetel_call() if call_logger else False
        is_twilio_ws = call_logger._is_twilio_ws_call() if call_logger else False
        if (is_ozonetel or is_twilio_ws) and call_logger:
            # Set end_time if not already set
            call_logger.ensure_end_time("on_client_disconnected_ozonetel")
            
            # Mark call as ended
            call_logger.mark_call_ended_via_san_stop()
            
            # CRITICAL: Store transcript BEFORE triggering send_final_log
            # This ensures transcript is available when send_final_log runs
            if hasattr(call_logger, 'transcript') and call_logger.transcript:
                try:
                    # Prepare chat array from transcript (matching webhook format)
                    chat = _prepare_chat_from_transcript(call_logger.transcript)
                    
                    # Calculate chars_used
                    chars_used = sum(len(entry.get("text", "")) for entry in call_logger.transcript)
                    
                    # Use metadata_call_id or call_id for MongoDB lookup
                    mongo_call_id = call_logger.metadata_call_id if hasattr(call_logger, 'metadata_call_id') and call_logger.metadata_call_id else call_logger.call_id
                    
                    # Store transcript immediately BEFORE triggering send_final_log
                    transcript_stored = await store_complete_transcript(
                        mongo_call_id,
                        call_logger.transcript,
                        chat=chat,
                        chars_used=chars_used
                    )
                    provider_label = "Twilio WS" if is_twilio_ws else "Ozonetel"
                    if transcript_stored:
                        logger.info(f"✅ Transcript stored for {provider_label} call {call_id} before send_final_log ({len(call_logger.transcript)} entries)")
                    else:
                        logger.warning(f"⚠️ Failed to store transcript for {provider_label} call {call_id} before send_final_log")
                except Exception as e:
                    provider_label = "Twilio WS" if is_twilio_ws else "Ozonetel"
                    logger.error(f"❌ Error storing transcript for {provider_label} call {call_id} before send_final_log: {e}")
            
            provider_label = "Twilio WS" if is_twilio_ws else "Ozonetel"
            # Check if log already sent to prevent duplicates
            # The lock in send_final_log will also prevent duplicates, but check here to avoid unnecessary task creation
            if not (hasattr(call_logger, "_log_sent") and call_logger._log_sent):
                is_ozonetel_inbound = False
                try:
                    is_ozonetel_inbound = call_logger._is_ozonetel_inbound_call()
                except Exception:
                    is_ozonetel_inbound = False

                # IMPORTANT: For inbound Ozonetel, do not defer finalization on cost webhook completion.
                # If worker exits between disconnect and finally, deferred finalization can be lost.
                should_trigger_now = cost_tracker._webhooks_sent or is_ozonetel_inbound
                if should_trigger_now:
                    logger.info(f"📊 {provider_label} websocket disconnected - triggering immediate final log send for {call_id}")
                    fallback = context.messages if (context and hasattr(context, "messages") and context.messages) else None
                    asyncio.create_task(
                        call_logger.send_final_log(
                            force=False, fallback_messages=fallback, defer_active_call_release=True
                        )
                    )
                    logger.info(f"📊 Triggered immediate final log send for {provider_label} call {call_id} on websocket disconnect")
                else:
                    logger.info(
                        f"📊 {provider_label} call {call_id}: deferring final log trigger on disconnect "
                        "until cost webhooks are sent (will send in finally block)"
                    )
            else:
                logger.info(f"📊 {provider_label} call {call_id} already has log sent, skipping duplicate trigger on disconnect")
        
        # Stop recording and upload
        try:
            await recording_service.stop()
            logger.info("🎙️ Recording stopped")
            
            # Upload all recordings (mixed, human, assistant) to cloud storage
            recording_results = await recording_service.upload_all_recordings(call_logger, call_id or "unknown")
            
            # Only overwrite URLs when recording service produced at least one URL.
            # This avoids wiping provider/AudioSocket recording URLs with all-None values.
            if any(url for url in recording_results.values()):
                call_logger.set_recording_urls(recording_results)
            else:
                logger.info("📹 Recording service returned no URLs; preserving existing AudioSocket/provider recording URLs")
            
            # Log results
            for recording_type, url in recording_results.items():
                if url:
                    logger.info(f"☁️ {recording_type.capitalize()} recording uploaded successfully: {url}")
                else:
                    logger.info(f"💾 {recording_type.capitalize()} recording saved locally (cloud upload failed or disabled)")
        except Exception as e:
            logger.error(f"❌ Error handling recording: {e}")
        
        # Cancel transcript capture task
        if not transcript_task.done():
            try:
                transcript_task.cancel()
            except Exception as e:
                logger.warning(f"📝 Error cancelling transcript capture task: {e}")
        
        # Cancel timeout task
        if not timeout_task.done():
            try:
                timeout_task.cancel()
            except Exception as e:
                logger.warning(f"⏰ Error cancelling timeout task: {e}")

        # Ensure pipeline and services (including Deepgram STT) are cancelled/disconnected
        # before we compute and send final cost webhooks, so final STT metadata (total
        # duration) has been processed by observers.
        try:
            await task.cancel()
        except (asyncio.CancelledError, Exception) as e:
            logger.warning(f"⚠️ Error cancelling task: {e}")
        
        # Check and update call status before sending final log
        check_and_update_call_status()
        
        # NOTE: For Ozonetel calls (provider 8), we send final log immediately on websocket disconnect
        # because Ozonetel doesn't send SAN stop events. For SAN calls, we wait for SAN stop event.
        # The on_client_disconnected event can fire prematurely for SAN calls (e.g., temporary disconnection),
        # so we only send final log after SAN stop event is received for SAN calls.
        
        # CRITICAL: Save transcript to MongoDB immediately when call ends (before sending logs)
        # This ensures transcript is saved even if log sending fails
        if hasattr(call_logger, '_call_ended_via_san_stop') and call_logger._call_ended_via_san_stop:
            if call_logger and hasattr(call_logger, 'transcript') and call_logger.transcript:
                try:
                    # Prepare chat array from transcript (matching webhook format)
                    chat = _prepare_chat_from_transcript(call_logger.transcript)
                    
                    # Calculate chars_used
                    chars_used = sum(len(entry.get("text", "")) for entry in call_logger.transcript)
                    
                    # Use metadata_call_id or call_id for MongoDB lookup
                    mongo_call_id = call_logger.metadata_call_id if hasattr(call_logger, 'metadata_call_id') and call_logger.metadata_call_id else call_logger.call_id
                    
                    # Store transcript immediately when call ends
                    transcript_stored = await store_complete_transcript(
                        mongo_call_id,
                        call_logger.transcript,
                        chat=chat,
                        chars_used=chars_used
                    )
                    if transcript_stored:
                        logger.info(f"✅ Transcript and chat stored in MongoDB immediately when call ended for call {call_id} ({len(call_logger.transcript)} transcript entries)")
                    else:
                        logger.warning(f"⚠️ Failed to store transcript in MongoDB for call {call_id}")
                except Exception as e:
                    logger.error(f"❌ Error storing transcript in MongoDB for call {call_id}: {e}")
        
        # Only send cost webhooks if call has actually ended (SAN stop received)
        if hasattr(call_logger, '_call_ended_via_san_stop') and call_logger._call_ended_via_san_stop:
            await _send_cost_webhooks_safely("on_client_disconnected")
        
        # Cleanup Langfuse observer before finishing handler
        if langfuse_enabled and langfuse_observer:
            try:
                await langfuse_observer.cleanup()
                logger.info("✅ Langfuse data flushed")
            except Exception as e:
                logger.warning(f"⚠️ Error cleaning up Langfuse: {e}")

    @transport.event_handler("on_error")
    async def on_error(transport, error):
        logger.error(f"❌ Transport error for call {call_id}: {error}")
        
        # Stop recording and upload
        try:
            await recording_service.stop()
            logger.info("🎙️ Recording stopped (error handler)")
            
            # Upload all recordings (mixed, human, assistant) to cloud storage
            recording_results = await recording_service.upload_all_recordings(call_logger, call_id or "unknown")
            
            # Only overwrite URLs when recording service produced at least one URL.
            # This avoids wiping provider/AudioSocket recording URLs with all-None values.
            if any(url for url in recording_results.values()):
                call_logger.set_recording_urls(recording_results)
            else:
                logger.info("📹 Recording service returned no URLs; preserving existing AudioSocket/provider recording URLs")
            
            # Log results
            for recording_type, url in recording_results.items():
                if url:
                    logger.info(f"☁️ {recording_type.capitalize()} recording uploaded successfully: {url}")
                else:
                    logger.info(f"💾 {recording_type.capitalize()} recording saved locally (cloud upload failed or disabled)")
        except Exception as e:
            logger.error(f"❌ Error handling recording in error handler: {e}")
        
        # Cancel transcript capture task
        if not transcript_task.done():
            try:
                transcript_task.cancel()
            except Exception as e:
                logger.warning(f"📝 Error cancelling transcript capture task: {e}")
        
        # Cancel timeout task
        if not timeout_task.done():
            try:
                timeout_task.cancel()
            except Exception as e:
                logger.warning(f"⏰ Error cancelling timeout task: {e}")
        
        # Check and update call status before sending final log
        check_and_update_call_status()
        
        # Set end_time if not already set (call has clearly ended if we're in error handler)
        call_logger.ensure_end_time("on_error")
        
        # Log cost summary before sending final log
        await _send_cost_webhooks_safely("on_error")
        # Store transcript/conversation before sending final log (ensure Mongo has it)
        if call_logger and hasattr(call_logger, "transcript") and call_logger.transcript:
            try:
                chat = []
                current_speaker = None
                current_text_parts = []
                for entry in call_logger.transcript:
                    speaker = entry.get("speaker", "")
                    text = entry.get("text", "")
                    timestamp = entry.get("timestamp", "")
                    speaker_lower = speaker.lower()
                    if speaker_lower == current_speaker and current_speaker is not None:
                        current_text_parts.append(text)
                        chat[-1]["text"] = " ".join(current_text_parts)
                    else:
                        current_speaker = speaker_lower
                        current_text_parts = [text]
                        chat.append({
                            "timestamp": timestamp,
                            "speaker": speaker,
                            "text": text
                        })
                chars_used = sum(len(entry.get("text", "")) for entry in call_logger.transcript)
                mongo_call_id = call_logger.metadata_call_id if hasattr(call_logger, "metadata_call_id") and call_logger.metadata_call_id else call_logger.call_id
                await store_complete_transcript(
                    mongo_call_id,
                    call_logger.transcript,
                    chat=chat,
                    chars_used=chars_used
                )
            except Exception as transcript_err:
                logger.warning(f"⚠️ Failed to store transcript before send_final_log in on_error for call {call_id}: {transcript_err}")
        # Send final call log with transcript
        # Use force=False initially - send_final_log will allow send if conditions are met
        fallback = context.messages if (context and hasattr(context, "messages") and context.messages) else None
        await call_logger.send_final_log(force=False, fallback_messages=fallback, defer_active_call_release=True)
        
        try:
            await task.cancel()
        except Exception as e:
            logger.warning(f"⚠️ Error cancelling task after error: {e}")

    # Arm the max-call-duration watcher (no-op if call_settings.max_call_duration
    # is unset/0). Hangs up via the same provider-aware path as the LLM
    # `hangup_call` tool, so disposition resolves to "agent-ended".
    from agents.utils.max_duration_watcher import (
        start_max_duration_watcher,
        cancel_watcher as _cancel_max_duration_watcher,
    )
    max_duration_task = start_max_duration_watcher(
        call_logger=call_logger,
        transport=transport,
        call_id=call_id,
        provider=provider,
        agent_config=agent_config,
    )

    # Run the bot
    try:
        runner = PipelineRunner(handle_sigint=False)

        await runner.run(task)
    except Exception as e:
        logger.error(f"❌ Bot runner error for call {call_id}: {e}")
        try:
            await task.cancel()
        except Exception as cancel_error:
            logger.warning(f"⚠️ Error cancelling task after runner error: {cancel_error}")
    finally:
        await _cancel_max_duration_watcher(max_duration_task)
        # Force-cancel any TaskManager tasks the pipeline left dangling.
        #
        # Pipecat's PipelineTask only cancels its NAMED main tasks (push,
        # up, down, heartbeat, idle) in ``_cancel_tasks``; processor- and
        # observer-spawned tasks are expected to be cancelled by each
        # processor's own ``cleanup()``.  In practice some don't —
        # diagnostics showed ~60 surviving ``TaskManager.create_task`` tasks
        # per call (Deepgram listeners, audio senders, speaking-state
        # monitors, frame queue readers).  Each holds queue/frame refs
        # that retain ``InputAudioRawFrame``s for the process lifetime.
        #
        # Walk the TaskManager and cancel + await any survivor.  We cap
        # each cancel-wait at 0.5s so the worst-case sweep is bounded
        # (60 × 0.5 = 30s) even if some inner coroutines swallow
        # CancelledError.  Survivor task NAMES are logged so the leaking
        # processor can be patched at source.
        try:
            tm = getattr(task, "_task_manager", None)
            if tm is not None:
                survivors = list(tm.current_tasks())
                if survivors:
                    survivor_names = [t.get_name() for t in survivors]
                    logger.info(
                        f"🧹 Pipeline left {len(survivors)} dangling tasks for call {call_id}; "
                        f"force-cancelling. Names: {survivor_names}"
                    )
                    for _t in survivors:
                        try:
                            await tm.cancel_task(_t, timeout=0.5)
                        except Exception as _cancel_err:
                            logger.debug(
                                f"⚠️ force-cancel of {_t.get_name()} failed (non-fatal): {_cancel_err}"
                            )
                    # Anything still alive after cooperative cancel won't
                    # respond to further cancellation — log so we know
                    # which spawner to fix at source.
                    still_alive = [t.get_name() for t in tm.current_tasks() if not t.done()]
                    if still_alive:
                        logger.warning(
                            f"⚠️ {len(still_alive)} pipeline tasks survived force-cancel for call {call_id} "
                            f"(coroutine ignored CancelledError). Names: {still_alive}"
                        )
        except Exception as _force_err:
            logger.debug(f"⚠️ TaskManager survivor sweep failed (non-fatal) for {call_id}: {_force_err}")

        # Lifecycle: transition to the "finalizing" stage as the very first
        # thing in the finally block — before any post-call work (cost
        # webhooks, send_final_log, S3 uploads, recording uploads). We snapshot
        # any terminal status that was already set (by set_status_from_disposition,
        # mark_user_idle_end, on_client_disconnected, etc.) so we can restore
        # it after finalizing work completes. If the existing flow hasn't
        # produced a terminal yet, we'll default to "completed" at the end.
        _pre_finalize_terminal_status: Optional[str] = None
        try:
            from agents.utils.lifecycle import (
                capture_pre_finalize_status as _lifecycle_capture,
                mark_finalizing as _lifecycle_mark_finalizing,
            )
            if call_logger is not None:
                _pre_finalize_terminal_status = _lifecycle_capture(call_logger)
                await _lifecycle_mark_finalizing(call_logger)
        except Exception as _mark_fin_err:
            logger.debug(f"⚠️ lifecycle mark_finalizing failed (non-fatal) for {call_id}: {_mark_fin_err}")

        # End MCP session when call ends (DELETE /session/<mcp_session_id>)
        try:
            from core.mcp_calling import end_mcp_session
            metadata_call_id = None
            if call_info and isinstance(call_info.get("metadata"), dict):
                metadata_call_id = call_info["metadata"].get("call_id")
            if not metadata_call_id and agent_config:
                cd = agent_config.get("callData") or agent_config.get("call_data") or {}
                if isinstance(cd, dict):
                    metadata_call_id = (cd.get("metadata") or {}).get("call_id") if isinstance(cd.get("metadata"), dict) else None
            await end_mcp_session(call_id or "", metadata_call_id=metadata_call_id)
        except Exception as mcp_end_err:
            logger.warning("⚠️ MCP end session failed: %s", mcp_end_err)

        # Stop recording and upload if still running
        try:
            await recording_service.stop()
            logger.info("🎙️ Recording stopped (finally block)")
            
            # Upload all recordings (mixed, human, assistant) to cloud storage
            recording_results = await recording_service.upload_all_recordings(call_logger, call_id or "unknown")
            
            # Only overwrite URLs when recording service produced at least one URL.
            # This avoids wiping provider/AudioSocket recording URLs with all-None values.
            if any(url for url in recording_results.values()):
                call_logger.set_recording_urls(recording_results)
            else:
                logger.info("📹 Recording service returned no URLs; preserving existing AudioSocket/provider recording URLs")
            
            # Log results
            for recording_type, url in recording_results.items():
                if url:
                    logger.info(f"☁️ {recording_type.capitalize()} recording uploaded successfully: {url}")
                else:
                    logger.info(f"💾 {recording_type.capitalize()} recording saved locally (cloud upload failed or disabled)")
        except Exception as e:
            logger.error(f"❌ Error handling recording in finally block: {e}")
        
        # Cancel transcript capture task if still running. We MUST await the
        # cancellation rather than fire-and-forget: a bare .cancel() only
        # *requests* cancellation, and the coroutine isn't unwound (and its
        # references aren't released) until it next resumes and we await it.
        # Without the await the task can linger in the event-loop registry for
        # the process lifetime, contributing to the slow per-call task leak.
        if not transcript_task.done():
            transcript_task.cancel()
            try:
                await asyncio.wait_for(transcript_task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            except Exception as e:
                logger.warning(f"📝 Error awaiting transcript capture task cancel: {e}")

        # Cancel timeout task if still running (await the cancel — see above).
        if not timeout_task.done():
            timeout_task.cancel()
            try:
                await asyncio.wait_for(timeout_task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            except Exception as e:
                logger.warning(f"⏰ Error awaiting timeout task cancel: {e}")
        
        # Check and update call status before sending final log
        check_and_update_call_status()
        
        # Set end_time if not already set (call has clearly ended if we're in finally block)
        call_logger.ensure_end_time("finally")
        
        # CRITICAL FAILSAFE: If transcript is empty but context has messages, reconstruct transcript
        # This handles cases where transcript capture task failed but LLM conversation happened
        if call_logger and hasattr(call_logger, 'transcript'):
            transcript_empty = not call_logger.transcript or len(call_logger.transcript) == 0
            context_has_messages = context and hasattr(context, 'messages') and len(context.messages) > 0
            
            if transcript_empty and context_has_messages:
                logger.warning(
                    f"⚠️ TRANSCRIPT RECONSTRUCTION: Transcript is empty but context has {len(context.messages)} messages. "
                    f"Reconstructing transcript from context.messages (transcript capture task may have failed)."
                )
                
                try:
                    # Reconstruct transcript from context messages
                    from datetime import datetime, timezone
                    reconstruction_time = datetime.now(timezone.utc)
                    
                    reconstructed_count = 0
                    for msg in context.messages:
                        if isinstance(msg, dict):
                            role = msg.get("role", "")
                            content = msg.get("content", "")
                            normalized_content = _normalize_transcript_message_content(content)
                            
                            if role.lower() in ["user", "assistant"] and normalized_content:
                                speaker = "user" if role.lower() == "user" else "assistant"
                                
                                # Add to transcript with timestamp
                                transcript_entry = {
                                    "timestamp": reconstruction_time.isoformat(),
                                    "speaker": speaker,
                                    "text": normalized_content
                                }
                                call_logger.transcript.append(transcript_entry)
                                reconstructed_count += 1
                    
                    if reconstructed_count > 0:
                        logger.info(
                            f"✅ TRANSCRIPT RECONSTRUCTION SUCCESS: Recovered {reconstructed_count} transcript entries "
                            f"from context.messages for call {call_id}"
                        )
                    else:
                        logger.error(
                            f"❌ TRANSCRIPT RECONSTRUCTION FAILED: No valid messages found in context.messages. "
                            f"Context has {len(context.messages)} messages but none were user/assistant messages with content."
                        )
                except Exception as recon_err:
                    logger.error(f"❌ Error reconstructing transcript from context: {recon_err}")
                    import traceback
                    logger.error(traceback.format_exc())
            elif transcript_empty and not context_has_messages:
                logger.error(
                    f"❌ CRITICAL: Both transcript AND context.messages are empty for call {call_id}. "
                    f"This indicates a complete failure of conversation capture. "
                    f"Transcript capture task may have crashed or never started."
                )
        
        # CRITICAL: Save transcript to MongoDB immediately before sending logs
        # This ensures transcript is saved even if log sending fails
        if call_logger:
            has_transcript = hasattr(call_logger, 'transcript') and call_logger.transcript
            transcript_length = len(call_logger.transcript) if hasattr(call_logger, 'transcript') and call_logger.transcript else 0
            
            if has_transcript:
                try:
                    # Prepare chat array from transcript (matching webhook format)
                    chat = _prepare_chat_from_transcript(call_logger.transcript)
                    
                    # Calculate chars_used
                    chars_used = sum(len(entry.get("text", "")) for entry in call_logger.transcript)
                    
                    # Use metadata_call_id or call_id for MongoDB lookup
                    mongo_call_id = call_logger.metadata_call_id if hasattr(call_logger, 'metadata_call_id') and call_logger.metadata_call_id else call_logger.call_id
                    
                    # Store transcript immediately before sending logs
                    transcript_stored = await store_complete_transcript(
                        mongo_call_id,
                        call_logger.transcript,
                        chat=chat,
                        chars_used=chars_used
                    )
                    if transcript_stored:
                        logger.info(f"✅ Transcript and chat stored in MongoDB (finally block) for call {call_id} ({len(call_logger.transcript)} transcript entries)")
                    else:
                        logger.error(f"❌ Failed to store transcript in MongoDB (finally block) for call {call_id} - store_complete_transcript returned False")
                except Exception as e:
                    logger.error(f"❌ Error storing transcript in MongoDB (finally block) for call {call_id}: {e}")
                    import traceback
                    logger.debug(traceback.format_exc())
            else:
                # Log when transcript is missing in finally block - helps debug missing transcripts
                logger.warning(f"⚠️ Transcript not stored in finally block for call {call_id} - transcript is empty (length: {transcript_length})")
        else:
            logger.warning(f"⚠️ Call logger not available in finally block for call {call_id}")
        
        # Send cost webhooks synchronously before final log send so every call
        # has cost persisted/sent before webhook payload is finalized.
        if not cost_tracker._webhooks_sent:
            await _send_cost_webhooks_safely("finally_pre_final_log")
        
        # Send final call log with transcript
        # Use force=False initially - send_final_log will allow send if:
        # - SAN stop event was received, OR
        # - Call has failed disposition, OR  
        # - Call has end_time set (we just set it above), OR
        # - Call has been active for >30 seconds (likely completed)
        # send_final_log will also fetch webhook data from MongoDB if it arrived at different container
        # This ensures logs are sent even if SAN stop event was missed or webhook arrived elsewhere
        # Pass context.messages as fallback so send_final_log can recover transcript if still empty
        fallback_messages = None
        if context and hasattr(context, "messages") and context.messages:
            fallback_messages = context.messages
        try:
            await call_logger.send_final_log(
                force=False, fallback_messages=fallback_messages, defer_active_call_release=True
            )
        except Exception as e:
            # CRITICAL: If send_final_log fails, log error but don't crash
            # This ensures the finally block completes even if log sending fails
            logger.error(f"❌ Critical error sending final log for call {call_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Note: Data may still be stored in MongoDB if webhook_payload was created before the error
        
        # SAFETY NET: if cost webhooks still are not sent, make one final awaited attempt.
        if not cost_tracker._webhooks_sent:
            logger.warning(
                f"⚠️ Cost webhooks NOT sent before/after send_final_log for call {call_id} - "
                "running final synchronous retry"
            )
            await _send_cost_webhooks_safely("post_final_log_safety_net")

        # Lifecycle: post-call work is done — transition from "finalizing" to
        # the terminal status (user-ended / agent-ended / failed / etc.). We
        # restore whatever terminal was already determined during the call
        # (captured at finally-entry). If nothing was determined, fall back to
        # "completed". This runs BEFORE active_calls release so the metrics
        # dashboard gets one tick of the terminal status before the entry
        # disappears — useful for tracking terminal-disposition distribution.
        try:
            from agents.utils.lifecycle import mark_terminal as _lifecycle_mark_terminal
            if call_logger is not None:
                await _lifecycle_mark_terminal(call_logger, _pre_finalize_terminal_status)
        except Exception as _mark_term_err:
            logger.debug(f"⚠️ lifecycle mark_terminal failed (non-fatal) for {call_id}: {_mark_term_err}")

        # Connection /metrics: drop this call from active_calls after logs + cost finalization
        if call_logger is not None:
            try:
                from agents.utils.active_call_tracker import release_tracked_call_for_logger

                n = release_tracked_call_for_logger(call_logger, reason="run_bot_finally")
                if n:
                    logger.info(
                        f"🧹 active_calls: cleared {n} tracking key(s) after pipeline teardown for call {call_id}"
                    )
            except Exception as rel_err:
                logger.debug(f"⚠️ active_calls release after run_bot: {rel_err}")

        # Safety net: ensure CallLogger is de-registered from the global
        # registries (``_active_call_loggers`` / ``_metadata_call_loggers``)
        # even if ``send_final_log`` raised before reaching its own
        # ``cleanup()`` call.  Cleanup is idempotent — running it twice is
        # cheap and prevents diagnostics from showing stale loggers at
        # 0 active_calls (observed: ``_active_call_loggers=1`` after the
        # call ended cleanly).
        try:
            if call_logger is not None:
                call_logger.cleanup()
        except Exception as _cl_err:
            logger.debug(f"⚠️ safety-net call_logger.cleanup() failed (non-fatal) for {call_id}: {_cl_err}")

        # Clear call context if we set it
        if context_token is not None:
            clear_call_id(context_token)