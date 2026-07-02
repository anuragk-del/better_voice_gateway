
"""Cost tracking for call metrics - aggregates STT, LLM, and TTS usage metrics."""

import os
import json
from typing import Optional, Dict, Any
import asyncio
import httpx
from urllib.parse import urlparse
from datetime import datetime, timezone
from loguru import logger
from agents.utils.http_client_pool import HTTPClientPool
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from agents.services.call_details import (
    update_cost_data as update_call_cost_data,
    update_cost_webhook_results as update_call_cost_webhook_results,
)

from unleashx.frames.frames import MetricsFrame
from unleashx.metrics.metrics import (
    LLMUsageMetricsData,
    STTUsageMetricsData,
    TTSUsageMetricsData,
)
from unleashx.observers.base_observer import BaseObserver, FramePushed


class CostTracker(BaseObserver):
    """Observer that tracks and aggregates cost-related metrics from the pipeline.
    
    Tracks totals for:
    - STT audio duration (seconds)
    - LLM input tokens
    - LLM output tokens
    - LLM cache input tokens
    - TTS characters
    
    Also tracks service/provider names and model names for each service type.
    """

    def __init__(self, agent_config: Optional[Dict[str, Any]] = None, call_id: Optional[str] = None):
        """Initialize the cost tracker with zero totals.
        
        Args:
            agent_config: Optional agent configuration dict to extract metadata from.
            call_id: Optional call ID to use as session_id in webhooks.
        """
        super().__init__()
        self.total_stt_duration = 0.0
        self.total_llm_input_tokens = 0
        self.total_llm_output_tokens = 0
        self.total_llm_cache_input_tokens = 0
        self.total_tts_characters = 0
        
        # Track service/provider names and models
        self.stt_service: Optional[str] = None
        self.stt_model: Optional[str] = None
        self.llm_provider: Optional[str] = None
        self.llm_model: Optional[str] = None
        self.tts_provider: Optional[str] = None
        self.tts_model: Optional[str] = None
        
        # Store agent config and call_id for webhook sending
        self.agent_config = agent_config or {}
        self.call_id = call_id
        
        # Track processed metrics to prevent duplicates
        self._processed_llm_metrics = set()  # Store (prompt_tokens, completion_tokens, cache_tokens) tuples
        # TTS/STT MetricsFrames travel downstream through every pipeline processor, so
        # on_push_frame fires once per hop. Deduplicate by object ID so each metric is
        # counted exactly once regardless of how many processors the frame traverses.
        self._processed_tts_metric_ids = set()  # id(TTSUsageMetricsData)
        # Ensure cost webhooks are sent at most once per call, even if multiple callers invoke send_cost_webhooks
        self._webhooks_sent = False
        # Incremental cost persistence guardrails
        self._last_cost_sync_ts = 0.0
        self._cost_sync_interval_seconds = float(os.getenv("COST_INCREMENTAL_SYNC_SECONDS", "8"))
        self._cost_sync_task: Optional[asyncio.Task] = None
    
    def _get_assistant_config(self) -> Dict[str, Any]:
        """Get assistant config (stt, tts, llm) from agent_config.
        
        Handles both shapes: agent_config['assistant'] and
        agent_config['callData']['agent_details']['assistant'].
        """
        if not self.agent_config:
            return {}
        assistant = self.agent_config.get("assistant")
        if isinstance(assistant, dict):
            return assistant
        call_data = self.agent_config.get("callData") or {}
        agent_details = call_data.get("agent_details") if isinstance(call_data, dict) else {}
        assistant = agent_details.get("assistant") if isinstance(agent_details, dict) else None
        return assistant if isinstance(assistant, dict) else {}
    
    def _provider_from_config(self, service_key: str):
        """Get provider name from assistant config for a service (stt, tts, llm).
        Returns the value exactly as in agent config; no normalization.
        """
        assistant = self._get_assistant_config()
        block = assistant.get(service_key) if isinstance(assistant, dict) else None
        if not isinstance(block, dict):
            return ""
        name = block.get("service") or block.get("provider")
        return name if name is not None else ""
    
    def _model_from_config(self, service_key: str):
        """Get model name from assistant config for a service (stt, tts, llm).
        Returns the value exactly as in agent config; no normalization.
        """
        assistant = self._get_assistant_config()
        block = assistant.get(service_key) if isinstance(assistant, dict) else None
        if not isinstance(block, dict):
            return ""
        name = block.get("model_name") or block.get("model")
        return name if name is not None else ""
    
    def _stt_language_from_config(self) -> str:
        """Get STT language from assistant config. Returns empty string if not set."""
        assistant = self._get_assistant_config()
        block = assistant.get("stt") if isinstance(assistant, dict) else None
        if not isinstance(block, dict):
            return ""
        lang = block.get("language")
        return (lang or "").strip().lower() if isinstance(lang, str) else ""
    
    def _resolve_stt_model_for_cost(self, stt_provider: str, stt_model: str) -> str:
        """Resolve STT model for cost webhook. For Deepgram nova-3 (or nova-3-* / "nova 3" / "nova 3 general"),
        use multilingual/monolingual based on language. Never send nova-3-general etc. to cost webhook.
        If language is multi/multilingual -> nova-3-multilingual; otherwise -> nova-3-monolingual.
        Applied in all cases (usage > 0 or 0).
        """
        if not stt_provider or not stt_model:
            return stt_model or ""
        provider_lower = (stt_provider if isinstance(stt_provider, str) else "").strip().lower()
        model_str = (stt_model if isinstance(stt_model, str) else str(stt_model)).strip().lower()
        if provider_lower != "deepgram":
            return stt_model
        # Normalize spaces to hyphens so "nova 3", "nova 3 general" are treated as nova-3
        model_normalized = model_str.replace(" ", "-")
        is_nova3 = model_normalized == "nova-3" or model_normalized.startswith("nova-3-")
        if not is_nova3:
            return stt_model
        language = self._stt_language_from_config()
        if language in ("multi", "multilingual"):
            return "nova-3-multilingual"
        return "nova-3-monolingual"
    
    def _extract_provider_name(self, processor_name: str) -> str:
        """Extract clean provider/service name from processor name.
        
        Examples:
        - "DeepgramSTTService#0" -> "deepgram"
        - "OpenAILLMService#1" -> "openai"
        - "AzureLLMService" -> "azure"
        - "CartesiaTTSService#0" -> "cartesia"
        
        Args:
            processor_name: The full processor service name (may include #number).
            
        Returns:
            Clean provider/service name.
        """
        # Remove instance numbers like #0, #1, etc.
        if "#" in processor_name:
            processor_name = processor_name.split("#")[0]
        
        # Remove common suffixes
        processor_lower = processor_name.lower()
        
        # Determine service type
        is_llm = "llm" in processor_lower
        is_stt = "stt" in processor_lower
        is_tts = "tts" in processor_lower
        
        # Remove service type suffixes
        for suffix in ["sttservice", "llmservice", "ttsservice", "service"]:
            if processor_lower.endswith(suffix):
                processor_lower = processor_lower[:-len(suffix)]
                break
        
        # Normalize provider names for webhook compatibility
        return self._normalize_provider_name(processor_lower, is_llm=is_llm)
    
    def _normalize_provider_name(self, provider: str, is_llm: bool = False) -> str:
        """Normalize provider name for webhook compatibility.
        
        Args:
            provider: Raw provider name (e.g., "azure", "openai").
            is_llm: Whether this is for LLM service.
            
        Returns:
            Normalized provider name.
        """
        # Special case: Azure LLM should be "azure_openai"
        if is_llm and provider == "azure":
            return "azure_openai"

        # Some service classes carry an extra API/model marker in their name beyond the
        # provider (e.g. GeminiLiveTTSService -> "geminilive", SmallestPulseSTTService ->
        # "smallestpulse"). After the service suffix is stripped, map these back to the
        # plain provider name used for pricing/webhooks.
        provider_aliases = {
            "geminilive": "gemini",
            "smallestpulse": "smallest",
        }
        if provider in provider_aliases:
            return provider_aliases[provider]

        return provider

    async def on_push_frame(self, data: FramePushed):
        """Process metrics frames and accumulate cost-related metrics.
        
        Args:
            data: Frame push event data containing the frame and metadata.
        """
        try:
            frame = data.frame
            if isinstance(frame, MetricsFrame):
                for metric in frame.data:
                    # Track STT audio duration: Deepgram live API sends cumulative duration (total so far per stream).
                    # Use max so we report the true total once, not sum of cumulative values (which over-counts).
                    if isinstance(metric, STTUsageMetricsData):
                        try:
                            sec = float(metric.value)
                            if sec > self.total_stt_duration:
                                self.total_stt_duration = sec
                        except (TypeError, ValueError):
                            pass
                        # Track STT service and model (use first non-None values)
                        if not self.stt_service:
                            self.stt_service = self._extract_provider_name(metric.processor)
                        if not self.stt_model and metric.model:
                            self.stt_model = metric.model
                    
                    # Track LLM token usage
                    elif isinstance(metric, LLMUsageMetricsData):
                        token_usage = metric.value
                        
                        # Create deduplication key from token counts
                        cache_tokens = token_usage.cache_read_input_tokens or 0
                        metric_key = (token_usage.prompt_tokens, token_usage.completion_tokens, cache_tokens)
                        
                        # Skip if we've already processed this exact metric (duplicate frame)
                        if metric_key in self._processed_llm_metrics:
                            logger.debug(f"⚠️ Skipping duplicate LLM metric: input={token_usage.prompt_tokens}, output={token_usage.completion_tokens}, cached={cache_tokens}")
                            continue
                        
                        # Mark as processed
                        self._processed_llm_metrics.add(metric_key)
                        
                        # Accumulate token counts
                        self.total_llm_input_tokens += token_usage.prompt_tokens
                        self.total_llm_output_tokens += token_usage.completion_tokens
                        if token_usage.cache_read_input_tokens is not None:
                            self.total_llm_cache_input_tokens += token_usage.cache_read_input_tokens
                        
                        logger.debug(f"✅ Tracked LLM tokens: input={token_usage.prompt_tokens}, output={token_usage.completion_tokens}, cached={cache_tokens}")
                        
                        # Track LLM provider and model (use first non-None values)
                        if not self.llm_provider:
                            self.llm_provider = self._extract_provider_name(metric.processor)
                        if not self.llm_model and metric.model:
                            self.llm_model = metric.model
                    
                    # Track TTS character usage
                    elif isinstance(metric, TTSUsageMetricsData):
                        # MetricsFrames traverse every downstream processor, so on_push_frame
                        # fires once per hop. Use object ID to count each metric only once.
                        metric_id = id(metric)
                        if metric_id in self._processed_tts_metric_ids:
                            continue
                        self._processed_tts_metric_ids.add(metric_id)
                        self.total_tts_characters += metric.value
                        # Track TTS provider and model (use first non-None values)
                        if not self.tts_provider:
                            self.tts_provider = self._extract_provider_name(metric.processor)
                        if not self.tts_model and metric.model:
                            self.tts_model = metric.model
        
        except Exception as e:
            logger.debug(f"⚠️ Error in cost tracker: {e}")
        finally:
            self._schedule_incremental_cost_sync()

    def _schedule_incremental_cost_sync(self) -> None:
        """Schedule throttled, non-blocking cost_data sync into calls collection."""
        try:
            if not self.call_id:
                return
            now = asyncio.get_event_loop().time()
            if now - self._last_cost_sync_ts < self._cost_sync_interval_seconds:
                return
            if self._cost_sync_task and not self._cost_sync_task.done():
                return
            self._last_cost_sync_ts = now
            self._cost_sync_task = asyncio.create_task(self._sync_incremental_cost_data())
        except Exception as e:
            logger.debug(f"⚠️ Failed to schedule incremental cost sync: {e}")

    async def _sync_incremental_cost_data(self) -> None:
        """Persist the latest in-memory cost snapshot to call record."""
        try:
            payload = self.get_final_cost_data()
            if not payload or not self.call_id:
                return
            await update_call_cost_data(self.call_id, payload)
        except Exception as e:
            logger.debug(f"⚠️ Incremental cost sync failed for call {self.call_id}: {e}")

    def _extract_metadata(self) -> Dict[str, Any]:
        """Extract metadata values from agent_config.
        
        Returns:
            Dictionary with extracted metadata values.
        """
        # Start with call_id from parameter
        call_id = self.call_id or ""
        
        metadata = {
            "service_id": "voicex-ai",
            "session_id": call_id,
            "company_id": 0,
            "workspace_id": 0,
            "callback_url": "https://dev.tryunleashx.com/api/guest/cost-saving-webhook",
            "webhook_base_url": None,  # Will be extracted from status_callback
            "agent_id": "unknown",
            "track_id": "unknown",
            "execution_id": "unknown",
            "call_id": call_id,
            "environment": os.getenv("ENVIRONMENT", "development"),
        }
        
        if not self.agent_config:
            return metadata
        
        # Extract from callData structure (highest priority)
        call_data = self.agent_config.get("callData", {})
        if isinstance(call_data, dict):
            # Extract company_id directly from callData (highest priority)
            company_id = call_data.get("company_id")
            if company_id is not None:
                try:
                    metadata["company_id"] = int(company_id)
                except (ValueError, TypeError):
                    pass
            
            # Extract workspace_id directly from callData (highest priority)
            workspace_id = call_data.get("workspace_id")
            if workspace_id is not None:
                try:
                    metadata["workspace_id"] = int(workspace_id)
                except (ValueError, TypeError):
                    pass
            
            # Extract agent_id from callData.agent_id (string) - highest priority
            agent_id = call_data.get("agent_id")
            if agent_id is not None:
                metadata["agent_id"] = str(agent_id)
            
            # Extract base URL from status_callback for cost webhook
            status_callback = call_data.get("status_callback")
            if status_callback:
                logger.debug(f"📞 Found status_callback: {status_callback}")
                try:
                    parsed_url = urlparse(status_callback)
                    # Extract domain from netloc (remove port if present) and normalize to lowercase
                    netloc = parsed_url.netloc
                    domain = netloc.split(':')[0] if ':' in netloc else netloc
                    domain = domain.lower().strip()
                    
                    # Domain mapping: map certain domains to their canonical versions
                    domain_mapping = {
                        "dev.tryunleashx.com": "dev.tryunleashx.com",
                        "devai.tryunleashx.com": "dev.tryunleashx.com",
                        "www.tryunleashx.com": "www.tryunleashx.com",
                        "ai.tryunleashx.com": "www.tryunleashx.com",
                        "www.unleashx.in": "www.unleashx.in",
                        "ai.unleashx.in": "www.unleashx.in"
                    }
                    
                    # Apply domain mapping if domain is in the mapping
                    mapped_domain = domain_mapping.get(domain, domain)
                    base_url = f"{parsed_url.scheme}://{mapped_domain}"
                    
                    # Log domain mapping for debugging
                    if domain != mapped_domain:
                        logger.debug(f"🔄 Domain mapped: {domain} -> {mapped_domain}")
                    
                    # Store base URL for webhook URL construction
                    metadata["webhook_base_url"] = base_url
                    # Construct cost webhook URL using the base URL
                    metadata["callback_url"] = f"{base_url}/api/guest/cost-saving-webhook"
                    logger.debug(f"✅ Set callback_url from status_callback: {metadata['callback_url']}")
                except Exception as e:
                    logger.debug(f"⚠️ Error parsing status_callback URL: {e}")
                    # If parsing fails, keep default callback_url
            
            # Get metadata from callData.metadata (contains agent_id as int, track_id as str, call_id, etc.)
            call_metadata = call_data.get("metadata", {})
            if isinstance(call_metadata, dict):
                # Extract call_id from metadata (preferred over passed call_id)
                metadata_call_id = call_metadata.get("call_id")
                if metadata_call_id:
                    call_id = str(metadata_call_id)
                    metadata["session_id"] = call_id
                    metadata["call_id"] = call_id
                
                # agent_id can be int or str - use if not already set from callData.agent_id
                if metadata["agent_id"] == "unknown" and call_metadata.get("agent_id") is not None:
                    metadata["agent_id"] = str(call_metadata.get("agent_id"))
                
                # track_id is a string
                track_id = call_metadata.get("track_id")
                if track_id:
                    metadata["track_id"] = str(track_id)
                
                # execution_id might be in metadata or input_data
                execution_id = call_metadata.get("execution_id")
                if execution_id:
                    metadata["execution_id"] = str(execution_id)
                
                # Check input_data for execution_id or other fields
                input_data = call_metadata.get("input_data", {})
                if isinstance(input_data, dict):
                    if not metadata["execution_id"] or metadata["execution_id"] == "unknown":
                        execution_id = input_data.get("execution_id")
                        if execution_id:
                            metadata["execution_id"] = str(execution_id)
                    # Also check for company_id and workspace_id in input_data (fallback)
                    if metadata["company_id"] == 0:
                        company_id = input_data.get("company_id")
                        if company_id is not None:
                            try:
                                metadata["company_id"] = int(company_id)
                            except (ValueError, TypeError):
                                pass
                    if metadata["workspace_id"] == 0:
                        workspace_id = input_data.get("workspace_id")
                        if workspace_id is not None:
                            try:
                                metadata["workspace_id"] = int(workspace_id)
                            except (ValueError, TypeError):
                                pass
                
                # Fallback: check call_metadata for company_id and workspace_id if still 0
                if metadata["company_id"] == 0:
                    company_id = call_metadata.get("company_id")
                    if company_id is not None:
                        try:
                            metadata["company_id"] = int(company_id)
                        except (ValueError, TypeError):
                            pass
                if metadata["workspace_id"] == 0:
                    workspace_id = call_metadata.get("workspace_id")
                    if workspace_id is not None:
                        try:
                            metadata["workspace_id"] = int(workspace_id)
                        except (ValueError, TypeError):
                            pass
        
        # Also check top-level metadata for fallback values
        top_metadata = self.agent_config.get("metadata", {})
        if isinstance(top_metadata, dict):
            # Check for call_id in top-level metadata (fallback)
            if (not metadata["call_id"] or metadata["call_id"] == "unknown") and top_metadata.get("call_id"):
                call_id = str(top_metadata.get("call_id"))
                metadata["session_id"] = call_id
                metadata["call_id"] = call_id
            if (not metadata["agent_id"] or metadata["agent_id"] == "unknown") and top_metadata.get("agent_id"):
                metadata["agent_id"] = str(top_metadata.get("agent_id"))
            if metadata["track_id"] == "unknown" and top_metadata.get("track_id"):
                metadata["track_id"] = str(top_metadata.get("track_id"))
            if metadata["execution_id"] == "unknown" and top_metadata.get("execution_id"):
                metadata["execution_id"] = str(top_metadata.get("execution_id"))
            # Convert company_id and workspace_id to integers if not already set
            if metadata["company_id"] == 0 and top_metadata.get("company_id"):
                try:
                    metadata["company_id"] = int(top_metadata.get("company_id"))
                except (ValueError, TypeError):
                    pass
            if metadata["workspace_id"] == 0 and top_metadata.get("workspace_id"):
                try:
                    metadata["workspace_id"] = int(top_metadata.get("workspace_id"))
                except (ValueError, TypeError):
                    pass
        
        return metadata
    
    def _build_model_name(self, model: Optional[str]) -> str:
        """Build model name, removing version suffixes if needed.
        
        Examples:
        - "nova-3-general" -> "nova-3"
        - "gpt-4o" -> "gpt-4o"
        - "eleven_flash_v2_5" -> "eleven_flash"
        
        Args:
            model: The full model name.
            
        Returns:
            Simplified model name.
        """
        if not model:
            return ""
        
        # For hyphen-separated models, keep first two parts (e.g., "nova-3-general" -> "nova-3")
        if "-" in model:
            parts = model.split("-")
            if len(parts) >= 3:
                # Keep first two parts (e.g., "nova-3-general" -> "nova-3")
                model = "-".join(parts[:2])
        
        # Remove version suffixes like _v2_5
        if "_v" in model:
            model = model.split("_v")[0]
        
        return model
    
    async def _send_cost_webhook(self, service_name: str, provider: str, model: str, usage: list) -> Dict[str, Any]:
        """Send cost webhook for a specific service.
        
        Args:
            service_name: Service name ("stt", "llm", or "tts").
            provider: Provider name (e.g., "deepgram", "openai").
            model: Model name.
            usage: List of usage dicts with type, value, and metric.
            
        Returns:
            Dict with success status, status_code, and error message if any.
        """
        result = {
            "service_name": service_name,
            "sent": False,
            "status_code": None,
            "error": None,
            "webhook_url": None,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        # Extract metadata and prepare payload summary first (needed for logging in all cases)
        metadata = self._extract_metadata()
        model_display = model if model is not None else ""
        usage_summary = ", ".join([f"{u.get('type', '')}:{u.get('value', 0)}" for u in usage])
        payload_summary = f"{service_name.upper()} | company_id:{metadata['company_id']} workspace_id:{metadata['workspace_id']} agent_id:{metadata['agent_id']} | {provider}({model_display}) | usage:[{usage_summary}]"
        
        # Cost webhook URL is always the fixed endpoint (not the callback_url from status_callback)
        # The callback_url in payload uses base URL from status_callback for status callbacks
        webhook_url = os.getenv("COST_WEBHOOK_URL", "http://35.200.218.16:8002/webhook")
        result["webhook_url"] = webhook_url

        # service_id is always "voicex"
        service_id_value = "voicex-ai"

        # session_id should be equal to call_id from metadata
        session_id_value = metadata.get("call_id") or metadata.get("session_id") or self.call_id or "unknown"

        # Build payload with exact model name (no simplification)
        payload = {
            "service_id": service_id_value,
            "session_id": session_id_value,
            "company_id": metadata["company_id"],
            "workspace_id": metadata["workspace_id"],
            "callback_url": metadata["callback_url"],
            "metadata": {
                "agent_id": metadata["agent_id"],
                "track_id": metadata["track_id"],
                "execution_id": metadata["execution_id"],
                "call_id": metadata["call_id"],
                "Voice_infra": "3",
                "note": "",
                "service_name": service_name,
                "provider": provider,
                "model": model_display,
            },
            "config": {
                "service_name": service_name,
                "provider": provider,
                "model": model_display,
                "usage": usage,
            },
            "environment": metadata["environment"],
        }

        # Log the EXACT request body sent to the cost webhook. Includes call
        # direction/provider so inbound vs web vs outbound can be told apart, and
        # lets us confirm company_id/workspace_id are non-zero for every call type.
        try:
            call_data_dbg = self.agent_config.get("callData", {}) if isinstance(self.agent_config, dict) else {}
            direction_dbg = call_data_dbg.get("direction") if isinstance(call_data_dbg, dict) else None
            provider_dbg = call_data_dbg.get("provider") if isinstance(call_data_dbg, dict) else None
            logger.info(
                f"💰 Cost webhook REQUEST [{service_name.upper()}] → {webhook_url} | "
                f"direction={direction_dbg} provider={provider_dbg} | "
                f"payload={json.dumps(payload, default=str)}"
            )
        except Exception as dbg_err:
            logger.debug(f"⚠️ Failed to log cost webhook request payload: {dbg_err}")

        # Use shared HTTP client pool to avoid connection leaks
        http_pool = await HTTPClientPool.get_instance()
        client = http_pool.get_httpx_client()

        max_attempts = 3
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.post(webhook_url, json=payload, timeout=10.0)
                result["status_code"] = response.status_code

                if response.is_success:
                    result["sent"] = True
                    result["error"] = None
                    logger.info(f"✅ Cost webhook {service_name.upper()}: {payload_summary}")
                    return result

                # Retry only on transient HTTP statuses; fail fast on hard 4xx errors.
                result["error"] = f"HTTP {response.status_code}: {response.text[:200]}"
                retryable_status = response.status_code == 429 or response.status_code >= 500
                if attempt < max_attempts and retryable_status:
                    wait_seconds = 0.5 * (2 ** (attempt - 1))
                    logger.warning(
                        f"❌ Cost webhook {service_name.upper()}: {payload_summary} | "
                        f"Error: HTTP {response.status_code} (attempt {attempt}/{max_attempts}, retrying in {wait_seconds:.1f}s)"
                    )
                    await asyncio.sleep(wait_seconds)
                    continue

                logger.warning(
                    f"❌ Cost webhook {service_name.upper()}: {payload_summary} | "
                    f"Error: HTTP {response.status_code} (attempt {attempt}/{max_attempts})"
                )
                return result

            except httpx.TimeoutException as e:
                last_error = f"Timeout: {str(e)}"
            except httpx.RequestError as e:
                last_error = f"Request error: {str(e)}"
            except Exception as e:
                last_error = f"{type(e).__name__}: {str(e)}"

            result["error"] = last_error
            if attempt < max_attempts:
                wait_seconds = 0.5 * (2 ** (attempt - 1))
                logger.warning(
                    f"❌ Cost webhook {service_name.upper()}: {payload_summary} | "
                    f"Error: {last_error} (attempt {attempt}/{max_attempts}, retrying in {wait_seconds:.1f}s)"
                )
                await asyncio.sleep(wait_seconds)
            else:
                logger.warning(
                    f"❌ Cost webhook {service_name.upper()}: {payload_summary} | "
                    f"Error: {last_error} (attempt {attempt}/{max_attempts})"
                )
        
        return result
    
    def _get_mongo_client(self) -> Optional[MongoClient]:
        """Get MongoDB client connection."""
        try:
            mongo_url = os.getenv("MONGO_DB_URL", "mongodb://43.204.206.231:27017/")
            client = MongoClient(
                mongo_url,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=5000
            )
            # Test connection
            client.admin.command('ping')
            return client
        except Exception as e:
            logger.debug(f"⚠️ MongoDB connection error: {e}")
            return None
    
    async def _store_cost_data_in_mongo(self, cost_data: Dict[str, Any], webhook_results: Dict[str, Dict[str, Any]]) -> bool:
        """Store cost data and webhook status in MongoDB.
        
        Args:
            cost_data: Dictionary with cost metrics (stt, llm, tts values).
            webhook_results: Dictionary with webhook send results for each service.
            
        Returns:
            True if stored successfully, False otherwise.
        """
        try:
            client = await asyncio.to_thread(self._get_mongo_client)
            if not client:
                logger.debug("⚠️ Cannot store cost data - MongoDB not connected")
                return False
            
            metadata = self._extract_metadata()
            call_id = metadata.get("call_id") or self.call_id or "unknown"
            
            database = client["unleashx_calls"]
            collection = database["cost_data"]
            
            # Prepare document to store
            cost_doc = {
                "call_id": call_id,
                "session_id": metadata.get("session_id", call_id),
                "agent_id": metadata.get("agent_id", "unknown"),
                "company_id": metadata.get("company_id", 0),
                "workspace_id": metadata.get("workspace_id", 0),
                "track_id": metadata.get("track_id", "unknown"),
                "execution_id": metadata.get("execution_id", "unknown"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "cost_data": cost_data,
                "webhook_results": webhook_results,
            }
            
            # Store in MongoDB (upsert by call_id)
            def _store_sync():
                collection.update_one(
                    {"call_id": call_id},
                    {"$set": cost_doc},
                    upsert=True
                )
            
            await asyncio.to_thread(_store_sync)
            client.close()
            
            logger.info(f"✅ Cost data stored in MongoDB for call: {call_id}")
            return True
            
        except Exception as e:
            logger.warning(f"⚠️ Error storing cost data in MongoDB: {e}")
            return False
    
    async def send_cost_webhooks(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Send cost webhooks for STT, LLM, and TTS services.

        Always sends all 3 webhooks (even if values are 0) and stores
        cost data and webhook status in MongoDB.
        Provider and model are taken from metrics when present, otherwise from agent config.

        If env SEND_COST_WEBHOOK_AT_CALL_END is "false", cost data is persisted
        to MongoDB but the HTTP webhook send is skipped. resend_cost_webhooks.py
        will deliver the webhooks later from the persisted cost_data. Pass
        force=True to bypass this gate (used by the resend path).
        """
        # Safeguard: avoid sending cost webhooks multiple times for the same call
        if self._webhooks_sent:
            logger.debug("💰 Skipping cost webhooks - already sent for this call")
            return {}

        # If agent_config is missing/empty, attempt to rehydrate from MongoDB so
        # we can still derive meaningful metadata (company_id, workspace_id,
        # agent_id, callback_url). Previously this was a silent DEBUG-logged
        # skip, which is the root cause of "cost data stored but webhook never
        # delivered" — Ozonetel recovery paths, multi-container handoffs, and
        # any code site that creates a CostTracker without forwarding the full
        # agent config would silently drop the cost webhook.
        if not self.agent_config and self.call_id:
            try:
                from agents.services.call_details import get_call_by_id
                hydration_record = await get_call_by_id(self.call_id)
                if isinstance(hydration_record, dict):
                    hydrated_cfg = hydration_record.get("full_agent_config") or {}
                    if not hydrated_cfg:
                        # Build a minimal agent_config from top-level call_record
                        # fields so _extract_metadata yields real IDs instead of
                        # the "unknown" / 0 defaults.
                        hydrated_cfg = {
                            "callData": {
                                "company_id": hydration_record.get("company_id"),
                                "workspace_id": hydration_record.get("workspace_id"),
                                "agent_id": hydration_record.get("agent_id"),
                                "status_callback": hydration_record.get("status_callback"),
                            }
                        }
                    if hydrated_cfg:
                        self.agent_config = hydrated_cfg
                        logger.info(
                            f"💰 Hydrated agent_config from MongoDB for cost webhook of call {self.call_id}"
                        )
            except Exception as hydrate_err:
                logger.warning(
                    f"⚠️ Failed to hydrate agent_config from MongoDB for cost webhook of call {self.call_id}: {hydrate_err}"
                )

        if not self.agent_config:
            # Still missing after hydration — send anyway with defaults from
            # _extract_metadata so cost data reaches the receiver, but warn
            # loudly so the underlying misconfiguration is visible in logs.
            logger.warning(
                f"⚠️ Cost webhook: agent_config unavailable for call {self.call_id}; "
                f"sending with default metadata (company_id=0, agent_id=unknown). "
                f"Investigate why agent_config was not forwarded to CostTracker."
            )
        metadata = self._extract_metadata()
        cost_sync_call_id = self.call_id or metadata.get("call_id") or metadata.get("session_id") or ""

        # Reconcile with MongoDB before sending. For every metric (STT / LLM /
        # TTS) take the MAX of this tracker's in-memory value and the value
        # persisted in MongoDB's cost_data, then send the larger one. This
        # guards against under-reporting when this tracker missed some usage —
        # e.g. a fresh CostTracker on a disconnect/recovery path or a
        # multi-container handoff never accumulated the metrics, while the
        # original tracker's incremental sync already persisted the real totals.
        await self._merge_max_usage_from_mongo(cost_sync_call_id)

        webhook_results = {}
        
        # Report the provider/model names as they appear in the agent config, just
        # lowercased. Metrics-derived names come from the implementing service class
        # (e.g. "GoogleLLMService" -> "google"), which diverges from the configured
        # name (e.g. "Gemini") and made the same agent report inconsistent providers
        # across calls. Config wins; metrics is only a fallback when config is empty.
        def _lower(value: Any) -> str:
            return str(value).strip().lower() if value is not None else ""

        stt_provider = _lower(self._provider_from_config("stt") or self.stt_service)
        stt_model = _lower(self._model_from_config("stt") or self.stt_model)
        # Deepgram nova-3: send nova-3-multilingual if language is multi, else nova-3-monolingual
        stt_model = self._resolve_stt_model_for_cost(stt_provider, stt_model)
        llm_provider = _lower(self._provider_from_config("llm") or self.llm_provider)
        llm_model = _lower(self._model_from_config("llm") or self.llm_model)
        tts_provider = _lower(self._provider_from_config("tts") or self.tts_provider)
        tts_model = _lower(self._model_from_config("tts") or self.tts_model)
        
        # Calculate uncached input tokens (input tokens minus cached tokens)
        uncached_input_tokens = self.total_llm_input_tokens - self.total_llm_cache_input_tokens
        
        cost_data = {
            "stt": {
                "duration_seconds": self.total_stt_duration,
                "duration_minutes": self.total_stt_duration / 60.0 if self.total_stt_duration > 0 else 0.0,
                "provider": stt_provider,
                "model": stt_model,
            },
            "llm": {
                "input_tokens": uncached_input_tokens,  # Only uncached tokens
                "output_tokens": self.total_llm_output_tokens,
                "cache_input_tokens": self.total_llm_cache_input_tokens,
                "provider": llm_provider,
                "model": llm_model,
            },
            "tts": {
                "characters": self.total_tts_characters,
                "provider": tts_provider,
                "model": tts_model,
            }
        }

        # IMPORTANT: Store to MongoDB FIRST before sending HTTP webhooks.
        # This guarantees data is persisted even if HTTP webhook calls fail or
        # the outer task is torn down while the HTTP calls are in-flight.
        await self._store_cost_data_in_mongo(cost_data, {})
        if cost_sync_call_id:
            await update_call_cost_data(cost_sync_call_id, cost_data)

        # Gate end-of-call HTTP send via env flag. When disabled, cost_data is
        # already persisted above; resend_cost_webhooks.py will deliver later.
        if not force:
            send_enabled = os.getenv("SEND_COST_WEBHOOK_AT_CALL_END", "true").strip().lower() in ("true", "1", "yes", "on")
            if not send_enabled:
                logger.info(
                    f"💰 SEND_COST_WEBHOOK_AT_CALL_END=false; cost_data persisted for call {self.call_id} "
                    f"— HTTP webhook send skipped, will be delivered by resend_cost_webhooks.py"
                )
                return {}

        # Always send STT webhook (even if duration is 0)
        duration_minutes = self.total_stt_duration / 60.0
        stt_result = await self._send_cost_webhook(
            service_name="stt",
            provider=stt_provider,
            model=stt_model,
            usage=[
                {
                    "type": "minutes",
                    "value": duration_minutes,
                    "metric": "audio"
                },
                {
                    "type": "seconds",
                    "value": self.total_stt_duration,
                    "metric": "audio"
                }
            ]
        )
        webhook_results["stt"] = stt_result
        
        # Always send LLM webhook (even if tokens are 0)
        # Calculate uncached input tokens (subtract cached from total input)
        uncached_input_tokens = self.total_llm_input_tokens - self.total_llm_cache_input_tokens
        
        usage = []
        if uncached_input_tokens > 0:
            usage.append({
                "type": "token",
                "value": uncached_input_tokens,  # Only uncached input tokens
                "metric": "input"
            })
        if self.total_llm_cache_input_tokens > 0:
            usage.append({
                "type": "token",
                "value": self.total_llm_cache_input_tokens,
                "metric": "cached_input"
            })
        if self.total_llm_output_tokens > 0:
            usage.append({
                "type": "token",
                "value": self.total_llm_output_tokens,
                "metric": "output"
            })
        
        # If no usage, send empty usage array
        if not usage:
            usage = [{
                "type": "token",
                "value": 0,
                "metric": "input"
            }]
        
        llm_result = await self._send_cost_webhook(
            service_name="llm",
            provider=llm_provider,
            model=llm_model,
            usage=usage
        )
        webhook_results["llm"] = llm_result
        
        # Always send TTS webhook (even if characters are 0)
        tts_result = await self._send_cost_webhook(
            service_name="tts",
            provider=tts_provider,
            model=tts_model,
            usage=[{
                "type": "characters",
                "value": self.total_tts_characters,
                "metric": "input"
            }]
        )
        webhook_results["tts"] = tts_result
        
        # Update MongoDB record with HTTP webhook send results (best-effort).
        # The initial store above already persists the cost data; this just adds
        # the webhook delivery status to the same document.
        await self._store_cost_data_in_mongo(cost_data, webhook_results)
        if cost_sync_call_id:
            await update_call_cost_data(cost_sync_call_id, cost_data)

        # Mark as sent so subsequent calls are no-ops
        all_sent = bool(webhook_results) and all(
            (webhook_results.get(k) or {}).get("sent") is True for k in ("stt", "llm", "tts")
        )
        self._webhooks_sent = all_sent
        if cost_sync_call_id:
            try:
                await update_call_cost_webhook_results(
                    call_id=cost_sync_call_id,
                    webhook_results=webhook_results,
                    all_sent=all_sent,
                )
            except Exception as status_err:
                logger.debug(f"⚠️ Failed to update cost webhook status in calls collection for {cost_sync_call_id}: {status_err}")
        if all_sent:
            logger.info(f"💰 ✅ All 3 cost webhooks sent and stored for call {self.call_id}")
        else:
            logger.warning(f"⚠️ Cost webhooks partially/fully failed for call {self.call_id}; will require retry/reconciliation")
        return webhook_results

    async def _merge_max_usage_from_mongo(self, call_id: str) -> None:
        """Reconcile in-memory usage totals with MongoDB's persisted cost_data
        by taking the per-field MAX, so the larger value is always sent.

        Applied independently to every STT / LLM / TTS metric: whichever of the
        in-memory total and the persisted value is larger wins. This protects
        against under-reporting when this tracker missed usage (e.g. a fresh
        CostTracker on a recovery/handoff path) without ever lowering a value
        this tracker legitimately accumulated. Provider/model are filled in from
        the persisted record only where this tracker has none.
        """
        if not call_id:
            return
        try:
            from agents.services.call_details import get_call_by_id, get_call_by_session_id
            record = await get_call_by_id(call_id)
            if not record:
                record = await get_call_by_session_id(call_id)
            cost_data = (record or {}).get("cost_data") if isinstance(record, dict) else None
            if not isinstance(cost_data, dict) or not cost_data:
                return

            stt = cost_data.get("stt") or {}
            llm = cost_data.get("llm") or {}
            tts = cost_data.get("tts") or {}

            # MongoDB stores uncached input separately from cached input; the
            # in-memory total_llm_input_tokens is the sum of the two. Max each
            # component independently, then recompose.
            mongo_stt_seconds = float(stt.get("duration_seconds") or 0)
            mongo_uncached_input = int(llm.get("input_tokens") or 0)
            mongo_cache_input = int(llm.get("cache_input_tokens") or 0)
            mongo_output = int(llm.get("output_tokens") or 0)
            mongo_tts_chars = int(tts.get("characters") or 0)

            mem_uncached_input = self.total_llm_input_tokens - self.total_llm_cache_input_tokens

            new_stt_seconds = max(self.total_stt_duration, mongo_stt_seconds)
            new_uncached_input = max(mem_uncached_input, mongo_uncached_input)
            new_cache_input = max(self.total_llm_cache_input_tokens, mongo_cache_input)
            new_output = max(self.total_llm_output_tokens, mongo_output)
            new_tts_chars = max(self.total_tts_characters, mongo_tts_chars)

            changed = (
                new_stt_seconds != self.total_stt_duration
                or new_uncached_input != mem_uncached_input
                or new_cache_input != self.total_llm_cache_input_tokens
                or new_output != self.total_llm_output_tokens
                or new_tts_chars != self.total_tts_characters
            )

            self.total_stt_duration = new_stt_seconds
            self.total_llm_cache_input_tokens = new_cache_input
            self.total_llm_input_tokens = new_uncached_input + new_cache_input
            self.total_llm_output_tokens = new_output
            self.total_tts_characters = new_tts_chars

            # Fill provider/model only where missing so config/metrics keep priority.
            self.stt_service = self.stt_service or stt.get("provider")
            self.stt_model = self.stt_model or stt.get("model")
            self.llm_provider = self.llm_provider or llm.get("provider")
            self.llm_model = self.llm_model or llm.get("model")
            self.tts_provider = self.tts_provider or tts.get("provider")
            self.tts_model = self.tts_model or tts.get("model")

            if changed:
                logger.info(
                    f"💰 Reconciled cost usage with MongoDB (per-field max) for call {call_id} "
                    f"→ stt={new_stt_seconds}s, llm_in={new_uncached_input}, "
                    f"llm_cache={new_cache_input}, llm_out={new_output}, tts={new_tts_chars}"
                )
        except Exception as merge_err:
            logger.warning(
                f"⚠️ Failed to reconcile cost usage with MongoDB for call {call_id}: {merge_err}"
            )

    def log_totals(self):
        """Log all accumulated cost metrics in a single line with service details."""
        # Use config fallback so provider/model show even when there was no usage
        stt_p = self.stt_service or self._provider_from_config("stt") or "unknown"
        stt_m = self.stt_model or self._model_from_config("stt")
        llm_p = self.llm_provider or self._provider_from_config("llm") or "unknown"
        llm_m = self.llm_model or self._model_from_config("llm")
        tts_p = self.tts_provider or self._provider_from_config("tts") or "unknown"
        tts_m = self.tts_model or self._model_from_config("tts")
        
        stt_info = f"{stt_p}" + (f" ({stt_m})" if stt_m else "")
        llm_info = f"{llm_p}" + (f" ({llm_m})" if llm_m else "")
        tts_info = f"{tts_p}" + (f" ({tts_m})" if tts_m else "")
        
        # Calculate uncached input tokens for display
        uncached_input_tokens = self.total_llm_input_tokens - self.total_llm_cache_input_tokens
        total_input_tokens = self.total_llm_input_tokens
        
        logger.info(
            f"💰 Call Cost Summary | "
            f"STT: {stt_info} - Duration: {self.total_stt_duration:.2f}s | "
            f"LLM: {llm_info} - Uncached Input: {uncached_input_tokens}, Cached Input: {self.total_llm_cache_input_tokens}, Total Input: {total_input_tokens}, Output: {self.total_llm_output_tokens} | "
            f"TTS: {tts_info} - Characters: {self.total_tts_characters}"
        )
    
    def get_final_cost_data(self) -> Dict[str, Any]:
        """Build final cost payload from in-memory totals.
        
        This does not depend on webhook delivery or MongoDB reads.
        """
        stt_provider = self.stt_service or self._provider_from_config("stt")
        stt_model = self.stt_model or self._model_from_config("stt")
        stt_model = self._resolve_stt_model_for_cost(stt_provider, stt_model)
        llm_provider = self.llm_provider or self._provider_from_config("llm")
        llm_model = self.llm_model or self._model_from_config("llm")
        tts_provider = self.tts_provider or self._provider_from_config("tts")
        tts_model = self.tts_model or self._model_from_config("tts")
        uncached_input_tokens = self.total_llm_input_tokens - self.total_llm_cache_input_tokens
        
        return {
            "stt": {
                "duration_seconds": self.total_stt_duration,
                "duration_minutes": self.total_stt_duration / 60.0 if self.total_stt_duration > 0 else 0.0,
                "provider": stt_provider,
                "model": stt_model,
            },
            "llm": {
                "input_tokens": uncached_input_tokens,
                "output_tokens": self.total_llm_output_tokens,
                "cache_input_tokens": self.total_llm_cache_input_tokens,
                "provider": llm_provider,
                "model": llm_model,
            },
            "tts": {
                "characters": self.total_tts_characters,
                "provider": tts_provider,
                "model": tts_model,
            }
        }


async def resend_cost_webhooks_from_persisted_data(call_record: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Re-send cost webhooks using persisted cost_data from calls collection.
    """
    if not isinstance(call_record, dict):
        return {}
    call_id = str(call_record.get("call_id") or "")
    cost_data = call_record.get("cost_data") or {}
    if not call_id or not isinstance(cost_data, dict) or not cost_data:
        return {}

    # Build an agent_config for the CostTracker. Prefer the fully-captured
    # ``full_agent_config`` on the call record, but fall back to top-level
    # fields (company_id / workspace_id / agent_id / status_callback) when
    # ``full_agent_config`` is missing or empty. Without this fallback the
    # reconciliation pass used to hit the same empty-agent_config skip that
    # caused the miss in the first place, making cost webhooks unrecoverable.
    resend_agent_config = call_record.get("full_agent_config") or {}
    if not resend_agent_config:
        resend_agent_config = {
            "callData": {
                "company_id": call_record.get("company_id"),
                "workspace_id": call_record.get("workspace_id"),
                "agent_id": call_record.get("agent_id"),
                "status_callback": call_record.get("status_callback"),
            }
        }

    tracker = CostTracker(
        agent_config=resend_agent_config,
        call_id=call_id,
    )

    stt = cost_data.get("stt") or {}
    llm = cost_data.get("llm") or {}
    tts = cost_data.get("tts") or {}

    try:
        tracker.total_stt_duration = float(stt.get("duration_seconds") or 0.0)
    except Exception:
        tracker.total_stt_duration = 0.0
    try:
        tracker.total_llm_input_tokens = int(llm.get("input_tokens") or 0) + int(llm.get("cache_input_tokens") or 0)
    except Exception:
        tracker.total_llm_input_tokens = 0
    try:
        tracker.total_llm_cache_input_tokens = int(llm.get("cache_input_tokens") or 0)
    except Exception:
        tracker.total_llm_cache_input_tokens = 0
    try:
        tracker.total_llm_output_tokens = int(llm.get("output_tokens") or 0)
    except Exception:
        tracker.total_llm_output_tokens = 0
    try:
        tracker.total_tts_characters = int(tts.get("characters") or 0)
    except Exception:
        tracker.total_tts_characters = 0

    tracker.stt_service = str(stt.get("provider") or "")
    tracker.stt_model = str(stt.get("model") or "")
    tracker.llm_provider = str(llm.get("provider") or "")
    tracker.llm_model = str(llm.get("model") or "")
    tracker.tts_provider = str(tts.get("provider") or "")
    tracker.tts_model = str(tts.get("model") or "")
    tracker._webhooks_sent = False

    return await tracker.send_cost_webhooks(force=True)
        