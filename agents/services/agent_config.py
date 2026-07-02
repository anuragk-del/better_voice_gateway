from fastapi import FastAPI, HTTPException, status, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Optional, Dict, Any, List, Union
from datetime import datetime, timezone
import httpx
import asyncio
import re
import json
from loguru import logger


def format_timestamp_with_milliseconds(dt: datetime) -> str:
    """Format datetime to ISO string with millisecond precision (3 decimal places).
    
    Args:
        dt: datetime object to format
        
    Returns:
        ISO format string with milliseconds (e.g., '2024-01-01T12:00:00.123Z')
    """
    # Convert microseconds to milliseconds (divide by 1000, keep 3 digits)
    milliseconds = dt.microsecond // 1000
    # Format base datetime without microseconds
    base_str = dt.replace(microsecond=0).isoformat()
    # Add milliseconds with 3-digit padding
    if dt.tzinfo is None or dt.tzinfo == timezone.utc:
        # UTC timezone - use Z format
        if base_str.endswith('+00:00'):
            base_str = base_str.replace('+00:00', '')
        return f"{base_str}.{milliseconds:03d}Z"
    else:
        # Other timezone - preserve timezone info
        if '.' in base_str:
            # Already has fractional seconds (shouldn't happen after replace, but safe)
            base_str = base_str.split('.')[0]
        return f"{base_str}.{milliseconds:03d}"

# IMPORTANT: Import call_context FIRST to install the log capture handler
# This ensures all logs with call_id prefix are captured for the log file
from agents.utils.call_context import add_log_to_call
import os

from agents.utils.http_client_pool import HTTPClientPool

app = FastAPI(title="Agent Services API", version="1.0.0", description="Combined API for Agent Configuration and Call Logs")

# Add CORS middleware to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and mount call log API routes
try:
    from agents.services.call_log_api import app as call_log_app
    app.mount("/call-log", call_log_app)
except ImportError:
    logger.error("❌ Failed to import call_log_api.py")
    pass

# In-memory storage for agent configurations (temporary, per-call basis)
# Key format: "agent_id:phone_number:timestamp" for uniqueness
agent_configs: Dict[str, Dict[str, Any]] = {}

# In-memory storage for SAN webhook data (for multi-container access)
# Key: call_id or linkedid, Value: webhook payload
webhook_data: Dict[str, Dict[str, Any]] = {}

# In-memory FIFO queue for pending provider 8 (Ozonetel) calls
# List of dicts: [{"call_id": str, "phone_number": str, "timestamp": str}, ...]
# Used to match Ozonetel triggered calls with Asterisk connections
provider_8_pending_calls: List[Dict[str, str]] = []

# Track matched configs to prevent reuse (multi-container safety)
# Key: call_session_id or call_id, Value: timestamp when matched
matched_configs: Dict[str, datetime] = {}

# Lock for atomic config matching (prevents race conditions with concurrent calls)
_config_matching_lock = asyncio.Lock()

# ---------------------------------------------------------------------------
# TTL bookkeeping for the in-memory dicts above. Without these sweeps the
# agent-api process grows unbounded: ``webhook_data`` and ``matched_configs``
# have writers but no deleters, and ``agent_configs`` has deleters only on
# the match-success path. After a few thousand calls the agent-api was
# sitting at multi-GB RAM. The sweep runs every ACC_CONFIG_SWEEP_SECS and
# drops entries older than ACC_CONFIG_STALE_SECS.
# ---------------------------------------------------------------------------
_agent_configs_first_seen: Dict[str, float] = {}
_webhook_data_first_seen: Dict[str, float] = {}
_agent_config_sweeper_task: Optional[asyncio.Task] = None
_AGENT_CONFIG_STALE_SECS = float(os.environ.get("AGENT_CONFIG_STALE_SECS", "1800"))  # 30 min
_AGENT_CONFIG_SWEEP_SECS = float(os.environ.get("AGENT_CONFIG_SWEEP_SECS", "120"))  # 2 min


def _mark_agent_config_seen(key: str) -> None:
    """Record the first time we saw this key so TTL sweep can age it out."""
    import time as _t
    if key and key not in _agent_configs_first_seen:
        _agent_configs_first_seen[key] = _t.monotonic()


def _mark_webhook_data_seen(key: str) -> None:
    import time as _t
    if key and key not in _webhook_data_first_seen:
        _webhook_data_first_seen[key] = _t.monotonic()


def _sweep_agent_config_state(max_age_seconds: float) -> Dict[str, int]:
    """Drop entries from agent_configs / webhook_data / matched_configs whose
    first-seen timestamp is older than ``max_age_seconds``. Returns a count of
    entries removed from each dict for logging. Safe to call repeatedly.
    """
    import time as _t
    now = _t.monotonic()
    removed = {"agent_configs": 0, "webhook_data": 0, "matched_configs": 0, "provider_8_pending_calls": 0}

    # agent_configs
    stale_agent = [k for k, first in _agent_configs_first_seen.items() if (now - first) > max_age_seconds]
    for k in stale_agent:
        if k in agent_configs:
            del agent_configs[k]
            removed["agent_configs"] += 1
        _agent_configs_first_seen.pop(k, None)
    # Also reap agent_configs keys we never tracked (defensive — pre-existing
    # entries from before this sweeper was introduced).
    untracked = [k for k in list(agent_configs.keys()) if k not in _agent_configs_first_seen]
    for k in untracked:
        _agent_configs_first_seen[k] = now  # start tracking from now

    # webhook_data
    stale_wh = [k for k, first in _webhook_data_first_seen.items() if (now - first) > max_age_seconds]
    for k in stale_wh:
        if k in webhook_data:
            del webhook_data[k]
            removed["webhook_data"] += 1
        _webhook_data_first_seen.pop(k, None)
    untracked_wh = [k for k in list(webhook_data.keys()) if k not in _webhook_data_first_seen]
    for k in untracked_wh:
        _webhook_data_first_seen[k] = now

    # matched_configs (stores datetime as value — compare against it directly)
    cutoff = datetime.now(timezone.utc).timestamp() - max_age_seconds
    stale_m = []
    for k, v in list(matched_configs.items()):
        try:
            ts = v.timestamp() if isinstance(v, datetime) else 0
        except Exception:
            ts = 0
        if ts < cutoff:
            stale_m.append(k)
    for k in stale_m:
        matched_configs.pop(k, None)
        removed["matched_configs"] += 1

    # provider_8_pending_calls — it's a list of dicts with "timestamp" ISO strings.
    # Drop entries older than max_age so it doesn't grow forever.
    if provider_8_pending_calls:
        kept = []
        for entry in provider_8_pending_calls:
            ts_raw = entry.get("timestamp") if isinstance(entry, dict) else None
            try:
                ts_dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")) if ts_raw else None
                if ts_dt and ts_dt.tzinfo is None:
                    ts_dt = ts_dt.replace(tzinfo=timezone.utc)
                age_ok = ts_dt is not None and (datetime.now(timezone.utc) - ts_dt).total_seconds() < max_age_seconds
            except Exception:
                age_ok = False
            if age_ok:
                kept.append(entry)
            else:
                removed["provider_8_pending_calls"] += 1
        provider_8_pending_calls[:] = kept

    return removed


async def _agent_config_sweeper_loop() -> None:
    """Background task: periodically sweep stale entries from agent_configs,
    webhook_data, matched_configs, and provider_8_pending_calls.

    Memory-safe by construction — each sweep is O(dict size) and releases
    references as it goes. Runs on the agent-api's event loop.
    """
    while True:
        try:
            await asyncio.sleep(_AGENT_CONFIG_SWEEP_SECS)
            removed = _sweep_agent_config_state(_AGENT_CONFIG_STALE_SECS)
            total = sum(removed.values())
            if total:
                logger.info(
                    "🧹 agent_config sweep removed %d entries (ac=%d wh=%d mc=%d p8=%d) "
                    "| sizes: ac=%d wh=%d mc=%d p8=%d",
                    total,
                    removed["agent_configs"], removed["webhook_data"],
                    removed["matched_configs"], removed["provider_8_pending_calls"],
                    len(agent_configs), len(webhook_data),
                    len(matched_configs), len(provider_8_pending_calls),
                )
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.warning(f"⚠️ agent_config sweeper error (continuing): {e}")


@app.on_event("startup")
async def _start_agent_config_sweeper() -> None:
    """Launch the background sweeper on agent-api startup."""
    global _agent_config_sweeper_task
    if _agent_config_sweeper_task is None or _agent_config_sweeper_task.done():
        _agent_config_sweeper_task = asyncio.create_task(_agent_config_sweeper_loop())
        logger.info(
            "🧹 agent_config background sweeper started "
            f"(stale_after={_AGENT_CONFIG_STALE_SECS:.0f}s, every={_AGENT_CONFIG_SWEEP_SECS:.0f}s)"
        )


@app.on_event("shutdown")
async def _stop_agent_config_sweeper() -> None:
    """Cancel the sweeper on shutdown."""
    global _agent_config_sweeper_task
    task = _agent_config_sweeper_task
    _agent_config_sweeper_task = None
    if task and not task.done():
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

# Connection service URL (port 8000 where connection.py runs)
# In Docker: use host only, e.g. "http://connection" or "http://voicetesting.tryunleashx"
# Locally: "http://localhost" (no port; set CONNECTION_SERVICE_URL if needed)
CONNECTION_SERVICE_URL = os.environ.get("CONNECTION_SERVICE_URL", "http://localhost")


def normalize_caller_id(phone: str, call_id: str = None) -> str:
    """
    Normalize caller ID to format: 10 digits only (e.g., 8062810349).
    Removes country codes like +91 or 91, and removes leading 0.
    This is specifically for SAN caller_id field.
    
    Args:
        phone: Phone number in any format (e.g., "+918062810349", "918062810349", "08062810349")
        call_id: Optional call ID for log correlation
    
    Returns:
        Normalized phone number in format: 10 digits only
    
    Examples:
        normalize_caller_id("+918062810349") -> "8062810349"
        normalize_caller_id("918062810349") -> "8062810349"
        normalize_caller_id("08062810349") -> "8062810349"
        normalize_caller_id("8062810349") -> "8062810349"
    """
    # Helper for logging with call_id prefix AND capture for log file
    def log_msg(level: str, msg: str):
        from datetime import datetime, timezone
        prefix = f"{call_id} | " if call_id else ""
        getattr(logger, level)(f"{prefix}{msg}")
        
        # Also explicitly add to call logs buffer for the log file
        if call_id:
            log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            log_entry = f"{call_id} | {log_time} | {level.upper(): <8} | agent_config:normalize_caller_id - {msg}"
            add_log_to_call(call_id, log_entry)
    
    if not phone:
        return phone
    
    # Remove all non-digit characters (spaces, +, -, etc.)
    digits_only = re.sub(r'\D', '', phone)
    
    # Remove country code 91 if present at the start
    if digits_only.startswith('91') and len(digits_only) > 10:
        digits_only = digits_only[2:]  # Remove '91' prefix
    
    # Remove leading 0 if present
    if digits_only.startswith('0') and len(digits_only) == 11:
        digits_only = digits_only[1:]  # Remove leading '0'
    
    # Ensure we have exactly 10 digits
    if len(digits_only) == 10:
        log_msg("info", f"📞 Normalized caller_id: {phone} -> {digits_only}")
        return digits_only
    else:
        log_msg("warning", f"⚠️ Unexpected caller_id format: {phone} (digits: {digits_only}, length: {len(digits_only)})")
        return digits_only  # Return as-is


def normalize_e164(phone: str, call_id: str = None) -> str:
    """Normalize a phone number to E.164 format for Twilio (e.g. +918448157123).

    Handles Indian numbers by default (country code 91).
    If the number already starts with '+', it is returned as-is after stripping spaces.
    """
    if not phone:
        return phone
    phone = phone.strip()
    if phone.startswith("+"):
        return re.sub(r'[^\d+]', '', phone)
    digits = re.sub(r'\D', '', phone)
    # If it looks like an Indian number without country code, prepend +91
    if len(digits) == 10:
        return f"+91{digits}"
    if len(digits) == 11 and digits.startswith("0"):
        return f"+91{digits[1:]}"
    if len(digits) >= 11 and digits.startswith("91"):
        return f"+{digits}"
    # Fallback: prepend '+' if missing
    return f"+{digits}"


def normalize_phone_number(phone: str, call_id: str = None) -> str:
    """
    Normalize phone number to format: 0 + 10 digits (e.g., 07860722131).
    Removes country codes like +91 or 91, and ensures leading 0.
    
    Args:
        phone: Phone number in any format (e.g., "+917860722131", "917860722131", "7860722131")
        call_id: Optional call ID for log correlation
    
    Returns:
        Normalized phone number in format: 0 + 10 digits
    
    Examples:
        normalize_phone_number("+917860722131") -> "07860722131"
        normalize_phone_number("917860722131") -> "07860722131"
        normalize_phone_number("7860722131") -> "07860722131"
        normalize_phone_number("07860722131") -> "07860722131"
    """
    # Helper for logging with call_id prefix AND capture for log file
    def log_msg(level: str, msg: str):
        from datetime import datetime, timezone
        prefix = f"{call_id} | " if call_id else ""
        getattr(logger, level)(f"{prefix}{msg}")
        
        # Also explicitly add to call logs buffer for the log file
        if call_id:
            log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            log_entry = f"{call_id} | {log_time} | {level.upper(): <8} | agent_config:normalize_phone_number - {msg}"
            add_log_to_call(call_id, log_entry)
    
    if not phone:
        return phone
    
    # Remove all non-digit characters (spaces, +, -, etc.)
    digits_only = re.sub(r'\D', '', phone)
    
    # Remove country code 91 if present at the start
    if digits_only.startswith('91') and len(digits_only) > 10:
        digits_only = digits_only[2:]  # Remove '91' prefix
    
    # Ensure we have exactly 10 digits
    if len(digits_only) == 10:
        # Add leading 0 if not present
        normalized = '0' + digits_only
        log_msg("info", f"📞 Normalized phone number: {phone} -> {normalized}")
        return normalized
    elif len(digits_only) == 11 and digits_only.startswith('0'):
        # Already in correct format
        log_msg("info", f"📞 Phone number already normalized: {phone}")
        return digits_only
    else:
        # Log warning but return as-is if format is unexpected
        log_msg("warning", f"⚠️ Unexpected phone number format: {phone} (digits: {digits_only}, length: {len(digits_only)})")
        # Try to fix: if 11 digits without leading 0, remove first digit and add 0
        if len(digits_only) == 11 and not digits_only.startswith('0'):
            normalized = '0' + digits_only[1:]
            log_msg("info", f"📞 Attempted normalization: {phone} -> {normalized}")
            return normalized
        # If 10 digits, add 0
        elif len(digits_only) == 10:
            normalized = '0' + digits_only
            log_msg("info", f"📞 Normalized phone number: {phone} -> {normalized}")
            return normalized
        return phone


def replace_template_variables(text: str, input_data: Dict[str, Any], call_id: str = None) -> str:
    """
    Replace template variables in the format {{variable_name}} or {variable_name} with values from input_data.
    Variable names can contain letters, digits, underscores, hyphens, and dots.
    
    Args:
        text: Text containing template variables like {{User_name}} or {{buyer-name}}
        input_data: Dictionary containing the values to replace, e.g., {"user_name": "Lisha", "buyer-name": "John"}
        call_id: Optional call ID for log correlation
    
    Returns:
        Text with variables replaced, or original text if value not found
    
    Example:
        replace_template_variables("Hello {{User_name}}", {"user_name": "Lisha"})
        Returns: "Hello Lisha"
        
        replace_template_variables("Hello {{buyer-name}}", {"buyer-name": "John"})
        Returns: "Hello John"
        
        replace_template_variables("Hello {User_name}", {"user_name": "Lisha"})
        Returns: "Hello Lisha"
    """
    # Helper for logging with call_id prefix AND capture for log file
    def log_msg(level: str, msg: str):
        from datetime import datetime, timezone
        prefix = f"{call_id} | " if call_id else ""
        getattr(logger, level)(f"{prefix}{msg}")
        
        # Also explicitly add to call logs buffer for the log file
        if call_id:
            log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            log_entry = f"{call_id} | {log_time} | {level.upper(): <8} | agent_config:replace_template_variables - {msg}"
            add_log_to_call(call_id, log_entry)
    
    if not text or not input_data:
        return text
    
    result = text
    
    # Process double curly brackets {{variable_name}} first
    # Allow word characters, hyphens, and dots in variable names
    double_pattern = r'\{\{([\w.-]+)\}\}'
    double_matches = re.findall(double_pattern, text)
    
    for match in double_matches:
        # Try exact match first
        value = input_data.get(match)
        
        # If not found, try case-insensitive match
        if value is None:
            for key, val in input_data.items():
                if key.lower() == match.lower():
                    value = val
                    break
        
        # Replace if value found, otherwise keep the placeholder
        if value is not None:
            result = result.replace(f"{{{{{match}}}}}", str(value))
            log_msg("debug", f"🔄 Replaced {{ {match} }} with {value}")
        else:
            log_msg("warning", f"⚠️ Template variable {{ {match} }} not found in metadata, keeping original")
    
    # Process single curly brackets {variable_name}
    # Allow word characters, hyphens, and dots in variable names
    single_pattern = r'(?<!\{)\{([\w.-]+)\}(?!\})'  # Match {var} but not {{var}}
    single_matches = re.findall(single_pattern, result)  # Use result to avoid double-replacement
    
    for match in single_matches:
        # Try exact match first
        value = input_data.get(match)
        
        # If not found, try case-insensitive match
        if value is None:
            for key, val in input_data.items():
                if key.lower() == match.lower():
                    value = val
                    break
        
        # Replace if value found, otherwise keep the placeholder
        if value is not None:
            result = result.replace(f"{{{match}}}", str(value))
            log_msg("debug", f"🔄 Replaced {{ {match} }} with {value}")
        else:
            log_msg("warning", f"⚠️ Template variable {{ {match} }} not found in metadata, keeping original")
    
    return result


def replace_flow_node_variables(flow_config: Dict[str, Any], metadata_dict: Dict[str, Any], call_id: str = None) -> Dict[str, Any]:
    """
    Recursively replace template variables in flow nodes (text and prompt fields).
    
    Args:
        flow_config: Flow configuration dictionary with nodes
        metadata_dict: Dictionary containing metadata values for replacement
        call_id: Optional call ID for log correlation
    
    Returns:
        Flow configuration with variables replaced
    """
    # Helper for logging with call_id prefix AND capture for log file
    def log_msg(level: str, msg: str):
        from datetime import datetime, timezone
        prefix = f"{call_id} | " if call_id else ""
        getattr(logger, level)(f"{prefix}{msg}")
        
        # Also explicitly add to call logs buffer for the log file
        if call_id:
            log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            log_entry = f"{call_id} | {log_time} | {level.upper(): <8} | agent_config:replace_flow_node_variables - {msg}"
            add_log_to_call(call_id, log_entry)
    
    if not flow_config or not metadata_dict:
        return flow_config
    
    # Create a copy to avoid modifying the original
    processed_flow = json.loads(json.dumps(flow_config))  # Deep copy
    
    # Process nodes if they exist
    nodes = processed_flow.get("nodes", {})
    if nodes:
        log_msg("info", f"🔄 Processing {len(nodes)} flow nodes for variable replacement")
        
        for node_name, node_config in nodes.items():
            # Replace variables in 'text' field (for speak nodes)
            if "text" in node_config and node_config["text"]:
                original_text = node_config["text"]
                node_config["text"] = replace_template_variables(original_text, metadata_dict, call_id)
                if node_config["text"] != original_text:
                    log_msg("info", f"🔄 Updated text in node '{node_name}': {node_config['text']}")
            
            # Replace variables in 'prompt' field (for conversational nodes)
            if "prompt" in node_config and node_config["prompt"]:
                original_prompt = node_config["prompt"]
                node_config["prompt"] = replace_template_variables(original_prompt, metadata_dict, call_id)
                if node_config["prompt"] != original_prompt:
                    # Per-node prompts can be multi-KB and there can be many
                    # nodes per flow. Gate behind env flag; emit summary
                    # otherwise.
                    if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
                        log_msg("info", f"🔄 Updated prompt in node '{node_name}': {node_config['prompt']}")
                    else:
                        log_msg(
                            "info",
                            f"🔄 Updated prompt in node '{node_name}': length={len(node_config['prompt'])} chars (set LOG_FULL_AGENT_PAYLOAD=true to dump full prompt)",
                        )
    
    return processed_flow


class InterruptionSettings(BaseModel):
    enabled: Union[bool, int]  # Can be bool or int (1/0)
    interruption_value: Union[str, int]  # Can be str or int (will be converted to str)
    
    @field_validator('enabled', mode='before')
    @classmethod
    def convert_enabled(cls, v):
        if isinstance(v, int):
            return bool(v)
        return v
    
    @field_validator('interruption_value', mode='before')
    @classmethod
    def convert_interruption_value(cls, v):
        if isinstance(v, int):
            return str(v)
        return v

class IdealCaseSettings(BaseModel):
    ideal_message: str
    ideal_end_message: str
    silence_timeout: int

class CallSettings(BaseModel):
    model_config = ConfigDict(extra='allow')  # Allow extra fields like disable_stt_mute

    call_recording: Union[bool, int]  # Can be bool or int (1/0)
    voice_activity_detection: Union[bool, int]  # Can be bool or int (1/0)
    tool_calling: bool
    max_call_duration: int

    # Call-start gatekeeper feature flags. All optional; when omitted the
    # host falls back to USER_STARTS_FIRST / ENABLE_SCREEN_CALL / ENABLE_IVR
    # env vars, defaulting to False.
    user_starts_first: Optional[Union[bool, int]] = None
    enable_screen_call: Optional[Union[bool, int]] = None
    enable_ivr: Optional[Union[bool, int]] = None
    # Optional IVR navigation goal; when None and IVR is enabled, a sensible
    # default ("reach a live human agent") is used.
    ivr_goal: Optional[str] = None

    @field_validator('call_recording', 'voice_activity_detection', mode='before')
    @classmethod
    def convert_bool_fields(cls, v):
        if isinstance(v, int):
            return bool(v)
        return v

    @field_validator('user_starts_first', 'enable_screen_call', 'enable_ivr', mode='before')
    @classmethod
    def convert_optional_bool(cls, v):
        if v is None or v == "":
            return None
        if isinstance(v, int):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "on")
        return v

class TransferSettings(BaseModel):
    is_transferable: bool
    transfer_number: Optional[str] = None

class VoicemailSettings(BaseModel):
    enabled: Union[bool, int] = False  # Can be bool or int (1/0)
    message: str = "I am ending the call as it is going to the voicemail."
    
    @field_validator('enabled', mode='before')
    @classmethod
    def convert_enabled(cls, v):
        if isinstance(v, int):
            return bool(v)
        return v

class STTConfig(BaseModel):
    service: str
    model_name: str
    language: str
    api_key: str
    encoding: Optional[str] = None


class TTSConfig(BaseModel):
    service: str
    model_name: str
    voice_name: str
    language: str
    api_key: str
    stability: Optional[float] = None
    similarity_boost: Optional[float] = None
    style: Optional[float] = None
    speed: Optional[float] = None
    pronunciation: Optional[Dict[str, str]] = None
    pronunciation_dictionary_locators: Optional[List[dict]] = None


class LLMConfig(BaseModel):
    service: str
    model_name: str
    max_tokens: int
    temperature: float
    api_key: str


class MetadataOutput(BaseModel):
    metadata_output_key: str
    metadata_output_definition: str


class VoiceSetting(BaseModel):
    speed: Optional[Union[str, float]] = None
    stability: Optional[Union[str, float]] = None
    voice_style: Optional[Union[str, int]] = None
    speaker_boost: Optional[bool] = None
    similarity_boost: Optional[Union[str, float]] = None
    tone: Optional[int] = None
    style: Optional[int] = None
    instruction_sensitivity: Optional[int] = None


class VADSettings(BaseModel):
    vad_confidence: Optional[float] = None
    vad_start_sec: Optional[float] = None
    vad_stop_sec: Optional[float] = None
    vad_min_volume: Optional[float] = None


class Auth(BaseModel):
    user_id: Optional[int] = None
    workspace_id: Optional[int] = None
    company_id: Optional[int] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None


class AssistantConfig(BaseModel):
    model_config = ConfigDict(extra='allow')  # Allow extra fields
    
    name: str
    timezone: Optional[str] = None
    initial_message: str
    prompt: str
    interruption: InterruptionSettings
    ideal_case: IdealCaseSettings
    call_settings: CallSettings
    transfer_settings: TransferSettings
    stt: STTConfig
    tts: TTSConfig
    llm: LLMConfig
    voicemail: Optional[VoicemailSettings] = None
    metadata_output: Optional[List[MetadataOutput]] = None
    ambience_selected: Optional[str] = None
    voice_setting: Optional[VoiceSetting] = None
    vad_settings: Optional[VADSettings] = None
    enable_noise_reduction: Optional[bool] = None
    noise_reduction: Optional[float] = None
    backlgroud_ambiance_volume: Optional[float] = None  # Note: typo in field name preserved


class AgentDetails(BaseModel):
    assistant: AssistantConfig


class Metadata(BaseModel):
    model_config = ConfigDict(extra='allow')  # Allow extra fields like buyer_name, product_name, etc.
    
    agent_id: int
    phone_number: str
    workflow_id: int
    prompt: str
    track_id: str
    disposition_options: List[Any] = []
    rate_limit: int
    no_of_channels: int
    encoding: str
    packet_size: int
    input_data: Optional[Dict[str, Any]] = {}
    # New fields
    provider: Optional[int] = None
    call_id: Optional[str] = None
    voice_infra: Optional[str] = None
    name: Optional[str] = None
    auth: Optional[Auth] = None
    execution_id: Optional[str] = None
    node_id: Optional[int] = None
    is_follow_up_call: Optional[bool] = None
    number_context: Optional[str] = None
    caller_did: Optional[str] = None
    agent_details: Optional[Dict[str, Any]] = None  # Nested agent_details in metadata
    METADATA_OUTPUT: Optional[List[MetadataOutput]] = None
    company_id: Optional[int] = None
    workspace_id: Optional[int] = None


class CallData(BaseModel):
    model_config = ConfigDict(extra='allow')  # Allow extra fields
    
    agent_id: str
    to_phone: str
    from_phone: str
    context_id: Optional[str] = None
    number_context: str
    provider: int
    status_callback: Optional[str] = None
    metadata: Metadata
    agent_details: AgentDetails
    # New fields
    company_id: Optional[int] = None
    workspace_id: Optional[int] = None
    track_id: Optional[str] = None


class AgentConfigRequest(BaseModel):
    callData: CallData


class AgentConfigResponse(BaseModel):
    message: str
    agent_id: str
    timestamp: str


@app.post("/agent-config", response_model=AgentConfigResponse, status_code=status.HTTP_201_CREATED)
async def create_agent_config(request: Request):
    """
    Receive agent configuration and automatically trigger the call.
    Each call gets fresh configuration - no reuse of old configs.
    
    Args:
        request: FastAPI Request object to access raw body
        
    Returns:
        Confirmation message with agent_id and timestamp
    """
    # Helper function to add call_id prefix to log messages AND capture for log file
    def log_with_call_id(level: str, message: str, call_id: str = None):
        from datetime import datetime, timezone
        prefix = f"{call_id} | " if call_id else ""
        full_message = f"{prefix}{message}"
        getattr(logger, level)(full_message)
        
        # Also explicitly add to call logs buffer for the log file
        if call_id:
            log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            log_entry = f"{call_id} | {log_time} | {level.upper(): <8} | agent_config:create_agent_config - {message}"
            add_log_to_call(call_id, log_entry)
    
    metadata_call_id = None  # Will be extracted from payload
    
    try:
        # Get raw request body and log it exactly as received
        raw_body = await request.body()
        try:
            raw_json = json.loads(raw_body.decode('utf-8'))
            # Extract metadata call_id early for logging
            call_data = raw_json.get("callData", {})
            if isinstance(call_data, dict):
                metadata = call_data.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("call_id"):
                    metadata_call_id = str(metadata["call_id"])
            
            # Dumping the full raw payload here on every trigger is multi-KB
            # per call. When a batch of 10+ calls fires, this floods the host
            # Docker logging pipeline (json-file driver -> disk) and creates
            # back-pressure that stalls *every* container's stdout — which on
            # the connection containers shows up as audio-sender 20ms cadence
            # slips ("audio breaks"). Emit a short summary by default and
            # gate the full dump behind LOG_FULL_AGENT_PAYLOAD=true for
            # opt-in debugging.
            if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
                log_with_call_id("info", f"=== EXACT RAW PAYLOAD RECEIVED ===\n{json.dumps(raw_json, indent=2)}\n{'='*50}", metadata_call_id)
            else:
                _top_keys = list(raw_json.keys()) if isinstance(raw_json, dict) else []
                _payload_bytes = len(raw_body)
                log_with_call_id(
                    "info",
                    f"=== RAW PAYLOAD RECEIVED === keys={_top_keys} bytes={_payload_bytes} (set LOG_FULL_AGENT_PAYLOAD=true to dump full body)",
                    metadata_call_id,
                )
            
            # Extract metadata for template replacement and process flow nodes in raw JSON before parsing
            call_data = raw_json.get("callData", {})
            metadata_dict = call_data.get("metadata", {}) if isinstance(call_data, dict) else {}
            
            # Process flow nodes in raw JSON before parsing (if flow exists)
            if isinstance(call_data, dict):
                agent_details = call_data.get("agent_details", {})
                if isinstance(agent_details, dict):
                    assistant = agent_details.get("assistant", {})
                    if isinstance(assistant, dict) and "flow" in assistant:
                        flow_data = assistant["flow"]
                        processed_flow = replace_flow_node_variables(flow_data, metadata_dict, metadata_call_id)
                        assistant["flow"] = processed_flow
                        log_with_call_id("info", "✅ Processed flow nodes in raw JSON for variable replacement", metadata_call_id)
            
            # Use the parsed JSON for Pydantic validation (now with processed flow)
            body_data = raw_json
        except json.JSONDecodeError as e:
            logger.error(f"❌ Could not parse raw body as JSON: {e}")
            logger.info(f"=== RAW BODY (bytes) ===\n{raw_body.decode('utf-8', errors='replace')[:1000]}\n{'='*50}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON in request body: {str(e)}"
            )
        
        # Parse with Pydantic
        config = AgentConfigRequest(**body_data)
        
        # Same backpressure rationale as the raw-payload log above — emit a
        # short summary by default and gate the full dump on the env flag.
        if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
            log_with_call_id("info", f"=== PARSED AGENT CONFIGURATION ===\n{config.model_dump_json(indent=2)}\n{'='*50}", metadata_call_id)
        else:
            log_with_call_id(
                "info",
                f"=== PARSED AGENT CONFIGURATION === agent_id={config.callData.agent_id} provider={config.callData.provider} (set LOG_FULL_AGENT_PAYLOAD=true to dump full config)",
                metadata_call_id,
            )
        
        agent_id = config.callData.agent_id
        provider = config.callData.provider
        
        # Provider-specific phone normalization:
        # - Twilio (10): E.164
        # - Plivo/Vobiz (13/12): preserve E.164 as provided
        # - SAN/Ozonetel flows: legacy normalization behavior
        if provider == 10:
            to_phone = normalize_e164(config.callData.to_phone, metadata_call_id)
            from_phone = normalize_e164(config.callData.from_phone, metadata_call_id)
            log_with_call_id(
                "info",
                f"📞 Twilio (provider 10) E.164: to={to_phone}, from={from_phone}",
                metadata_call_id,
            )
        elif provider == 13:
            to_phone = normalize_e164(config.callData.to_phone, metadata_call_id)
            from_phone = normalize_e164(config.callData.from_phone, metadata_call_id)
            log_with_call_id(
                "info",
                f"📞 Plivo (provider 13) E.164: to={to_phone}, from={from_phone}",
                metadata_call_id,
            )
        elif provider == 12:
            to_phone = normalize_e164(config.callData.to_phone, metadata_call_id)
            from_phone = normalize_e164(config.callData.from_phone, metadata_call_id)
            log_with_call_id(
                "info",
                f"📞 Vobiz (provider 12) E.164: to={to_phone}, from={from_phone}",
                metadata_call_id,
            )
        else:
            log_with_call_id("info", f"🔍 DEBUG: Input to_phone: {config.callData.to_phone}", metadata_call_id)
            log_with_call_id("info", f"🔍 DEBUG: Input from_phone: {config.callData.from_phone}", metadata_call_id)
            # Normalize phone number to format: 0 + 10 digits
            to_phone = normalize_phone_number(config.callData.to_phone, metadata_call_id)
            log_with_call_id("info", f"🔍 DEBUG: Normalized to_phone: {to_phone}", metadata_call_id)

            # Normalize caller_id to format: 10 digits only (for SAN API)
            from_phone = normalize_caller_id(config.callData.from_phone, metadata_call_id)
            log_with_call_id("info", f"🔍 DEBUG: Normalized from_phone: {from_phone}", metadata_call_id)
        
        # Create unique key for this specific call (not reusable)
        timestamp = datetime.now(timezone.utc).isoformat()
        unique_call_key = f"{agent_id}:{to_phone}:{timestamp}"
        
        # Extract call details
        interruption_enabled = config.callData.agent_details.assistant.interruption.enabled
        
        # Get metadata directly for template replacement
        metadata_dict = config.callData.metadata.model_dump()
        # Same backpressure rationale as the EXACT RAW PAYLOAD / PARSED AGENT
        # CONFIGURATION dumps above — metadata can be multi-KB. Gate behind
        # the env flag; emit a short summary by default.
        if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
            log_with_call_id("info", f"📋 Metadata for template replacement: {metadata_dict}", metadata_call_id)
        else:
            log_with_call_id(
                "info",
                f"📋 Metadata for template replacement: keys={list(metadata_dict.keys()) if isinstance(metadata_dict, dict) else 'n/a'} (set LOG_FULL_AGENT_PAYLOAD=true to dump full metadata)",
                metadata_call_id,
            )
        
        # Replace template variables in initial_message and prompt
        assistant = config.callData.agent_details.assistant
        if not assistant.timezone:
            assistant.timezone = "Asia/Kolkata"
            log_with_call_id("info", "🕒 No timezone provided; defaulting to Asia/Kolkata for this assistant configuration", metadata_call_id)
        original_initial_message = assistant.initial_message
        original_prompt = assistant.prompt
        
        # Replace variables in initial_message
        if original_initial_message and metadata_dict:
            assistant.initial_message = replace_template_variables(original_initial_message, metadata_dict, metadata_call_id)
            if assistant.initial_message != original_initial_message:
                # initial_message is small (usually <200 chars); keep full at INFO.
                log_with_call_id("info", f"🔄 Updated initial_message: {assistant.initial_message}", metadata_call_id)

        # Replace variables in prompt
        if original_prompt and metadata_dict:
            assistant.prompt = replace_template_variables(original_prompt, metadata_dict, metadata_call_id)
            if assistant.prompt != original_prompt:
                # Prompts can be many KB and are the largest single dump in the
                # whole pipeline. Gate behind env flag; emit length summary
                # otherwise.
                if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
                    log_with_call_id("info", f"🔄 Updated prompt: {assistant.prompt}", metadata_call_id)
                else:
                    log_with_call_id(
                        "info",
                        f"🔄 Updated prompt: length={len(assistant.prompt)} chars (set LOG_FULL_AGENT_PAYLOAD=true to dump full prompt)",
                        metadata_call_id,
                    )
        
        # Process flow nodes in the parsed config (flow is stored in model_extra for extra fields)
        if hasattr(assistant, 'model_extra') and assistant.model_extra and 'flow' in assistant.model_extra:
            flow_data = assistant.model_extra['flow']
            processed_flow = replace_flow_node_variables(flow_data, metadata_dict, metadata_call_id)
            assistant.model_extra['flow'] = processed_flow
            log_with_call_id("info", "✅ Processed flow nodes in parsed config for variable replacement", metadata_call_id)
        
        # Get prompt_type from assistant config (stored in model_extra for extra fields)
        prompt_type = None
        if hasattr(assistant, 'model_extra') and assistant.model_extra:
            prompt_type = assistant.model_extra.get('prompt_type')

        # Inject memory_recall (previous call summaries) into the prompt when enabled
        memory_recall = None
        if hasattr(assistant, 'model_extra') and assistant.model_extra:
            memory_recall = assistant.model_extra.get('memory_recall')
        if isinstance(memory_recall, dict) and memory_recall.get('enabled'):
            previous_summaries = memory_recall.get('previous_summaries') or []
            valid_summaries = [
                s for s in previous_summaries
                if isinstance(s, dict) and s.get('summary')
            ]
            if valid_summaries:
                summary_lines = ["\n\n## PREVIOUS CONVERSATION MEMORY",
                                 "You have spoken with this user before. Use the summaries below as context "
                                 "for the current call to maintain continuity and avoid re-asking what is "
                                 "already known. Do not read these summaries aloud."]
                for idx, item in enumerate(valid_summaries, start=1):
                    call_id_val = item.get('call_id', 'unknown')
                    summary_text = str(item.get('summary', '')).strip()
                    summary_lines.append(f"\nPrevious conversation {idx} (call_id: {call_id_val}):\n{summary_text}")
                memory_block = "\n".join(summary_lines)
                if assistant.prompt:
                    assistant.prompt = assistant.prompt.rstrip() + memory_block
                else:
                    assistant.prompt = memory_block.lstrip()
                log_with_call_id("info", f"🧠 Injected memory_recall into prompt ({len(valid_summaries)} previous summaries)", metadata_call_id)
            else:
                log_with_call_id("info", "🧠 memory_recall enabled but no valid previous_summaries to inject", metadata_call_id)
        elif isinstance(memory_recall, dict):
            log_with_call_id("info", "⏭️ memory_recall present but disabled - skipping previous_summaries injection", metadata_call_id)

        # Add hangup instruction at the bottom of every prompt (skip if prompt_type is 2)
        if prompt_type != 2:
            hangup_instruction = "\n\nCALL TERMINATION PROTOCOL (MANDATORY and should never be mentioned in response to the user)\n\nWhen the conversation is complete, the user is not interested or the user says goodbye:\n\n1. Say the final closing message to the user.\n   - Polite and neutral\n   - No questions\n   - No new information\n\n2. Immediately AFTER the final message, call the tool `hangup_call` in the SAME response.\n\n3. Do NOT say anything after calling the tool.\n\nFailure to call `hangup_call` after a closing message is a critical error.\n\nFINAL CHECK:\nIf the message you just generated clearly sounds like a closing or goodbye, you must now call `hangup_call`."
            if assistant.prompt:
                assistant.prompt = assistant.prompt.rstrip() + hangup_instruction
            else:
                assistant.prompt = hangup_instruction.strip()
            log_with_call_id("info", "✅ Added hangup instruction to prompt", metadata_call_id)
        else:
            log_with_call_id("info", f"⏭️ Skipped adding hangup instruction (prompt_type is {prompt_type})", metadata_call_id)
        
        # Store the modified config after template replacement
        modified_config = config.model_dump()
        
        # Print the full request after replacement before starting the call.
        # This is the same payload structure as EXACT RAW PAYLOAD but with
        # template variables substituted. Multi-KB JSON; gate behind the
        # env flag and emit a short summary otherwise.
        if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
            log_with_call_id("info", f"=== FULL REQUEST AFTER VARIABLE REPLACEMENT ===\n{json.dumps(modified_config, indent=2, default=str)}\n{'='*50}", metadata_call_id)
        else:
            log_with_call_id(
                "info",
                f"=== FULL REQUEST AFTER VARIABLE REPLACEMENT === agent_id={config.callData.agent_id} provider={config.callData.provider} prompt_len={len(assistant.prompt) if assistant.prompt else 0} (set LOG_FULL_AGENT_PAYLOAD=true to dump full request)",
                metadata_call_id,
            )
        
        # Update the stored config with the modified values
        agent_configs[unique_call_key] = modified_config
        log_with_call_id("info", f"✅ Config stored with template replacements (key: {unique_call_key})", metadata_call_id)
        
        # Prepare payload for trigger-call with FRESH config
        trigger_payload = {
            "to_phone": to_phone,
            "from_phone": from_phone,
            "app_id": 9,  # Default app_id
            "enable_interruptions": interruption_enabled,
            "agent_config": config.callData.agent_details.model_dump(),  # Fresh config with replaced variables
            "full_agent_config": modified_config,  # Complete config with status_callback and replaced variables
            "unique_call_key": unique_call_key  # For tracking
        }
        
        # Trigger the call asynchronously (don't wait for completion)
        trigger_call_url = f"{CONNECTION_SERVICE_URL}/trigger-call"
        log_with_call_id("info", f"🔗 Trigger call URL (will hit): {trigger_call_url}", metadata_call_id)
        log_with_call_id("info", f"📞 Triggering NEW call to {to_phone} with FRESH config", metadata_call_id)
        asyncio.create_task(trigger_call_async(trigger_payload, agent_id, unique_call_key, metadata_call_id))
        
        # Schedule cleanup after 30 minutes (in case call never completes)
        asyncio.create_task(schedule_config_cleanup(unique_call_key, 1800))  # 30 min timeout
        
        response_body = AgentConfigResponse(
            message="New agent configuration received and call triggered",
            agent_id=agent_id,
            timestamp=timestamp
        )
        # Multi-line response dump on every config-create call. Small per call
        # but fires during burst triggers — gate behind env flag, summary
        # otherwise. The response is also returned to the client so debugging
        # is still possible without logging the body.
        if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
            log_with_call_id("info", f"=== API RESPONSE (config received) ===\n{response_body.model_dump_json(indent=2)}\n{'='*50}", metadata_call_id)
        else:
            log_with_call_id("info", f"=== API RESPONSE === agent_id={agent_id} timestamp={timestamp} (set LOG_FULL_AGENT_PAYLOAD=true to dump full response)", metadata_call_id)
        return response_body
    
    except Exception as e:
        logger.error(f"❌ Error processing agent configuration: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process agent configuration: {str(e)}"
        )


async def trigger_call_async(payload: dict, agent_id: str, unique_call_key: str, metadata_call_id: str = None):
    """
    Asynchronously trigger a call via the connection service.
    
    Args:
        payload: Call trigger payload with fresh configuration
        agent_id: Agent ID for logging
        unique_call_key: Unique key for this call
        metadata_call_id: Call ID from metadata for log correlation
    """
    # Helper function to add call_id prefix to log messages AND capture for log file
    def log_with_call_id(level: str, message: str):
        from datetime import datetime, timezone
        prefix = f"{metadata_call_id} | " if metadata_call_id else ""
        full_message = f"{prefix}{message}"
        getattr(logger, level)(full_message)
        
        # Also explicitly add to call logs buffer for the log file
        if metadata_call_id:
            log_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            log_entry = f"{metadata_call_id} | {log_time} | {level.upper(): <8} | agent_config:trigger_call_async - {message}"
            add_log_to_call(metadata_call_id, log_entry)
    
    try:
        http_pool = await HTTPClientPool.get_instance()
        client = http_pool.get_httpx_client()
        
        trigger_call_url = f"{CONNECTION_SERVICE_URL}/trigger-call"
        log_with_call_id("info", f"🔗 Trigger call URL (hitting): {trigger_call_url}")
        log_with_call_id("info", f"🚀 Sending NEW call trigger to {trigger_call_url}")
        response = await client.post(
            trigger_call_url,
            json=payload,
            timeout=30.0
        )
        
        # Log the trigger-call response. Multi-line dump per call during
        # burst triggers; gate behind env flag and emit a one-line summary
        # otherwise. Failures still surface as ERROR below with the full
        # error text, so debugging stays possible.
        try:
            response_json = response.json()
            response_str = json.dumps(response_json, indent=2, default=str)
            _summary_keys = list(response_json.keys()) if isinstance(response_json, dict) else []
        except Exception:
            response_str = response.text
            _summary_keys = []
        if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
            log_with_call_id("info", f"=== TRIGGER-CALL RESPONSE (status={response.status_code}) ===\n{response_str}\n{'='*50}")
        else:
            log_with_call_id("info", f"=== TRIGGER-CALL RESPONSE === status={response.status_code} keys={_summary_keys} (set LOG_FULL_AGENT_PAYLOAD=true to dump full response)")
        
        if response.status_code == 200:
            try:
                result = response.json()
            except Exception:
                result = {"raw": response.text}
            log_with_call_id("info", f"✅ NEW call triggered successfully for agent {agent_id}: {result}")
        else:
            log_with_call_id("error", f"❌ Failed to trigger call for agent {agent_id}: {response.status_code} - {response.text}")
            # Clean up config on failure
            if unique_call_key in agent_configs:
                del agent_configs[unique_call_key]
                log_with_call_id("info", f"🧹 Cleaned up failed config: {unique_call_key}")
                
    except Exception as e:
        log_with_call_id("error", f"❌ Error triggering call for agent {agent_id}: {e}")
        # Clean up config on error
        if unique_call_key in agent_configs:
            del agent_configs[unique_call_key]
            log_with_call_id("info", f"🧹 Cleaned up config after error: {unique_call_key}")


async def schedule_config_cleanup(unique_call_key: str, delay_seconds: int):
    """
    Schedule automatic cleanup of config after specified delay.
    Safety mechanism to prevent config buildup if call never completes.
    
    Args:
        unique_call_key: Unique key for the config to clean up
        delay_seconds: Delay in seconds before cleanup
    """
    await asyncio.sleep(delay_seconds)
    
    if unique_call_key in agent_configs:
        del agent_configs[unique_call_key]
        logger.info(f"🧹 Auto-cleanup: Removed config after {delay_seconds}s timeout: {unique_call_key}")


@app.get("/agent-config/{agent_id}")
async def get_agent_config(agent_id: str):
    """
    Retrieve agent configuration data by agent_id.
    
    Args:
        agent_id: The unique identifier for the agent
        
    Returns:
        Agent configuration data
    """
    try:
        if agent_id not in agent_configs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent configuration not found for agent_id: {agent_id}"
            )
        
        logger.info(f"Agent configuration retrieved for agent_id: {agent_id}")
        return agent_configs[agent_id]
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving agent configuration: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve agent configuration: {str(e)}"
        )


@app.get("/agent-config")
async def get_all_agent_configs():
    """
    Retrieve all currently active agent configurations.
    Note: Configs are temporary and cleaned up after each call.
    
    Returns:
        Dictionary of all active agent configurations
    """
    try:
        logger.info(f"Retrieved active agent configurations. Count: {len(agent_configs)}")
        return {
            "count": len(agent_configs),
            "active_configs": agent_configs,
            "note": "These are temporary configs for active/pending calls. Cleaned up after call ends."
        }
    except Exception as e:
        logger.error(f"Error retrieving all agent configurations: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve agent configurations: {str(e)}"
        )


@app.delete("/agent-config/{agent_id}")
async def delete_agent_config(agent_id: str):
    """
    Delete agent configuration by agent_id.
    
    Args:
        agent_id: The unique identifier for the agent
        
    Returns:
        Confirmation message
    """
    try:
        if agent_id not in agent_configs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent configuration not found for agent_id: {agent_id}"
            )
        
        del agent_configs[agent_id]
        logger.info(f"Agent configuration deleted for agent_id: {agent_id}")
        
        return {
            "message": "Agent configuration deleted successfully",
            "agent_id": agent_id
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting agent configuration: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete agent configuration: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Status of the API
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_configs": len(agent_configs)
    }


@app.get("/internal/get-config/{unique_call_key:path}")
async def get_config_by_key(unique_call_key: str):
    """
    Internal endpoint for connection containers to fetch agent config.
    Used in multi-container setups where configs are stored in API memory.
    
    **THREAD-SAFE**: Direct lookup by key is safe, but we mark as matched to prevent reuse.
    
    Args:
        unique_call_key: The unique call key (format: agent_id:phone:timestamp) or call_session_id
    
    Returns:
        The agent configuration if found
    """
    logger.info(f"📋 Config request for key: {unique_call_key}")
    
    # Use lock to ensure atomic check-and-mark
    async with _config_matching_lock:
        if unique_call_key in agent_configs:
            # Check if already matched
            if unique_call_key in matched_configs:
                logger.warning(f"⚠️ Config {unique_call_key} already matched - preventing reuse")
                return {
                    "status": "already_matched",
                    "config": None
                }
            
            config = agent_configs[unique_call_key]
            
            # Mark as matched to prevent reuse (atomic)
            matched_configs[unique_call_key] = datetime.now(timezone.utc)
            
            logger.info(f"✅ Config found for key: {unique_call_key} (marked as matched)")
            return {
                "status": "found",
                "config": config
            }
        
        # CRITICAL: Try to match by call_session_id stored inside config (for corrupted UUI cases)
        # This is the PRIMARY matching method when direct key lookup fails
        # Search ALL configs by their internal call_session_id values
        call_session_match = None
        call_session_match_key = None
        all_stored_session_ids = []
        
        logger.debug(f"📊 Searching {len(agent_configs)} configs for UUID match with: {unique_call_key}")
        
        for stored_key, stored_config in agent_configs.items():
            # Skip if already matched
            if stored_key in matched_configs:
                continue
            
            # Check if call_session_id in config matches (even if key doesn't)
            stored_call_session_id = stored_config.get("callData", {}).get("call_session_id")
            if stored_call_session_id:
                all_stored_session_ids.append(f"{stored_key}:{stored_call_session_id}")
                
                # Extract UUID hex from stored call_session_id (format: "ozonetel_{uuid_hex}")
                stored_uuid_hex = None
                if stored_call_session_id.startswith("ozonetel_"):
                    stored_uuid_hex = stored_call_session_id.replace("ozonetel_", "")
                    logger.debug(f"📊 Stored config {stored_key}: call_session_id={stored_call_session_id}, UUID hex={stored_uuid_hex}")
                elif len(stored_call_session_id) == 32 and all(c in '0123456789abcdefABCDEF' for c in stored_call_session_id):
                    # Already a UUID hex (32 hex chars)
                    stored_uuid_hex = stored_call_session_id.lower()
                    logger.debug(f"📊 Stored config {stored_key}: call_session_id is raw UUID hex={stored_uuid_hex}")
                
                # Extract UUID hex from requested key (might be raw UUID hex from Asterisk)
                requested_uuid_hex = None
                if len(unique_call_key) == 32 and all(c in '0123456789abcdefABCDEF' for c in unique_call_key):
                    # It's a raw UUID hex (32 hex chars from binary UUID)
                    requested_uuid_hex = unique_call_key.lower()
                    logger.debug(f"📊 Requested key is raw UUID hex: {requested_uuid_hex}")
                elif unique_call_key.startswith("ozonetel_"):
                    requested_uuid_hex = unique_call_key.replace("ozonetel_", "").lower()
                    logger.debug(f"📊 Requested key has ozonetel_ prefix, UUID hex: {requested_uuid_hex}")
                
                # Try exact match first (most reliable)
                if stored_call_session_id == unique_call_key:
                    call_session_match = stored_config
                    call_session_match_key = stored_key
                    logger.info(f"✅ Config found by EXACT call_session_id match: {stored_key} (call_session_id: {stored_call_session_id})")
                    break
                
                # Try UUID hex match (for binary UUID from Asterisk)
                if stored_uuid_hex and requested_uuid_hex:
                    logger.debug(f"📊 Comparing UUID hex: stored={stored_uuid_hex} vs requested={requested_uuid_hex}")
                    if stored_uuid_hex == requested_uuid_hex:
                        call_session_match = stored_config
                        call_session_match_key = stored_key
                        logger.info(f"✅ Config found by UUID hex match: {stored_key} (stored: {stored_call_session_id}, UUID hex: {stored_uuid_hex})")
                        break
                
                # Try case-insensitive match (for encoding issues)
                if stored_call_session_id.lower() == unique_call_key.lower():
                    call_session_match = stored_config
                    call_session_match_key = stored_key
                    logger.info(f"✅ Config found by case-insensitive call_session_id match: {stored_key} (call_session_id: {stored_call_session_id})")
                    break
                
                # Try partial match (for corrupted UUI that still contains some characters)
                # Only if both strings have reasonable length and there's significant overlap
                if len(unique_call_key) >= 5 and len(stored_call_session_id) >= 5:
                    # Check if sanitized UUI contains significant portion of stored ID or vice versa
                    min_len = min(len(unique_call_key), len(stored_call_session_id))
                    overlap_threshold = max(5, min_len * 0.3)  # At least 30% overlap or 5 chars
                    
                    if unique_call_key in stored_call_session_id or stored_call_session_id in unique_call_key:
                        # Additional validation: check if there's enough overlap
                        common_chars = sum(1 for c in unique_call_key if c in stored_call_session_id)
                        if common_chars >= overlap_threshold:
                            call_session_match = stored_config
                            call_session_match_key = stored_key
                            logger.info(f"✅ Config found by partial call_session_id match: {stored_key} (stored: {stored_call_session_id}, requested: {unique_call_key}, overlap: {common_chars} chars)")
                            break
        
        if call_session_match and call_session_match_key:
            # Mark as matched to prevent reuse (atomic)
            matched_configs[call_session_match_key] = datetime.now(timezone.utc)
            
            # CRITICAL: Also store the config with the requested UUID as key for direct lookup
            # This ensures that if the requested UUID is different from stored key, future lookups work
            if unique_call_key != call_session_match_key:
                agent_configs[unique_call_key] = call_session_match
                logger.info(f"📊 Also stored config with requested UUID key: {unique_call_key} (original key: {call_session_match_key})")
            
            return {
                "status": "found",
                "config": call_session_match
            }
        elif all_stored_session_ids:
            # Log available session IDs for debugging
            logger.warning(f"⚠️ No call_session_id match found. Requested UUID: {unique_call_key}")
            logger.warning(f"⚠️ Available call_session_ids (first 5): {all_stored_session_ids[:5]}")
            # Extract UUID hex from requested key for comparison
            requested_uuid_hex = None
            if len(unique_call_key) == 32 and all(c in '0123456789abcdefABCDEF' for c in unique_call_key):
                requested_uuid_hex = unique_call_key.lower()
            elif unique_call_key.startswith("ozonetel_"):
                requested_uuid_hex = unique_call_key.replace("ozonetel_", "").lower()
            
            if requested_uuid_hex:
                logger.warning(f"⚠️ Requested UUID hex: {requested_uuid_hex}")
                # Show UUID hex from stored configs for comparison
                for stored_info in all_stored_session_ids[:5]:
                    parts = stored_info.split(":")
                    if len(parts) >= 2:
                        stored_id = parts[1]
                        if stored_id.startswith("ozonetel_"):
                            stored_uuid_hex = stored_id.replace("ozonetel_", "")
                            logger.warning(f"⚠️   Stored UUID hex: {stored_uuid_hex} (from {parts[0]})")
        
        # Try partial match by phone number (for cases where call_id format differs)
        # NOTE: This is less reliable - prefer using exact call_session_id
        phone_match = None
        phone_match_key = None
        for stored_key, stored_config in agent_configs.items():
            # Skip if already matched
            if stored_key in matched_configs:
                continue
            
            # Extract phone from key (format: agent_id:phone:timestamp)
            key_parts = stored_key.split(":")
            if len(key_parts) >= 2:
                stored_phone = key_parts[1]
                # Check if phone appears in the requested key
                if stored_phone in unique_call_key or unique_call_key in stored_key:
                    phone_match = stored_config
                    phone_match_key = stored_key
                    logger.info(f"✅ Config found by phone match: {stored_key}")
                    break
        
        if phone_match and phone_match_key:
            # Mark as matched to prevent reuse (atomic)
            matched_configs[phone_match_key] = datetime.now(timezone.utc)
            return {
                "status": "found",
                "config": phone_match
            }
    
    logger.warning(f"⚠️ Config not found for key: {unique_call_key}")
    logger.debug(f"📊 Available keys: {list(agent_configs.keys())[:10]}...")
    return {
        "status": "not_found",
        "config": None
    }


@app.post("/internal/store-call-config")
async def store_call_config(request_data: dict):
    """
    Internal endpoint for storing call config that can be retrieved by call_id.
    Used when trigger-call needs to store config accessible by any container.
    
    **THREAD-SAFE**: Uses lock to ensure atomic storage, preventing race conditions
    when multiple containers store configs concurrently.
    """
    call_id = request_data.get("call_id")
    config = request_data.get("config")
    
    if not call_id or not config:
        raise HTTPException(status_code=400, detail="call_id and config are required")
    
    # Store config with timestamp for freshness validation (millisecond precision)
    if "callData" not in config:
        config["callData"] = {}
    if "registered_at" not in config["callData"]:
        config["callData"]["registered_at"] = format_timestamp_with_milliseconds(datetime.now(timezone.utc))
    
    # Use lock to ensure atomic storage (prevents race conditions with concurrent stores)
    async with _config_matching_lock:
        agent_configs[call_id] = config
        logger.info(f"✅ Stored config for call_id: {call_id} (total configs: {len(agent_configs)})")
    
    return {"status": "stored", "call_id": call_id}


@app.get("/internal/get-recent-config")
async def get_recent_config(max_age_seconds: float = 300.0, phone_number: Optional[str] = None):
    """
    Get the most recent unmatched config within max_age_seconds.
    Used for phone number-based matching when call_session_id is not available.
    
    **THREAD-SAFE**: Uses asyncio.Lock to prevent race conditions with concurrent calls.
    If 5 calls arrive simultaneously, each will get a different config atomically.
    
    **PHONE VALIDATION**: If phone_number is provided, only configs matching that phone number
    will be returned. This prevents wrong matches in concurrent calls.
    
    Args:
        max_age_seconds: Maximum age in seconds (default: 5 minutes)
        phone_number: Optional phone number to validate match (prevents wrong matches)
    
    Returns:
        The most recent unmatched config if found
    """
    # CRITICAL: Use lock to ensure atomic matching (prevents race conditions)
    # Only one request can match a config at a time
    async with _config_matching_lock:
        current_time = datetime.now(timezone.utc)
        recent_configs = []
        
        # Helper function to normalize phone numbers for comparison
        def normalize_phone(p):
            """Normalize phone number for comparison (keep last 10 digits)."""
            if not p:
                return ""
            digits = ''.join(filter(str.isdigit, str(p)))
            if len(digits) > 10:
                digits = digits[-10:]
            return digits
        
        phone_normalized = normalize_phone(phone_number) if phone_number else None
        
        # Find all recent unmatched configs
        for call_id, config in agent_configs.items():
            # Skip if already matched (double-check inside lock)
            if call_id in matched_configs:
                continue
            
            # Validate config structure
            if "callData" not in config:
                continue
            
            # CRITICAL: If phone_number provided, validate it matches
            # This prevents wrong matches in concurrent calls
            if phone_normalized:
                config_to_phone = config.get("callData", {}).get("to_phone", "")
                if config_to_phone:
                    config_normalized = normalize_phone(config_to_phone)
                    if config_normalized != phone_normalized:
                        # Skip this config - phone number doesn't match
                        logger.debug(
                            f"⚠️ Skipping config {call_id} - phone mismatch: "
                            f"requested={phone_number} (normalized: {phone_normalized}), "
                            f"config={config_to_phone} (normalized: {config_normalized})"
                        )
                        continue
                    else:
                        logger.info(
                            f"✅ Phone number validation passed for config {call_id}: "
                            f"{phone_number} matches {config_to_phone}"
                        )
            
            # Check freshness
            registered_at_str = config.get("callData", {}).get("registered_at")
            if registered_at_str:
                try:
                    registered_at = datetime.fromisoformat(registered_at_str.replace('Z', '+00:00'))
                    age_seconds = (current_time - registered_at).total_seconds()
                    
                    if age_seconds <= max_age_seconds:
                        recent_configs.append({
                            "call_id": call_id,
                            "config": config,
                            "age_seconds": age_seconds,
                            "registered_at_dt": registered_at,  # Store datetime object for precise sorting
                            "registered_at": format_timestamp_with_milliseconds(registered_at)
                        })
                except Exception as e:
                    logger.debug(f"⚠️ Error parsing timestamp for {call_id}: {e}")
                    continue
        
        if not recent_configs:
            logger.debug(f"⚠️ No recent unmatched configs found (within {max_age_seconds}s)")
            return {
                "status": "not_found",
                "config": None
            }
        
        # Sort by registration time (most recent first) using datetime object for millisecond precision
        recent_configs.sort(key=lambda x: x["registered_at_dt"], reverse=True)
        most_recent = recent_configs[0]
        
        # ATOMIC: Mark as matched BEFORE releasing lock (prevents other requests from getting it)
        matched_configs[most_recent["call_id"]] = current_time
        
        logger.info(
            f"✅ Returning most recent unmatched config: {most_recent['call_id']} "
            f"(age: {most_recent['age_seconds']:.0f}s, total recent: {len(recent_configs)}, "
            f"remaining unmatched: {len(recent_configs) - 1})"
        )
        
        return {
            "status": "found",
            "config": most_recent["config"],
            "call_id": most_recent["call_id"],
            "age_seconds": most_recent["age_seconds"]
        }


@app.post("/internal/mark-config-matched")
async def mark_config_matched(request_data: dict):
    """
    Mark a config as matched to prevent reuse.
    Used when a config is successfully matched to a call.
    """
    call_id = request_data.get("call_id")
    if not call_id:
        raise HTTPException(status_code=400, detail="call_id is required")
    
    matched_configs[call_id] = datetime.now(timezone.utc)
    logger.info(f"✅ Marked config as matched: {call_id}")
    
    return {"status": "marked", "call_id": call_id}


@app.post("/internal/store-webhook-data")
async def store_webhook_data(request_data: dict):
    """
    Internal endpoint for storing SAN webhook data.
    Used in multi-container setups where webhooks arrive at different containers than call handlers.
    
    Args:
        call_id: The call_id or linkedid
        webhook_data: The webhook payload
    """
    call_id = request_data.get("call_id") or request_data.get("linkedid")
    webhook_payload = request_data.get("webhook_data") or request_data
    
    if not call_id:
        raise HTTPException(status_code=400, detail="call_id or linkedid is required")
    
    # Store webhook data (merge if exists)
    if call_id in webhook_data:
        webhook_data[call_id].update(webhook_payload)
        logger.info(f"✅ Updated webhook data for call_id: {call_id}")
    else:
        webhook_data[call_id] = webhook_payload
        logger.info(f"✅ Stored webhook data for call_id: {call_id}")
    # TTL bookkeeping so the background sweeper can age this entry out.
    _mark_webhook_data_seen(call_id)

    return {"status": "stored", "call_id": call_id}


@app.get("/internal/get-webhook-data/{call_id:path}")
async def get_webhook_data(call_id: str):
    """
    Internal endpoint to fetch webhook data by call_id.

    Args:
        call_id: The call_id or linkedid
    """
    logger.info(f"📋 Webhook data request for call_id: {call_id}")

    if call_id in webhook_data:
        logger.info(f"✅ Webhook data found for call_id: {call_id}")
        return {
            "status": "found",
            "webhook_data": webhook_data[call_id]
        }

    logger.warning(f"⚠️ Webhook data not found for call_id: {call_id}")
    return {
        "status": "not_found",
        "webhook_data": None
    }


def _sanitize_bson(doc: Any) -> Any:
    """Recursively convert BSON-native types (ObjectId, datetime) into JSON-
    serializable forms so FastAPI can return the Mongo record as-is.

    Tiny: walks the record once without deep copies. Runs in O(fields) with
    no per-call state retained, so memory stays flat."""
    if isinstance(doc, dict):
        return {str(k): _sanitize_bson(v) for k, v in doc.items()}
    if isinstance(doc, list):
        return [_sanitize_bson(v) for v in doc]
    if isinstance(doc, datetime):
        # datetime already imported at top of file
        return doc.isoformat() if doc.tzinfo else doc.replace(tzinfo=timezone.utc).isoformat()
    # ObjectId, Decimal128, Binary, etc. — stringify as last-resort fallback.
    try:
        from bson import ObjectId  # type: ignore
        if isinstance(doc, ObjectId):
            return str(doc)
    except Exception:
        pass
    if isinstance(doc, (str, int, float, bool)) or doc is None:
        return doc
    return str(doc)


@app.get("/internal/call-details/{call_id:path}")
async def get_call_details(call_id: str):
    """Fetch the full MongoDB call record for a given call_id / session_id.

    Memory-efficient: reuses the agent-api's existing MongoDB connection
    pool (no new client is instantiated per request), returns a single
    ``find_one()`` result, and sanitizes BSON in-place with no deep copies.
    A single call record is typically 10-100 KB depending on transcript
    size; at 30 requests per second that's still <3 MB peak RAM added.

    The handler tries lookup by public ``call_id`` first (the value the
    dashboard UI will most commonly paste in), then falls back to the
    internal ``session_id`` (e.g. ``ozonetel_abc123...``) so the same
    endpoint works whether the user has the public or internal id.

    Args:
        call_id: Public call_id (e.g. ``call_0de688f2558a``) OR internal
                 session_id (e.g. ``ozonetel_5343efed92...``).

    Returns:
        {"status": "found", "call": {...}} or {"status": "not_found"}.
    """
    call_id_stripped = (call_id or "").strip()
    if not call_id_stripped:
        raise HTTPException(status_code=400, detail="call_id must not be empty")

    try:
        from agents.services.call_details import get_call_by_id, get_call_by_session_id
    except Exception as import_err:
        logger.error(f"❌ call-details: failed to import call_details service: {import_err}")
        raise HTTPException(status_code=500, detail="call_details service unavailable")

    record = None
    try:
        record = await get_call_by_id(call_id_stripped)
    except Exception as e:
        logger.debug(f"⚠️ call-details: lookup by call_id failed for {call_id_stripped}: {e}")

    if not record:
        # Fallback: try as a session_id (used internally by all telephony
        # providers as the pipeline key). This lets the UI accept either form.
        try:
            record = await get_call_by_session_id(call_id_stripped)
        except Exception as e:
            logger.debug(f"⚠️ call-details: lookup by session_id failed for {call_id_stripped}: {e}")

    if not record:
        logger.info(f"📋 call-details: no record found for '{call_id_stripped}'")
        return {"status": "not_found", "call": None}

    # Sanitize BSON once before serialization; FastAPI will then JSON-encode.
    try:
        safe_record = _sanitize_bson(record)
    except Exception as sanitize_err:
        logger.warning(f"⚠️ call-details: BSON sanitize failed, falling back to string form: {sanitize_err}")
        safe_record = {"_raw": str(record)}

    logger.info(f"📋 call-details: returning record for {call_id_stripped}")
    return {"status": "found", "call": safe_record}


@app.post("/internal/enqueue-provider-8-call")
async def enqueue_provider_8_call(request_data: dict):
    """
    Internal endpoint for enqueueing a pending provider 8 (Ozonetel) call.
    Used when triggering Ozonetel calls to allow Asterisk connections to find the config.
    
    Args:
        call_id: The generated call_id for this call
        phone_number: The phone number being called
        timestamp: ISO timestamp of when the call was triggered
    """
    call_id = request_data.get("call_id")
    phone_number = request_data.get("phone_number")
    timestamp = request_data.get("timestamp")
    
    if not call_id:
        raise HTTPException(status_code=400, detail="call_id is required")
    
    # Add to the end of the queue (FIFO)
    provider_8_pending_calls.append({
        "call_id": call_id,
        "phone_number": phone_number or "unknown",
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat()
    })
    
    logger.info(
        f"✅ Enqueued provider 8 call: {call_id} (phone: {phone_number}). "
        f"Queue size: {len(provider_8_pending_calls)}"
    )
    
    # Clean up old entries (older than 5 minutes)
    from datetime import timedelta
    cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=5)
    initial_size = len(provider_8_pending_calls)
    provider_8_pending_calls[:] = [
        call for call in provider_8_pending_calls
        if datetime.fromisoformat(call["timestamp"].replace("Z", "+00:00")) > cutoff_time
    ]
    if len(provider_8_pending_calls) < initial_size:
        logger.info(f"🧹 Cleaned up {initial_size - len(provider_8_pending_calls)} stale pending calls")
    
    return {
        "success": True,
        "call_id": call_id,
        "queue_size": len(provider_8_pending_calls)
    }


@app.post("/internal/dequeue-provider-8-call")
async def dequeue_provider_8_call():
    """
    Internal endpoint for dequeuing the oldest pending provider 8 (Ozonetel) call.
    Used by Asterisk connections to find the matching call config in FIFO order.
    
    Returns:
        success: True if a call was dequeued, False if queue is empty
        call_id: The dequeued call_id (if success=True)
        phone_number: The phone number for this call (if success=True)
    """
    # Clean up old entries first (older than 5 minutes)
    from datetime import timedelta
    cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=5)
    initial_size = len(provider_8_pending_calls)
    provider_8_pending_calls[:] = [
        call for call in provider_8_pending_calls
        if datetime.fromisoformat(call["timestamp"].replace("Z", "+00:00")) > cutoff_time
    ]
    if len(provider_8_pending_calls) < initial_size:
        logger.info(f"🧹 Cleaned up {initial_size - len(provider_8_pending_calls)} stale pending calls during dequeue")
    
    # Dequeue the oldest call (FIFO - from the front of the list)
    if provider_8_pending_calls:
        call_data = provider_8_pending_calls.pop(0)
        logger.info(
            f"✅ Dequeued provider 8 call: {call_data['call_id']} (phone: {call_data['phone_number']}). "
            f"Remaining queue size: {len(provider_8_pending_calls)}"
        )
        return {
            "success": True,
            "call_id": call_data["call_id"],
            "phone_number": call_data["phone_number"],
            "timestamp": call_data["timestamp"]
        }
    else:
        logger.debug("📝 No pending provider 8 calls in queue")
        return {
            "success": False,
            "call_id": None
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5656)

