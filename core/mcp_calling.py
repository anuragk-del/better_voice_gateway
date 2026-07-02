"""
MCP (Model Context Protocol) initialize service.
Calls the MCP server /initialize API when a call starts so the MCP server knows the call and agent.
Also registers MCP tools as LLM functions.
"""
import os
import logging
from typing import Any, Dict, Optional, List

import httpx

logger = logging.getLogger(__name__)

# Default host for MCP initialize (can be overridden via env later)
DEFAULT_HOST_KEY = "dev-tryunleashx"

# Store MCP responses by OUR call/session identifiers (not MCP response body's session_id).
# Callers should store under the same call_id passed to run_bot so the agent can find the response.
# The session_id in the MCP response body is for MCP tool execution only.
_mcp_responses: Dict[str, Dict[str, Any]] = {}
_mcp_base_urls: Dict[str, str] = {}
# Store MCP tool metadata by function name for schema generation.
# This dict is read globally by ``get_mcp_tool_metadata`` (e.g. from
# llm_service_factory) and so cannot be partitioned per-call.  However it
# was leaking: ``register_mcp_tools_as_functions`` inserts entries here
# but ``end_mcp_session`` never removed them.  Observed at 88 entries with
# 0 active calls in /internal/memory-diagnostics.
#
# Fix: keep a per-call set of tool names plus a global refcount so we can
# safely pop entries when their last referencing call ends.
_mcp_tool_metadata: Dict[str, Dict[str, Any]] = {}
_mcp_tool_refcount: Dict[str, int] = {}
_mcp_tools_per_call: Dict[str, set] = {}

# TTL tracking so entries that don't match (e.g. multi-container split between
# ``run_bot`` call_id and the original metadata call_id) don't sit forever.
# CallLogger.cleanup() pops these too — this TTL is a safety net.
import time as _mcp_time
_mcp_responses_first_seen: Dict[str, float] = {}


def _mark_mcp_seen(key: str) -> None:
    """Record first-seen time for a key so the TTL sweep can age it out."""
    if key and key not in _mcp_responses_first_seen:
        _mcp_responses_first_seen[key] = _mcp_time.monotonic()


def cleanup_stale_mcp_responses(max_age_seconds: float = 1800.0) -> int:
    """Drop MCP response/base-url entries older than ``max_age_seconds``.

    Called from the log_retry_service sweeper. Returns the number of entries
    removed. Defensive: adopts untracked keys so pre-existing entries age
    out cleanly after process start.
    """
    now = _mcp_time.monotonic()
    stale = [k for k, first in list(_mcp_responses_first_seen.items()) if (now - first) > max_age_seconds]
    for k in stale:
        _mcp_responses.pop(k, None)
        _mcp_base_urls.pop(k, None)
        _mcp_responses_first_seen.pop(k, None)
    # Adopt any untracked keys so they age out from now.
    for k in list(_mcp_responses.keys()):
        if k not in _mcp_responses_first_seen:
            _mcp_responses_first_seen[k] = now
    for k in list(_mcp_base_urls.keys()):
        if k not in _mcp_responses_first_seen:
            _mcp_responses_first_seen[k] = now
    return len(stale)


def _get_metadata_from_config(agent_config: Optional[Dict[str, Any]] = None, call_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Extract metadata from agent_config or call_data."""
    if call_data and isinstance(call_data, dict):
        return call_data.get("metadata", {}) or {}
    if agent_config and isinstance(agent_config, dict):
        cd = agent_config.get("callData", agent_config.get("call_data", {}))
        if isinstance(cd, dict):
            return cd.get("metadata", {}) or {}
    return {}


def _get_host_key_from_callback_url(
    agent_config: Optional[Dict[str, Any]] = None,
    call_data: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Resolve host_key from callback_url present in call payload/config."""
    candidates: List[Optional[str]] = []

    if isinstance(call_data, dict):
        metadata = call_data.get("metadata", {}) if isinstance(call_data.get("metadata"), dict) else {}
        candidates.extend([
            call_data.get("callback_url"),
            call_data.get("status_callback"),
            metadata.get("callback_url"),
            metadata.get("status_callback"),
        ])

    if isinstance(agent_config, dict):
        cd = agent_config.get("callData", agent_config.get("call_data", {}))
        if isinstance(cd, dict):
            metadata = cd.get("metadata", {}) if isinstance(cd.get("metadata"), dict) else {}
            candidates.extend([
                cd.get("callback_url"),
                cd.get("status_callback"),
                metadata.get("callback_url"),
                metadata.get("status_callback"),
            ])

    for candidate in candidates:
        if candidate is None:
            continue
        value = str(candidate).strip()
        if value:
            return value
    return None


async def call_mcp_initialize(
    *,
    token: Optional[str] = None,
    agent_id: Optional[str] = None,
    host: Optional[str] = None,
    agent_config: Optional[Dict[str, Any]] = None,
    call_data: Optional[Dict[str, Any]] = None,
    call_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Call MCP server /initialize with token, agent_id, and host.
    Token and agent_id can be passed explicitly or extracted from agent_config/call_data metadata.

    Returns the JSON response body on success, None on skip/failure. Logs and prints the response.
    """
    base_url = (os.getenv("MCP_INITIALIZE_URL") or "").strip().rstrip("/")
    if not base_url:
        logger.info("MCP initialize skipped: MCP_INITIALIZE_URL is not set")
        return None

    metadata = _get_metadata_from_config(agent_config=agent_config, call_data=call_data)
    if token is None:
        token = (metadata.get("voice_agent_token") or "").strip() or None
    if agent_id is None and metadata:
        raw = metadata.get("agent_id")
        agent_id = str(raw).strip() if raw is not None else None
    if agent_id is not None:
        agent_id = str(agent_id)
    if host is None:
        host = _get_host_key_from_callback_url(agent_config=agent_config, call_data=call_data)
        if not host:
            host = os.getenv("MCP_HOST_KEY", DEFAULT_HOST_KEY)

    if not token or not agent_id:
        logger.info(
            "MCP initialize skipped: missing token or agent_id (has_token=%s, has_agent_id=%s, metadata_keys=%s, call_id=%s)",
            bool(token),
            bool(agent_id),
            list(metadata.keys()) if isinstance(metadata, dict) else [],
            call_id,
        )
        return None

    url = f"{base_url}/initialize"
    payload = {
        "token": token,
        "agent_id": agent_id,
        "host": host,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(url, json=payload, headers={"Content-Type": "application/json"})
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {"text": response.text}
            logger.info("MCP initialize response: status=%s body=%s", response.status_code, body)
            response.raise_for_status()
            
            # Store response for tool registration. Keys are OUR call/session identifiers only.
            # Note: body["session_id"] is MCP service's own session ID (for tool execution); we never use it as a storage key.
            if call_id and body:
                _mcp_responses[call_id] = body
                _mcp_base_urls[call_id] = base_url
                logger.info(f"📦 Stored MCP response for call_id: {call_id}")
                # Also store under our call_session_id from callData so run_bot can find by that if it differs from call_id
                metadata = _get_metadata_from_config(agent_config=agent_config, call_data=call_data)
                our_session_id = None
                if isinstance(agent_config, dict):
                    cd = agent_config.get("callData", agent_config.get("call_data", {}))
                    if isinstance(cd, dict):
                        our_session_id = cd.get("call_session_id") or cd.get("session_id")
                if our_session_id and str(our_session_id) != call_id:
                    _mcp_responses[str(our_session_id)] = body
                    _mcp_base_urls[str(our_session_id)] = base_url
                    logger.info(f"📦 Also stored MCP response for our call_session_id: {our_session_id}")
            
            return body
    except Exception as e:
        logger.warning("MCP initialize failed: %s", e, exc_info=True)
        return None


async def end_mcp_session(call_id: str, metadata_call_id: Optional[str] = None) -> None:
    """
    End the MCP session when the call ends by calling DELETE {base_url}/session/<session_id>.
    Uses the MCP session_id from the stored initialize response for this call.

    Args:
        call_id: Call/session id used to look up stored MCP response
        metadata_call_id: Optional metadata call_id to try if call_id lookup fails
    """
    mcp_response = _mcp_responses.get(call_id)
    base_url = _mcp_base_urls.get(call_id)
    if (not mcp_response or not base_url) and metadata_call_id and metadata_call_id != call_id:
        mcp_response = _mcp_responses.get(metadata_call_id)
        base_url = _mcp_base_urls.get(metadata_call_id)

    if not mcp_response or not base_url:
        logger.debug("No stored MCP response for call, skipping end session (call_id=%s)", call_id)
        return

    mcp_session_id = mcp_response.get("session_id")
    if not mcp_session_id:
        logger.debug("MCP response has no session_id, skipping end session (call_id=%s)", call_id)
        return

    base_url = base_url.strip().rstrip("/")
    url = f"{base_url}/session/{mcp_session_id}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.delete(url, headers={"Content-Type": "application/json"})
            if response.status_code in (200, 204):
                logger.info("MCP session ended for call_id=%s (mcp_session_id=%s)", call_id, mcp_session_id)
            else:
                body = response.text
                logger.warning("MCP end session returned %s: %s (call_id=%s)", response.status_code, body, call_id)
            response.raise_for_status()
    except Exception as e:
        logger.warning("MCP end session failed for call_id=%s: %s", call_id, e, exc_info=True)
    finally:
        # Clear stored data so we don't double-delete or leak memory.
        #
        # MCP responses are stored under multiple keys:
        #   - the telephony call_id
        #   - the metadata call_id (if different)
        #   - the MCP session_id from the response body (set in
        #     ``call_mcp_initialize`` line 189 as a fallback for late lookup)
        #
        # The session_id key was previously surviving cleanup because the
        # pop loop only iterated (call_id, metadata_call_id).  Find every
        # key in ``_mcp_responses`` that maps to the same response body
        # so all are cleared together.
        keys_to_clean: set = set()
        for k in (call_id, metadata_call_id):
            if k:
                keys_to_clean.add(str(k))
        if mcp_response is not None:
            sid = mcp_response.get("session_id") if isinstance(mcp_response, dict) else None
            if sid:
                keys_to_clean.add(str(sid))
            try:
                for _k, _v in list(_mcp_responses.items()):
                    if _v is mcp_response:
                        keys_to_clean.add(_k)
            except Exception:
                pass
        for key in keys_to_clean:
            _mcp_responses.pop(key, None)
            _mcp_base_urls.pop(key, None)
            owned = _mcp_tools_per_call.pop(key, None)
            if owned:
                for tname in owned:
                    new_count = _mcp_tool_refcount.get(tname, 1) - 1
                    if new_count <= 0:
                        _mcp_tool_refcount.pop(tname, None)
                        _mcp_tool_metadata.pop(tname, None)
                    else:
                        _mcp_tool_refcount[tname] = new_count


def register_mcp_tools_for_call(llm, call_id: str, metadata_call_id: Optional[str] = None):
    """
    Register MCP tools for a specific call using stored MCP response.

    Args:
        llm: The LLM service instance to register functions on
        call_id: The call ID (session_id) to look up stored MCP response
        metadata_call_id: Optional metadata call_id to try if call_id lookup fails
    """
    # Try call_id first (session_id)
    mcp_response = _mcp_responses.get(call_id)
    base_url = _mcp_base_urls.get(call_id)

    # If not found and metadata_call_id provided, try that
    if (not mcp_response or not base_url) and metadata_call_id and metadata_call_id != call_id:
        logger.debug(f"MCP response not found for call_id: {call_id}, trying metadata_call_id: {metadata_call_id}")
        mcp_response = _mcp_responses.get(metadata_call_id)
        base_url = _mcp_base_urls.get(metadata_call_id)

    if not mcp_response or not base_url:
        logger.debug(f"No stored MCP response for call_id: {call_id} or metadata_call_id: {metadata_call_id} (available call_ids: {list(_mcp_responses.keys())})")
        return

    logger.info(f"🔧 Found stored MCP response for call_id: {call_id}, registering tools...")
    # Track tools under ALL known keys for this call so the cleanup path
    # (end_mcp_session) can free them regardless of which key the caller
    # uses.  Caller may pass the MCP session_id as ``call_id`` while
    # end_mcp_session is invoked with the original telephony call_id —
    # without dual-key tracking, _mcp_tool_metadata leaks one entry per
    # registered tool per call.
    tracking_keys = [k for k in (call_id, metadata_call_id) if k]
    register_mcp_tools_as_functions(llm, mcp_response, base_url, tracking_keys=tracking_keys)


def register_mcp_tools_as_functions(
    llm,
    mcp_response: Dict[str, Any],
    base_url: str,
    call_id: Optional[str] = None,
    tracking_keys: Optional[List[str]] = None,
):
    """
    Register MCP tools from the initialize response as LLM functions.
    
    Args:
        llm: The LLM service instance to register functions on
        mcp_response: The response from MCP /initialize API containing tools
        base_url: The MCP server base URL for calling tools
    """
    if not mcp_response:
        logger.debug("No MCP response provided, skipping tool registration")
        return
    
    tools = mcp_response.get("tools", [])
    session_id = mcp_response.get("session_id")
    
    if not tools:
        logger.info("No MCP tools to register")
        return
    
    if not session_id:
        logger.warning("MCP response missing session_id, cannot register tools")
        return
    
    logger.info(f"🔧 Registering {len(tools)} MCP tools as LLM functions (session_id: {session_id})")
    
    registered_count = 0
    for tool in tools:
        try:
            tool_name = tool.get("name")
            tool_description = tool.get("description", "")
            input_schema = tool.get("inputSchema", {})
            
            if not tool_name:
                logger.warning("MCP tool missing name, skipping")
                continue
            
            # Create function handler that calls MCP server
            # Use closure to capture tool_name, session_id, and base_url
            def create_mcp_tool_handler(t_name: str, s_id: str, mcp_url: str):
                """Create a handler function for an MCP tool."""
                async def mcp_tool_handler(params):
                    """Handle MCP tool execution."""
                    try:
                        arguments = getattr(params, "arguments", {}) or {}
                        
                        logger.info(f"🔧 Calling MCP tool '{t_name}' with arguments: {arguments}")
                        
                        # Call MCP server's tool execution endpoint
                        tool_url = f"{mcp_url.strip()}/tools/call"
                        payload = {
                            "session_id": s_id,
                            "tool_name": t_name,
                            "arguments": arguments,
                        }
                        headers = {
                            "Content-Type": "application/json",
                            "X-Session-ID": s_id,
                        }
                        
                        logger.debug(f"🔧 MCP tool call - URL: {tool_url}, Headers: {headers}, Payload: {payload}")
                        
                        async with httpx.AsyncClient(timeout=30.0) as client:
                            response = await client.post(
                                tool_url,
                                json=payload,
                                headers=headers
                            )
                            result = response.json() if response.headers.get("content-type", "").startswith("application/json") else {"text": response.text}
                            response.raise_for_status()
                            
                            logger.info(f"✅ MCP tool '{t_name}' executed successfully")
                            
                            # Call result callback with the response
                            await params.result_callback({
                                "success": True,
                                "data": result,
                            })
                    except Exception as exc:
                        logger.error(f"❌ Error executing MCP tool '{t_name}': {exc}")
                        await params.result_callback({
                            "success": False,
                            "error": str(exc),
                        })
                
                return mcp_tool_handler
            
            # Register the function handler
            handler = create_mcp_tool_handler(tool_name, session_id, base_url)
            llm.register_function(tool_name, handler)
            
            # Store MCP tool metadata for schema generation in get_llm_tools()
            _mcp_tool_metadata[tool_name] = {
                "description": tool_description,
                "inputSchema": input_schema,
            }
            # Track per-call ownership so end_mcp_session can free unused
            # entries.  Same tool name may be registered for several
            # concurrent calls — refcount lets us pop only when the last
            # call referencing it ends.  Track under every known key for
            # this call (call_id + metadata_call_id) so cleanup works
            # regardless of which key end_mcp_session is invoked with.
            keys_for_tracking = list(tracking_keys) if tracking_keys else ([call_id] if call_id else [])
            for tk in keys_for_tracking:
                if not tk:
                    continue
                tools_set = _mcp_tools_per_call.setdefault(tk, set())
                if tool_name not in tools_set:
                    tools_set.add(tool_name)
                    _mcp_tool_refcount[tool_name] = _mcp_tool_refcount.get(tool_name, 0) + 1
            
            # Also register the function schema for tool definition
            # Convert inputSchema to parameters format expected by LLM
            parameters = input_schema if input_schema else {
                "type": "object",
                "properties": {},
                "required": []
            }
            
            # Register function config for proper schema
            function_config = {
                "description": tool_description,
                "parameters": parameters,
            }
            
            # Try to register as function_config if supported
            if hasattr(llm, 'register_function_config'):
                llm.register_function_config(tool_name, function_config)
            
            logger.info(f"✅ Registered MCP tool as function: {tool_name}")
            registered_count += 1
            
        except Exception as e:
            logger.error(f"❌ Failed to register MCP tool {tool.get('name', 'unknown')}: {e}")
            continue
    
    logger.info(f"✅ Successfully registered {registered_count}/{len(tools)} MCP tools as LLM functions")


def get_mcp_tool_metadata(function_name: str) -> Optional[Dict[str, Any]]:
    """Get MCP tool metadata for a function name (for schema generation)."""
    return _mcp_tool_metadata.get(function_name)
