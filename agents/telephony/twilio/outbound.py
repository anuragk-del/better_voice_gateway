"""Twilio WebSocket (Media Streams) call integration — outbound + shared WS handler.

Provider = 10.

This module provides:
  - ``trigger_twilio_outbound_call``  – initiates a call via Twilio REST API
    with TwiML that connects a Media Stream back to our WebSocket endpoint.
  - ``handle_twilio_media_stream_ws`` – accepts a Twilio Media Stream
    WebSocket (outbound *or* inbound), builds a ``FastAPIWebsocketTransport``
    with the ``TwilioFrameSerializer``, and delegates to the shared dynamic
    pipeline (``agents.agent.run_bot``).
  - ``register_twilio_routes`` – wires outbound, inbound, and WS
    endpoints into a FastAPI app.

Inbound-specific helpers live in ``agents.telephony.twilio.inbound``.
"""

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import uuid4

import aiohttp
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from loguru import logger

from unleashx.transports.network.fastapi_websocket import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from unleashx.serializers.twilio import TwilioFrameSerializer
from unleashx.audio.vad.vad_analyzer import VADParams
from unleashx.audio.vad.silero import SileroVADAnalyzer
from agents.telephony.twilio.credentials import extract_twilio_creds_from_config

TWILIO_PROVIDER_ID = 10

_pending_calls: Dict[str, Dict[str, Any]] = {}
_pending_calls_lock = asyncio.Lock()


async def _store_pending_call(call_key: str, call_data: dict):
    async with _pending_calls_lock:
        _pending_calls[call_key] = call_data


async def _pop_pending_call(call_key: str) -> Optional[dict]:
    async with _pending_calls_lock:
        return _pending_calls.pop(call_key, None)


async def _find_pending_call_by_phone(to_phone: str) -> Optional[tuple]:
    """Find the most recent pending call by destination phone number."""
    clean_phone = to_phone.replace("+", "").replace("-", "").replace(" ", "")
    async with _pending_calls_lock:
        matches = []
        for key, data in _pending_calls.items():
            stored_phone = (data.get("to_phone") or "").replace("+", "").replace("-", "").replace(" ", "")
            if stored_phone and (stored_phone in clean_phone or clean_phone in stored_phone):
                matches.append((key, data))
        if not matches:
            return None
        matches.sort(key=lambda x: x[1].get("timestamp", ""), reverse=True)
        return matches[0]


def build_storable_twilio_outbound_config(
    to_phone: str,
    from_phone: str,
    agent_config: Optional[dict],
    full_agent_config: Optional[dict],
    *,
    call_session_id: str,
) -> dict:
    """Shape outbound Twilio config for ``/internal/store-call-config`` (Agent API)."""
    import copy

    storable = full_agent_config
    if not isinstance(storable, dict):
        storable = {
            "callData": {
                "agent_id": "unknown",
                "agent_details": agent_config or {},
                "from_phone": from_phone or "",
                "to_phone": to_phone or "",
                "call_session_id": call_session_id,
                "provider": TWILIO_PROVIDER_ID,
                "direction": "outbound",
                "metadata": {"call_id": call_session_id},
            }
        }
    else:
        storable = copy.deepcopy(storable)
        call_data = storable.get("callData")
        if not isinstance(call_data, dict):
            call_data = {}
            storable["callData"] = call_data

        call_data["provider"] = TWILIO_PROVIDER_ID
        call_data["direction"] = call_data.get("direction") or "outbound"
        call_data["call_session_id"] = call_session_id
        call_data["from_phone"] = call_data.get("from_phone") or from_phone or ""
        call_data["to_phone"] = call_data.get("to_phone") or to_phone or ""

        if not call_data.get("agent_details") and agent_config:
            call_data["agent_details"] = agent_config

        metadata = call_data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            call_data["metadata"] = metadata
        metadata["call_id"] = metadata.get("call_id") or call_session_id

    return storable


async def _agent_api_store_call_config(call_id: str, config: dict) -> None:
    import httpx

    api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
    async with httpx.AsyncClient(timeout=5.0) as client:
        await client.post(
            f"{api_url}/internal/store-call-config",
            json={"call_id": call_id, "config": config},
        )


async def _fetch_twilio_outbound_config_from_agent_api(
    connection_id: str,
    call_key: Optional[str],
    call_sid: str,
) -> Optional[dict]:
    """Resolve outbound call state from Agent API when this worker has no in-memory pending entry."""
    import httpx
    from urllib.parse import quote

    api_url = os.environ.get("AGENT_API_URL", "http://unleashx-agent-api:5656")
    keys_ordered: list[str] = []
    if call_key:
        keys_ordered.append(call_key)
    if call_sid and call_sid not in keys_ordered:
        keys_ordered.append(call_sid)

    def _pending_from_api_config(api_config: dict, sid: str) -> dict:
        call_data = api_config.get("callData") if isinstance(api_config.get("callData"), dict) else {}
        # The pre-store at /trigger-twilio-call uses call_key (not yet known CallSid) as
        # call_session_id. Once the WS arrives we DO know the CallSid — force it here so
        # that downstream code (especially _create_initial_call_record_sync) uses CallSid
        # as the MongoDB session_id. Otherwise the Twilio status/recording webhook can't
        # find the record by CallSid.
        if sid and isinstance(call_data, dict):
            call_data["call_session_id"] = sid
        return {
            "agent_config": call_data.get("agent_details"),
            "full_agent_config": api_config,
            "unique_call_key": sid or call_data.get("call_session_id"),
            "from_phone": call_data.get("from_phone", ""),
            "to_phone": call_data.get("to_phone", ""),
        }

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            for key in keys_ordered:
                max_retries = 4 if key == call_sid else 1
                for attempt in range(max_retries):
                    resp = await client.get(
                        f"{api_url}/internal/get-config/{quote(key, safe='')}"
                    )
                    if resp.status_code == 200:
                        body = resp.json()
                        if body.get("status") == "found":
                            cfg = body.get("config")
                            if isinstance(cfg, dict):
                                logger.info(
                                    f"[{connection_id}] Loaded Twilio outbound config from Agent API "
                                    f"(lookup={key[:24]}..., attempt={attempt + 1})"
                                )
                                return _pending_from_api_config(cfg, call_sid)
                    if attempt + 1 < max_retries:
                        await asyncio.sleep(0.12)
    except Exception as exc:
        logger.warning(
            f"[{connection_id}] Agent API config fetch failed for Twilio "
            f"call_key={call_key}, callSid={call_sid}: {exc}"
        )
    return None


async def trigger_twilio_outbound_call(
    to_phone: str,
    from_phone: str,
    websocket_url: str,
    agent_config: Optional[dict] = None,
    full_agent_config: Optional[dict] = None,
    unique_call_key: Optional[str] = None,
    account_sid: Optional[str] = None,
    auth_token: Optional[str] = None,
    extra_twiml_params: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Trigger an outbound call via Twilio REST API using Media Streams.

    Twilio will connect a bidirectional Media Stream back to *websocket_url*
    once the callee answers.

    Returns a dict with ``success``, ``call_sid``, and ``call_key``.
    """
    if not account_sid or not auth_token:
        extracted_sid, extracted_token = extract_twilio_creds_from_config(
            full_agent_config, agent_config
        )
        account_sid = account_sid or extracted_sid
        auth_token = auth_token or extracted_token

    if not account_sid or not auth_token:
        return {
            "success": False,
            "error": "Twilio telephony_creds.account_sid and telephony_creds.auth_token are required in provider 10 payload",
        }

    if not to_phone:
        return {"success": False, "error": "to_phone is required"}

    if not from_phone:
        return {"success": False, "error": "from_phone is required"}

    call_key = f"twilio-{uuid4().hex[:12]}"

    # Build <Parameter> elements for custom data on the stream
    param_elements = f'<Parameter name="callKey" value="{call_key}"/>'
    if extra_twiml_params:
        for pname, pval in extra_twiml_params.items():
            param_elements += f'<Parameter name="{pname}" value="{pval}"/>'

    twiml = (
        "<Response>"
        "<Connect>"
        f'<Stream url="{websocket_url}">'
        f"{param_elements}"
        "</Stream>"
        "</Connect>"
        "</Response>"
    )

    logger.info(f"Triggering Twilio outbound call: {from_phone} -> {to_phone}")
    logger.debug(f"TwiML: {twiml}")

    # Store pending call before triggering so the WS handler can find it
    await _store_pending_call(call_key, {
        "to_phone": to_phone,
        "from_phone": from_phone,
        "agent_config": agent_config,
        "full_agent_config": full_agent_config,
        "unique_call_key": unique_call_key,
        "provider": TWILIO_PROVIDER_ID,
        "twilio_account_sid": account_sid,
        "twilio_auth_token": auth_token,
        "status": "initiated",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    # Multi-container: persist by call_key before Twilio REST so any worker can
    # load config as soon as the Media Stream connects (same callKey in TwiML).
    try:
        pre_cfg = build_storable_twilio_outbound_config(
            to_phone,
            from_phone,
            agent_config,
            full_agent_config,
            call_session_id=call_key,
        )
        await _agent_api_store_call_config(call_key, pre_cfg)
        logger.debug(f"Pre-stored Twilio outbound config in Agent API for call_key={call_key}")
    except Exception as pre_err:
        logger.warning(f"Agent API pre-store failed (multi-container may miss config): {pre_err}")

    api_url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls.json"
    payload = {
        "To": to_phone,
        "From": from_phone,
        "Twiml": twiml,
    }

    # Status callback: use public/LB URL in multi-container (TWILIO_PUBLIC_BASE_URL / TWILIO_STATUS_CALLBACK_URL).
    status_callback = (os.getenv("TWILIO_STATUS_CALLBACK_URL") or "").strip() or None
    if not status_callback and websocket_url:
        from agents.telephony.twilio.inbound import resolve_twilio_status_callback_url

        status_callback = resolve_twilio_status_callback_url(websocket_url)
    if status_callback:
        payload["StatusCallback"] = status_callback
        payload["StatusCallbackEvent"] = "initiated ringing answered completed"
        payload["StatusCallbackMethod"] = "POST"
        logger.info(f"StatusCallback URL set: {status_callback}")

    # Enable recording so Twilio sends RecordingUrl in the status callback
    if os.getenv("TWILIO_RECORD_CALLS", "true").lower() in ("true", "1", "yes"):
        payload["Record"] = "true"
        payload["RecordingStatusCallback"] = status_callback
        payload["RecordingStatusCallbackMethod"] = "POST"

    try:
        auth = aiohttp.BasicAuth(account_sid, auth_token)
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, auth=auth, data=payload) as resp:
                resp_body = await resp.json()
                if resp.status in (200, 201):
                    call_sid = resp_body.get("sid", "")
                    logger.info(f"Twilio call created: CallSid={call_sid}, to={to_phone}")

                    # Update pending call with call_sid
                    async with _pending_calls_lock:
                        if call_key in _pending_calls:
                            _pending_calls[call_key]["call_sid"] = call_sid

                    return {
                        "success": True,
                        "call_sid": call_sid,
                        "call_key": call_key,
                        "message": f"Twilio outbound call initiated to {to_phone}",
                    }
                else:
                    error_msg = resp_body.get("message", await resp.text())
                    logger.error(f"Twilio API error {resp.status}: {error_msg}")
                    await _pop_pending_call(call_key)
                    failure_reason = f"Twilio API {resp.status}: {error_msg}"
                    await _send_twilio_failure_log(
                        agent_config=full_agent_config,
                        error_reason=failure_reason,
                        from_phone=from_phone,
                        to_phone=to_phone,
                        call_id=call_key,
                    )
                    return {"success": False, "error": failure_reason}
    except Exception as exc:
        logger.exception(f"Failed to trigger Twilio outbound call: {exc}")
        await _pop_pending_call(call_key)
        await _send_twilio_failure_log(
            agent_config=full_agent_config,
            error_reason=str(exc),
            from_phone=from_phone,
            to_phone=to_phone,
            call_id=call_key,
        )
        return {"success": False, "error": str(exc)}


async def _send_twilio_failure_log(
    *,
    agent_config: Optional[dict],
    error_reason: str,
    from_phone: str,
    to_phone: str,
    call_id: Optional[str] = None,
) -> None:
    """Best-effort wrapper around ``send_telephony_failure_log`` so a logging
    failure can never break the Twilio trigger's own error response."""
    try:
        from agents.services.call_logger import send_telephony_failure_log

        await send_telephony_failure_log(
            agent_config=agent_config,
            error_reason=error_reason,
            from_phone=from_phone,
            to_phone=to_phone,
            provider=TWILIO_PROVIDER_ID,
            call_id=call_id,
        )
    except Exception as log_err:
        logger.warning(f"⚠️ Twilio failure log dispatch failed: {log_err}")


async def handle_twilio_media_stream_ws(
    websocket: WebSocket,
    active_calls: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """Handle inbound Twilio Media Stream WebSocket connection.

    This is called when Twilio connects back to our server after the callee
    answers.  We parse the ``connected`` / ``start`` events to extract
    ``streamSid`` and ``callSid``, build the transport, and run the pipeline.
    """
    connection_start = time.time()
    client_ip = websocket.client.host if websocket.client else "unknown"
    client_port = websocket.client.port if websocket.client else "unknown"
    connection_id = f"twilio-ws-{client_ip}:{client_port}-{int(connection_start * 1000)}"

    logger.info(f"[{connection_id}] Twilio Media Stream WebSocket connection attempt")

    call_key: Optional[str] = None
    call_sid: Optional[str] = None
    stream_sid: Optional[str] = None
    pending_call: Optional[dict] = None
    bot_task: Optional[asyncio.Task] = None

    try:
        await asyncio.wait_for(websocket.accept(), timeout=10.0)
        establish_ms = (time.time() - connection_start) * 1000
        logger.info(f"[{connection_id}] WebSocket accepted in {establish_ms:.1f}ms")

        # Read initial Twilio handshake messages.
        # Twilio sends: 1) {"event":"connected"} 2) {"event":"start", "start":{...}}
        start_data = None
        for _ in range(5):
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=15.0)
            msg = json.loads(raw)
            event = msg.get("event", "")
            logger.info(f"[{connection_id}] Twilio event: {event}")

            if event == "connected":
                logger.info(f"[{connection_id}] Twilio connected event received")
                continue

            if event == "start":
                start_data = msg.get("start", {})
                stream_sid = start_data.get("streamSid")
                call_sid = start_data.get("callSid")

                # Try to find call_key from custom parameters
                custom_params = start_data.get("customParameters", {})
                call_key = custom_params.get("callKey")

                logger.info(
                    f"[{connection_id}] Twilio start: "
                    f"streamSid={stream_sid}, callSid={call_sid}, callKey={call_key}"
                )
                break

        if not stream_sid or not call_sid:
            logger.error(f"[{connection_id}] Missing streamSid or callSid from Twilio")
            await websocket.close(code=1008, reason="Missing stream/call identifiers")
            return

        # Resolve pending call configuration
        if call_key:
            pending_call = await _pop_pending_call(call_key)
        if not pending_call:
            # Fallback: match by callSid in pending calls
            async with _pending_calls_lock:
                for k, v in list(_pending_calls.items()):
                    if v.get("call_sid") == call_sid:
                        pending_call = _pending_calls.pop(k)
                        call_key = k
                        break

        if not pending_call and call_sid:
            pending_call = await _fetch_twilio_outbound_config_from_agent_api(
                connection_id, call_key, call_sid
            )

        # Detect inbound vs outbound from customParameters
        custom_params = start_data.get("customParameters", {}) if start_data else {}
        is_inbound = custom_params.get("direction") == "inbound"

        if not pending_call and is_inbound:
            # ── Inbound call: fetch agent config from guest API ──
            caller_number = custom_params.get("callerNumber", "")
            called_number = custom_params.get("calledNumber", "")
            logger.info(
                f"[{connection_id}] Inbound Twilio call detected: "
                f"caller={caller_number}, did={called_number}, callSid={call_sid}"
            )
            from agents.telephony.twilio.inbound import fetch_inbound_agent_config

            full_agent_config = await fetch_inbound_agent_config(
                did_number=called_number,
                caller_number=caller_number,
                call_sid=call_sid,
            )
            if full_agent_config:
                agent_config = (
                    full_agent_config.get("callData", {}).get("agent_details")
                )
                unique_call_key = f"twilio_inbound_{call_sid}"
                pending_call = {
                    "agent_config": agent_config,
                    "full_agent_config": full_agent_config,
                    "unique_call_key": unique_call_key,
                    "from_phone": caller_number,
                    "to_phone": called_number,
                }
            else:
                logger.error(
                    f"[{connection_id}] Could not resolve inbound config for "
                    f"did={called_number}. Closing WebSocket."
                )
                await websocket.close(code=1008, reason="No agent configured for this number")
                return
        elif not pending_call:
            logger.warning(
                f"[{connection_id}] No pending call config found for "
                f"callKey={call_key}, callSid={call_sid}. Using defaults."
            )
            pending_call = {}

        agent_config = pending_call.get("agent_config")
        full_agent_config = pending_call.get("full_agent_config")
        unique_call_key = pending_call.get("unique_call_key")

        # Use callSid as the call_id for the pipeline
        call_id = call_sid

        # Set call_id context for log correlation so all subsequent logs
        # show the metadata call_id (e.g. "call_13423 | ...") instead of
        # the raw Twilio CallSid.
        from agents.utils.call_context import set_call_id, clear_call_id

        context_token = None
        log_call_id = call_id
        log_agent_id = None
        if full_agent_config and isinstance(full_agent_config, dict):
            cd = full_agent_config.get("callData", {})
            if isinstance(cd, dict):
                log_agent_id = cd.get("agent_id")
                meta = cd.get("metadata", {})
                if isinstance(meta, dict) and meta.get("call_id"):
                    log_call_id = str(meta["call_id"])
        context_token = set_call_id(
            log_call_id, str(log_agent_id) if log_agent_id else None
        )

        account_sid = pending_call.get("twilio_account_sid", "")
        auth_token = pending_call.get("twilio_auth_token", "")
        if not account_sid or not auth_token:
            extracted_sid, extracted_token = extract_twilio_creds_from_config(
                full_agent_config, agent_config
            )
            account_sid = account_sid or extracted_sid
            auth_token = auth_token or extracted_token
        if not account_sid or not auth_token:
            logger.error(
                f"[{connection_id}] Missing Twilio telephony credentials in payload config "
                f"for provider 10 callSid={call_sid}"
            )
            await websocket.close(code=1008, reason="Missing Twilio telephony credentials")
            return

        # Build TwilioFrameSerializer
        serializer = TwilioFrameSerializer(
            stream_sid=stream_sid,
            call_sid=call_sid,
            account_sid=account_sid,
            auth_token=auth_token,
        )

        # Build VAD analyzer
        vad_analyzer = SileroVADAnalyzer(params=VADParams())

        # Build transport
        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                vad_enabled=True,
                vad_analyzer=vad_analyzer,
                serializer=serializer,
            ),
        )

        # Attach provider info and call metadata on transport for downstream use
        transport._call_info = {
            "provider": TWILIO_PROVIDER_ID,
            "call_sid": call_sid,
            "stream_sid": stream_sid,
            "twilio_account_sid": account_sid,
            "twilio_auth_token": auth_token,
            "from_phone": pending_call.get("from_phone", ""),
            "to_phone": pending_call.get("to_phone", ""),
            "full_agent_config": full_agent_config,
        }

        # Build call_info for run_bot (same structure the SAN path uses)
        call_info = {
            "from_phone": pending_call.get("from_phone", ""),
            "to_phone": pending_call.get("to_phone", ""),
            "organization_id": "unleashx",
            "full_agent_config": full_agent_config,
            "call_status": "ANSWER",
            "provider": TWILIO_PROVIDER_ID,
        }

        # Optionally track in the shared active_calls dict
        if active_calls is not None:
            active_calls[call_id] = {
                "status": "active",
                "provider": TWILIO_PROVIDER_ID,
                "to_phone": pending_call.get("to_phone"),
                "from_phone": pending_call.get("from_phone"),
                "stream_sid": stream_sid,
                "call_sid": call_sid,
                "agent_config": agent_config,
                "full_agent_config": full_agent_config,
                "unique_call_key": unique_call_key,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        logger.info(f"[{connection_id}] Starting dynamic pipeline for Twilio call {call_id}")

        # Notify MCP if available
        try:
            from core.mcp_calling import call_mcp_initialize

            mcp_call_id = call_id
            if full_agent_config and isinstance(full_agent_config, dict):
                cd = full_agent_config.get("callData", {})
                if isinstance(cd, dict):
                    meta = cd.get("metadata", {})
                    if isinstance(meta, dict) and meta.get("call_id"):
                        mcp_call_id = str(meta["call_id"])
            await call_mcp_initialize(agent_config=full_agent_config, call_id=mcp_call_id)
        except Exception as mcp_err:
            logger.debug(f"MCP initialize skipped or failed: {mcp_err}")

        # Create initial call record in MongoDB
        try:
            from agents.services.call_details import create_initial_call_record

            await create_initial_call_record(
                call_id=call_id,
                agent_config=full_agent_config,
                call_info={
                    "to_phone": pending_call.get("to_phone", ""),
                    "from_phone": pending_call.get("from_phone", ""),
                    "provider": TWILIO_PROVIDER_ID,
                    "status": "initiated",
                },
            )
            logger.info(f"Initial call record created for Twilio call {call_id}")
        except Exception as db_err:
            logger.warning(f"Failed to create initial call record: {db_err}")

        # For inbound calls: start recording via REST API
        if is_inbound:
            try:
                from agents.telephony.twilio.inbound import (
                    resolve_twilio_status_callback_url,
                    start_inbound_call_recording,
                )

                rec_callback_url = (os.getenv("TWILIO_STATUS_CALLBACK_URL") or "").strip()
                if not rec_callback_url:
                    ws_host = websocket.headers.get("host", "") or (websocket.url.hostname or "")
                    if ws_host:
                        rec_callback_url = resolve_twilio_status_callback_url(
                            f"wss://{ws_host}/twilio-media-stream"
                        )

                async def _start_recording():
                    try:
                        await start_inbound_call_recording(
                            call_sid,
                            status_callback_url=rec_callback_url,
                            account_sid=account_sid,
                            auth_token=auth_token,
                        )
                    except Exception as exc:
                        logger.warning(f"📹 Inbound recording task failed for {call_sid}: {exc}")

                asyncio.create_task(_start_recording())
            except Exception as rec_err:
                logger.warning(f"📹 Inbound recording setup skipped: {rec_err}")

        # Run the dynamic pipeline via the shared run_bot
        from agents.agent import run_bot

        bot_task = asyncio.create_task(
            run_bot(
                call_id=call_id,
                custom_transport=transport,
                enable_interruptions=True,
                agent_config=agent_config,
                call_info=call_info,
                unique_call_key=unique_call_key,
            )
        )

        try:
            await bot_task
        except asyncio.CancelledError:
            logger.info(f"[{connection_id}] Bot task cancelled for call {call_id}")
        except Exception as bot_err:
            logger.error(f"[{connection_id}] Bot task error: {bot_err}")

    except asyncio.TimeoutError:
        logger.error(f"[{connection_id}] Timeout during Twilio WebSocket handshake")
    except Exception as exc:
        logger.exception(f"[{connection_id}] Error in Twilio media stream handler: {exc}")
    finally:
        # Clean up active calls tracking
        if active_calls is not None and call_sid and call_sid in active_calls:
            active_calls.pop(call_sid, None)

        # Cancel bot task if still running
        if bot_task and not bot_task.done():
            bot_task.cancel()
            try:
                await bot_task
            except (asyncio.CancelledError, Exception):
                pass

        # Clear call_id log context
        if context_token is not None:
            try:
                clear_call_id(context_token)
            except Exception:
                pass

        elapsed_s = time.time() - connection_start
        logger.info(f"[{connection_id}] Twilio media stream ended after {elapsed_s:.1f}s")


def register_twilio_routes(
    app: FastAPI,
    active_calls: Optional[Dict[str, Dict[str, Any]]] = None,
    server_ip: str = "",
):
    """Register Twilio WebSocket, trigger, and voice-webhook endpoints on *app*.

    Parameters
    ----------
    app : FastAPI
        The FastAPI application to add routes to.
    active_calls : dict, optional
        Shared dict tracking active calls (same one used by TelephonyConnection).
    server_ip : str
        Public IP/hostname used to build the WebSocket callback URL.
    """
    if active_calls is None:
        active_calls = {}

    @app.websocket("/twilio-media-stream")
    async def twilio_media_stream_endpoint(websocket: WebSocket):
        """WebSocket endpoint for Twilio Media Streams — outbound and inbound (provider 10)."""
        await handle_twilio_media_stream_ws(websocket, active_calls=active_calls)

    @app.post("/twilio/voice")
    async def twilio_voice_endpoint(request: Request):
        """Twilio Voice URL for inbound calls — returns TwiML with <Stream>."""
        from agents.telephony.twilio.inbound import (
            handle_twilio_voice_webhook,
            resolve_twilio_ws_url,
        )

        ws_host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
        ws_url = resolve_twilio_ws_url(ws_host)
        return await handle_twilio_voice_webhook(request, ws_url=ws_url)

    @app.post("/trigger-twilio-call")
    async def trigger_twilio_call_endpoint(request_data: dict):
        """Trigger an outbound call via Twilio WebSocket Media Streams (provider 10).

        Expected JSON body::

            {
                "to_phone": "+1234567890",
                "from_phone": "+0987654321",       // optional, falls back to TWILIO_PHONE_NUMBER
                "agent_config": { ... },            // optional
                "full_agent_config": { ... },       // optional
                "unique_call_key": "...",           // optional
            }
        """
        from agents.utils.call_context import set_call_id, clear_call_id

        context_token = None
        full_agent_config = request_data.get("full_agent_config")
        if full_agent_config and isinstance(full_agent_config, dict):
            call_data = full_agent_config.get("callData", {})
            if isinstance(call_data, dict):
                agent_id = call_data.get("agent_id")
                metadata = call_data.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("call_id"):
                    context_token = set_call_id(
                        str(metadata["call_id"]),
                        str(agent_id) if agent_id else None,
                    )

        try:
            to_phone = request_data.get("to_phone")
            from_phone = request_data.get("from_phone", "")
            agent_config = request_data.get("agent_config")
            unique_call_key = request_data.get("unique_call_key")

            if not to_phone:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "to_phone is required"},
                )

            from agents.telephony.twilio.inbound import resolve_twilio_ws_url

            ws_host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
            ws_url = resolve_twilio_ws_url(ws_host)

            result = await trigger_twilio_outbound_call(
                to_phone=to_phone,
                from_phone=from_phone,
                websocket_url=ws_url,
                agent_config=agent_config,
                full_agent_config=full_agent_config,
                unique_call_key=unique_call_key,
            )

            if result.get("success"):
                call_key = result.get("call_key", "")
                call_sid = result.get("call_sid", "")

                # Store in shared active_calls
                active_calls[call_sid] = {
                    "status": "initiated",
                    "provider": TWILIO_PROVIDER_ID,
                    "to_phone": to_phone,
                    "from_phone": from_phone,
                    "agent_config": agent_config,
                    "full_agent_config": full_agent_config,
                    "unique_call_key": unique_call_key,
                    "call_key": call_key,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

                # Re-key config in Agent API by CallSid (+ metadata call_id) for multi-container.
                try:
                    import httpx

                    storable_config = build_storable_twilio_outbound_config(
                        to_phone,
                        from_phone,
                        agent_config,
                        full_agent_config,
                        call_session_id=call_sid,
                    )
                    api_url = os.environ.get(
                        "AGENT_API_URL", "http://unleashx-agent-api:5656"
                    )
                    async with httpx.AsyncClient(timeout=5.0) as client:
                        await client.post(
                            f"{api_url}/internal/store-call-config",
                            json={"call_id": call_sid, "config": storable_config},
                        )
                        metadata_call_id = (
                            storable_config.get("callData", {})
                            .get("metadata", {})
                            .get("call_id")
                            if isinstance(storable_config.get("callData", {}), dict)
                            else None
                        )
                        if metadata_call_id and str(metadata_call_id) != str(call_sid):
                            await client.post(
                                f"{api_url}/internal/store-call-config",
                                json={
                                    "call_id": str(metadata_call_id),
                                    "config": storable_config,
                                },
                            )
                            logger.info(
                                f"Stored Twilio config mapping metadata_call_id={metadata_call_id} -> callSid={call_sid}"
                            )
                    logger.info(f"Stored Twilio config in API for callSid={call_sid}")
                except Exception as api_err:
                    logger.warning(f"Failed to store config in API: {api_err}")

                return JSONResponse(
                    status_code=200,
                    content={
                        "success": True,
                        "message": result.get("message", "Call initiated"),
                        "call_sid": call_sid,
                        "call_key": call_key,
                        "provider": "twilio_websocket",
                        "provider_id": TWILIO_PROVIDER_ID,
                    },
                )
            else:
                return JSONResponse(
                    status_code=500,
                    content={
                        "success": False,
                        "error": result.get("error", "Unknown error"),
                        "provider": "twilio_websocket",
                    },
                )
        finally:
            if context_token:
                clear_call_id(context_token)


# Backward-compatible alias
register_twilio_outbound_routes = register_twilio_routes
