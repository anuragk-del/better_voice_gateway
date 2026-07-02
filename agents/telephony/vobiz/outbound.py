"""Vobiz websocket call integration (outbound)."""

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import quote
from uuid import uuid4

import aiohttp
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from loguru import logger

from unleashx.audio.vad.silero import SileroVADAnalyzer
from unleashx.audio.vad.vad_analyzer import VADParams
from unleashx.serializers.plivo import PlivoFrameSerializer
from unleashx.transports.network.fastapi_websocket import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from agents.telephony.vobiz.xml import build_vobiz_stream_xml, build_vobiz_transfer_xml

VOBIZ_PROVIDER_ID = 12

_pending_calls: Dict[str, Dict[str, Any]] = {}
_pending_calls_lock = asyncio.Lock()


async def _store_pending_call(call_key: str, call_data: dict):
    async with _pending_calls_lock:
        _pending_calls[call_key] = call_data


async def _pop_pending_call(call_key: str) -> Optional[dict]:
    async with _pending_calls_lock:
        return _pending_calls.pop(call_key, None)


def _append_query_param(url: str, key: str, value: str) -> str:
    """Append a query param, URL-encoding the value so `+` and other reserved
    characters survive the round-trip (e.g. `+918...` would otherwise be
    decoded as ` 918...` on the receiving end)."""
    delimiter = "&" if "?" in url else "?"
    return f"{url}{delimiter}{key}={quote(str(value), safe='')}"


async def _fetch_inbound_config_by_did(
    did_phone: str, caller_phone: str, call_id: str
) -> Optional[dict]:
    """Fetch inbound agent config from guest API using DID + caller number.

    Uses the same backend API as Ozonetel/Twilio inbound
    (``GET /api/guest/agent-deatils-mobile``) and builds a ``full_agent_config``
    matching the structure those flows produce so ``run_bot`` works unchanged.
    """
    if not did_phone or not caller_phone:
        return None

    import httpx

    # Backend API expects numbers without '+' prefix (matches Twilio/Ozonetel).
    clean_did = did_phone.lstrip("+")
    clean_caller = caller_phone.lstrip("+")

    backend_base_url = os.environ.get("BACKEND_BASE_URL", "https://tryunleashx.com").rstrip("/")
    guest_api_url = f"{backend_base_url}/api/guest/agent-deatils-mobile"
    params = {"agent_id": clean_did, "incoming_number": clean_caller}

    logger.info(
        f"📞 Vobiz inbound: fetching config from {guest_api_url} "
        f"(did={clean_did}, caller={clean_caller})"
    )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(guest_api_url, params=params)

        if response.status_code != 200:
            body_snippet = ""
            try:
                body_snippet = response.text[:300]
            except Exception:
                pass
            logger.warning(
                f"📞 Vobiz inbound: guest API returned {response.status_code} "
                f"for did={clean_did} caller={clean_caller} body={body_snippet!r}"
            )
            return None

        api_response = response.json()
        is_success = (
            api_response.get("error") is False or api_response.get("code") == 200
        )
        if not is_success or not api_response.get("data"):
            logger.warning(
                f"📞 Vobiz inbound: guest API returned no data for did={clean_did}"
            )
            return None

        data = api_response["data"]
        agent_details = data.get("agent_details", {})
        api_call_id = data.get("call_id", "")
        api_metadata = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
        session_id = call_id

        # company_id/workspace_id live inside the API response's callData object.
        # Read them from there (falling back to data top-level) so the cost webhook
        # gets real IDs instead of 0.
        api_call_data = data.get("callData", {}) if isinstance(data.get("callData"), dict) else {}
        resolved_company_id = api_call_data.get("company_id") or data.get("company_id")
        resolved_workspace_id = api_call_data.get("workspace_id") or data.get("workspace_id")

        full_agent_config: Dict[str, Any] = {
            "callData": {
                "agent_id": str(data.get("agent_id", clean_did)),
                "agent_details": agent_details,
                "from_phone": data.get("from_phone", clean_caller),
                "to_phone": data.get("to_phone", clean_did),
                "call_session_id": session_id,
                "direction": "inbound",
                "provider": VOBIZ_PROVIDER_ID,
                "status_callback": data.get("status_callback", ""),
                "company_id": resolved_company_id,
                "workspace_id": resolved_workspace_id,
                "track_id": data.get("track_id", api_metadata.get("track_id", "")),
                "context_id": data.get("context_id", ""),
                "number_context": data.get("number_context", ""),
                "metadata": {
                    "call_id": api_call_id if api_call_id else session_id,
                    "api_call_id": api_call_id,
                    "agent_id": data.get("agent_id"),
                    "company_id": resolved_company_id,
                    "workspace_id": resolved_workspace_id,
                    "phone_number": data.get("to_phone", clean_did),
                    "voice_infra": api_metadata.get("voice_infra", "unleashx"),
                    "track_id": data.get("track_id", api_metadata.get("track_id", "")),
                    "provider": VOBIZ_PROVIDER_ID,
                    "execution_id": api_metadata.get("execution_id", ""),
                    "workflow_id": api_metadata.get("workflow_id", 0),
                    "node_id": api_metadata.get("node_id", 0),
                    "rate_limit": api_metadata.get("rate_limit", 0),
                    "no_of_channels": api_metadata.get("no_of_channels", 0),
                    "encoding": api_metadata.get("encoding", ""),
                    "caller_did": api_metadata.get("caller_did", ""),
                    "number_context": data.get("number_context", api_metadata.get("number_context", "")),
                },
            }
        }
        return full_agent_config
    except Exception as exc:
        logger.exception(
            f"📞 Vobiz inbound: error fetching guest config for DID={clean_did}, "
            f"caller={clean_caller}: {exc}"
        )
        return None


async def trigger_vobiz_outbound_call(
    to_phone: str,
    from_phone: str,
    answer_url: str,
    full_agent_config: Optional[dict] = None,
    agent_config: Optional[dict] = None,
    unique_call_key: Optional[str] = None,
    auth_id: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Trigger outbound call via Vobiz REST API.

    Credential precedence: explicit args → agent config (`assistant.telephony_creds`)
    → ``VOBIZ_AUTH_ID`` / ``VOBIZ_AUTH_TOKEN`` env vars.
    """
    if not auth_id or not auth_token:
        from agents.telephony.vobiz.credentials import extract_vobiz_creds_from_config

        cfg_auth_id, cfg_auth_token = extract_vobiz_creds_from_config(
            full_agent_config, agent_config
        )
        auth_id = auth_id or cfg_auth_id
        auth_token = auth_token or cfg_auth_token
        if cfg_auth_id and cfg_auth_token:
            logger.info(
                f"Vobiz outbound: using credentials from agent config "
                f"(auth_id={cfg_auth_id[:6]}***)"
            )
    auth_id = auth_id or os.getenv("VOBIZ_AUTH_ID", "")
    auth_token = auth_token or os.getenv("VOBIZ_AUTH_TOKEN", "")
    if not auth_id or not auth_token:
        return {
            "success": False,
            "error": (
                "Vobiz auth_id/auth_token required — set telephony_creds in "
                "assistant config or VOBIZ_AUTH_ID/VOBIZ_AUTH_TOKEN env vars"
            ),
        }
    if not to_phone:
        return {"success": False, "error": "to_phone is required"}
    if not from_phone:
        return {"success": False, "error": "from_phone is required"}
    if not answer_url:
        return {"success": False, "error": "answer_url is required"}

    call_key = f"vobiz-{uuid4().hex[:12]}"
    await _store_pending_call(
        call_key,
        {
            "to_phone": to_phone,
            "from_phone": from_phone,
            "agent_config": agent_config,
            "full_agent_config": full_agent_config,
            "unique_call_key": unique_call_key,
            "provider": VOBIZ_PROVIDER_ID,
            "status": "initiated",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            # Persist resolved creds so downstream operations (transfer,
            # recording reupload) can reuse the same per-call account.
            "auth_id": auth_id,
            "auth_token": auth_token,
        },
    )

    # Hangup URL: prefer explicit env override, else derive a local /vobiz/hangup
    # endpoint from SERVER_IP so end-of-call details are POSTed back to us.
    hangup_url = os.getenv("VOBIZ_HANGUP_URL") or os.getenv("VOBIZ_STATUS_CALLBACK_URL") or ""
    if not hangup_url:
        host = os.getenv("SERVER_IP", "").strip()
        if host:
            http_scheme = "https" if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
            hangup_url = f"{http_scheme}://{host}/vobiz/hangup"
    xml_url = _append_query_param(answer_url, "callKey", call_key)

    api_url = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/"
    payload: Dict[str, str] = {
        "from": from_phone,
        "to": to_phone,
        "answer_url": xml_url,
        "answer_method": "POST",
    }
    if hangup_url:
        payload["hangup_url"] = hangup_url
        payload["hangup_method"] = "POST"

    headers = {
        "Content-Type": "application/json",
        "X-Auth-ID": auth_id,
        "X-Auth-Token": auth_token,
    }

    logger.info(
        f"Vobiz outbound trigger: from={from_phone!r} to={to_phone!r} "
        f"answer_url={xml_url!r} hangup_url={hangup_url!r}"
    )

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, headers=headers, json=payload) as resp:
                raw_body = await resp.text()
                try:
                    resp_json = await resp.json(content_type=None)
                except Exception:
                    resp_json = {}
                if resp.status in (200, 201, 202):
                    request_uuid = (
                        resp_json.get("request_uuid")
                        or resp_json.get("call_uuid")
                        or resp_json.get("message_uuid")
                        or ""
                    )
                    logger.info(
                        f"Vobiz outbound call created: request_uuid={request_uuid}, to={to_phone}"
                    )
                    async with _pending_calls_lock:
                        if call_key in _pending_calls:
                            _pending_calls[call_key]["request_uuid"] = request_uuid
                    return {
                        "success": True,
                        "request_uuid": request_uuid,
                        "call_key": call_key,
                        "message": f"Vobiz outbound call initiated to {to_phone}",
                    }
                await _pop_pending_call(call_key)
                error_details = resp_json if resp_json else raw_body
                logger.error(
                    f"Vobiz outbound trigger failed: status={resp.status} "
                    f"from={from_phone!r} to={to_phone!r} response={error_details}"
                )
                return {"success": False, "error": f"Vobiz API {resp.status}: {error_details}"}
    except Exception as exc:
        await _pop_pending_call(call_key)
        logger.exception(f"Failed to trigger Vobiz outbound call: {exc}")
        return {"success": False, "error": str(exc)}


async def transfer_vobiz_call(
    call_uuid: str,
    transfer_to: str,
    transfer_xml_url: str,
    caller_id: Optional[str] = None,
    auth_id: Optional[str] = None,
    auth_token: Optional[str] = None,
    legs: str = "aleg",
    full_agent_config: Optional[dict] = None,
    agent_config: Optional[dict] = None,
    call_info: Optional[dict] = None,
) -> Dict[str, Any]:
    """Transfer a live Vobiz call to another number.

    Calls Vobiz's per-call update API with an `aleg_url` that points back to our
    `/vobiz/transfer` endpoint. That endpoint returns <Dial><Number>...</Number></Dial>
    XML so Vobiz forwards the caller to `transfer_to`.

    Credential precedence: explicit args → call_info / agent config
    (``assistant.telephony_creds``) → ``VOBIZ_AUTH_ID`` / ``VOBIZ_AUTH_TOKEN`` env.
    """
    if not auth_id or not auth_token:
        from agents.telephony.vobiz.credentials import (
            extract_vobiz_creds_from_call_info,
            extract_vobiz_creds_from_config,
        )

        if call_info and (not auth_id or not auth_token):
            ci_auth_id, ci_auth_token = extract_vobiz_creds_from_call_info(call_info)
            auth_id = auth_id or ci_auth_id
            auth_token = auth_token or ci_auth_token
        if (not auth_id or not auth_token) and (full_agent_config or agent_config):
            cfg_auth_id, cfg_auth_token = extract_vobiz_creds_from_config(
                full_agent_config, agent_config
            )
            auth_id = auth_id or cfg_auth_id
            auth_token = auth_token or cfg_auth_token
    auth_id = auth_id or os.getenv("VOBIZ_AUTH_ID", "")
    auth_token = auth_token or os.getenv("VOBIZ_AUTH_TOKEN", "")
    if not auth_id or not auth_token:
        return {
            "success": False,
            "error": (
                "Vobiz auth_id/auth_token required — set telephony_creds in "
                "assistant config or VOBIZ_AUTH_ID/VOBIZ_AUTH_TOKEN env vars"
            ),
        }
    if not call_uuid:
        return {"success": False, "error": "call_uuid is required"}
    if not transfer_to:
        return {"success": False, "error": "transfer_to is required"}
    if not transfer_xml_url:
        return {"success": False, "error": "transfer_xml_url is required"}

    aleg_url = _append_query_param(transfer_xml_url, "to", transfer_to)
    if caller_id:
        aleg_url = _append_query_param(aleg_url, "caller_id", caller_id)

    api_url = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/{call_uuid}/"
    payload: Dict[str, str] = {
        "legs": legs,
        "aleg_url": aleg_url,
        "aleg_method": "POST",
    }
    headers = {
        "Content-Type": "application/json",
        "X-Auth-ID": auth_id,
        "X-Auth-Token": auth_token,
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, headers=headers, json=payload) as resp:
                raw_body = await resp.text()
                if resp.status in (200, 201, 202):
                    logger.info(
                        f"Vobiz transfer initiated: call={call_uuid} -> {transfer_to} "
                        f"via {aleg_url}"
                    )
                    return {
                        "success": True,
                        "call_uuid": call_uuid,
                        "transfer_to": transfer_to,
                        "message": f"Transfer initiated to {transfer_to}",
                    }
                logger.error(
                    f"Vobiz transfer failed: status={resp.status} body={raw_body}"
                )
                return {
                    "success": False,
                    "error": f"Vobiz transfer API {resp.status}: {raw_body}",
                }
    except Exception as exc:
        logger.exception(f"Failed to transfer Vobiz call {call_uuid}: {exc}")
        return {"success": False, "error": str(exc)}


async def handle_vobiz_media_stream_ws(
    websocket: WebSocket,
    active_calls: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """Handle Vobiz websocket media stream and run shared bot pipeline."""
    call_id = None
    stream_id = None
    pending_call: Optional[dict] = None
    context_token = None
    bot_task: Optional[asyncio.Task] = None

    try:
        await websocket.accept()
        logger.info(
            f"Vobiz WS: accepted connection, query_params={dict(websocket.query_params)}"
        )

        # Read raw WS messages so we can see exactly what Vobiz sends.
        # Vobiz claims Plivo-compatibility but format may differ subtly.
        start_data: Dict[str, Any] = {}
        stream_id = None
        call_id = None
        try:
            for msg_idx in range(5):
                try:
                    raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                except asyncio.TimeoutError:
                    logger.error(
                        f"Vobiz WS: timeout waiting for start event (msg #{msg_idx}). "
                        f"Vobiz opened WS but never sent any data — likely call didn't connect "
                        f"or Vobiz expects a different protocol."
                    )
                    await websocket.close(code=1008, reason="Start event timeout")
                    return
                logger.info(f"Vobiz WS: raw msg #{msg_idx}: {raw_msg[:500]}")
                try:
                    parsed = json.loads(raw_msg)
                except json.JSONDecodeError:
                    logger.warning(f"Vobiz WS: non-JSON message: {raw_msg[:200]}")
                    continue
                logger.info(f"Vobiz WS: parsed event={parsed.get('event')} keys={list(parsed.keys())}")
                event_name = (parsed.get("event") or "").lower()
                # Accept Plivo-style "start" event with streamId/callId
                start_block = parsed.get("start") or {}
                sid = (
                    start_block.get("streamId")
                    or start_block.get("stream_id")
                    or parsed.get("streamId")
                    or parsed.get("stream_id")
                )
                cid = (
                    start_block.get("callId")
                    or start_block.get("call_id")
                    or parsed.get("callId")
                    or parsed.get("call_id")
                )
                if sid and cid:
                    stream_id = sid
                    call_id = cid
                    media_format = start_block.get("mediaFormat") or {}
                    start_data = {
                        "stream_id": stream_id,
                        "call_id": call_id,
                        "media_encoding": media_format.get("encoding"),
                        "media_sample_rate": media_format.get("sampleRate"),
                    }
                    logger.info(
                        f"Vobiz WS: parsed start event stream_id={stream_id} call_id={call_id} "
                        f"event={event_name}"
                    )
                    break
        except Exception as parse_exc:
            logger.exception(f"Vobiz WS: error parsing start event: {parse_exc}")
            await websocket.close(code=1008, reason="Start parse error")
            return

        if not stream_id or not call_id:
            logger.error("Vobiz WS: missing stream_id or call_id after reading messages")
            await websocket.close(code=1008, reason="Missing identifiers")
            return

        call_key = websocket.query_params.get("callKey")
        if call_key:
            pending_call = await _pop_pending_call(call_key)
        if not pending_call:
            pending_call = {}
        if not pending_call.get("from_phone"):
            pending_call["from_phone"] = (
                websocket.query_params.get("from_phone") or websocket.query_params.get("from") or ""
            )
        if not pending_call.get("to_phone"):
            pending_call["to_phone"] = (
                websocket.query_params.get("to_phone") or websocket.query_params.get("to") or ""
            )

        # Inbound flow: no callKey AND no agent_config → resolve config by DID.
        if not call_key and not pending_call.get("full_agent_config"):
            inbound_did = pending_call.get("to_phone", "")
            inbound_caller = pending_call.get("from_phone", "")
            inbound_full_cfg = await _fetch_inbound_config_by_did(
                inbound_did, inbound_caller, call_id
            )
            if inbound_full_cfg:
                pending_call["full_agent_config"] = inbound_full_cfg
                call_data = inbound_full_cfg.get("callData", {})
                pending_call["agent_config"] = (
                    call_data.get("agent_details", {}).get("assistant")
                    if isinstance(call_data, dict)
                    else None
                )
                pending_call["from_phone"] = (
                    pending_call.get("from_phone") or call_data.get("from_phone", "")
                )
                pending_call["to_phone"] = (
                    pending_call.get("to_phone") or call_data.get("to_phone", "")
                )
                logger.info(f"Vobiz inbound: loaded config by DID {inbound_did}")
            else:
                logger.error(f"Vobiz inbound: missing agent config for DID {inbound_did}")
                await websocket.close(code=1008, reason="No config for inbound DID")
                return

        agent_config = pending_call.get("agent_config")
        full_agent_config = pending_call.get("full_agent_config")
        unique_call_key = pending_call.get("unique_call_key")

        log_call_id = call_id
        log_agent_id = None
        if isinstance(full_agent_config, dict):
            call_data_block = full_agent_config.get("callData", {})
            if isinstance(call_data_block, dict):
                log_agent_id = call_data_block.get("agent_id")
                metadata = call_data_block.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("call_id"):
                    log_call_id = str(metadata["call_id"])

        from agents.utils.call_context import set_call_id, clear_call_id

        context_token = set_call_id(log_call_id, str(log_agent_id) if log_agent_id else None)

        media_enc = (start_data.get("media_encoding") or "").strip() or None
        media_sr = start_data.get("media_sample_rate")
        vobiz_sr = int(media_sr) if media_sr is not None else 8000
        serializer = PlivoFrameSerializer(
            stream_id=stream_id,
            call_id=call_id,
            params=PlivoFrameSerializer.InputParams(
                plivo_sample_rate=vobiz_sr,
                incoming_media_encoding=media_enc,
                auto_hang_up=False,
            ),
        )
        vad_analyzer = SileroVADAnalyzer(params=VADParams())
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
        transport._call_info = {
            "provider": VOBIZ_PROVIDER_ID,
            "call_sid": call_id,
            "stream_sid": stream_id,
            "from_phone": pending_call.get("from_phone", ""),
            "to_phone": pending_call.get("to_phone", ""),
            "full_agent_config": full_agent_config,
        }

        call_info = {
            "from_phone": pending_call.get("from_phone", ""),
            "to_phone": pending_call.get("to_phone", ""),
            "organization_id": "unleashx",
            "full_agent_config": full_agent_config,
            "call_status": "ANSWER",
            "provider": VOBIZ_PROVIDER_ID,
        }

        if active_calls is not None:
            active_calls[call_id] = {
                "status": "active",
                "provider": VOBIZ_PROVIDER_ID,
                "to_phone": pending_call.get("to_phone"),
                "from_phone": pending_call.get("from_phone"),
                "stream_sid": stream_id,
                "call_sid": call_id,
                "agent_config": agent_config,
                "full_agent_config": full_agent_config,
                "unique_call_key": unique_call_key,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        try:
            from agents.services.call_details import create_initial_call_record

            await create_initial_call_record(
                call_id=call_id,
                agent_config=full_agent_config,
                call_info={
                    "to_phone": pending_call.get("to_phone", ""),
                    "from_phone": pending_call.get("from_phone", ""),
                    "provider": VOBIZ_PROVIDER_ID,
                    "status": "initiated",
                },
            )
        except Exception as db_err:
            logger.warning(f"Failed to create initial Vobiz call record: {db_err}")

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
        # Block the bot's natural send_final_log so we can include the recording
        # URL (which arrives via the RecordStop webhook ~30s after call end).
        # Our /vobiz/hangup handler will trigger the send once the reupload
        # completes or VOBIZ_RECORDING_WAIT_SECONDS elapses.
        from agents.telephony.vobiz.webhook import mark_vobiz_call_for_deferred_send

        asyncio.create_task(mark_vobiz_call_for_deferred_send(call_id))
        await bot_task
    except Exception as exc:
        logger.exception(f"Error in Vobiz media stream handler: {exc}")
    finally:
        if active_calls is not None and call_id and call_id in active_calls:
            active_calls.pop(call_id, None)
        if bot_task and not bot_task.done():
            bot_task.cancel()
            try:
                await bot_task
            except Exception:
                pass
        if call_id:
            logger.debug(f"Vobiz WS closed call_id={call_id}")
        if context_token is not None:
            try:
                clear_call_id(context_token)
            except Exception:
                pass


def register_vobiz_routes(
    app: FastAPI,
    active_calls: Optional[Dict[str, Dict[str, Any]]] = None,
    server_ip: str = "",
):
    """Register Vobiz routes on FastAPI app."""
    if active_calls is None:
        active_calls = {}

    @app.websocket("/vobiz-media-stream")
    async def vobiz_media_stream_endpoint(websocket: WebSocket):
        await handle_vobiz_media_stream_ws(websocket, active_calls=active_calls)

    @app.api_route("/vobiz/answer", methods=["GET", "POST"])
    async def vobiz_answer_endpoint(request: Request):
        ws_host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
        ws_scheme = "wss" if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes") else "ws"
        base_ws_url = os.getenv("VOBIZ_MEDIA_STREAM_URL", f"{ws_scheme}://{ws_host}/vobiz-media-stream")
        call_key = request.query_params.get("callKey", "")

        if call_key:
            # Outbound: pending_call already holds the agent config.
            ws_url = _append_query_param(base_ws_url, "callKey", call_key)
        else:
            # Inbound (no callKey): parse Vobiz's POSTed call metadata so the WS
            # handler can look up the agent config by DID.
            from_number = ""
            to_number = ""
            call_uuid = ""
            try:
                if request.method == "POST":
                    form = await request.form()
                    from_number = form.get("From", "") or form.get("from", "")
                    to_number = form.get("To", "") or form.get("to", "")
                    call_uuid = form.get("CallUUID", "") or form.get("call_uuid", "")
                if not from_number:
                    from_number = request.query_params.get("From", "") or request.query_params.get("from", "")
                if not to_number:
                    to_number = request.query_params.get("To", "") or request.query_params.get("to", "")
                if not call_uuid:
                    call_uuid = request.query_params.get("CallUUID", "")
            except Exception as parse_exc:
                logger.warning(f"Vobiz /vobiz/answer: failed to parse inbound form: {parse_exc}")

            logger.info(
                f"Vobiz inbound voice: CallUUID={call_uuid} From={from_number} To={to_number}"
            )

            ws_url = base_ws_url
            if from_number:
                ws_url = _append_query_param(ws_url, "from", from_number)
                ws_url = _append_query_param(ws_url, "from_phone", from_number)
            if to_number:
                ws_url = _append_query_param(ws_url, "to", to_number)
                ws_url = _append_query_param(ws_url, "to_phone", to_number)

        callback_url = (
            os.getenv("VOBIZ_STREAM_STATUS_CALLBACK_URL")
            or os.getenv("VOBIZ_STATUS_CALLBACK_URL")
            or ""
        )
        if not callback_url:
            http_scheme = "https" if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
            callback_url = f"{http_scheme}://{ws_host}/vobiz/hangup"
        xml = build_vobiz_stream_xml(ws_url, status_callback_url=callback_url)
        return Response(content=xml, media_type="application/xml")

    @app.api_route("/vobiz/hangup", methods=["POST", "GET"])
    async def vobiz_hangup_endpoint(request: Request):
        from agents.telephony.vobiz.webhook import handle_vobiz_webhook

        return await handle_vobiz_webhook(request)

    @app.api_route("/vobiz/transfer", methods=["POST", "GET"])
    async def vobiz_transfer_endpoint(request: Request):
        destination = (
            request.query_params.get("to")
            or request.query_params.get("number")
            or ""
        )
        if not destination:
            logger.error("Vobiz /vobiz/transfer: missing 'to' query parameter")
            return Response(
                content='<?xml version="1.0" encoding="UTF-8"?><Response/>',
                media_type="application/xml",
                status_code=400,
            )
        caller_id = request.query_params.get("caller_id", "")
        xml = build_vobiz_transfer_xml(destination, caller_id=caller_id)
        logger.info(f"Vobiz /vobiz/transfer: returning Dial XML to {destination}")
        return Response(content=xml, media_type="application/xml")

    @app.post("/trigger-vobiz-call")
    async def trigger_vobiz_call_endpoint(request_data: dict):
        to_phone = request_data.get("to_phone")
        from_phone = request_data.get("from_phone", os.getenv("VOBIZ_PHONE_NUMBER", ""))
        full_agent_config = request_data.get("full_agent_config")
        agent_config = request_data.get("agent_config")
        unique_call_key = request_data.get("unique_call_key")

        if not to_phone:
            return JSONResponse(status_code=400, content={"success": False, "error": "to_phone is required"})

        http_scheme = "https" if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
        host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
        answer_url = os.getenv("VOBIZ_ANSWER_URL", f"{http_scheme}://{host}/vobiz/answer")

        result = await trigger_vobiz_outbound_call(
            to_phone=to_phone,
            from_phone=from_phone,
            answer_url=answer_url,
            full_agent_config=full_agent_config,
            agent_config=agent_config,
            unique_call_key=unique_call_key,
        )
        if result.get("success"):
            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "provider": "vobiz_websocket",
                    "provider_id": VOBIZ_PROVIDER_ID,
                    "request_uuid": result.get("request_uuid"),
                    "call_key": result.get("call_key"),
                    "message": result.get("message"),
                },
            )
        return JSONResponse(
            status_code=500,
            content={"success": False, "provider": "vobiz_websocket", "error": result.get("error")},
        )
