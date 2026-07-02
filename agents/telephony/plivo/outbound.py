"""Plivo websocket call integration (inbound + outbound)."""

import asyncio
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import uuid4

import aiohttp
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from loguru import logger
from pymongo import ReturnDocument

from agents.utils.http_client_pool import HTTPClientPool
from unleashx.audio.vad.silero import SileroVADAnalyzer
from unleashx.audio.vad.vad_analyzer import VADParams
from unleashx.runner.utils import parse_telephony_websocket
from unleashx.serializers.plivo import PlivoFrameSerializer
from unleashx.transports.network.fastapi_websocket import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from agents.telephony.plivo.credentials import extract_plivo_creds_from_config
from agents.telephony.plivo.xml import build_plivo_stream_xml

PLIVO_PROVIDER_ID = 13

_pending_calls: Dict[str, Dict[str, Any]] = {}
_pending_calls_lock = asyncio.Lock()
_mapping_indexes_ready = False


async def _store_pending_call(call_key: str, call_data: dict):
    async with _pending_calls_lock:
        _pending_calls[call_key] = call_data


async def _pop_pending_call(call_key: str) -> Optional[dict]:
    async with _pending_calls_lock:
        return _pending_calls.pop(call_key, None)


async def _find_pending_call_by_phone(to_phone: str) -> Optional[tuple]:
    """Find the most recent pending call by destination phone number.

    Same-container fallback for when the WS arrives without a usable callKey
    (e.g. answer URL truncated, Plivo dropped query params). Returns
    ``(key, data)`` for the caller to pop, or ``None``.
    """
    if not to_phone:
        return None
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


def _get_plivo_mapping_collection():
    from agents.services.call_details import call_details_service

    db = getattr(call_details_service, "database", None)
    if db is None:
        return None
    return db["plivo_call_mapping"]


def _ensure_mapping_indexes():
    global _mapping_indexes_ready
    if _mapping_indexes_ready:
        return
    col = _get_plivo_mapping_collection()
    if col is None:
        return
    try:
        col.create_index("call_key", unique=True)
        col.create_index("request_uuid", sparse=True)
        col.create_index("call_uuid", sparse=True)
        col.create_index("created_at", expireAfterSeconds=3600)
        _mapping_indexes_ready = True
    except Exception as exc:
        logger.debug(f"Plivo mapping index init skipped: {exc}")


async def _store_plivo_mapping(call_key: str, pending_call: dict, request_uuid: str):
    """Persist temporary Plivo outbound mapping for multi-container handoff."""
    from agents.utils.mongo_executor import mongo_to_thread

    col = _get_plivo_mapping_collection()
    if col is None:
        return
    _ensure_mapping_indexes()
    doc = {
        "call_key": call_key,
        "request_uuid": request_uuid or None,
        "provider": PLIVO_PROVIDER_ID,
        "status": "triggered",
        "claimed": False,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
        "data": pending_call,
    }
    await mongo_to_thread(
        lambda: col.update_one({"call_key": call_key}, {"$set": doc}, upsert=True),
        timeout=5.0,
    )


async def _claim_plivo_mapping(call_key: str) -> Optional[dict]:
    """Atomically claim mapping doc by call_key so only one container consumes it."""
    from agents.utils.mongo_executor import mongo_to_thread

    col = _get_plivo_mapping_collection()
    if col is None:
        return None
    _ensure_mapping_indexes()

    def _claim():
        return col.find_one_and_update(
            {"call_key": call_key, "claimed": {"$ne": True}},
            {"$set": {"claimed": True, "claimed_at": datetime.now(timezone.utc), "updated_at": datetime.now(timezone.utc)}},
            return_document=ReturnDocument.AFTER,
        )

    doc = await mongo_to_thread(_claim, timeout=5.0)
    if not doc:
        return None
    return doc.get("data") if isinstance(doc.get("data"), dict) else None


async def _claim_plivo_mapping_with_retry(
    call_key: str,
    max_attempts: int = 4,
    sleep_seconds: float = 0.12,
) -> Optional[dict]:
    """Claim Plivo mapping with retries to absorb Mongo write-replication lag.

    When the trigger container's mapping write hasn't propagated yet to the
    container handling the inbound WS, the first claim returns None even
    though the doc is on its way. A short retry loop bridges that window.
    """
    for attempt in range(max_attempts):
        data = await _claim_plivo_mapping(call_key)
        if data:
            if attempt > 0:
                logger.info(
                    f"Plivo mapping claim succeeded for call_key={call_key} on attempt {attempt + 1}"
                )
            return data
        if attempt + 1 < max_attempts:
            await asyncio.sleep(sleep_seconds)
    return None


async def _bind_plivo_mapping_to_call_uuid(call_key: str, call_uuid: str, stream_id: str):
    """Bind final Plivo CallUUID after websocket start."""
    from agents.utils.mongo_executor import mongo_to_thread

    if not call_key or not call_uuid:
        return
    col = _get_plivo_mapping_collection()
    if col is None:
        return
    _ensure_mapping_indexes()
    await mongo_to_thread(
        lambda: col.update_one(
            {"call_key": call_key},
            {
                "$set": {
                    "call_uuid": call_uuid,
                    "stream_id": stream_id,
                    "status": "ws_started",
                    "updated_at": datetime.now(timezone.utc),
                }
            },
            upsert=False,
        ),
        timeout=5.0,
    )


async def get_plivo_mapping_by_call_uuid(call_uuid: str) -> Optional[dict]:
    """Public helper for webhook fallback: fetch mapping data by CallUUID."""
    from agents.utils.mongo_executor import mongo_to_thread

    col = _get_plivo_mapping_collection()
    if col is None or not call_uuid:
        return None
    _ensure_mapping_indexes()
    doc = await mongo_to_thread(lambda: col.find_one({"call_uuid": call_uuid}), timeout=5.0)
    if not doc:
        return None
    data = doc.get("data")
    return data if isinstance(data, dict) else None


async def _fetch_inbound_config_by_did(did_phone: str, caller_phone: str, call_id: str) -> Optional[dict]:
    """Fetch inbound agent config from guest API using DID + caller number."""
    if not did_phone or not caller_phone:
        return None
    backend_base_url = os.environ.get("BACKEND_BASE_URL", "https://tryunleashx.com").rstrip("/")
    guest_api_url = f"{backend_base_url}/api/guest/agent-deatils-mobile"
    try:
        http_pool = await HTTPClientPool.get_instance()
        client = http_pool.get_httpx_client()
        response = await client.get(
            guest_api_url,
            params={"agent_id": did_phone, "incoming_number": caller_phone},
        )
        if response.status_code != 200:
            logger.warning(
                f"Plivo inbound: guest config lookup failed for DID={did_phone}, caller={caller_phone} "
                f"(status={response.status_code})"
            )
            return None
        api_response = response.json()
        is_success = (api_response.get("error") is False) or (api_response.get("code") == 200)
        if not is_success or not api_response.get("data"):
            logger.warning(f"Plivo inbound: no guest config found for DID={did_phone}, caller={caller_phone}")
            return None
        data = api_response["data"]
        agent_details = data.get("agent_details", {}) if isinstance(data, dict) else {}
        metadata = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
        # Build same full_agent_config shape run_bot expects.
        full_agent_config = {
            "callData": {
                "agent_id": str(data.get("agent_id", did_phone)),
                "to_phone": did_phone,
                "from_phone": caller_phone,
                "provider": PLIVO_PROVIDER_ID,
                "number_context": data.get("number_context", "did"),
                "direction": "inbound",
                "status_callback": data.get("status_callback", ""),
                "agent_details": agent_details,
                "metadata": {
                    "call_id": call_id,
                    "agent_id": data.get("agent_id"),
                    "company_id": data.get("company_id", metadata.get("company_id")),
                    "workspace_id": data.get("workspace_id", metadata.get("workspace_id")),
                    "track_id": data.get("track_id", metadata.get("track_id", "")),
                    "phone_number": caller_phone,
                    **metadata,
                },
            }
        }
        return full_agent_config
    except Exception as exc:
        logger.warning(
            f"Plivo inbound: error fetching guest config for DID={did_phone}, caller={caller_phone}: {exc}"
        )
        return None


async def trigger_plivo_outbound_call(
    to_phone: str,
    from_phone: str,
    answer_url: str,
    full_agent_config: Optional[dict] = None,
    agent_config: Optional[dict] = None,
    unique_call_key: Optional[str] = None,
    auth_id: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Trigger outbound call via Plivo REST API."""
    if not auth_id or not auth_token:
        cfg_auth_id, cfg_auth_token = extract_plivo_creds_from_config(
            full_agent_config, agent_config
        )
        auth_id = auth_id or cfg_auth_id
        auth_token = auth_token or cfg_auth_token
    auth_id = auth_id or os.getenv("PLIVO_AUTH_ID", "")
    auth_token = auth_token or os.getenv("PLIVO_AUTH_TOKEN", "")
    if not auth_id or not auth_token:
        return {
            "success": False,
            "error": (
                "Plivo telephony_creds.authId and telephony_creds.authToken are required "
                "(or set PLIVO_AUTH_ID / PLIVO_AUTH_TOKEN env vars)"
            ),
        }
    if not to_phone:
        return {"success": False, "error": "to_phone is required"}
    if not from_phone:
        return {"success": False, "error": "from_phone is required"}
    if not answer_url:
        return {"success": False, "error": "answer_url is required"}

    call_key = f"plivo-{uuid4().hex[:12]}"
    await _store_pending_call(
        call_key,
        {
            "to_phone": to_phone,
            "from_phone": from_phone,
            "agent_config": agent_config,
            "full_agent_config": full_agent_config,
            "unique_call_key": unique_call_key,
            "provider": PLIVO_PROVIDER_ID,
            "status": "initiated",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )

    callback_url = os.getenv("PLIVO_STATUS_CALLBACK_URL", "")
    xml_url = f"{answer_url}?callKey={call_key}"

    api_url = f"https://api.plivo.com/v1/Account/{auth_id}/Call/"
    payload: Dict[str, str] = {
        "from": from_phone,
        "to": to_phone,
        "answer_url": xml_url,
        "answer_method": "POST",
    }
    if callback_url:
        payload["hangup_url"] = callback_url
        payload["hangup_method"] = "POST"

    try:
        auth = aiohttp.BasicAuth(auth_id, auth_token)
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, auth=auth, data=payload) as resp:
                resp_json = await resp.json(content_type=None)
                if resp.status in (200, 201, 202):
                    request_uuid = resp_json.get("request_uuid", "")
                    logger.info(f"Plivo outbound call created: request_uuid={request_uuid}, to={to_phone}")
                    async with _pending_calls_lock:
                        if call_key in _pending_calls:
                            _pending_calls[call_key]["request_uuid"] = request_uuid
                    # Multi-container handoff storage (shared Mongo).
                    try:
                        to_store = {
                            "to_phone": to_phone,
                            "from_phone": from_phone,
                            "agent_config": agent_config,
                            "full_agent_config": full_agent_config,
                            "unique_call_key": unique_call_key,
                            "provider": PLIVO_PROVIDER_ID,
                        }
                        await _store_plivo_mapping(call_key, to_store, request_uuid)
                    except Exception as map_err:
                        logger.warning(f"Plivo mapping store failed for call_key={call_key}: {map_err}")
                    return {
                        "success": True,
                        "request_uuid": request_uuid,
                        "call_key": call_key,
                        "message": f"Plivo outbound call initiated to {to_phone}",
                    }
                await _pop_pending_call(call_key)
                failure_reason = f"Plivo API {resp.status}: {resp_json}"
                await _send_plivo_failure_log(
                    agent_config=full_agent_config,
                    error_reason=failure_reason,
                    from_phone=from_phone,
                    to_phone=to_phone,
                    call_id=call_key,
                )
                return {"success": False, "error": failure_reason}
    except Exception as exc:
        await _pop_pending_call(call_key)
        logger.exception(f"Failed to trigger Plivo outbound call: {exc}")
        await _send_plivo_failure_log(
            agent_config=full_agent_config,
            error_reason=str(exc),
            from_phone=from_phone,
            to_phone=to_phone,
            call_id=call_key,
        )
        return {"success": False, "error": str(exc)}


async def _send_plivo_failure_log(
    *,
    agent_config: Optional[dict],
    error_reason: str,
    from_phone: str,
    to_phone: str,
    call_id: Optional[str] = None,
) -> None:
    """Best-effort wrapper around ``send_telephony_failure_log`` so a logging
    failure can never break the Plivo trigger's own error response."""
    try:
        from agents.services.call_logger import send_telephony_failure_log

        await send_telephony_failure_log(
            agent_config=agent_config,
            error_reason=error_reason,
            from_phone=from_phone,
            to_phone=to_phone,
            provider=PLIVO_PROVIDER_ID,
            call_id=call_id,
        )
    except Exception as log_err:
        logger.warning(f"⚠️ Plivo failure log dispatch failed: {log_err}")


async def handle_plivo_media_stream_ws(
    websocket: WebSocket,
    active_calls: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """Handle Plivo websocket media stream and run shared bot pipeline."""
    call_key = None
    call_id = None
    stream_id = None
    pending_call: Optional[dict] = None
    context_token = None
    bot_task: Optional[asyncio.Task] = None

    try:
        await websocket.accept()

        transport_type, plivo_start = await parse_telephony_websocket(websocket)
        if transport_type != "plivo":
            logger.error(f"Plivo WS: unexpected transport {transport_type}")
            await websocket.close(code=1008, reason="Unsupported transport")
            return

        stream_id = plivo_start.get("stream_id")
        call_id = plivo_start.get("call_id")
        if not stream_id or not call_id:
            logger.error("Plivo WS: missing stream_id or call_id")
            await websocket.close(code=1008, reason="Missing identifiers")
            return

        call_key = websocket.query_params.get("callKey")
        if call_key:
            pending_call = await _pop_pending_call(call_key)
            if not pending_call:
                pending_call = await _claim_plivo_mapping_with_retry(call_key)

        # Phone-number fallback: if the callKey path failed (or no callKey
        # was passed at all), try matching by destination phone against the
        # local in-memory pending dict before giving up on outbound config.
        if not pending_call:
            to_from_query = (
                websocket.query_params.get("to_phone") or websocket.query_params.get("to") or ""
            )
            match = await _find_pending_call_by_phone(to_from_query)
            if match:
                matched_key, matched_data = match
                popped = await _pop_pending_call(matched_key)
                pending_call = popped or matched_data
                if not call_key:
                    call_key = matched_key
                logger.info(
                    f"Plivo WS: matched pending call by phone fallback "
                    f"(to={to_from_query}, key={matched_key})"
                )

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

        # Inbound flow (no callKey): resolve full agent config by DID (called number).
        if not call_key and not pending_call.get("full_agent_config"):
            inbound_did = pending_call.get("to_phone", "")
            inbound_caller = pending_call.get("from_phone", "")
            inbound_full_cfg = await _fetch_inbound_config_by_did(inbound_did, inbound_caller, call_id)
            if inbound_full_cfg:
                pending_call["full_agent_config"] = inbound_full_cfg
                call_data = inbound_full_cfg.get("callData", {})
                pending_call["agent_config"] = (
                    call_data.get("agent_details", {}).get("assistant")
                    if isinstance(call_data, dict)
                    else None
                )
                # Keep actual telephony numbers from inbound webhook query params if present
                pending_call["from_phone"] = pending_call.get("from_phone") or call_data.get("from_phone", "")
                pending_call["to_phone"] = pending_call.get("to_phone") or call_data.get("to_phone", "")
                logger.info(f"Plivo inbound: loaded config by DID {inbound_did}")
            else:
                logger.error(f"Plivo inbound: missing agent config for DID {inbound_did}")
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

        media_enc = (plivo_start.get("media_encoding") or "").strip() or None
        media_sr = plivo_start.get("media_sample_rate")
        plivo_sr = int(media_sr) if media_sr is not None else 8000
        cfg_auth_id, cfg_auth_token = extract_plivo_creds_from_config(
            full_agent_config, agent_config
        )
        serializer = PlivoFrameSerializer(
            stream_id=stream_id,
            call_id=call_id,
            auth_id=cfg_auth_id or os.getenv("PLIVO_AUTH_ID", ""),
            auth_token=cfg_auth_token or os.getenv("PLIVO_AUTH_TOKEN", ""),
            params=PlivoFrameSerializer.InputParams(
                plivo_sample_rate=plivo_sr,
                incoming_media_encoding=media_enc,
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
            "provider": PLIVO_PROVIDER_ID,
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
            "provider": PLIVO_PROVIDER_ID,
        }

        if active_calls is not None:
            active_calls[call_id] = {
                "status": "active",
                "provider": PLIVO_PROVIDER_ID,
                "to_phone": pending_call.get("to_phone"),
                "from_phone": pending_call.get("from_phone"),
                "stream_sid": stream_id,
                "call_sid": call_id,
                "agent_config": agent_config,
                "full_agent_config": full_agent_config,
                "unique_call_key": unique_call_key,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        if call_key:
            try:
                await _bind_plivo_mapping_to_call_uuid(call_key, call_id, stream_id)
            except Exception as map_bind_err:
                logger.debug(f"Plivo mapping bind skipped for call_key={call_key}: {map_bind_err}")

        try:
            from agents.services.call_details import create_initial_call_record

            await create_initial_call_record(
                call_id=call_id,
                agent_config=full_agent_config,
                call_info={
                    "to_phone": pending_call.get("to_phone", ""),
                    "from_phone": pending_call.get("from_phone", ""),
                    "provider": PLIVO_PROVIDER_ID,
                    "status": "initiated",
                },
            )
        except Exception as db_err:
            logger.warning(f"Failed to create initial Plivo call record: {db_err}")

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
        await bot_task
    except Exception as exc:
        logger.exception(f"Error in Plivo media stream handler: {exc}")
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
            logger.debug(f"Plivo WS closed call_id={call_id}")
        if context_token is not None:
            try:
                from agents.utils.call_context import clear_call_id

                clear_call_id(context_token)
            except Exception:
                pass


def register_plivo_routes(
    app: FastAPI,
    active_calls: Optional[Dict[str, Dict[str, Any]]] = None,
    server_ip: str = "",
):
    """Register Plivo routes on FastAPI app."""
    if active_calls is None:
        active_calls = {}

    @app.websocket("/plivo-media-stream")
    async def plivo_media_stream_endpoint(websocket: WebSocket):
        await handle_plivo_media_stream_ws(websocket, active_calls=active_calls)

    @app.post("/plivo/voice")
    async def plivo_voice_endpoint(request: Request):
        from agents.telephony.plivo.inbound import handle_plivo_inbound_voice_webhook

        ws_host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
        ws_scheme = "wss" if os.getenv("PLIVO_USE_TLS", "true").lower() in ("true", "1", "yes") else "ws"
        ws_url = os.getenv("PLIVO_MEDIA_STREAM_URL", f"{ws_scheme}://{ws_host}/plivo-media-stream")
        return await handle_plivo_inbound_voice_webhook(request, ws_url=ws_url)

    @app.post("/plivo/answer")
    async def plivo_answer_endpoint(request: Request):
        ws_host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
        ws_scheme = "wss" if os.getenv("PLIVO_USE_TLS", "true").lower() in ("true", "1", "yes") else "ws"
        base_ws_url = os.getenv("PLIVO_MEDIA_STREAM_URL", f"{ws_scheme}://{ws_host}/plivo-media-stream")
        call_key = request.query_params.get("callKey", "")
        ws_url = f"{base_ws_url}?callKey={call_key}" if call_key else base_ws_url
        callback_url = os.getenv("PLIVO_STREAM_STATUS_CALLBACK_URL", os.getenv("PLIVO_STATUS_CALLBACK_URL", ""))
        xml = build_plivo_stream_xml(ws_url, status_callback_url=callback_url)
        return Response(content=xml, media_type="application/xml")

    @app.post("/trigger-plivo-call")
    async def trigger_plivo_call_endpoint(request_data: dict):
        to_phone = request_data.get("to_phone")
        from_phone = request_data.get("from_phone", os.getenv("PLIVO_PHONE_NUMBER", ""))
        full_agent_config = request_data.get("full_agent_config")
        agent_config = request_data.get("agent_config")
        unique_call_key = request_data.get("unique_call_key")

        if not to_phone:
            return JSONResponse(status_code=400, content={"success": False, "error": "to_phone is required"})

        http_scheme = "https" if os.getenv("PLIVO_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
        host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
        answer_url = os.getenv("PLIVO_ANSWER_URL", f"{http_scheme}://{host}/plivo/answer")

        result = await trigger_plivo_outbound_call(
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
                    "provider": "plivo_websocket",
                    "provider_id": PLIVO_PROVIDER_ID,
                    "request_uuid": result.get("request_uuid"),
                    "call_key": result.get("call_key"),
                    "message": result.get("message"),
                },
            )
        return JSONResponse(
            status_code=500,
            content={"success": False, "provider": "plivo_websocket", "error": result.get("error")},
        )
