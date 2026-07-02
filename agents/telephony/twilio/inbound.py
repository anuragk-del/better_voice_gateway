"""Twilio WebSocket (Media Streams) inbound call integration.

Provider = 10, direction = inbound.

This module provides:
  - ``fetch_inbound_agent_config``    – fetches agent config from the guest
    API using the DID / caller number (same API as Ozonetel inbound).
  - ``handle_twilio_voice_webhook``   – Twilio Voice URL handler that returns
    TwiML with ``<Connect><Stream>`` for inbound calls.
  - ``start_inbound_call_recording``  – enables recording on the active call
    via the Twilio REST API so a RecordingUrl is available post-call.
"""

import os
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import aiohttp
from fastapi import Request
from fastapi.responses import Response
from loguru import logger

TWILIO_PROVIDER_ID = 10


def resolve_twilio_ws_url(server_ip: str) -> str:
    """Public WebSocket URL Twilio should use for Media Streams.

    Prefer ``TWILIO_MEDIA_STREAM_URL`` (full wss://… URL). For load-balanced /
    multi-container setups, set ``TWILIO_PUBLIC_BASE_URL`` (e.g.
    ``https://voice.example.com``) so TwiML is not built with a single
    container's ``SERVER_IP``.
    """
    explicit = (os.getenv("TWILIO_MEDIA_STREAM_URL") or "").strip()
    if explicit:
        return explicit

    public_base = (os.getenv("TWILIO_PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if public_base:
        if "://" not in public_base:
            public_base = f"https://{public_base}"
        parsed = urlparse(public_base)
        scheme = "wss" if parsed.scheme in ("https", "wss") else "ws"
        netloc = parsed.netloc or public_base.split("://", 1)[-1].split("/")[0]
        return f"{scheme}://{netloc}/twilio-media-stream"

    ws_scheme = "wss" if os.getenv("TWILIO_USE_TLS", "true").lower() in ("true", "1", "yes") else "ws"
    host = server_ip or os.getenv("SERVER_IP", "0.0.0.0")
    return f"{ws_scheme}://{host}/twilio-media-stream"


def resolve_twilio_status_callback_url(ws_url: str) -> str:
    """HTTPS URL for Twilio status / recording webhooks (must hit your LB, not one pod)."""
    explicit = (os.getenv("TWILIO_STATUS_CALLBACK_URL") or "").strip()
    if explicit:
        return explicit

    public_base = (os.getenv("TWILIO_PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if public_base:
        if "://" not in public_base:
            public_base = f"https://{public_base}"
        parsed = urlparse(public_base)
        scheme = "https" if parsed.scheme in ("https", "wss") else "http"
        netloc = parsed.netloc or public_base.split("://", 1)[-1].split("/")[0]
        return f"{scheme}://{netloc}/twilio/call-completion-webhook"

    parsed = urlparse(ws_url)
    scheme = "https" if parsed.scheme in ("wss", "https") else "http"
    return f"{scheme}://{parsed.netloc}/twilio/call-completion-webhook"


async def fetch_inbound_agent_config(
    did_number: str,
    caller_number: str,
    call_sid: str,
) -> Optional[Dict[str, Any]]:
    """Fetch agent configuration for an inbound Twilio call from the guest API.

    Uses the same backend API as Ozonetel inbound
    (``GET /api/guest/agent-deatils-mobile``) and builds a ``full_agent_config``
    structure identical to the outbound path so ``run_bot`` works unchanged.

    Returns ``None`` when the API call fails or the DID is not configured.
    """
    import httpx
    from agents.services.agent_config import (
        replace_template_variables,
        replace_flow_node_variables,
    )

    clean_did = did_number.lstrip("+")
    clean_caller = caller_number.lstrip("+")

    backend_base_url = os.environ.get("BACKEND_BASE_URL", "https://tryunleashx.com")
    guest_api_url = f"{backend_base_url}/api/guest/agent-deatils-mobile"
    params = {"agent_id": clean_did, "incoming_number": clean_caller}

    logger.info(
        f"📞 Twilio inbound: fetching config from {guest_api_url} "
        f"(did={clean_did}, caller={clean_caller})"
    )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(guest_api_url, params=params)

        if response.status_code != 200:
            logger.warning(
                f"📞 Twilio inbound: guest API returned {response.status_code} "
                f"for did={clean_did}"
            )
            return None

        api_response = response.json()
        is_success = (
            api_response.get("error") is False or api_response.get("code") == 200
        )
        if not is_success or not api_response.get("data"):
            logger.warning(f"📞 Twilio inbound: guest API returned no data for did={clean_did}")
            return None

        data = api_response["data"]
        agent_details = data.get("agent_details", {})
        api_call_id = data.get("call_id", "")
        api_metadata = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
        session_id = call_sid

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
                "from_phone": data.get("from_phone", caller_number),
                "to_phone": data.get("to_phone", caller_number),
                "call_session_id": session_id,
                "direction": "inbound",
                "provider": TWILIO_PROVIDER_ID,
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
                    "phone_number": data.get("to_phone", caller_number),
                    "voice_infra": api_metadata.get("voice_infra", "unleashx"),
                    "track_id": data.get("track_id", api_metadata.get("track_id", "")),
                    "provider": TWILIO_PROVIDER_ID,
                    "execution_id": api_metadata.get("execution_id", ""),
                    "workflow_id": api_metadata.get("workflow_id", 0),
                    "node_id": api_metadata.get("node_id", 0),
                    "rate_limit": api_metadata.get("rate_limit", 0),
                    "no_of_channels": api_metadata.get("no_of_channels", 0),
                    "encoding": api_metadata.get("encoding", "PCMU"),
                    "packet_size": api_metadata.get("packet_size", 0),
                    "disposition_options": api_metadata.get("disposition_options", []),
                    "voice_agent_token": data.get("voice_agent_token") or api_metadata.get("voice_agent_token"),
                    "did": clean_did,
                    "caller": clean_caller,
                    "callsid": call_sid,
                    "inbound_call": True,
                },
            }
        }

        # Template replacement (same as Ozonetel inbound)
        try:
            metadata_dict = full_agent_config["callData"].get("metadata", {})
            assistant_block = agent_details.get("assistant", {}) if isinstance(agent_details, dict) else {}
            if isinstance(metadata_dict, dict) and isinstance(assistant_block, dict):
                call_id_for_tmpl = metadata_dict.get("call_id", session_id)
                prompt = assistant_block.get("prompt")
                if isinstance(prompt, str) and prompt:
                    assistant_block["prompt"] = replace_template_variables(
                        prompt, metadata_dict, call_id_for_tmpl
                    )
                initial_msg = assistant_block.get("initial_message")
                if isinstance(initial_msg, str) and initial_msg:
                    assistant_block["initial_message"] = replace_template_variables(
                        initial_msg, metadata_dict, call_id_for_tmpl
                    )
                flow_data = assistant_block.get("flow")
                if isinstance(flow_data, dict) and flow_data:
                    assistant_block["flow"] = replace_flow_node_variables(
                        flow_data, metadata_dict, call_id_for_tmpl
                    )
        except Exception as tmpl_err:
            logger.warning(f"📞 Twilio inbound: template replacement failed: {tmpl_err}")

        logger.info(
            f"📞 Twilio inbound: config resolved for did={clean_did}, "
            f"agent_id={data.get('agent_id')}, call_id={full_agent_config['callData']['metadata']['call_id']}"
        )
        return full_agent_config

    except Exception as exc:
        logger.exception(f"📞 Twilio inbound: failed to fetch config: {exc}")
        return None


async def handle_twilio_voice_webhook(
    request: Request,
    ws_url: str,
) -> Response:
    """Twilio Voice URL handler for inbound calls.

    When Twilio receives an inbound PSTN call on a purchased number, it POSTs
    to this endpoint.  We return TwiML that opens a Media Stream back to our
    WebSocket, passing caller/DID info as ``customParameters`` so the WS
    handler can fetch the right agent config.

    Recording is started via the REST API from the WS handler
    (``start_inbound_call_recording``) once the stream connects — not via
    TwiML, because ``<Record>`` blocks execution before ``<Connect>``.
    """
    body = await request.body()
    body_str = body.decode("utf-8") if body else ""
    parsed = parse_qs(body_str)
    data = {k: (v[0] if isinstance(v, (list, tuple)) else v) for k, v in parsed.items()}

    call_sid = data.get("CallSid", "")
    caller = data.get("From", "")
    called = data.get("To", "")
    direction = data.get("Direction", "inbound")

    logger.info(
        f"📞 Twilio Voice webhook: CallSid={call_sid}, From={caller}, "
        f"To={called}, Direction={direction}"
    )

    status_callback_url = resolve_twilio_status_callback_url(ws_url)
    logger.info(f"📞 Inbound statusCallback URL: {status_callback_url}")

    # Build <Connect> with statusCallback so Twilio POSTs call lifecycle
    # events (completed, duration, recording URL, etc.) to our webhook.
    connect_attrs = f'action="{status_callback_url}" method="POST"'
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f"<Connect {connect_attrs}>"
        f'<Stream url="{ws_url}">'
        f'<Parameter name="direction" value="inbound"/>'
        f'<Parameter name="callerNumber" value="{caller}"/>'
        f'<Parameter name="calledNumber" value="{called}"/>'
        "</Stream></Connect>"
        "</Response>"
    )

    return Response(content=twiml, media_type="application/xml")


async def start_inbound_call_recording(
    call_sid: str,
    status_callback_url: str = "",
    account_sid: str = "",
    auth_token: str = "",
) -> bool:
    """Start recording on an active inbound Twilio call via the REST API.

    Returns True on success, False on failure (non-fatal — call continues).
    """
    if not account_sid or not auth_token or not call_sid:
        logger.warning(
            f"📹 Skipping inbound recording: "
            f"account_sid={'set' if account_sid else 'MISSING'}, "
            f"auth_token={'set' if auth_token else 'MISSING'}, "
            f"call_sid={call_sid or 'MISSING'}"
        )
        return False

    if not status_callback_url:
        status_callback_url = resolve_twilio_status_callback_url(
            resolve_twilio_ws_url(os.getenv("SERVER_IP", ""))
        )

    endpoint = (
        f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}"
        f"/Calls/{call_sid}/Recordings.json"
    )
    auth = aiohttp.BasicAuth(account_sid, auth_token)
    payload: Dict[str, str] = {
        "RecordingChannels": "2",
        "Trim": "do-not-trim",
    }
    if status_callback_url:
        payload["RecordingStatusCallback"] = status_callback_url
        payload["RecordingStatusCallbackMethod"] = "POST"

    logger.info(
        f"📹 Starting inbound recording for {call_sid} "
        f"(callback={status_callback_url or 'none'})"
    )

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, auth=auth, data=payload) as resp:
                if resp.status in (200, 201):
                    resp_data = await resp.json()
                    rec_sid = resp_data.get("sid", "")
                    logger.info(f"📹 Inbound recording started for {call_sid} (RecordingSid={rec_sid})")
                    return True
                else:
                    text = await resp.text()
                    logger.warning(
                        f"📹 Failed to start inbound recording for {call_sid}: "
                        f"status={resp.status}, body={text[:300]}"
                    )
                    return False
    except Exception as exc:
        logger.warning(f"📹 Error starting inbound recording for {call_sid}: {exc}")
        return False
