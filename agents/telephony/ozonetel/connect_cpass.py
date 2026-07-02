"""Ozonetel CPaaS telephony integration (provider 9)."""

import os
import json
from typing import Optional, Dict, Any
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loguru import logger

from agents.utils.http_client_pool import HTTPClientPool


OZONETEL_CPAAS_API_KEY = os.getenv("OZONETEL_API_KEY", "KK1d44928b1a0c9288a6f8dfc5550e90c7")
OZONETEL_CPAAS_API_URL = os.getenv(
    "OZONETEL_CPAAS_API_URL",
    "http://in1-cpaas.ozonetel.com/outbound/outbound.php",
)
OZONETEL_CPAAS_OUTBOUND_VERSION = os.getenv("OZONETEL_CPAAS_OUTBOUND_VERSION", "2")
OZONETEL_CPAAS_SIP_TRUNK = os.getenv("OZONETEL_CPAAS_SIP_TRUNK", "SIP4")
OZONETEL_CPAAS_DIAL_TIMEOUT = os.getenv("OZONETEL_CPAAS_DIAL_TIMEOUT", "40")
OZONETEL_CPAAS_DIAL_LIMITTIME = os.getenv("OZONETEL_CPAAS_DIAL_LIMITTIME", "10000")
OZONETEL_CPAAS_CALLBACK_URL = os.getenv(
    "OZONETEL_CPAAS_CALLBACK_URL",
    "https://devvoicex.tryunleashx.com/ozonetel/webhook",
)


def _digits_only(value: str) -> str:
    return "".join(filter(str.isdigit, value or ""))


def _normalize_to_phone(phone_number: str) -> Optional[str]:
    digits = _digits_only(phone_number)
    if len(digits) < 10:
        return None
    # CPaaS expects destination phone in local 10-digit format.
    return digits[-10:]


def _normalize_from_phone(from_number: str) -> Optional[str]:
    digits = _digits_only(from_number)
    if not digits:
        return None
    # Convert to India country-code format for SIP dial target.
    if len(digits) == 10:
        return f"91{digits}"
    if len(digits) >= 12 and digits.startswith("91"):
        return digits[:12]
    if len(digits) > 10:
        return digits[-12:]
    return None


def _parse_xml_response(xml_payload: str) -> Dict[str, Any]:
    try:
        root = ET.fromstring(xml_payload)
        status = (root.findtext("status") or "").strip().lower()
        message = (root.findtext("message") or "").strip()
        return {"status": status, "message": message}
    except ET.ParseError:
        return {"status": "", "message": "", "raw": xml_payload}


async def trigger_ozonetel_cpaas_call(
    to_number: str,
    from_number: str,
) -> Dict[str, Any]:
    """Trigger outbound call via Ozonetel CPaaS API.

    Uses message from XML response as unique call_session_id.
    """
    if not OZONETEL_CPAAS_API_KEY:
        error_msg = "OZONETEL_CPAAS_API_KEY not configured"
        logger.error(f"❌ {error_msg}")
        return {"success": False, "error": error_msg}

    to_phone = _normalize_to_phone(to_number)
    if not to_phone:
        error_msg = f"Invalid to_number: {to_number}"
        logger.error(f"❌ {error_msg}")
        return {"success": False, "error": error_msg}

    normalized_from = _normalize_from_phone(from_number)
    if not normalized_from:
        error_msg = f"Invalid from_number: {from_number}"
        logger.error(f"❌ {error_msg}")
        return {"success": False, "error": error_msg}

    dial_target = f"+{normalized_from}@{OZONETEL_CPAAS_SIP_TRUNK}"
    extra_data_xml = (
        f'<response><dial record="true" is_sip="true" limittime="{OZONETEL_CPAAS_DIAL_LIMITTIME}" '
        f'timeout="{OZONETEL_CPAAS_DIAL_TIMEOUT}" answer_on_connect="true" '
        f'promptToCalledNumber="no">{dial_target}</dial></response>'
    )

    query_params = {
        "api_key": OZONETEL_CPAAS_API_KEY,
        "phone_no": to_phone,
        "caller_id": normalized_from,
        "outbound_version": OZONETEL_CPAAS_OUTBOUND_VERSION,
        "extra_data": extra_data_xml,
        "callback_url": OZONETEL_CPAAS_CALLBACK_URL,
    }
    request_url = f"{OZONETEL_CPAAS_API_URL}?{urlencode(query_params)}"
    logger.info(f"🚀 Triggering Ozonetel CPaaS call to {to_phone}")
    logger.debug(f"📦 Ozonetel CPaaS URL: {request_url}")

    try:
        http_pool = await HTTPClientPool.get_instance()
        session = http_pool.get_aiohttp_session()

        async with session.get(request_url, timeout=30.0) as response:
            response_text = await response.text()
            parsed = _parse_xml_response(response_text)
            # Parsed Ozonetel CPaaS response can be multi-KB. During batch
            # triggers (10+ concurrent calls) this floods the host log
            # pipeline and back-pressures other containers. Gate behind
            # the standard env flag; emit summary with key fields by default.
            if os.getenv("LOG_FULL_AGENT_PAYLOAD", "false").strip().lower() in ("1", "true", "yes"):
                logger.info(f"📬 Ozonetel CPaaS response: {json.dumps(parsed)}")
            else:
                _keys = list(parsed.keys()) if isinstance(parsed, dict) else []
                logger.info(
                    f"📬 Ozonetel CPaaS response: status_code={response.status} "
                    f"keys={_keys} (set LOG_FULL_AGENT_PAYLOAD=true to dump full response)"
                )

            if response.status != 200:
                error_msg = f"Ozonetel CPaaS returned status {response.status}: {response_text}"
                logger.error(f"❌ {error_msg}")
                return {"success": False, "error": error_msg, "status_code": response.status}

            if parsed.get("status") != "queued":
                error_msg = parsed.get("message") or "Call was not queued"
                logger.error(f"❌ Ozonetel CPaaS queue failed: {error_msg}")
                return {"success": False, "error": error_msg, "response": parsed}

            call_session_id = parsed.get("message")
            if not call_session_id:
                return {"success": False, "error": "CPaaS response missing message (session id)", "response": parsed}

            return {
                "success": True,
                "response": parsed,
                "call_session_id": call_session_id,
            }
    except Exception as e:
        error_msg = f"Error calling Ozonetel CPaaS API: {str(e)}"
        logger.error(f"❌ {error_msg}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "error": error_msg}


async def handle_provider_9_call(request_data: dict) -> Dict[str, Any]:
    """Handle provider 9 call trigger through Ozonetel CPaaS."""
    full_agent_config = request_data.get("full_agent_config")
    agent_config = request_data.get("agent_config")

    to_number = request_data.get("to_phone") or request_data.get("phone_number")
    from_number = request_data.get("from_phone")

    if full_agent_config and "callData" in full_agent_config:
        to_number = (
            to_number
            or full_agent_config["callData"].get("to_phone")
            or full_agent_config["callData"].get("phone_number")
        )
        from_number = from_number or full_agent_config["callData"].get("from_phone")

    if agent_config and "callData" in agent_config:
        to_number = (
            to_number
            or agent_config["callData"].get("to_phone")
            or agent_config["callData"].get("phone_number")
        )
        from_number = from_number or agent_config["callData"].get("from_phone")

    if not to_number:
        error_msg = "to_number not found in request or agent config"
        await _send_cpaas_failure_log(
            agent_config=full_agent_config,
            error_reason=error_msg,
            from_phone=from_number or "",
            to_phone=to_number or "",
        )
        return {"success": False, "error": error_msg}
    if not from_number:
        error_msg = "from_number not found in request or agent config"
        await _send_cpaas_failure_log(
            agent_config=full_agent_config,
            error_reason=error_msg,
            from_phone=from_number or "",
            to_phone=to_number,
        )
        return {"success": False, "error": error_msg}

    result = await trigger_ozonetel_cpaas_call(to_number=to_number, from_number=from_number)
    if not result.get("success"):
        await _send_cpaas_failure_log(
            agent_config=full_agent_config,
            error_reason=result.get("error") or "Ozonetel CPaaS call failed",
            from_phone=from_number,
            to_phone=to_number,
        )
    return result


async def _send_cpaas_failure_log(
    *,
    agent_config: Optional[Dict[str, Any]],
    error_reason: str,
    from_phone: str,
    to_phone: str,
    call_id: Optional[str] = None,
) -> None:
    """Best-effort wrapper around ``send_telephony_failure_log`` so a logging
    failure can never break the Ozonetel CPaaS trigger's own error response."""
    try:
        from agents.services.call_logger import send_telephony_failure_log

        await send_telephony_failure_log(
            agent_config=agent_config,
            error_reason=error_reason,
            from_phone=from_phone,
            to_phone=to_phone,
            provider=9,
            call_id=call_id,
        )
    except Exception as log_err:
        logger.warning(f"⚠️ Ozonetel CPaaS failure log dispatch failed: {log_err}")


def setup_ozonetel_cpaas_routes(app: FastAPI):
    """Optional debug endpoint for triggering provider 9 calls directly."""

    @app.post("/ozonetel/trigger-call-cpaas")
    async def ozonetel_trigger_call_cpaas(request_data: dict):
        result = await handle_provider_9_call(request_data)
        status_code = 200 if result.get("success") else result.get("status_code", 500)
        return JSONResponse(status_code=status_code, content=result)

    logger.info("✅ Ozonetel CPaaS routes registered at /ozonetel/trigger-call-cpaas")
