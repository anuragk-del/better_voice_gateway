"""Plivo inbound voice webhook: return XML that starts Stream to our websocket."""

import os
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import Request
from fastapi.responses import Response
from loguru import logger

from agents.telephony.plivo.xml import build_plivo_stream_xml


def _append_ws_numbers(ws_url: str, from_number: str, to_number: str) -> str:
    """Attach inbound numbers to websocket URL so downstream can create call logger."""
    split = urlsplit(ws_url)
    query = dict(parse_qsl(split.query, keep_blank_values=True))
    if from_number:
        query["from"] = from_number
        query["from_phone"] = from_number
    if to_number:
        query["to"] = to_number
        query["to_phone"] = to_number
    return urlunsplit((split.scheme, split.netloc, split.path, urlencode(query), split.fragment))


async def handle_plivo_inbound_voice_webhook(request: Request, ws_url: str) -> Response:
    form_data = await request.form()
    payload = dict(form_data)
    from_number = payload.get("From", "")
    to_number = payload.get("To", "")
    logger.info(
        f"Plivo inbound voice: CallUUID={payload.get('CallUUID', '')} "
        f"From={from_number} To={to_number}"
    )

    status_cb = os.getenv("PLIVO_STREAM_STATUS_CALLBACK_URL", "") or os.getenv(
        "PLIVO_STATUS_CALLBACK_URL", ""
    )
    ws_url_with_numbers = _append_ws_numbers(ws_url, from_number, to_number)
    xml = build_plivo_stream_xml(ws_url_with_numbers, status_callback_url=status_cb)
    return Response(content=xml, media_type="application/xml")
