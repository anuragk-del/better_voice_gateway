"""Vobiz answer XML: optional session <Record> + <Stream> to websocket."""

import os
from typing import Optional


def xml_escape(value: Optional[str]) -> str:
    if value is None:
        return ""
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _default_hangup_url() -> str:
    """Derive http(s)://{SERVER_IP}/vobiz/hangup from env when explicit URL unset."""
    host = os.getenv("SERVER_IP", "").strip()
    if not host:
        return ""
    scheme = "https" if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes") else "http"
    return f"{scheme}://{host}/vobiz/hangup"


def _recording_callback_url() -> str:
    for key in (
        "VOBIZ_RECORDING_CALLBACK_URL",
        "VOBIZ_STREAM_STATUS_CALLBACK_URL",
        "VOBIZ_STATUS_CALLBACK_URL",
    ):
        v = os.getenv(key, "").strip()
        if v:
            return v
    return _default_hangup_url()


def _record_session_enabled() -> bool:
    raw = os.getenv("VOBIZ_RECORD_SESSION", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _record_prefix_xml() -> str:
    if not _record_session_enabled():
        return ""
    url = _recording_callback_url()
    if not url:
        return ""
    esc = xml_escape(url)
    return (
        f'<Record recordSession="true" callbackUrl="{esc}" callbackMethod="POST" '
        'fileFormat="mp3" recordChannelType="mono" redirect="false"/>'
    )


def build_vobiz_transfer_xml(destination_number: str, caller_id: str = "") -> str:
    """Build the XML returned to Vobiz's aleg_url to transfer a call to a number."""
    dial_attrs = ""
    if caller_id:
        dial_attrs = f' callerId="{xml_escape(caller_id)}"'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f"<Dial{dial_attrs}><Number>{xml_escape(destination_number)}</Number></Dial>"
        "</Response>"
    )


def build_vobiz_stream_xml(ws_url: str, status_callback_url: str = "") -> str:
    attrs = ""
    if status_callback_url:
        attrs = (
            f' statusCallbackUrl="{xml_escape(status_callback_url)}"'
            ' statusCallbackMethod="POST"'
        )
    record = _record_prefix_xml()
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f"{record}"
        f'<Stream keepCallAlive="true" bidirectional="true" '
        f'contentType="audio/x-mulaw;rate=8000"{attrs}>{xml_escape(ws_url)}</Stream>'
        "</Response>"
    )
