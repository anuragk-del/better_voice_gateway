"""Plivo answer XML: optional session <Record> + <Stream> to websocket."""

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


def _recording_callback_url() -> str:
    for key in (
        "PLIVO_RECORDING_CALLBACK_URL",
        "PLIVO_STREAM_STATUS_CALLBACK_URL",
        "PLIVO_STATUS_CALLBACK_URL",
    ):
        v = os.getenv(key, "").strip()
        if v:
            return v
    return ""


def _record_session_enabled() -> bool:
    raw = os.getenv("PLIVO_RECORD_SESSION", "true").strip().lower()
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


def build_plivo_stream_xml(ws_url: str, status_callback_url: str = "") -> str:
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
