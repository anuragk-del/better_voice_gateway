"""Vobiz HTTP webhook for end-of-call details.

Receives three callbacks per call (all pointing to the same endpoint by default):
  - Event=Hangup       — per-call hangup_url; carries CallStatus, Duration, HangupCause
  - Event=RecordStop   — Record element callbackUrl; carries RecordUrl (mp3)
  - Event=DroppedStream — Stream element statusCallbackUrl; carries stream errors

For unanswered calls (busy / no-answer / failed) the WebSocket never opens, so no
CallLogger exists in memory and no MongoDB call record was created. In that case
we bootstrap both from the pending-call registry (populated at trigger time) and
force-send the final log so the call still gets logged downstream.
"""

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, unquote_plus

from fastapi import Request
from fastapi.responses import JSONResponse
from loguru import logger


def _normalize_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    payload = data.copy()

    call_id = (
        payload.get("CallUUID")
        or payload.get("call_uuid")
        or payload.get("callId")
        or payload.get("call_id")
    )
    if call_id:
        payload["CallUUID"] = call_id

    recording_url = (
        payload.get("RecordingUrl")
        or payload.get("recording_url")
        or payload.get("RecordUrl")
        or payload.get("record_url")
        or payload.get("RecordingURL")
        or payload.get("RecordFile")
    )
    if recording_url:
        payload["RecordingUrl"] = recording_url
        payload["recfile"] = recording_url

    duration = (
        payload.get("Duration")
        or payload.get("duration")
        or payload.get("BillDuration")
        or payload.get("bill_duration")
    )
    if duration not in (None, ""):
        payload["Duration"] = duration
        try:
            payload["billsec"] = int(float(str(duration)))
        except Exception:
            pass

    status = (
        payload.get("Status")
        or payload.get("status")
        or payload.get("CallStatus")
        or payload.get("call_status")
        or ""
    )
    status_l = str(status).strip().lower()
    if status_l:
        payload["CallStatus"] = status
        # Per product spec: completed = ANSWER (user/agent-ended is decided downstream
        # by the bot/call_logger); everything else maps to NOANSWER.
        if status_l in ("completed", "answered", "answer"):
            payload["disposition"] = "ANSWER"
        elif status_l == "in-progress":
            # Mid-call event (e.g., RecordStop). Don't classify yet.
            payload["disposition"] = "IN-PROGRESS"
        else:
            payload["disposition"] = "NOANSWER"

    end_time = payload.get("EndTime") or payload.get("end_time") or payload.get("EventTime")
    if end_time:
        payload["end_time"] = end_time

    payload["_provider"] = "vobiz"
    return payload


def _parse_urlencoded_body(raw_text: str) -> Dict[str, Any]:
    parsed = parse_qs(raw_text, keep_blank_values=True)
    return {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in parsed.items()}


async def _parse_request_payload(request: Request) -> Dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        body_json = await request.json()
        if isinstance(body_json, dict):
            return body_json
        return {"_json": body_json}

    if "application/x-www-form-urlencoded" in content_type:
        body = await request.body()
        raw_text = body.decode("utf-8", errors="ignore") if body else ""
        data = _parse_urlencoded_body(raw_text)
        for k in list(data.keys()):
            if isinstance(data[k], str) and "%" in data[k]:
                try:
                    data[k] = unquote_plus(data[k])
                except Exception:
                    pass
        return data

    if "multipart/form-data" in content_type:
        try:
            form_data = await request.form()
            return dict(form_data)
        except Exception as exc:
            logger.warning(f"Vobiz webhook multipart parse failed: {exc}")
            body = await request.body()
            return {"_raw": body.decode("utf-8", errors="ignore") if body else ""}

    body = await request.body()
    if not body:
        return {}
    raw_text = body.decode("utf-8", errors="ignore")
    try:
        obj = json.loads(raw_text)
        if isinstance(obj, dict):
            return obj
        return {"_json": obj, "_raw": raw_text}
    except Exception:
        return {"_raw": raw_text}


async def _find_pending_call_by_uuid(call_uuid: str) -> Optional[Dict[str, Any]]:
    """Find pending call by request_uuid (== Vobiz CallUUID) without popping."""
    from agents.telephony.vobiz.outbound import _pending_calls, _pending_calls_lock

    async with _pending_calls_lock:
        for pending in _pending_calls.values():
            if pending.get("request_uuid") == call_uuid:
                return pending
    return None


async def _pop_pending_call_by_uuid(call_uuid: str) -> Optional[Dict[str, Any]]:
    """Remove and return pending call by request_uuid."""
    from agents.telephony.vobiz.outbound import _pending_calls, _pending_calls_lock

    async with _pending_calls_lock:
        for key, pending in list(_pending_calls.items()):
            if pending.get("request_uuid") == call_uuid:
                return _pending_calls.pop(key, None)
    return None


async def _bootstrap_unanswered_call(
    call_uuid: str, data: Dict[str, Any]
) -> Optional[Any]:
    """For unanswered calls: create a MongoDB call record AND a CallLogger
    from the trigger-time pending data so we can persist the webhook and
    send the final log. Returns the CallLogger if bootstrap succeeded."""
    pending = await _find_pending_call_by_uuid(call_uuid)
    if not pending:
        return None

    full_agent_config = pending.get("full_agent_config")
    if not isinstance(full_agent_config, dict):
        return None

    from_phone = pending.get("from_phone", "")
    to_phone = pending.get("to_phone", "")

    # 1) Ensure MongoDB call record exists so store_telephony_webhook can find it
    try:
        from agents.services.call_details import create_initial_call_record

        await create_initial_call_record(
            call_id=call_uuid,
            agent_config=full_agent_config,
            call_info={
                "from_phone": from_phone,
                "to_phone": to_phone,
                "provider": 12,
                "status": "initiated",
            },
        )
    except Exception as e:
        logger.warning(f"Vobiz bootstrap: create_initial_call_record failed: {e}")

    # 2) Create a CallLogger using the full agent config so the final-log payload
    #    is properly populated (agent_id, metadata.call_id, prompt, etc.).
    try:
        from services.call_logger import CallLogger

        metadata_call_id = None
        call_data = full_agent_config.get("callData", {})
        if isinstance(call_data, dict):
            metadata = call_data.get("metadata", {})
            if isinstance(metadata, dict) and metadata.get("call_id"):
                metadata_call_id = str(metadata["call_id"])

        try:
            call_logger = CallLogger.from_agent_config(
                agent_config=full_agent_config,
                call_id=metadata_call_id or call_uuid,
            )
        except Exception:
            # Fallback to plain constructor if from_agent_config fails.
            call_logger = CallLogger(
                call_id=metadata_call_id or call_uuid,
                from_number=from_phone,
                to_number=to_phone,
                stream_id=call_uuid,
                assistant_id="unleashx-agent",
                organization_id="unleashx",
                agent_config=full_agent_config,
            )

        if metadata_call_id:
            call_logger.metadata_call_id = metadata_call_id
            call_logger.call_id = metadata_call_id
        call_logger.internal_call_id = call_uuid
        call_logger.stream_id = call_uuid
        if not getattr(call_logger, "from_number", "") and from_phone:
            call_logger.from_number = from_phone
        if not getattr(call_logger, "to_number", "") and to_phone:
            call_logger.to_number = to_phone

        return call_logger
    except Exception as e:
        logger.warning(f"Vobiz bootstrap: CallLogger creation failed: {e}")
        return None


# --- Deferred final-log orchestration -----------------------------------------
# We want the final-log webhook to carry the recording URL. Vobiz only sends
# the recording (via RecordStop) ~30s AFTER the call ends, so the bot's natural
# send_final_log (which fires the moment the pipeline shuts down) would go out
# without it. We therefore:
#   1) Block the natural send by setting _log_sent=True on the call_logger as
#      soon as it appears in the registry (mark_vobiz_call_for_deferred_send).
#   2) On Hangup webhook arrival, schedule _vobiz_send_after_recording() which
#      waits for the recording-ready event (or a timeout), unblocks the logger,
#      and triggers send_final_log.
#   3) _process_vobiz_recording_async() sets the event once reupload finishes.

_VOBIZ_RECORDING_READY_TIMEOUT = float(os.getenv("VOBIZ_RECORDING_WAIT_SECONDS", "60"))

_vobiz_recording_events: Dict[str, asyncio.Event] = {}
_vobiz_recording_events_lock = asyncio.Lock()


async def _get_or_create_recording_event(call_uuid: str) -> asyncio.Event:
    async with _vobiz_recording_events_lock:
        ev = _vobiz_recording_events.get(call_uuid)
        if ev is None:
            ev = asyncio.Event()
            _vobiz_recording_events[call_uuid] = ev
        return ev


async def _cleanup_recording_event(call_uuid: str) -> None:
    async with _vobiz_recording_events_lock:
        _vobiz_recording_events.pop(call_uuid, None)


async def mark_vobiz_call_for_deferred_send(call_id: str, max_wait: float = 5.0) -> None:
    """Block the bot's natural send_final_log so our Hangup webhook handler can
    trigger it later (after the recording webhook + reupload complete). Polls
    the registry briefly because the CallLogger is created inside run_bot()."""
    from services.call_logger import get_call_logger_by_id

    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        cl = get_call_logger_by_id(call_id)
        if cl is not None:
            try:
                cl._log_sent = True
                cl._vobiz_pending_send = True
            except Exception:
                pass
            logger.info(
                f"Vobiz: deferring send_final_log for call={call_id} "
                f"(will trigger after recording is ready or {_VOBIZ_RECORDING_READY_TIMEOUT}s timeout)"
            )
            return
        await asyncio.sleep(0.1)
    logger.warning(
        f"Vobiz: could not find call_logger for call={call_id} within {max_wait}s; "
        f"natural send_final_log will fire as usual"
    )


async def _vobiz_send_after_recording(
    call_uuid: str,
    bootstrapped: bool,
    disposition: Optional[str],
    timeout: float = _VOBIZ_RECORDING_READY_TIMEOUT,
) -> None:
    """Wait until the recording reupload completes (or timeout), then unblock
    and send the final log so the recording URL is included in the payload."""
    event = await _get_or_create_recording_event(call_uuid)
    try:
        await asyncio.wait_for(event.wait(), timeout=timeout)
        logger.info(
            f"Vobiz: recording ready for call={call_uuid}, triggering send_final_log"
        )
    except asyncio.TimeoutError:
        logger.warning(
            f"Vobiz: recording-ready timeout ({timeout}s) for call={call_uuid}; "
            f"sending final log without recording URL"
        )

    from services.call_logger import get_call_logger_by_id

    cl = get_call_logger_by_id(call_uuid)
    if cl is None:
        logger.warning(
            f"Vobiz: call_logger missing for call={call_uuid} at deferred-send time; "
            f"final log not sent"
        )
        await _cleanup_recording_event(call_uuid)
        return

    try:
        cl._log_sent = False
        cl._vobiz_pending_send = False
    except Exception:
        pass

    force = bool(bootstrapped) or disposition == "NOANSWER"
    try:
        await cl.send_final_log(force=force)
        logger.info(
            f"Vobiz: final log sent for call={call_uuid} "
            f"(force={force}, bootstrapped={bootstrapped})"
        )
    except Exception as e:
        logger.exception(f"Vobiz: send_final_log failed for call={call_uuid}: {e}")

    await _cleanup_recording_event(call_uuid)


async def _download_and_reupload_vobiz_recording(
    vobiz_url: str,
    call_id: str,
    auth_id: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> Optional[str]:
    """Download a Vobiz-hosted mp3 (which requires X-Auth headers) and re-upload
    it to our own S3 bucket under ``recordings/vobiz/`` so it's directly
    accessible without Vobiz credentials. Returns the new public URL, or
    ``None`` if any step fails (caller should fall back to the original URL).

    Credential precedence: explicit args → ``VOBIZ_AUTH_ID``/``VOBIZ_AUTH_TOKEN`` env.
    The caller is expected to resolve agent-config-based creds (via
    ``_resolve_vobiz_creds_for_call``) before invoking this.

    Uses the same S3 env vars as the audiosocket recording service:
    ``S3_BUCKET``, ``S3_ACCESS_KEY``, ``S3_SECRET``, ``AWS_REGION``, and the
    optional ``REC_CLOUDFRONT`` for a CDN-fronted URL.
    """
    if not vobiz_url:
        return None

    auth_id = auth_id or os.getenv("VOBIZ_AUTH_ID", "")
    auth_token = auth_token or os.getenv("VOBIZ_AUTH_TOKEN", "")
    if not auth_id or not auth_token:
        logger.warning(
            "Vobiz recording reupload: no auth credentials available "
            "(checked agent config + VOBIZ_AUTH_ID/VOBIZ_AUTH_TOKEN env)"
        )
        return None

    aws_access_key_id = os.getenv("S3_ACCESS_KEY")
    aws_secret_access_key = os.getenv("S3_SECRET")
    region_name = os.getenv("AWS_REGION")
    bucket = os.getenv("S3_BUCKET")
    if not all([aws_access_key_id, aws_secret_access_key, region_name, bucket]):
        logger.warning(
            "Vobiz recording reupload: missing S3 credentials "
            "(S3_ACCESS_KEY/S3_SECRET/AWS_REGION/S3_BUCKET); "
            "keeping original Vobiz URL"
        )
        return None

    try:
        import httpx
    except ImportError:
        logger.warning("Vobiz recording reupload: httpx not available")
        return None

    headers = {"X-Auth-ID": auth_id, "X-Auth-Token": auth_token}
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.get(vobiz_url, headers=headers)
        if resp.status_code != 200:
            logger.warning(
                f"Vobiz recording download failed: HTTP {resp.status_code} for {vobiz_url}"
            )
            return None
        audio_bytes = resp.content
        if not audio_bytes:
            logger.warning(f"Vobiz recording download returned empty body for {vobiz_url}")
            return None
    except Exception as e:
        logger.error(f"Vobiz recording download error for {vobiz_url}: {e}")
        return None

    safe_call_id = call_id or f"unknown_{int(time.time())}"
    s3_key = f"recordings/vobiz/{safe_call_id}_{int(time.time())}.mp3"

    def _do_upload() -> None:
        import boto3

        s3 = boto3.client(
            "s3",
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name,
        )
        s3.put_object(
            Bucket=bucket,
            Key=s3_key,
            Body=audio_bytes,
            ContentType="audio/mpeg",
        )

    try:
        await asyncio.to_thread(_do_upload)
    except Exception as e:
        logger.error(f"Vobiz recording S3 upload error for key {s3_key}: {e}")
        return None

    cloudfront_url = (os.getenv("REC_CLOUDFRONT") or "").rstrip("/")
    if cloudfront_url:
        public_url = f"{cloudfront_url}/{s3_key}"
    else:
        public_url = f"https://{bucket}.s3.{region_name}.amazonaws.com/{s3_key}"

    logger.info(
        f"✅ Vobiz recording reuploaded: {public_url} (size={len(audio_bytes)} bytes)"
    )
    return public_url


async def _resolve_vobiz_creds_for_call(call_uuid: str) -> tuple[str, str]:
    """Best-effort lookup of (auth_id, auth_token) for the Vobiz call, in order:
      1) live CallLogger.agent_config in the in-process registry
      2) pending-call registry (for not-yet-connected/unanswered calls)
      3) Mongo call record's stored ``full_agent_config``
    Returns ("", "") if nothing matched — the downloader will then fall back
    to ``VOBIZ_AUTH_ID``/``VOBIZ_AUTH_TOKEN`` env vars.
    """
    from agents.telephony.vobiz.credentials import extract_vobiz_creds_from_config

    # 1) Live CallLogger
    try:
        from services.call_logger import get_call_logger_by_id

        cl = get_call_logger_by_id(call_uuid)
        if cl is not None:
            agent_cfg = getattr(cl, "agent_config", None)
            if isinstance(agent_cfg, dict):
                a, t = extract_vobiz_creds_from_config(agent_cfg, None)
                if a and t:
                    return a, t
    except Exception as e:
        logger.debug(f"Vobiz creds: call_logger lookup failed: {e}")

    # 2) Pending-call registry (Vobiz UUID == request_uuid stored at trigger time)
    try:
        pending = await _find_pending_call_by_uuid(call_uuid)
        if isinstance(pending, dict):
            a = pending.get("auth_id", "") or ""
            t = pending.get("auth_token", "") or ""
            if a and t:
                return a, t
            full_cfg = pending.get("full_agent_config")
            if isinstance(full_cfg, dict):
                a, t = extract_vobiz_creds_from_config(full_cfg, None)
                if a and t:
                    return a, t
    except Exception as e:
        logger.debug(f"Vobiz creds: pending-call lookup failed: {e}")

    # 3) Mongo call record
    try:
        from agents.services.call_details import get_call_by_id

        record = await get_call_by_id(call_uuid)
        if isinstance(record, dict):
            full_cfg = record.get("full_agent_config")
            if isinstance(full_cfg, dict):
                a, t = extract_vobiz_creds_from_config(full_cfg, None)
                if a and t:
                    return a, t
    except Exception as e:
        logger.debug(f"Vobiz creds: Mongo lookup failed: {e}")

    return "", ""


async def _process_vobiz_recording_async(
    vobiz_url: str,
    mongo_call_id: str,
    call_uuid: str,
) -> None:
    """Download → reupload the Vobiz recording, then update Mongo + the live
    CallLogger (if still in the registry) with the new public URL. Falls back
    to the original Vobiz URL if reupload fails so we never lose the link."""
    auth_id, auth_token = await _resolve_vobiz_creds_for_call(call_uuid)
    if auth_id and auth_token:
        logger.info(
            f"Vobiz recording reupload: using per-call creds from agent config "
            f"(auth_id={auth_id[:6]}***) for call={call_uuid}"
        )

    try:
        public_url = await _download_and_reupload_vobiz_recording(
            vobiz_url,
            mongo_call_id or call_uuid,
            auth_id=auth_id or None,
            auth_token=auth_token or None,
        )
    except Exception as e:
        logger.exception(f"Vobiz recording pipeline error: {e}")
        public_url = None
    final_url = public_url or vobiz_url

    if mongo_call_id:
        try:
            from agents.services.call_details import update_recording_info

            await update_recording_info(
                mongo_call_id,
                recording=True,
                recording_url=final_url,
                recording_urls={
                    "vobiz_recording": final_url,
                    "vobiz_original": vobiz_url,
                },
            )
        except Exception as rec_err:
            logger.debug(f"Vobiz update_recording_info: {rec_err}")

    try:
        from services.call_logger import get_call_logger_by_id

        cl = get_call_logger_by_id(call_uuid)
        if cl is not None:
            try:
                cl.set_san_recording_url(final_url)
            except Exception:
                pass
            try:
                cl.recording_urls["vobiz_recording"] = final_url
            except Exception:
                pass
            try:
                cl.recording_url = final_url
            except Exception:
                pass
    except Exception as cl_err:
        logger.debug(f"Vobiz call_logger recording update: {cl_err}")

    # Signal anyone waiting on the recording-ready event so the deferred
    # send_final_log can fire with the recording URL attached.
    try:
        event = await _get_or_create_recording_event(call_uuid)
        event.set()
    except Exception as ev_err:
        logger.debug(f"Vobiz recording-ready signal: {ev_err}")


async def handle_vobiz_webhook(request: Request) -> JSONResponse:
    try:
        data = _normalize_payload(await _parse_request_payload(request))

        call_id = data.get("CallUUID")
        event = (data.get("Event") or "").strip()
        call_status = data.get("CallStatus")
        disposition = data.get("disposition")
        recording_url = data.get("RecordingUrl")
        duration_value = data.get("Duration")

        hangup_cause = data.get("HangupCause") or data.get("hangup_cause") or ""
        hangup_cause_name = data.get("HangupCauseName") or data.get("hangup_cause_name") or ""
        hangup_source = data.get("HangupSource") or data.get("hangup_source") or ""
        logger.info(
            f"Vobiz webhook: event={event} call={call_id} status={call_status} "
            f"disposition={disposition} duration={duration_value} "
            f"recording_url={recording_url or 'None'} "
            f"hangup_cause={hangup_cause!r} hangup_cause_name={hangup_cause_name!r} "
            f"hangup_source={hangup_source!r}"
        )

        if not call_id:
            return JSONResponse({"error": False, "code": 200, "data": {"success": True}})

        from agents.services.call_details import store_telephony_webhook
        from services.call_logger import get_call_logger_by_id

        call_record_from_db = await store_telephony_webhook(call_id, data)
        call_logger = get_call_logger_by_id(call_id)
        bootstrapped = False

        # Bootstrap path: only for the Hangup event of an unanswered call where
        # neither a DB record nor a CallLogger exists. We pop the pending entry
        # so memory doesn't leak.
        is_hangup = event.lower() == "hangup"
        if is_hangup and not call_record_from_db and call_logger is None:
            call_logger = await _bootstrap_unanswered_call(call_id, data)
            if call_logger is not None:
                bootstrapped = True
                await _pop_pending_call_by_uuid(call_id)
                # Re-store the webhook now that the call record exists.
                call_record_from_db = await store_telephony_webhook(call_id, data)
                logger.info(
                    f"Vobiz webhook: bootstrapped unanswered call {call_id} "
                    f"(disposition={disposition})"
                )

        if not call_record_from_db:
            logger.warning(f"Vobiz webhook: no DB row for CallUUID={call_id}")
            return JSONResponse({"error": False, "code": 200, "data": {"success": True}})

        mongo_call_id = call_record_from_db.get("call_id")

        # Recording (RecordStop event): download from Vobiz (needs auth), reupload
        # to our S3 under recordings/vobiz/, then update Mongo + call_logger with
        # the public URL. The task also handles fallback to the original URL on
        # failure, so we never lose the recording reference.
        if recording_url:
            asyncio.create_task(
                _process_vobiz_recording_async(
                    vobiz_url=recording_url,
                    mongo_call_id=mongo_call_id or "",
                    call_uuid=call_id,
                )
            )

        # Update duration in Mongo (Hangup event, when > 0)
        if mongo_call_id and duration_value not in (None, ""):
            try:
                from agents.services.call_details import update_duration

                duration_seconds = int(float(str(duration_value)))
                if duration_seconds > 0:
                    asyncio.create_task(update_duration(mongo_call_id, duration_seconds))
            except Exception as dur_err:
                logger.debug(f"Vobiz update_duration: {dur_err}")

        if not call_logger:
            return JSONResponse({"error": False, "code": 200, "data": {"success": True}})

        try:
            call_logger.add_telephony_webhook(data)

            # Recording URL on the call_logger is set asynchronously by
            # _process_vobiz_recording_async() (above) once the download +
            # reupload completes — don't set the raw Vobiz URL here.

            # On Hangup: set end_time + disposition (only override for unanswered),
            # then trigger send_final_log. For bootstrapped/unanswered calls we
            # force=True since there's no bot pipeline to do it.
            if is_hangup:
                call_logger.ensure_end_time("vobiz_webhook")
                call_logger.mark_call_ended_via_san_stop()

                # For unanswered (NOANSWER): set status explicitly; for ANSWER the
                # bot/call_logger has already determined user-ended vs agent-ended,
                # so don't overwrite.
                if disposition == "NOANSWER":
                    try:
                        call_logger.set_status_from_disposition("NOANSWER")
                    except Exception as ds_err:
                        logger.debug(f"Vobiz set_status_from_disposition: {ds_err}")
                    try:
                        if duration_value not in (None, ""):
                            call_logger.provider_billsec = int(float(str(duration_value)))
                    except Exception:
                        pass
                    if not call_logger.end_time:
                        call_logger.end_time = datetime.now(timezone.utc)

                # For ANSWER calls we deferred the natural send so the recording
                # URL can be attached. Schedule a task that waits for the
                # recording reupload to complete (or times out) then sends.
                # For NOANSWER/bootstrapped calls there's no recording — fire
                # immediately so the receiver gets the call-end log without delay.
                pending = bool(getattr(call_logger, "_vobiz_pending_send", False))
                already_sent = bool(getattr(call_logger, "_log_sent", False))

                if disposition == "NOANSWER" or bootstrapped or not pending:
                    if not already_sent or pending:
                        try:
                            call_logger._log_sent = False
                        except Exception:
                            pass
                        force = bootstrapped or disposition == "NOANSWER"
                        asyncio.create_task(call_logger.send_final_log(force=force))
                        logger.info(
                            f"Vobiz webhook: triggered send_final_log "
                            f"(force={force}, bootstrapped={bootstrapped}, "
                            f"reason={'NOANSWER' if disposition == 'NOANSWER' else 'no-defer-marker'}) "
                            f"for call={call_id}"
                        )
                else:
                    asyncio.create_task(
                        _vobiz_send_after_recording(
                            call_uuid=call_id,
                            bootstrapped=bootstrapped,
                            disposition=disposition,
                        )
                    )
                    logger.info(
                        f"Vobiz webhook: scheduled deferred send_final_log for call={call_id} "
                        f"(waiting up to {_VOBIZ_RECORDING_READY_TIMEOUT}s for recording)"
                    )
        except Exception as log_err:
            logger.warning(f"Vobiz webhook call_logger: {log_err}")

    except Exception as exc:
        logger.exception(f"Vobiz webhook error: {exc}")
    return JSONResponse({"error": False, "code": 200, "data": {"success": True}})
