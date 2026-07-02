"""Plivo HTTP webhooks (call status, recording URL, duration)."""

import asyncio
import json
from typing import Any, Dict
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
    )
    if recording_url:
        payload["RecordingUrl"] = recording_url
        payload["recfile"] = recording_url

    duration = (
        payload.get("Duration")
        or payload.get("duration")
        or payload.get("BillDuration")
        or payload.get("bill_duration")
        or payload.get("RecordingDuration")
        or payload.get("recording_duration")
    )
    if duration not in (None, ""):
        payload["Duration"] = duration
        try:
            payload["billsec"] = int(float(str(duration)))
        except Exception:
            pass

    status = (
        payload.get("CallStatus")
        or payload.get("call_status")
        or payload.get("Status")
        or payload.get("status")
        or ""
    )
    status_l = str(status).strip().lower()
    if status_l:
        payload["CallStatus"] = status
        if status_l in ("completed", "answered"):
            payload["disposition"] = "ANSWER"
        elif status_l == "busy":
            payload["disposition"] = "BUSY"
        elif status_l in ("no-answer", "noanswer", "failed"):
            payload["disposition"] = "NOANSWER"
        elif status_l in ("canceled", "cancelled"):
            payload["disposition"] = "CANCEL"
        else:
            payload["disposition"] = status_l.upper()

    end_time = payload.get("EndTime") or payload.get("end_time") or payload.get("EventTime")
    if end_time:
        payload["end_time"] = end_time

    payload["_provider"] = "plivo"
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
            logger.warning(f"Plivo webhook multipart parse failed: {exc}")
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


async def _handle_webhook(request: Request) -> JSONResponse:
    try:
        data = _normalize_payload(await _parse_request_payload(request))
        call_id = data.get("CallUUID")
        call_status = data.get("CallStatus")
        recording_url = data.get("RecordingUrl")
        duration_value = data.get("Duration")

        logger.info(
            f"Plivo webhook: call={call_id} status={call_status} "
            f"duration={duration_value} recording={bool(recording_url)}"
        )

        if not call_id:
            return JSONResponse({"error": False, "code": 200, "data": {"success": True}})

        from agents.services.call_details import store_telephony_webhook

        call_record_from_db = await store_telephony_webhook(call_id, data)
        if not call_record_from_db:
            # Multi-container fallback: bootstrap call record from Plivo mapping by CallUUID.
            try:
                from agents.telephony.plivo.outbound import get_plivo_mapping_by_call_uuid
                from agents.services.call_details import create_initial_call_record

                mapping_data = await get_plivo_mapping_by_call_uuid(call_id)
                if mapping_data:
                    bootstrap_cfg = mapping_data.get("full_agent_config") if isinstance(mapping_data, dict) else None
                    if isinstance(bootstrap_cfg, dict):
                        await create_initial_call_record(
                            call_id=call_id,
                            agent_config=bootstrap_cfg,
                            call_info={
                                "from_phone": mapping_data.get("from_phone", ""),
                                "to_phone": mapping_data.get("to_phone", ""),
                                "provider": bootstrap_cfg.get("callData", {}).get("provider", 13),
                                "status": "initiated",
                            },
                        )
                        call_record_from_db = await store_telephony_webhook(call_id, data)
            except Exception as map_err:
                logger.debug(f"Plivo webhook mapping bootstrap skipped: {map_err}")
        if not call_record_from_db:
            logger.warning(f"Plivo webhook: no DB row for CallUUID={call_id}")
            return JSONResponse({"error": False, "code": 200, "data": {"success": True}})

        mongo_call_id = call_record_from_db.get("call_id")

        if mongo_call_id and recording_url:
            try:
                from agents.services.call_details import update_recording_info

                asyncio.create_task(
                    update_recording_info(
                        mongo_call_id,
                        recording=True,
                        recording_url=recording_url,
                        recording_urls={"plivo_recording": recording_url},
                    )
                )
            except Exception as rec_err:
                logger.debug(f"Plivo update_recording_info: {rec_err}")

        if mongo_call_id and duration_value not in (None, ""):
            try:
                from agents.services.call_details import update_duration

                duration_seconds = int(float(str(duration_value)))
                asyncio.create_task(update_duration(mongo_call_id, duration_seconds))
            except Exception as dur_err:
                logger.debug(f"Plivo update_duration: {dur_err}")

        status_l = str(call_status or "").strip().lower()
        is_call_terminal = status_l in (
            "completed",
            "busy",
            "no-answer",
            "noanswer",
            "canceled",
            "cancelled",
            "failed",
        )
        if is_call_terminal or recording_url:
            try:
                from services.call_logger import get_call_logger_by_id

                call_logger = get_call_logger_by_id(call_id)
                if call_logger:
                    call_logger.add_telephony_webhook(data)
                    if recording_url:
                        call_logger.set_san_recording_url(recording_url)
                        call_logger.recording_urls["plivo_recording"] = recording_url
                    if is_call_terminal:
                        call_logger.ensure_end_time("plivo_webhook")
                        call_logger.mark_call_ended_via_san_stop()
                    # Send final log only on terminal call statuses.
                    # Plivo can send recording/in-progress webhook before completed;
                    # sending too early can lock duration as 0.
                    if is_call_terminal and not (hasattr(call_logger, "_log_sent") and call_logger._log_sent):
                        asyncio.create_task(call_logger.send_final_log(force=False))
            except Exception as log_err:
                logger.warning(f"Plivo webhook call_logger: {log_err}")
    except Exception as exc:
        logger.exception(f"Plivo webhook error: {exc}")
    return JSONResponse({"error": False, "code": 200, "data": {"success": True}})
