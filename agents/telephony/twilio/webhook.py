import asyncio
from urllib.parse import unquote, parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

app = FastAPI()


async def _handle_webhook(request: Request) -> JSONResponse:
    logger.info("📞 ===== Twilio Webhook received =====")
    data = {}
    try:
        body = await request.body()
        body_str = body.decode("utf-8") if body else ""
        logger.info(f"📞 Raw body: {body_str[:500]}")
        parsed = parse_qs(body_str)
        data = {k: (v[0] if isinstance(v, (list, tuple)) else v) for k, v in parsed.items()}
        for k in list(data.keys()):
            if isinstance(data[k], str) and "%" in data[k]:
                try:
                    data[k] = unquote(data[k])
                except Exception:
                    pass
        call_sid = data.get("CallSid")
        call_status = data.get("CallStatus")
        from_number = data.get("From")
        call_duration = data.get("CallDuration") or data.get("RecordingDuration")
        logger.info(
            f"📞 CallSid: {call_sid} | Status: {call_status} | "
            f"From: {from_number} | Duration: {call_duration}"
        )

        if call_sid:
            if "RecordingUrl" in data or "RecordingSid" in data:
                data["_twilio_webhook_type"] = "recording"
            elif "CallStatus" in data or "CallDuration" in data:
                data["_twilio_webhook_type"] = "call_completion"

            from agents.services.call_details import store_telephony_webhook
            call_record_from_db = await store_telephony_webhook(call_sid, data)
            if call_record_from_db:
                webhook_count = len(call_record_from_db.get("telephony_webhooks", []))
                logger.info(f"✅ Stored Twilio webhook in MongoDB for CallSid: {call_sid} (total webhooks: {webhook_count})")

                # Update recording info in MongoDB if present
                recording_url = data.get("RecordingUrl")
                if recording_url and call_record_from_db.get("call_id"):
                    try:
                        from agents.services.call_details import update_recording_info
                        mongo_call_id = call_record_from_db.get("call_id")
                        asyncio.create_task(
                            update_recording_info(
                                mongo_call_id,
                                recording=True,
                                recording_url=recording_url,
                                recording_urls={"twilio_recording": recording_url}
                            )
                        )
                        logger.info(f"📹 Updated recording info in MongoDB for call {mongo_call_id}")
                    except Exception as rec_err:
                        logger.debug(f"⚠️ Failed to update recording info: {rec_err}")

                # Update duration in MongoDB
                if call_duration and call_record_from_db.get("call_id"):
                    try:
                        from agents.services.call_details import update_duration
                        mongo_call_id = call_record_from_db.get("call_id")
                        dur_seconds = int(float(str(call_duration)))
                        asyncio.create_task(update_duration(mongo_call_id, dur_seconds))
                        logger.info(f"⏱️ Updated duration in MongoDB for call {mongo_call_id}: {dur_seconds}s")
                    except Exception as dur_err:
                        logger.debug(f"⚠️ Failed to update duration: {dur_err}")

                # Feed webhook data into the active CallLogger on call completion
                # OR recording completion (recording webhooks carry RecordingDuration
                # which is the only duration we get for Twilio WS outbound calls).
                is_call_terminal = call_status and call_status.lower() in (
                    "completed", "busy", "no-answer", "canceled", "failed"
                )
                is_recording_complete = data.get("RecordingStatus", "").lower() == "completed"
                if is_call_terminal or is_recording_complete:
                    try:
                        from services.call_logger import get_call_logger_by_id

                        call_logger = get_call_logger_by_id(call_sid)
                        if call_logger:
                            call_logger.add_telephony_webhook(data)
                            if recording_url:
                                call_logger.set_san_recording_url(recording_url)
                                call_logger.recording_urls["twilio_recording"] = recording_url
                            if is_call_terminal:
                                call_logger.ensure_end_time("twilio_webhook")
                                call_logger.mark_call_ended_via_san_stop()

                            # For Twilio WS inbound calls, only trigger send_final_log
                            # when the recording webhook arrives (has RecordingUrl).
                            # The call-completion / action webhooks fire first but lack
                            # recording data, so sending from them causes a wasteful
                            # retry loop and duplicate attempts.
                            # The websocket disconnect handler serves as the fallback
                            # if the recording webhook never arrives.
                            is_twilio_ws_inbound = (
                                hasattr(call_logger, "_is_twilio_ws_inbound_call")
                                and call_logger._is_twilio_ws_inbound_call()
                            )
                            should_send = True
                            if is_twilio_ws_inbound and not recording_url:
                                should_send = False
                                logger.info(
                                    f"📊 Twilio WS inbound: deferring send_final_log for {call_sid} "
                                    f"until recording webhook arrives"
                                )

                            if should_send and not (hasattr(call_logger, "_log_sent") and call_logger._log_sent):
                                asyncio.create_task(call_logger.send_final_log(force=False))
                                logger.info(f"📊 Triggered send_final_log from Twilio webhook for {call_sid}")
                            elif should_send:
                                logger.info(f"📊 Final log already sent for {call_sid}, skipping duplicate")
                        else:
                            logger.debug(
                                f"📊 No active CallLogger for {call_sid} "
                                f"(pipeline may have already completed and sent logs)"
                            )
                    except Exception as log_err:
                        logger.warning(f"⚠️ Error triggering send_final_log from Twilio webhook: {log_err}")
            else:
                logger.warning(f"⚠️ Could not store Twilio webhook for CallSid: {call_sid} (call record may not exist yet)")
    except Exception as e:
        logger.exception(f"❌ Twilio webhook error: {e}")
    return JSONResponse({
        "error": False,
        "code": 200,
        "data": {"success": True}
    })


@app.post("/call-completion-webhook")
async def webhook_endpoint(request: Request):
    """Webhook endpoint that receives Twilio status/recording callbacks."""
    return await _handle_webhook(request)
