import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from typing import List, Optional
from urllib.parse import quote, unquote

import aiohttp
from loguru import logger
from yarl import URL
from agents.telephony.twilio.credentials import extract_twilio_creds_from_call_info


def _format_input_metadata_for_transfer(metadata_input: Optional[dict] = None) -> str:
    """Render the caller's input metadata block to append after the transcript.

    Sourced from ``full_agent_config.callData.metadata_input`` — an open-ended
    dict of caller-provided fields (name, phone_number, etc.). Returns an empty
    string when no metadata is available so the transcript stays clean.
    """
    if not metadata_input or not isinstance(metadata_input, dict):
        return ""
    lines = ["", "--- caller Details ---"]
    for key, value in metadata_input.items():
        lines.append(f"{key} : {value}")
    return "\n".join(lines)


def _format_transcript_for_transfer(
    transcript: List[dict],
    metadata_input: Optional[dict] = None,
) -> str:
    """Render the in-memory transcript list as a plain-text file body."""
    lines = []
    for entry in transcript or []:
        speaker = str(entry.get("speaker", "")).strip() or "unknown"
        text = str(entry.get("text", "")).strip()
        timestamp = str(entry.get("timestamp", "")).strip()
        if not text:
            continue
        if timestamp:
            lines.append(f"[{timestamp}] {speaker}: {text}")
        else:
            lines.append(f"{speaker}: {text}")
    transcript_body = "\n".join(lines)
    metadata_body = _format_input_metadata_for_transfer(metadata_input)
    if not transcript_body:
        return metadata_body.lstrip("\n")
    if not metadata_body:
        return transcript_body
    return f"{transcript_body}\n{metadata_body}"


# Static prefix that the receiving IVR re-prepends before fetching the
# transcript. Stripping it keeps the UUI value compact.
S3_TRANSFER_UUI_PREFIX = (
    "https://telephonicagent-recordings.s3.amazonaws.com/transfer_data/"
)


def _strip_s3_prefix_for_uui(presigned_url: str) -> str:
    """Remove the static `https://<bucket>.s3.amazonaws.com/transfer_data/`
    prefix so only the date-scoped path + signed query string remains. The
    receiver reconstructs the full URL by re-adding the prefix."""
    if presigned_url and presigned_url.startswith(S3_TRANSFER_UUI_PREFIX):
        return presigned_url[len(S3_TRANSFER_UUI_PREFIX):]
    return presigned_url


async def _upload_transfer_transcript_and_get_presigned_url(
    call_id: str,
    transcript: List[dict],
    agent_id: str = "unknown",
    bucket: str = "telephonicagent-recordings",
    expiry_seconds: int = 432000,
    metadata_input: Optional[dict] = None,
) -> Optional[str]:
    """
    Upload the call transcript to S3 under ``transfer_data/`` and return a
    presigned GET URL valid for ``expiry_seconds`` (default 30 minutes).

    S3 key: transfer_data/{DD-MM-YY}/{agent_id}/{call_id}_{YYYYmmddTHHMMSSZ}.txt
    """
    try:
        import boto3

        aws_access_key_id = os.getenv("S3_ACCESS_KEY")
        aws_secret_access_key = os.getenv("S3_SECRET")
        region_name = os.getenv("AWS_REGION", "ap-south-1")

        if not aws_access_key_id or not aws_secret_access_key:
            logger.warning("📝 S3 credentials missing; cannot upload transfer transcript")
            return None

        body = _format_transcript_for_transfer(transcript, metadata_input=metadata_input)
        if not body:
            logger.info("📝 Transcript is empty; skipping S3 upload for transfer")
            return None

        now = datetime.now(timezone.utc)
        date_str = now.strftime("%d-%m-%y")
        upload_ts = now.strftime("%Y%m%dT%H%M%SZ")
        safe_call_id = call_id or "unknown_call"
        safe_agent_id = agent_id or "unknown"
        s3_key = f"transfer_data/{date_str}/{safe_agent_id}/{safe_call_id}_{upload_ts}.txt"

        def _do_upload_and_sign() -> Optional[str]:
            s3 = boto3.client(
                "s3",
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                region_name=region_name,
            )
            s3.put_object(
                Bucket=bucket,
                Key=s3_key,
                Body=body.encode("utf-8"),
                ContentType="text/plain; charset=utf-8",
            )
            return s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": s3_key},
                ExpiresIn=expiry_seconds,
            )

        presigned_url = await asyncio.to_thread(_do_upload_and_sign)
        if presigned_url:
            logger.info(
                "📝 ✅ Transfer transcript uploaded to s3://{}/{} (presigned URL expires in {}s)",
                bucket,
                s3_key,
                expiry_seconds,
            )
        return presigned_url

    except ImportError:
        logger.warning("📝 boto3 not installed; cannot upload transfer transcript")
        return None
    except Exception as e:
        logger.error(f"📝 Failed to upload transfer transcript to S3: {e}")
        return None

# ---------------------------------------------------------------------------
# Reusable call-transfer helpers
#
# The transfer logic below is shared by two callers:
#   1. The LLM-driven ``transfer_call`` function handlers (registered per
#      provider inside ``register_dynamic_functions``), and
#   2. The FlowBuilder ``transfer`` node, which transfers to the number
#      configured on the node itself.
#
# Each ``perform_*_transfer`` coroutine takes an explicit ``transfer_number``
# and returns a result dict ({"success": bool, ...}) instead of calling a
# result_callback, so it can be awaited directly from either caller.
# ---------------------------------------------------------------------------


def _normalize_phone_number(number) -> str:
    """Keep digits only so payload stays consistent with working cURL."""
    if number is None:
        return ""
    return "".join(ch for ch in str(number).strip() if ch.isdigit())


def _extract_last_10_digits(number) -> str:
    digits = _normalize_phone_number(number)
    return digits[-10:] if len(digits) >= 10 else ""


def _resolve_from_number_last_10(llm) -> str:
    """
    Resolve inbound caller/from number from transport context.
    Fallback keys include from_number to match runtime payload variants.
    """
    transport = getattr(llm, "_transport", None)
    call_info = getattr(transport, "_call_info", {}) if transport else {}
    call_data = call_info.get("callData", {}) if isinstance(call_info.get("callData"), dict) else {}
    metadata = call_info.get("metadata", {}) if isinstance(call_info.get("metadata"), dict) else {}
    candidates = [
        call_info.get("from_number"),
        call_info.get("from_phone"),
        call_info.get("caller"),
        call_info.get("from"),
        call_data.get("from_number"),
        call_data.get("from_phone"),
        call_data.get("caller"),
        call_data.get("from"),
        metadata.get("from_number"),
        metadata.get("from_phone"),
        metadata.get("caller"),
    ]
    for candidate in candidates:
        last_10 = _extract_last_10_digits(candidate)
        if last_10:
            return last_10
    return ""


def _resolve_asterisk_calls_service():
    """
    Reuse whichever asterisk_calls module is already loaded first.
    This avoids duplicate module singletons and repeated Mongo init logs.
    """
    existing_services = []
    for module_name in ("services.asterisk_calls", "agents.services.asterisk_calls"):
        module = sys.modules.get(module_name)
        if module and hasattr(module, "asterisk_calls_service"):
            existing_services.append(getattr(module, "asterisk_calls_service"))
    if existing_services:
        return existing_services[0]

    try:
        from services.asterisk_calls import asterisk_calls_service as svc
        return svc
    except ImportError:
        from agents.services.asterisk_calls import asterisk_calls_service as svc
        return svc


async def perform_ozonetel_transfer(llm, transfer_number):
    """Transfer the current call via the Ozonetel IVR Transfer API.

    Returns a result dict. ``transfer_number`` is the destination to dial.
    """
    try:
        logger.info("🛠️ perform_ozonetel_transfer invoked (provider=8)")

        if not transfer_number:
            logger.error("❌ No transfer number provided for Ozonetel transfer")
            return {"success": False, "error": "No transfer number provided"}

        _oz_api_key = os.getenv("OZONETEL_API_KEY", "")

        session_id = getattr(llm, '_session_id', None)
        logger.info("🆔 transfer_call session context: session_id_present={}", bool(session_id))
        if not session_id:
            logger.error("❌ No session_id available for Ozonetel transfer")
            return {"success": False, "error": "No session_id available for transfer"}

        # Any account key (legacy/UX/BJ) being present is enough to
        # proceed here; the exact key is resolved per-account below,
        # once the campaign_name is known.
        if not (
            _oz_api_key
            or os.getenv("OZONETEL_UX_API_KEY")
            or os.getenv("OZONETEL_BJ_API_KEY")
        ):
            logger.error(
                "❌ No Ozonetel API key configured "
                "(OZONETEL_API_KEY / OZONETEL_UX_API_KEY / OZONETEL_BJ_API_KEY)"
            )
            return {"success": False, "error": "Ozonetel API key not configured"}

        logger.info(f"📞 Initiating Ozonetel IVR transfer for session: {session_id}")
        logger.debug("🔐 Ozonetel API key present for transfer: {}", bool(_oz_api_key))

        asterisk_calls_service = _resolve_asterisk_calls_service()
        logger.debug("📦 Resolved asterisk_calls_service via canonical module resolution")

        logger.info("🔍 Looking up call record by x_uui/session_id={}", session_id)
        call_record = await asyncio.to_thread(
            asterisk_calls_service.get_asterisk_call_by_x_uui,
            session_id
        )

        if not call_record:
            from_last_10 = _resolve_from_number_last_10(llm)
            logger.info(
                "🔁 x_uui lookup miss for session_id={}; trying from_number/caller fallback (last10={})",
                session_id,
                from_last_10 or "NA",
            )
            if from_last_10:
                call_record = await asyncio.to_thread(
                    asterisk_calls_service.get_recent_asterisk_call_by_caller_suffix,
                    from_last_10,
                    10,
                    "ozonetel",
                    "inbound",
                )

        if not call_record:
            logger.error(
                "❌ No call record found in asterisk_calls for session_id={} using both x_uui and from_number→caller(last10) fallback",
                session_id,
            )
            return {"success": False, "error": f"No call record found for session: {session_id}"}

        ucid = str(call_record.get("original_data", {}).get("ucid", "")).strip()
        did = _normalize_phone_number(call_record.get("did", ""))
        caller = _normalize_phone_number(call_record.get("caller", ""))
        logger.info(
            "📋 transfer_call extracted fields: ucid_present={}, did_present={}, caller_present={}",
            bool(ucid),
            bool(did),
            bool(caller),
        )

        if not ucid or not did or not caller:
            logger.error(
                f"❌ Missing fields from call record - "
                f"ucid: {ucid}, did: {did}, caller: {caller}"
            )
            return {"success": False, "error": "Missing required call details (ucid/did/caller)"}

        logger.info(
            f"📞 Ozonetel transfer - ucid: {ucid}, did: {did}, "
            f"caller: {caller}, transfer_to: {transfer_number}"
        )

        transfer_to = _normalize_phone_number(transfer_number)
        # Note: `app_url_encoded` is constructed below, AFTER the
        # transcript upload, because the Bajaj variant embeds the
        # UUI value inside the appURL.

        # Upload transcript-so-far to S3 and get a 30-min presigned URL
        # so the agent receiving the transfer has the conversation context.
        uui_presigned_url = None
        try:
            transport_ref_pre = getattr(llm, '_transport', None)
            call_logger_pre = (
                getattr(transport_ref_pre, '_call_logger', None)
                if transport_ref_pre else None
            )
            if call_logger_pre is not None:
                transcript_snapshot = list(getattr(call_logger_pre, 'transcript', []) or [])
                transfer_call_id = getattr(call_logger_pre, 'call_id', None) or session_id
                transfer_agent_id = getattr(call_logger_pre, 'assistant_id', None) or "unknown"

                # Caller-provided input metadata lives at
                # callData.metadata_input on the agent config.
                # Different transports stash the agent config
                # in different places, so probe every known
                # layout (Ozonetel keeps it on
                # transport._full_agent_config; Vobiz/Plivo nest
                # it inside transport._call_info; run_bot also
                # mirrors callData onto transport._call_info).
                transfer_metadata_input = {}
                _checked_paths = []
                try:
                    full_cfg_candidates = []
                    if transport_ref_pre is not None:
                        full_cfg_candidates.append(
                            ("transport._full_agent_config",
                             getattr(transport_ref_pre, '_full_agent_config', None))
                        )
                        ci = getattr(transport_ref_pre, '_call_info', None)
                        if isinstance(ci, dict):
                            full_cfg_candidates.append(
                                ("transport._call_info['full_agent_config']",
                                 ci.get('full_agent_config'))
                            )
                            cd = ci.get('callData')
                            if isinstance(cd, dict):
                                # _call_info["callData"] is set by run_bot
                                # directly (no full_agent_config wrapper).
                                full_cfg_candidates.append(
                                    ("transport._call_info['callData']",
                                     {"callData": cd})
                                )
                        full_cfg_candidates.append(
                            ("transport._agent_config",
                             getattr(transport_ref_pre, '_agent_config', None))
                        )
                    for label, cfg in full_cfg_candidates:
                        _checked_paths.append(label)
                        if not isinstance(cfg, dict):
                            continue
                        call_data_pre = cfg.get('callData', {})
                        if not isinstance(call_data_pre, dict):
                            continue
                        mi = call_data_pre.get('metadata_input')
                        if isinstance(mi, dict) and mi:
                            transfer_metadata_input = mi
                            logger.info(
                                f"📝 metadata_input found via {label} "
                                f"({len(mi)} keys)"
                            )
                            break
                except Exception as mi_err:
                    logger.debug(
                        f"📝 Could not read metadata_input for transfer: {mi_err}"
                    )
                if not transfer_metadata_input:
                    logger.warning(
                        f"📝 metadata_input not found on any of: "
                        f"{_checked_paths}"
                    )

                uui_presigned_url = await _upload_transfer_transcript_and_get_presigned_url(
                    call_id=transfer_call_id,
                    transcript=transcript_snapshot,
                    agent_id=transfer_agent_id,
                    metadata_input=transfer_metadata_input,
                )
            else:
                logger.warning(
                    "⚠️ call_logger unavailable on transport; skipping transcript UUI upload"
                )
        except Exception as uui_err:
            logger.error(f"⚠️ Failed to prepare UUI transcript URL: {uui_err}")

        # Detect Bajaj from campaign_name (same convention as
        # agents/telephony/ozonetel/connect.py:_resolve_account_credentials).
        campaign_name_for_transfer = ""
        try:
            for cfg_candidate in (
                getattr(transport_ref_pre, '_full_agent_config', None)
                if transport_ref_pre else None,
                (getattr(transport_ref_pre, '_call_info', {}) or {}).get(
                    'full_agent_config'
                ) if transport_ref_pre else None,
                {
                    "callData": (
                        getattr(transport_ref_pre, '_call_info', {}) or {}
                    ).get('callData', {})
                } if transport_ref_pre else None,
            ):
                if not isinstance(cfg_candidate, dict):
                    continue
                cd_c = cfg_candidate.get('callData', {})
                if isinstance(cd_c, dict):
                    cname = cd_c.get('campaign_name')
                    if cname:
                        campaign_name_for_transfer = str(cname).strip()
                        break
        except Exception as cname_err:
            logger.debug(f"📞 Could not read campaign_name: {cname_err}")
        is_bajaj_transfer = (
            campaign_name_for_transfer.upper().startswith("BJ_")
        )

        # Resolve the Ozonetel API key for THIS account. Mirrors the
        # outbound convention in
        # connect.py:_resolve_account_credentials — Bajaj (BJ_)
        # campaigns authenticate with the Bajaj key, everything else
        # uses Unleashx (UX key, falling back to the legacy
        # OZONETEL_API_KEY for back-compat). Previously the transfer
        # path always used OZONETEL_API_KEY (Unleashx) regardless of
        # campaign, so Bajaj transfers hit the wrong account.
        if is_bajaj_transfer:
            _oz_account_label, _oz_env_prefix = "bajaj", "BJ"
            _oz_api_key_resolved = os.getenv("OZONETEL_BJ_API_KEY", "")
        else:
            _oz_account_label, _oz_env_prefix = "unleashx", "UX"
            _oz_api_key_resolved = os.getenv(
                "OZONETEL_UX_API_KEY",
                os.getenv("OZONETEL_API_KEY", ""),
            )

        if not _oz_api_key_resolved:
            logger.error(
                "❌ Ozonetel API key for account '{}' not configured "
                "(set OZONETEL_{}_API_KEY)",
                _oz_account_label,
                _oz_env_prefix,
            )
            return {
                "success": False,
                "error": (
                    f"Ozonetel API key for account "
                    f"'{_oz_account_label}' not configured"
                ),
            }

        logger.info(
            "🔐 Ozonetel transfer key resolved: account={}, campaign={!r}, key={}",
            _oz_account_label,
            campaign_name_for_transfer,
            f"{_oz_api_key_resolved[:4]}***" if _oz_api_key_resolved else "missing",
        )

        # Compute the UUI value (stripped S3 path) once, used in
        # both the Bajaj appURL and (for UX) the separate UUI param.
        uui_value = (
            _strip_s3_prefix_for_uui(uui_presigned_url)
            if uui_presigned_url else ""
        )
        # boto3's presigned URL pre-encodes the slashes inside
        # X-Amz-Credential as %2F, while the S3 key-path slashes
        # stay literal. Without normalizing, the later double
        # encode would emit %252F for the literal slashes but
        # %25252F (triple) for the pre-encoded credential slashes.
        # Decoding that single boto3 layer here makes the whole
        # value literal so every section ends up double-encoded
        # uniformly (%252F everywhere).
        if uui_value:
            uui_value = unquote(uui_value)

        # Build the appURL based on which Ozonetel account/campaign
        # this transfer belongs to.
        if is_bajaj_transfer:
            # Bajaj: route to internal DDParser. Embed UUI inside
            # the appURL single-encoded, then single-encode the
            # whole appURL — net effect: appURL is single-encoded,
            # UUI value inside is double-encoded.
            bajaj_uui_param = quote(uui_value, safe='') if uui_value else ""
            bajaj_flow_id = os.getenv("BAJAJ_DDPARSER_FLOW_ID", "59421")
            bajaj_skill = os.getenv("BAJAJ_DDPARSER_SKILL", "General")
            bajaj_app_url_raw = (
                "http://internal-kookoo-ddparser-2114638773.ap-south-1.elb.amazonaws.com"
                "/DDParser/v1/index.php"
                f"?tag_id=start&flow_id={bajaj_flow_id}&skill={bajaj_skill}"
                f"&UUI={bajaj_uui_param}&AgentTransfer=yes"
            )
            app_url_encoded = quote(bajaj_app_url_raw, safe='')
            logger.info(
                "📞 Ozonetel transfer (BAJAJ): campaign={!r}, "
                "appURL points to DDParser with embedded UUI",
                campaign_name_for_transfer,
            )
        else:
            # UX: existing pre-encoded dial.php URL with transfer_to.
            app_url_encoded = (
                f"https%3A%2F%2Fin1-cpaas.ozonetel.com%2Fcustomers%2Fdial.php%3Fnumber%3D{transfer_to}"
            )
            logger.info(
                "📞 Ozonetel transfer (UX): campaign={!r}, "
                "appURL=dial.php, transfer_to={}",
                campaign_name_for_transfer,
                transfer_to,
            )

        transfer_api_url = "https://in-ccaas.ozonetel.com/api/v1/CallControl/IVRTransfer"
        api_params = {
            "ucid": ucid,
            "did": did,
            "appURL": app_url_encoded,
            "api_key": _oz_api_key_resolved,
            "phoneno": caller,
        }
        # Encode other params only; appURL stays as-is.
        query_parts = [
            f"ucid={quote(ucid, safe='')}",
            f"did={quote(did, safe='')}",
            f"appURL={app_url_encoded}",
            f"api_key={quote(_oz_api_key_resolved, safe='')}",
            f"phoneno={quote(caller, safe='')}",
        ]
        if uui_value:
            api_params["UUI"] = uui_value
            # For Bajaj, UUI is already embedded inside the
            # appURL — don't repeat it as a separate query param.
            # For UX, send it as a separate param, double-encoded
            # so reserved chars survive both layers of decoding
            # on the receiver side.
            if not is_bajaj_transfer:
                query_parts.append(
                    f"UUI={quote(quote(uui_value, safe=''), safe='')}"
                )
        full_transfer_url = f"{transfer_api_url}?{'&'.join(query_parts)}"
        logger.info("🌐 Ozonetel IVRTransfer endpoint: {}", transfer_api_url)
        logger.info("📦 Ozonetel IVRTransfer payload(params): {}", api_params)
        logger.info("🔗 Ozonetel IVRTransfer full URL: {}", full_transfer_url)
        logger.info(
            "🧪 Ozonetel IVRTransfer curl: curl --location '{}'",
            full_transfer_url,
        )

        try:
            from utils.http_client_pool import HTTPClientPool
            logger.debug("🌐 Imported HTTPClientPool from utils.http_client_pool")
        except ImportError:
            from agents.utils.http_client_pool import HTTPClientPool
            logger.debug("🌐 Imported HTTPClientPool from agents.utils.http_client_pool")

        http_pool = await HTTPClientPool.get_instance()
        aiohttp_session = http_pool.get_aiohttp_session()
        logger.info("🚀 Calling Ozonetel IVRTransfer API: {}", transfer_api_url)

        # aiohttp+yarl may re-normalize query strings from a plain str URL; Ozonetel is
        # sensitive to exact encoding. Mark URL as already encoded.
        # Also use a curl-like User-Agent — some gateways reject custom bots with 203.
        transfer_req_url = URL(full_transfer_url, encoded=True)
        ivr_headers = {
            "User-Agent": os.getenv(
                "OZONETEL_IVR_TRANSFER_USER_AGENT",
                "curl/8.7.1",
            ),
            "Accept": "*/*",
        }
        logger.debug(
            "🌐 IVRTransfer request URL (encoded=True): {}",
            str(transfer_req_url),
        )

        async with aiohttp_session.get(
            transfer_req_url,
            timeout=aiohttp.ClientTimeout(total=30.0),
            headers=ivr_headers,
        ) as response:
            response_text = await response.text()
            logger.debug(
                "🌐 IVRTransfer response URL (final): {}",
                str(response.url),
            )
            logger.info(
                "📥 Ozonetel IVRTransfer response received: status={}, body_length={}",
                response.status,
                len(response_text or ""),
            )

            if response.status == 200:
                logger.info(f"✅ Ozonetel IVR transfer successful: {response_text}")

                transport_ref = getattr(llm, '_transport', None)
                if transport_ref and hasattr(transport_ref, '_call_logger'):
                    call_logger_ref = getattr(transport_ref, '_call_logger', None)
                    if call_logger_ref and hasattr(call_logger_ref, 'mark_transfer'):
                        call_logger_ref.mark_transfer(transfer_number)

                # Tell the AudioSocket bridge (audiosocket_adapter.js)
                # that this call is being transferred. Without this,
                # when our websocket closes the bridge sends a MSG_HANGUP
                # terminate frame to Ozonetel, which drops the call the
                # instant it is bridged — the exact "transfer then ends
                # immediately" symptom. Postman works because it has no
                # bridge to send that frame. The bridge uses this signal
                # to skip the hangup and let Ozonetel own the call.
                try:
                    raw_ws = getattr(transport_ref, '_raw_websocket', None) if transport_ref else None
                    if raw_ws is not None:
                        await raw_ws.send_text(json.dumps({"type": "transfer"}))
                        logger.info(
                            "📤 Sent 'transfer' signal to AudioSocket bridge "
                            "(suppress hangup-on-close so the bridge survives)"
                        )
                    else:
                        logger.debug(
                            "ℹ️ No raw websocket on transport; "
                            "skipping AudioSocket transfer signal"
                        )
                except Exception as _sig_err:
                    logger.warning(
                        "⚠️ Could not signal transfer to AudioSocket bridge "
                        "(non-fatal): {}",
                        _sig_err,
                    )

                try:
                    response_data = json.loads(response_text)
                except json.JSONDecodeError:
                    response_data = {"raw": response_text}

                logger.info("✅ Ozonetel transfer complete (success=True)")
                return {
                    "success": True,
                    "message": f"Call transferred to {transfer_number}",
                    "transfer_to": transfer_number,
                    "response": response_data,
                }
            else:
                logger.error(
                    f"❌ Ozonetel IVR transfer failed - "
                    f"status {response.status}: {response_text}"
                )
                return {
                    "success": False,
                    "error": f"Transfer API returned status {response.status}: {response_text}",
                }

    except Exception as e:
        logger.error(f"❌ Error in Ozonetel transfer handler: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "error": f"Error transferring call: {str(e)}"}


async def perform_twilio_transfer(llm, transfer_number):
    """Transfer a Twilio WebSocket call via REST API (update call with <Dial> TwiML)."""
    try:
        logger.info("🛠️ perform_twilio_transfer invoked (provider=10, Twilio WS)")
        if not transfer_number:
            return {"success": False, "error": "No transfer number provided"}
        import aiohttp as _aiohttp

        transport = getattr(llm, '_transport', None)
        call_info = getattr(transport, '_call_info', {}) or {} if transport else {}
        call_sid = call_info.get("call_sid", "")

        account_sid = call_info.get("twilio_account_sid", "")
        auth_token = call_info.get("twilio_auth_token", "")
        if (not account_sid or not auth_token) and isinstance(call_info, dict):
            extracted_sid, extracted_token = extract_twilio_creds_from_call_info(call_info)
            account_sid = account_sid or extracted_sid
            auth_token = auth_token or extracted_token

        if not call_sid or not account_sid or not auth_token:
            logger.error("❌ Missing Twilio payload credentials or call_sid for transfer")
            return {"success": False, "error": "Missing Twilio payload credentials or call_sid"}

        transfer_to = transfer_number
        # Ensure E.164 format
        if not transfer_to.startswith("+"):
            digits = "".join(ch for ch in transfer_to if ch.isdigit())
            if len(digits) == 10:
                transfer_to = f"+91{digits}"
            elif len(digits) >= 11 and digits.startswith("91"):
                transfer_to = f"+{digits}"
            else:
                transfer_to = f"+{digits}"

        twiml = f'<Response><Dial>{transfer_to}</Dial></Response>'
        endpoint = (
            f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}"
            f"/Calls/{call_sid}.json"
        )
        auth = _aiohttp.BasicAuth(account_sid, auth_token)

        async with _aiohttp.ClientSession() as session:
            async with session.post(
                endpoint, auth=auth, data={"Twiml": twiml}
            ) as resp:
                if resp.status in (200, 201):
                    logger.info(
                        f"✅ Twilio call {call_sid} transferred to {transfer_to}"
                    )
                    return {"success": True, "message": f"Call transferred to {transfer_to}"}
                else:
                    error_text = await resp.text()
                    logger.error(
                        f"❌ Twilio transfer failed: {resp.status} - {error_text}"
                    )
                    return {"success": False, "error": f"Transfer failed: {resp.status}"}
    except Exception as e:
        logger.error(f"❌ Error in Twilio transfer handler: {e}")
        return {"success": False, "error": f"Error transferring call: {str(e)}"}


async def perform_vobiz_transfer(llm, transfer_number):
    """Transfer a Vobiz call via Vobiz REST API + per-call aleg_url XML."""
    try:
        logger.info("🛠️ perform_vobiz_transfer invoked (provider=12, Vobiz)")
        if not transfer_number:
            return {"success": False, "error": "No transfer number provided"}
        from agents.telephony.vobiz.outbound import transfer_vobiz_call

        transport = getattr(llm, "_transport", None)
        call_info = getattr(transport, "_call_info", {}) or {} if transport else {}
        call_uuid = call_info.get("call_sid", "")

        if not call_uuid:
            logger.error("❌ Missing call_uuid for Vobiz transfer")
            return {"success": False, "error": "Missing call_uuid"}

        # Normalize transfer_to to E.164 with +91 for Indian numbers
        transfer_to = transfer_number
        if not transfer_to.startswith("+"):
            digits = "".join(ch for ch in transfer_to if ch.isdigit())
            if len(digits) == 10:
                transfer_to = f"+91{digits}"
            elif len(digits) >= 11 and digits.startswith("91"):
                transfer_to = f"+{digits}"
            else:
                transfer_to = f"+{digits}"

        # Construct the public URL for our /vobiz/transfer endpoint
        host = os.getenv("SERVER_IP", "").strip()
        if not host:
            logger.error("❌ SERVER_IP not set; cannot build Vobiz transfer XML URL")
            return {"success": False, "error": "SERVER_IP not configured"}
        http_scheme = (
            "https"
            if os.getenv("VOBIZ_USE_TLS", "true").lower() in ("true", "1", "yes")
            else "http"
        )
        transfer_xml_url = os.getenv(
            "VOBIZ_TRANSFER_XML_URL",
            f"{http_scheme}://{host}/vobiz/transfer",
        )

        # Use the trunk number (from_phone) as the callerId for the
        # <Dial> leg. Vobiz/the carrier rejects the leg if callerId
        # is missing or invalid — leading to immediate hangup.
        caller_id_for_dial = (
            call_info.get("from_phone")
            or os.getenv("VOBIZ_PHONE_NUMBER", "")
            or ""
        )
        if caller_id_for_dial and not caller_id_for_dial.startswith("+"):
            cid_digits = "".join(ch for ch in caller_id_for_dial if ch.isdigit())
            if len(cid_digits) == 10:
                caller_id_for_dial = f"+91{cid_digits}"
            elif len(cid_digits) >= 11 and cid_digits.startswith("91"):
                caller_id_for_dial = f"+{cid_digits}"
            elif cid_digits:
                caller_id_for_dial = f"+{cid_digits}"

        result = await transfer_vobiz_call(
            call_uuid=call_uuid,
            transfer_to=transfer_to,
            transfer_xml_url=transfer_xml_url,
            caller_id=caller_id_for_dial,
            call_info=call_info if isinstance(call_info, dict) else None,
            full_agent_config=getattr(
                transport, "_full_agent_config", None
            ) if transport else None,
            agent_config=getattr(
                transport, "_agent_config", None
            ) if transport else None,
        )

        if result.get("success"):
            logger.info(
                f"✅ Vobiz call {call_uuid} transfer initiated to {transfer_to}"
            )
            return {"success": True, "message": f"Call transferred to {transfer_to}"}
        else:
            logger.error(f"❌ Vobiz transfer failed: {result.get('error')}")
            return {"success": False, "error": result.get("error", "Vobiz transfer failed")}
    except Exception as e:
        logger.error(f"❌ Error in Vobiz transfer handler: {e}")
        return {"success": False, "error": f"Error transferring call: {str(e)}"}


def resolve_call_provider(llm):
    """Resolve the telephony provider id from the LLM's transport context."""
    transport = getattr(llm, '_transport', None)
    if not transport:
        return None
    call_info = getattr(transport, '_call_info', {}) or {}
    provider = call_info.get('provider')
    if provider is None:
        call_data = call_info.get('callData', {})
        if isinstance(call_data, dict):
            provider = call_data.get('provider')
    if provider is None:
        full_cfg = getattr(transport, '_full_agent_config', {})
        if isinstance(full_cfg, dict):
            provider = full_cfg.get('callData', {}).get('provider')
    return provider


async def perform_transfer(llm, transfer_number, provider=None):
    """Transfer the current call to ``transfer_number`` using the right provider.

    Resolves the telephony provider from the transport when not supplied.
    Returns a result dict ({"success": bool, ...}). Used by the FlowBuilder
    transfer node so the call is handed off to the number on that node.
    """
    if not transfer_number:
        return {"success": False, "error": "No transfer number provided"}
    if provider is None:
        provider = resolve_call_provider(llm)
    logger.info("📞 perform_transfer: provider={}, transfer_to={}", provider, transfer_number)
    if provider == 8:
        return await perform_ozonetel_transfer(llm, transfer_number)
    if provider == 10:
        return await perform_twilio_transfer(llm, transfer_number)
    if provider == 12:
        return await perform_vobiz_transfer(llm, transfer_number)
    return {"success": False, "error": f"Transfer not supported for provider {provider}"}


# Import hangup_call utility with fallback
try:
    # Try absolute import first
    from utils.hangup_call import hangup_call
except ImportError:
    try:
        # Try relative import as fallback
        from ..utils.hangup_call import hangup_call
    except ImportError as e:
        logger.warning(f"Could not import hangup_call utility: {e}")
        logger.warning("hangup_call function will not be available")
        # Define a dummy function to prevent crashes
        async def hangup_call(call_id: str):
            return {"success": False, "error": "hangup_call utility not available"}

# Import knowledge_base utility with fallback
try:
    from utils.knowledge_base import knowledge_base
except ImportError:
    try:
        from ..utils.knowledge_base import knowledge_base
    except ImportError as e:
        logger.warning(f"Could not import knowledge_base utility: {e}")
        logger.warning("knowledge_base function will not be available")

        def knowledge_base(*args, **kwargs):  # type: ignore[override]
            raise RuntimeError("knowledge_base utility not available")

def register_dynamic_functions(llm, functions_config):
    """Register dynamic functions from the configuration"""
    if not functions_config:
        logger.info("No dynamic functions configured, registering internal functions only")
    else:
        logger.info(f"Registering {len(functions_config)} dynamic functions")

    for func_config in functions_config:
        try:
            func_name = func_config.get("name")
            if not func_name:
                logger.warning("Function config missing name, skipping")
                continue

            # Skip internal functions that are handled separately
            if func_name in ["count_digits", "transfer_call", "hangup_call", "knowledge_base"]:
                logger.info(f"⏭️ Skipping internal function: {func_name}")
                continue

            # Skip functions with empty URLs (these are internal functions)
            if not func_config.get("url"):
                logger.info(f"⏭️ Skipping function with empty URL: {func_name}")
                continue

            # Convert the function config to the format expected by the LLM service
            function_config = {
                "url": func_config.get("url", ""),
                "method": func_config.get("method", "POST"),
                "headers": func_config.get("headers", {}),
                "body_format": func_config.get("body_format", "json"),
                "custom_body": func_config.get("custom_body", ""),
                "description": func_config.get("description", ""),
                "query_params": func_config.get("query_params", {}),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id_number": {
                            "type": "string",
                            "description": "The customer's ID number",
                        }
                    },
                    "required": ["id_number"],
                },
            }

            # Remove body_format for GET requests (as per working example)
            if function_config["method"].upper() == "GET":
                if "body_format" in function_config:
                    del function_config["body_format"]
                if "custom_body" in function_config:
                    del function_config["custom_body"]
                logger.info(f"✅ Removed body_format and custom_body for GET request: {func_name}")

            # Handle custom_body conversion - if it's a dict, convert to JSON string
            custom_body = func_config.get("custom_body", "")
            body_format = func_config.get("body_format", "json")

            if isinstance(custom_body, dict):
                json_str = json.dumps(custom_body, indent=4, ensure_ascii=False)
                function_config["custom_body"] = json_str
                if body_format == "custom":
                    function_config["body_format"] = "json"
                    logger.info(
                        f"✅ Converted custom_body from dict to JSON string and changed body_format from 'custom' to 'json' for function {func_name}"
                    )
                else:
                    logger.info(f"✅ Converted custom_body from dict to JSON string for function {func_name}")
            elif isinstance(custom_body, str):
                if custom_body.startswith("'''") and custom_body.endswith("'''"):
                    function_config["custom_body"] = custom_body[3:-3]
                    logger.info(f"✅ Removed triple quotes from custom_body string for function {func_name}")
                else:
                    try:
                        parsed_json = json.loads(custom_body)
                        function_config["custom_body"] = json.dumps(parsed_json, indent=4, ensure_ascii=False)
                        logger.info(f"✅ Parsed and reformatted custom_body as JSON for function {func_name}")
                    except json.JSONDecodeError:
                        function_config["custom_body"] = custom_body
                        logger.info(f"✅ Using custom_body as string (not JSON) for function {func_name}")
            else:
                function_config["custom_body"] = ""
                logger.warning(f"⚠️ Unknown custom_body type for function {func_name}: {type(custom_body)}")

            # Ensure custom_body is a string and not None
            if function_config["custom_body"] is None:
                function_config["custom_body"] = ""
                logger.info(f"✅ Set None custom_body to empty string for function {func_name}")

            # Handle body_format conversion
            if body_format == "custom":
                function_config["body_format"] = "json"
                logger.info(f"✅ Changed body_format from 'custom' to 'json' for function {func_name}")

            # Ensure query_params are properly set for GET requests
            if function_config["method"].upper() == "GET" and function_config.get("query_params"):
                logger.info(f"✅ GET request with query parameters: {function_config['query_params']} for function {func_name}")

            # Handle schema if provided and not empty
            schema = func_config.get("schema", {})
            if schema and isinstance(schema, dict) and schema.get("properties"):
                function_config["parameters"] = schema
                logger.info(f"✅ Using provided schema for function {func_name}")
            else:
                logger.info(f"✅ Using default schema for function {func_name}")

            # Log the final function configuration for debugging
            logger.debug(f"🔧 Final function config for {func_name}: {json.dumps(function_config, indent=2, ensure_ascii=False)}")
            logger.debug(f"🔧 Custom body for {func_name}: {repr(function_config.get('custom_body', ''))}")

            # Register the function
            llm.register_function_config(func_name, function_config)
            logger.info(f"✅ Registered function: {func_name}")
            logger.info(f"🔧 Function {func_name} custom_body type: {type(function_config.get('custom_body', ''))}")
            logger.info(f"🔧 Function {func_name} custom_body content: {repr(function_config.get('custom_body', ''))}")

        except Exception as e:
            logger.error(f"❌ Failed to register function {func_config.get('name', 'unknown')}: {e}")
            continue

    # Register common internal functions for call management
    try:
        # Register count_digits function if it exists on the LLM service
        if hasattr(llm, 'handle_count_digits'):
            llm.register_function("count_digits", llm.handle_count_digits)
            logger.info("✅ Registered count_digits function")
        else:
            logger.warning("⚠️ count_digits function not available on this LLM service")

        # Register transfer_call only for provider 8 (Ozonetel)
        try:
            transport = getattr(llm, '_transport', None)
            oz_provider = None
            oz_transfer_number = None
            provider_source = "unresolved"

            if transport:
                call_info = getattr(transport, '_call_info', {})
                oz_provider = call_info.get('provider')
                if oz_provider is not None:
                    provider_source = "transport._call_info.provider"
                if oz_provider is None:
                    call_data = call_info.get('callData', {})
                    if isinstance(call_data, dict):
                        oz_provider = call_data.get('provider')
                        if oz_provider is not None:
                            provider_source = "transport._call_info.callData.provider"
                if oz_provider is None:
                    full_cfg = getattr(transport, '_full_agent_config', {})
                    if isinstance(full_cfg, dict):
                        oz_provider = full_cfg.get('callData', {}).get('provider')
                        if oz_provider is not None:
                            provider_source = "transport._full_agent_config.callData.provider"

                agent_cfg = getattr(transport, '_agent_config', {})
                if isinstance(agent_cfg, dict) and 'assistant' in agent_cfg:
                    ts = agent_cfg['assistant'].get('transfer_settings', {})
                    if isinstance(ts, dict):
                        oz_transfer_number = ts.get('transfer_number')
                    elif hasattr(ts, 'transfer_number'):
                        oz_transfer_number = ts.transfer_number
            else:
                logger.warning("⚠️ transfer_call registration check: llm._transport not available")

            logger.info(
                "🔎 transfer_call registration context: provider={} (source={}), transfer_number_present={}",
                oz_provider,
                provider_source,
                bool(oz_transfer_number),
            )

            if oz_provider == 8 and oz_transfer_number:
                _oz_transfer_num = oz_transfer_number
                _oz_api_key = os.getenv("OZONETEL_API_KEY", "")
                masked_api_key = f"{_oz_api_key[:4]}***" if _oz_api_key else "missing"
                logger.info(
                    "✅ transfer_call registration eligible: provider=8, transfer_to={}, api_key={}",
                    _oz_transfer_num,
                    masked_api_key,
                )

                async def handle_ozonetel_transfer_call(params):
                    """LLM-driven Ozonetel transfer. Delegates to the shared
                    perform_ozonetel_transfer; an explicit transfer_to argument
                    overrides the configured number."""
                    arguments = getattr(params, "arguments", {}) or {}
                    transfer_number = (
                        arguments.get("transfer_to")
                        or arguments.get("transfer_number")
                        or _oz_transfer_num
                    )
                    result = await perform_ozonetel_transfer(llm, transfer_number)
                    await params.result_callback(result)

                llm.register_function("transfer_call", handle_ozonetel_transfer_call)
                logger.info(f"✅ Registered Ozonetel transfer_call (transfer_to: {_oz_transfer_num})")
            elif oz_provider == 10 and oz_transfer_number:
                _twilio_transfer_num = oz_transfer_number

                async def handle_twilio_transfer_call(params):
                    """LLM-driven Twilio transfer. Delegates to the shared
                    perform_twilio_transfer; an explicit transfer_to argument
                    overrides the configured number."""
                    arguments = getattr(params, "arguments", {}) or {}
                    transfer_number = (
                        arguments.get("transfer_to")
                        or arguments.get("transfer_number")
                        or _twilio_transfer_num
                    )
                    result = await perform_twilio_transfer(llm, transfer_number)
                    await params.result_callback(result)

                llm.register_function("transfer_call", handle_twilio_transfer_call)
                logger.info(f"✅ Registered Twilio WS transfer_call (transfer_to: {_twilio_transfer_num})")
            elif oz_provider == 12 and oz_transfer_number:
                _vobiz_transfer_num = oz_transfer_number

                async def handle_vobiz_transfer_call(params):
                    """LLM-driven Vobiz transfer. Delegates to the shared
                    perform_vobiz_transfer; an explicit transfer_to argument
                    overrides the configured number."""
                    arguments = getattr(params, "arguments", {}) or {}
                    transfer_number = (
                        arguments.get("transfer_to")
                        or arguments.get("transfer_number")
                        or _vobiz_transfer_num
                    )
                    result = await perform_vobiz_transfer(llm, transfer_number)
                    await params.result_callback(result)

                llm.register_function("transfer_call", handle_vobiz_transfer_call)
                logger.info(f"✅ Registered Vobiz transfer_call (transfer_to: {_vobiz_transfer_num})")
            else:
                logger.info(
                    "⏭️ Skipping transfer_call registration: provider={}, transfer_number_present={}",
                    oz_provider,
                    bool(oz_transfer_number),
                )
        except Exception as e:
            logger.warning(f"⚠️ Failed to check/register Ozonetel transfer_call: {e}")

        # Register hangup_call function using our utility
        async def handle_hangup_call(params):
            """Handle hangup call using SAN disconnect utility."""
            try:
                # Extract call_id from function arguments or transport context
                call_id = None
                
                # Get transport once (will be reused)
                transport = getattr(llm, '_transport', None)
                
                # Try to get call_id from function arguments first
                if hasattr(params, 'arguments') and params.arguments:
                    call_id = params.arguments.get('call_id', '')
                
                # If not in arguments, try to get from transport context
                if not call_id and transport:
                    call_info = getattr(transport, '_call_info', {})
                    call_id = call_info.get('callId', '') or call_info.get('call_id', '')
                    # Also try to get from callData if available
                    if not call_id:
                        call_data = call_info.get('callData', {})
                        if isinstance(call_data, dict):
                            call_id = call_data.get('call_id', '') or call_data.get('callId', '')
                    # Also check metadata for call_id (common location for websocket-front calls)
                    if not call_id:
                        metadata = call_info.get('metadata', {})
                        if isinstance(metadata, dict):
                            call_id = metadata.get('call_id', '') or metadata.get('callId', '')
                
                # Fallback: use session_id from LLM service
                if not call_id:
                    session_id = getattr(llm, '_session_id', None)
                    if session_id:
                        call_id = session_id
                
                # For websocket-front calls, allow empty call_id (we'll use a placeholder)
                # Check if this is websocket-front by checking transport type
                is_websocket_front = False
                if transport:
                    transport_type = type(transport).__name__
                    if transport_type == "FastAPIWebsocketTransport":
                        # Check if it's NOT SAN (has _san_audio_handler) and NOT telephony providers 8/10/12/13
                        has_san_audio_handler = hasattr(transport, '_san_audio_handler') and getattr(transport, '_san_audio_handler', None) is not None
                        call_info = getattr(transport, '_call_info', {})
                        provider = call_info.get("provider")
                        is_telephony_provider = provider in (8, 10, 12, 13)
                        is_websocket_front = not has_san_audio_handler and not is_telephony_provider
                
                # For websocket-front, use placeholder if call_id is empty
                if not call_id and is_websocket_front:
                    call_id = "websocket-front-call"
                    logger.info("⚠️ No call_id found for websocket-front call, using placeholder")
                elif not call_id:
                    logger.error("❌ No call_id found for hangup operation")
                    await params.result_callback({
                        "success": False,
                        "error": "No call_id found for hangup operation"
                    })
                    return
                
                logger.info(f"📞 Hanging up call: {call_id}")

                # If the call was already transferred (e.g. Ozonetel IVRTransfer),
                # the leg now belongs to the provider's bridge. Closing our
                # websocket / disconnecting here would tear down that bridged leg
                # and drop the call the instant it connects — which is exactly why
                # an app-initiated transfer "connects then ends immediately" while
                # the same request from Postman (no app leg to close) works. Skip
                # the hangup and let the provider own the call.
                if transport and hasattr(transport, '_call_logger'):
                    _cl = getattr(transport, '_call_logger', None)
                    if _cl is not None and getattr(_cl, 'is_transferred', False):
                        logger.info(
                            "📞 hangup_call skipped for call {}: already transferred; "
                            "leaving the leg to the provider so the bridge survives",
                            call_id,
                        )
                        await params.result_callback({
                            "success": True,
                            "message": "Call already transferred; hangup skipped to preserve the bridge",
                            "call_id": call_id,
                        })
                        return

                # Get provider from transport - required for proper hangup handling
                provider = None
                if transport:
                    if hasattr(transport, '_call_info'):
                        call_info = getattr(transport, '_call_info', {})
                        # Try to get provider from call_info
                        provider = call_info.get("provider")
                        # If not in call_info, try callData
                        if provider is None:
                            call_data = call_info.get("callData", {})
                            if isinstance(call_data, dict):
                                provider = call_data.get("provider")
                
                # Provider is required - return error if not found
                if provider is None:
                    logger.error("❌ Provider not found in transport - cannot determine hangup method")
                    await params.result_callback({
                        "success": False,
                        "error": "Provider information not available - cannot hangup call"
                    })
                    return
                
                # Mark hangup_call as triggered in call_logger (agent ended the call)
                if transport and hasattr(transport, '_call_logger'):
                    call_logger = getattr(transport, '_call_logger')
                    if call_logger:
                        call_logger.mark_hangup_call_triggered()
                        logger.info(f"📞 Marked hangup_call as triggered for call {call_id}")
                
                # Use our SAN disconnect utility (waits for bot to finish speaking before disconnecting)
                result = await hangup_call(
                    call_id, 
                    transport=transport, 
                    wait_for_bot=True,
                    provider=provider
                )
                
                if result.get("success"):
                    logger.info(f"✅ Call {call_id} hung up successfully")
                    await params.result_callback({
                        "success": True,
                        "message": f"Call {call_id} hung up successfully",
                        "call_id": call_id
                    })
                else:
                    logger.error(f"❌ Failed to hangup call {call_id}: {result.get('error', 'Unknown error')}")
                    await params.result_callback({
                        "success": False,
                        "error": result.get('error', 'Failed to hangup call'),
                        "call_id": call_id
                    })
                    
            except Exception as e:
                logger.error(f"❌ Error in hangup_call handler: {e}")
                await params.result_callback({
                    "success": False,
                    "error": f"Error hanging up call: {str(e)}"
                })

        llm.register_function("hangup_call", handle_hangup_call)
        logger.info("✅ Registered hangup_call function using SAN utility")
        
        # Verify hangup_call is registered
        if hasattr(llm, '_functions') and llm._functions and 'hangup_call' in llm._functions:
            logger.info("✅ hangup_call function successfully registered")
        else:
            logger.warning("⚠️ hangup_call function NOT found in registered functions")

        async def handle_knowledge_base(params):
            """Handle knowledge base similarity search."""
            try:
                arguments = getattr(params, "arguments", {}) or {}
                user_query = arguments.get("user_query")
                # Prefer agent ID captured on the LLM service at start-up
                agent_id_raw = getattr(llm, "_initial_agent_id", None)
                if not agent_id_raw:
                    agent_id_raw = arguments.get("agent_id")
                top_k = arguments.get("top_k", 3)

                if user_query is None or not str(user_query).strip():
                    raise ValueError("user_query is required")

                def _sanitize(value):
                    if value is None:
                        return None
                    value_str = str(value).strip()
                    if not value_str or value_str.lower() in {"default", "assistant", "unknown", "none", "agent_1"}:
                        return None
                    return value_str

                agent_id = _sanitize(agent_id_raw)

                if agent_id is None:
                    transport = getattr(llm, "_transport", None)
                    agent_id_candidates = []
                    if transport:
                        call_info = getattr(transport, "_call_info", {}) or {}
                        logger.debug(f"📞 knowledge_base call_info: {call_info}")
                        call_data_block = call_info.get("callData", {}) if isinstance(call_info.get("callData"), dict) else {}
                        metadata_block = call_info.get("metadata", {}) if isinstance(call_info.get("metadata"), dict) else {}
                        agent_id_candidates.extend(
                            [
                                call_info.get("agent_id"),
                                call_info.get("agentId"),
                                call_data_block.get("agent_id"),
                                metadata_block.get("agent_id"),
                            ]
                        )
                        call_data = call_data_block
                        metadata = metadata_block or (
                            call_data.get("metadata") if isinstance(call_data.get("metadata"), dict) else {}
                        )
                        if isinstance(metadata, dict):
                            agent_id_candidates.append(metadata.get("agent_id"))

                    # Check LLM-level metadata
                    agent_id_candidates.append(getattr(llm, "_agent_id", None))

                    agent_config = getattr(llm, "_agent_config", None)
                    if isinstance(agent_config, dict):
                        call_data = agent_config.get("callData", {})
                        metadata = call_data.get("metadata") if isinstance(call_data, dict) else {}
                        agent_id_candidates.extend(
                            [
                                agent_config.get("agent_id"),
                                call_data.get("agent_id") if isinstance(call_data, dict) else None,
                                metadata.get("agent_id") if isinstance(metadata, dict) else None,
                            ]
                        )

                    full_agent_config = getattr(llm, "_full_agent_config", None)
                    if isinstance(full_agent_config, dict):
                        call_data = full_agent_config.get("callData", {})
                        metadata = call_data.get("metadata") if isinstance(call_data, dict) else {}
                        agent_id_candidates.extend(
                            [
                                full_agent_config.get("agent_id"),
                                call_data.get("agent_id") if isinstance(call_data, dict) else None,
                                metadata.get("agent_id") if isinstance(metadata, dict) else None,
                            ]
                        )

                    agent_id = next((candidate for candidate in map(_sanitize, agent_id_candidates) if candidate), None)

                if agent_id is None:
                    raise ValueError("agent_id is required")

                # Update arguments with sanitized agent_id for downstream observers/logs
                if hasattr(params, "arguments") and isinstance(params.arguments, dict):
                    params.arguments["agent_id"] = agent_id

                logger.debug(
                    "📚 knowledge_base resolved context agent_id='{}' (original='{}')",
                    agent_id,
                    agent_id_raw,
                )

                try:
                    top_k_int = int(top_k)
                except (TypeError, ValueError):
                    top_k_int = 3

                logger.info(
                    "📚 Running knowledge_base search user_query='{}' agent_id='{}' top_k={}",
                    user_query,
                    agent_id,
                    top_k_int,
                )

                results = await asyncio.to_thread(
                    knowledge_base,
                    str(user_query),
                    str(agent_id),
                    top_k_int,
                )

                await params.result_callback(
                    {
                        "success": True,
                        "results": results,
                        "top_k": top_k_int,
                    }
                )
            except Exception as exc:
                exc_type = type(exc).__name__
                exc_msg = str(exc)
                logger.error(
                    "❌ Error in knowledge_base handler: type='{}' message='{}'",
                    exc_type,
                    exc_msg,
                )
                logger.exception("❌ knowledge_base handler full traceback")
                await params.result_callback(
                    {
                        "success": False,
                        "error": str(exc),
                    }
                )

        disable_knowledge_base_function = bool(getattr(llm, "_disable_knowledge_base_function", False))
        if disable_knowledge_base_function:
            logger.info("📚 Skipping knowledge_base internal function registration (KB prefetch strict mode enabled)")
        else:
            llm.register_function("knowledge_base", handle_knowledge_base)
            logger.info("✅ Registered knowledge_base internal function")

    except Exception as e:
        logger.warning(f"Failed to register internal functions: {e}")

    logger.info(f"Successfully registered {len(functions_config)} dynamic functions plus internal functions")
