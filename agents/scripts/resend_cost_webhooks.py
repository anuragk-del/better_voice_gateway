#!/usr/bin/env python3
"""
Replay cost webhooks directly from call_details.cost_data (standalone).

Usage examples:
  python3 resend_cost_webhooks.py --call-id call_6144c0ab4e88
  python3 resend_cost_webhooks.py --limit 100
  python3 resend_cost_webhooks.py --force --limit 200
  python3 resend_cost_webhooks.py --call-ids-file agents/scripts/call_id.txt
"""

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import httpx
from pymongo import MongoClient
from pymongo.errors import AutoReconnect, NetworkTimeout, ServerSelectionTimeoutError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("resend_cost_webhooks")

# call_details stores start_time/end_time as IST ISO-8601 strings (+05:30), so
# the "completed N minutes ago" cutoff must be computed in IST too.
IST_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


def _load_env_file(path: str) -> None:
    """Load KEY=VALUE pairs from a .env-like file without shell sourcing."""
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if not key:
                    continue
                # Keep already-exported shell vars authoritative.
                os.environ.setdefault(key, value)
    except Exception as exc:
        logger.warning("Failed loading env file %s: %s", path, exc)


def _bootstrap_env() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    candidates = [
        os.path.join(repo_root, "agents", ".env"),
        os.path.join(repo_root, ".env"),
    ]
    for candidate in candidates:
        _load_env_file(candidate)


_bootstrap_env()


def _get_mongo_client() -> MongoClient:
    mongo_url = os.getenv("MONGO_DB_URL", "mongodb://43.204.206.231:27017/")
    server_selection_timeout_ms = int(os.getenv("MONGO_SERVER_SELECTION_TIMEOUT_MS", "15000"))
    connect_timeout_ms = int(os.getenv("MONGO_CONNECT_TIMEOUT_MS", "15000"))
    socket_timeout_ms = int(os.getenv("MONGO_SOCKET_TIMEOUT_MS", "45000"))
    return MongoClient(
        mongo_url,
        serverSelectionTimeoutMS=server_selection_timeout_ms,
        connectTimeoutMS=connect_timeout_ms,
        socketTimeoutMS=socket_timeout_ms,
    )


def _extract_metadata(call_record: Dict[str, Any]) -> Dict[str, Any]:
    metadata = call_record.get("metadata") if isinstance(call_record.get("metadata"), dict) else {}
    call_data = call_record.get("call_data") if isinstance(call_record.get("call_data"), dict) else {}
    full_agent_config = (
        call_record.get("full_agent_config")
        if isinstance(call_record.get("full_agent_config"), dict)
        else {}
    )
    fac_call_data = (
        full_agent_config.get("callData")
        if isinstance(full_agent_config.get("callData"), dict)
        else {}
    )
    agent_config = (
        call_record.get("agent_config")
        if isinstance(call_record.get("agent_config"), dict)
        else {}
    )
    ac_call_data = (
        agent_config.get("callData")
        if isinstance(agent_config.get("callData"), dict)
        else {}
    )
    # Priority follows runtime shape in production docs.
    resolved_call_data = fac_call_data or call_data or ac_call_data
    call_data_meta = (
        resolved_call_data.get("metadata")
        if isinstance(resolved_call_data.get("metadata"), dict)
        else {}
    )
    auth = call_data_meta.get("auth") if isinstance(call_data_meta.get("auth"), dict) else {}

    call_id = str(call_record.get("call_id") or call_data_meta.get("call_id") or "")
    metadata_out: Dict[str, Any] = {
        "service_id": "voicex-ai",
        # Requirement: cost webhook session_id must be public call_id.
        "session_id": call_id,
        # company_id/workspace_id live at the top of callData (the live cost path
        # reads them there too). Check callData first, then callData.metadata, then
        # the call_record top-level / metadata.auth fallbacks, so resend matches the
        # live end-of-call send and doesn't fall back to 0.
        "company_id": int(
            resolved_call_data.get("company_id")
            or call_data_meta.get("company_id")
            or call_record.get("company_id")
            or auth.get("company_id")
            or 0
        ),
        "workspace_id": int(
            resolved_call_data.get("workspace_id")
            or call_data_meta.get("workspace_id")
            or call_record.get("workspace_id")
            or auth.get("workspace_id")
            or 0
        ),
        "agent_id": str(
            call_record.get("agent_id")
            or resolved_call_data.get("agent_id")
            or call_data_meta.get("agent_id")
            or "unknown"
        ),
        "track_id": str(call_record.get("track_id") or metadata.get("track_id") or call_data_meta.get("track_id") or "unknown"),
        "execution_id": str(call_data_meta.get("execution_id") or "unknown"),
        "call_id": call_id,
        "environment": os.getenv("ENVIRONMENT", "development"),
        "callback_url": "https://dev.tryunleashx.com/api/guest/cost-saving-webhook",
        "webhook_base_url": None,
    }

    # Map callback_url from status_callback like cost.py
    status_callback = (
        resolved_call_data.get("status_callback")
        or call_data_meta.get("status_callback")
        or metadata.get("status_callback")
    )
    if status_callback:
        try:
            parsed = urlparse(str(status_callback))
            netloc = parsed.netloc.split(":")[0].lower().strip()
            domain_mapping = {
                "dev.tryunleashx.com": "dev.tryunleashx.com",
                "devai.tryunleashx.com": "dev.tryunleashx.com",
                "www.tryunleashx.com": "www.tryunleashx.com",
                "ai.tryunleashx.com": "www.tryunleashx.com",
                "www.unleashx.in": "www.unleashx.in",
                "ai.unleashx.in": "www.unleashx.in",
            }
            mapped_domain = domain_mapping.get(netloc, netloc)
            base_url = f"{parsed.scheme}://{mapped_domain}" if parsed.scheme else f"https://{mapped_domain}"
            metadata_out["webhook_base_url"] = base_url
            metadata_out["callback_url"] = f"{base_url}/api/guest/cost-saving-webhook"
        except Exception:
            pass

    return metadata_out


def _normalize_provider(provider: str, is_llm: bool = False) -> str:
    # Send the agent-config name, lowercased. No provider remapping, so the resend
    # path matches what the live cost webhook sends.
    return str(provider).strip().lower() if provider is not None else ""


def _get_assistant_config(call_record: Dict[str, Any]) -> Dict[str, Any]:
    """Find the assistant config (stt/tts/llm blocks) inside the stored call record.

    Mirrors agents/utils/cost.py: checks full_agent_config first, then agent_config,
    handling both the flat `assistant` shape and the nested
    callData.agent_details.assistant shape.
    """
    for cfg_key in ("full_agent_config", "agent_config"):
        cfg = call_record.get(cfg_key)
        if not isinstance(cfg, dict):
            continue
        assistant = cfg.get("assistant")
        if isinstance(assistant, dict):
            return assistant
        call_data = cfg.get("callData") if isinstance(cfg.get("callData"), dict) else {}
        agent_details = call_data.get("agent_details") if isinstance(call_data.get("agent_details"), dict) else {}
        assistant = agent_details.get("assistant") if isinstance(agent_details, dict) else None
        if isinstance(assistant, dict):
            return assistant
    return {}


def _provider_from_config(call_record: Dict[str, Any], service_key: str) -> str:
    """Provider name from agent config for a service (stt/tts/llm). Exact, no lowering."""
    assistant = _get_assistant_config(call_record)
    block = assistant.get(service_key) if isinstance(assistant, dict) else None
    if not isinstance(block, dict):
        return ""
    name = block.get("service") or block.get("provider")
    return name if name is not None else ""


def _model_from_config(call_record: Dict[str, Any], service_key: str) -> str:
    """Model name from agent config for a service (stt/tts/llm). Exact, no lowering."""
    assistant = _get_assistant_config(call_record)
    block = assistant.get(service_key) if isinstance(assistant, dict) else None
    if not isinstance(block, dict):
        return ""
    name = block.get("model_name") or block.get("model")
    return name if name is not None else ""


def _stt_language_from_config(call_record: Dict[str, Any]) -> str:
    assistant = _get_assistant_config(call_record)
    block = assistant.get("stt") if isinstance(assistant, dict) else None
    if not isinstance(block, dict):
        return ""
    lang = block.get("language")
    return (lang or "").strip().lower() if isinstance(lang, str) else ""


def _resolve_stt_model_for_cost(call_record: Dict[str, Any], stt_provider: str, stt_model: str) -> str:
    """Deepgram nova-3 -> nova-3-multilingual/-monolingual based on configured language.
    Mirrors agents/utils/cost.py so live and resend agree.
    """
    if not stt_provider or not stt_model:
        return stt_model or ""
    provider_lower = (stt_provider if isinstance(stt_provider, str) else "").strip().lower()
    model_str = (stt_model if isinstance(stt_model, str) else str(stt_model)).strip().lower()
    if provider_lower != "deepgram":
        return stt_model
    model_normalized = model_str.replace(" ", "-")
    is_nova3 = model_normalized == "nova-3" or model_normalized.startswith("nova-3-")
    if not is_nova3:
        return stt_model
    language = _stt_language_from_config(call_record)
    if language in ("multi", "multilingual"):
        return "nova-3-multilingual"
    return "nova-3-monolingual"


def _service_payload(
    *,
    call_record: Dict[str, Any],
    service_name: str,
    provider: str,
    model: str,
    usage: List[Dict[str, Any]],
) -> Dict[str, Any]:
    meta = _extract_metadata(call_record)
    provider = _normalize_provider(provider, is_llm=(service_name == "llm"))
    model = str(model or "").strip().lower()
    return {
        "service_id": meta["service_id"],
        "session_id": meta["session_id"],
        "company_id": meta["company_id"],
        "workspace_id": meta["workspace_id"],
        "callback_url": meta.get("callback_url") or "https://dev.tryunleashx.com/api/guest/cost-saving-webhook",
        "event_type": "cost_data",
        "source": "voice_agent",
        "metadata": {
            "agent_id": meta["agent_id"],
            "track_id": meta["track_id"],
            "execution_id": meta["execution_id"],
            "call_id": meta["call_id"],
            "Voice_infra": "3",
            "note": "",
            "service_name": service_name,
            "provider": provider,
            "model": model,
        },
        "config": {
            "service_name": service_name,
            "provider": provider,
            "model": model,
            "usage": usage,
        },
        "environment": meta["environment"],
    }


async def _post_with_retry(client: httpx.AsyncClient, webhook_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    result = {"sent": False, "status_code": None, "error": None, "webhook_url": webhook_url}
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.post(webhook_url, json=payload, timeout=10.0)
            result["status_code"] = resp.status_code
            if resp.is_success:
                result["sent"] = True
                return result
            result["error"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if attempt < max_attempts and retryable:
                await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                continue
            return result
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                continue
            return result
    return result


def _cost_components(call_record: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    cost_data = call_record.get("cost_data") or {}
    return (
        cost_data.get("stt") or {},
        cost_data.get("llm") or {},
        cost_data.get("tts") or {},
    )


async def _resend_for_record(call_record: Dict[str, Any], webhook_url: str) -> Dict[str, Dict[str, Any]]:
    # Keep post target same as production cost.py behavior.
    target_webhook_url = (webhook_url or "").strip() or "http://35.200.218.16:8002/webhook"

    stt, llm, tts = _cost_components(call_record)
    # Provider/model come from the agent config (exact configured name), falling back
    # to whatever was stored in cost_data only when the config block is missing.
    # _service_payload lowercases both before sending.
    stt_provider = str(_provider_from_config(call_record, "stt") or stt.get("provider") or "")
    stt_model = str(_model_from_config(call_record, "stt") or stt.get("model") or "")
    stt_model = _resolve_stt_model_for_cost(call_record, stt_provider, stt_model)
    llm_provider = str(_provider_from_config(call_record, "llm") or llm.get("provider") or "")
    llm_model = str(_model_from_config(call_record, "llm") or llm.get("model") or "")
    tts_provider = str(_provider_from_config(call_record, "tts") or tts.get("provider") or "")
    tts_model = str(_model_from_config(call_record, "tts") or tts.get("model") or "")

    stt_minutes = float(stt.get("duration_minutes") or 0.0)
    llm_uncached_input = int(llm.get("input_tokens") or 0)
    llm_cached_input = int(llm.get("cache_input_tokens") or 0)
    llm_output = int(llm.get("output_tokens") or 0)
    tts_chars = int(tts.get("characters") or 0)

    llm_usage: List[Dict[str, Any]] = []
    if llm_uncached_input > 0:
        llm_usage.append({"type": "token", "value": llm_uncached_input, "metric": "input"})
    if llm_cached_input > 0:
        llm_usage.append({"type": "token", "value": llm_cached_input, "metric": "cached_input"})
    if llm_output > 0:
        llm_usage.append({"type": "token", "value": llm_output, "metric": "output"})
    if not llm_usage:
        llm_usage = [{"type": "token", "value": 0, "metric": "input"}]

    payloads = {
        "stt": _service_payload(
            call_record=call_record,
            service_name="stt",
            provider=stt_provider,
            model=stt_model,
            usage=[{"type": "minutes", "value": stt_minutes, "metric": "audio"}],
        ),
        "llm": _service_payload(
            call_record=call_record,
            service_name="llm",
            provider=llm_provider,
            model=llm_model,
            usage=llm_usage,
        ),
        "tts": _service_payload(
            call_record=call_record,
            service_name="tts",
            provider=tts_provider,
            model=tts_model,
            usage=[{"type": "characters", "value": tts_chars, "metric": "input"}],
        ),
    }

    async with httpx.AsyncClient() as client:
        stt_res = await _post_with_retry(client, target_webhook_url, payloads["stt"])
        llm_res = await _post_with_retry(client, target_webhook_url, payloads["llm"])
        tts_res = await _post_with_retry(client, target_webhook_url, payloads["tts"])
    return {"stt": stt_res, "llm": llm_res, "tts": tts_res}


def _read_call_ids_from_file(path: str) -> List[str]:
    if not path:
        return []
    call_ids: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            cid = raw.strip()
            if not cid or cid.startswith("#"):
                continue
            call_ids.append(cid)
    return call_ids


def _build_query(call_id: str, force: bool, lookback_hours: int, min_age_minutes: int) -> Dict[str, Any]:
    base = {
        "cost_data": {"$exists": True, "$ne": {}},
    }
    if call_id:
        base["call_id"] = call_id
        return base

    if force:
        return base

    now_utc = datetime.now(timezone.utc)
    # Lower bound on `timestamp` (UTC, call-initiation time) keeps the scan
    # bounded so Atlas can use the timestamp index efficiently.
    min_ts = (now_utc - timedelta(hours=max(1, lookback_hours))).isoformat()
    # Completion cutoff: end_time is the IST hangup time. Only resend for calls
    # that ended at least `min_age_minutes` ago, computed in IST to match the
    # stored +05:30 ISO strings. This guarantees the call is finished (end_time
    # only exists for completed calls) and its final cost sync has flushed.
    now_ist = now_utc.astimezone(IST_TIMEZONE)
    max_end_ist = (now_ist - timedelta(minutes=max(0, min_age_minutes))).isoformat()

    # Default batch mode: only completed calls with missing/failed webhook delivery.
    return {
        "$and": [
            base,
            {"timestamp": {"$gte": min_ts}},
            # end_time present + ended >= min_age ago. String compare is valid
            # because all end_time values share the same IST (+05:30) offset.
            {"end_time": {"$exists": True, "$ne": None, "$lte": max_end_ist}},
            {
                "$or": [
                    {"cost_webhooks_sent": {"$ne": True}},
                    {"cost_webhook_results": {"$exists": False}},
                    {"cost_webhook_results.stt.sent": {"$ne": True}},
                    {"cost_webhook_results.llm.sent": {"$ne": True}},
                    {"cost_webhook_results.tts.sent": {"$ne": True}},
                ]
            },
        ]
    }


def _fetch_candidates(
    call_id: str,
    limit: int,
    force: bool,
    db_name: str,
    collection_name: str,
    lookback_hours: int,
    sort_by_timestamp: bool,
    min_age_minutes: int,
) -> List[Dict[str, Any]]:
    query = _build_query(
        call_id=call_id,
        force=force,
        lookback_hours=lookback_hours,
        min_age_minutes=min_age_minutes,
    )
    projection = {
        "_id": 0,
        "call_id": 1,
        "session_id": 1,
        "agent_id": 1,
        "company_id": 1,
        "workspace_id": 1,
        "track_id": 1,
        "metadata": 1,
        "call_data": 1,
        "full_agent_config": 1,
        "agent_config": 1,
        "cost_data": 1,
        "start_time": 1,
        "end_time": 1,
    }

    # Retry transient Atlas/network timeouts during read.
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        client = _get_mongo_client()
        try:
            db = client[db_name]
            calls = db[collection_name]
            max_time_ms_env = os.getenv("MONGO_FIND_MAX_TIME_MS", "").strip()
            find_kwargs: Dict[str, Any] = {"projection": projection}
            if max_time_ms_env:
                try:
                    find_kwargs["max_time_ms"] = int(max_time_ms_env)
                except ValueError:
                    pass

            cursor = calls.find(query, **find_kwargs)
            if sort_by_timestamp:
                cursor = cursor.sort("timestamp", 1)
            cursor = cursor.batch_size(min(max(limit, 1), 25)).limit(limit)
            return list(cursor)
        except (NetworkTimeout, ServerSelectionTimeoutError, AutoReconnect) as exc:
            if attempt >= max_attempts:
                logger.error("Mongo fetch failed after %s attempts: %s", attempt, exc)
                raise
            wait_seconds = 1.5 * attempt
            logger.warning(
                "Mongo fetch timeout (attempt %s/%s): %s. Retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                wait_seconds,
            )
            # Use sync sleep to keep function simple/non-async.
            import time
            time.sleep(wait_seconds)
        finally:
            client.close()

    return []


def _all_sent(results: Dict[str, Dict[str, Any]]) -> bool:
    if not isinstance(results, dict) or not results:
        return False
    return all((results.get(k) or {}).get("sent") is True for k in ("stt", "llm", "tts"))


def _update_results_in_calls(
    call_id: str,
    session_id: str,
    results: Dict[str, Dict[str, Any]],
    all_sent: bool,
    db_name: str,
    collection_name: str,
) -> None:
    client = _get_mongo_client()
    try:
        db = client[db_name]
        calls = db[collection_name]
        selector: Dict[str, Any]
        if call_id and session_id:
            selector = {"$or": [{"call_id": call_id}, {"session_id": session_id}]}
        elif call_id:
            selector = {"call_id": call_id}
        else:
            selector = {"session_id": session_id}
        calls.update_one(
            selector,
            {
                "$set": {
                    "cost_webhook_results": results,
                    "cost_webhooks_sent": bool(all_sent),
                    "cost_webhook_updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
        )
    finally:
        client.close()


def _mongo_debug(call_id: str, db_name: str, collection_name: str) -> None:
    client = _get_mongo_client()
    try:
        mongo_url = os.getenv("MONGO_DB_URL", "mongodb://43.204.206.231:27017/")
        safe_url = mongo_url.split("@")[-1] if "@" in mongo_url else mongo_url
        db = client[db_name]
        calls = db[collection_name]
        logger.info("Mongo target: %s / db=%s / collection=%s", safe_url, db_name, collection_name)
        if call_id:
            total_call = calls.count_documents({"call_id": call_id})
            with_cost = calls.count_documents({"call_id": call_id, "cost_data": {"$exists": True, "$ne": {}}})
            logger.info("Debug call_id=%s | docs=%s | docs_with_cost_data=%s", call_id, total_call, with_cost)
    finally:
        client.close()


async def _run(
    call_id: str,
    limit: int,
    force: bool,
    db_name: str,
    collection_name: str,
    lookback_hours: int,
    sort_by_timestamp: bool,
    debug: bool,
    call_ids_file: str,
    min_age_minutes: int,
) -> int:
    # Fixed destination endpoint (same as cost.py); callback_url is part of payload.
    webhook_url = os.getenv("COST_WEBHOOK_URL", "http://35.200.218.16:8002/webhook").strip()
    if debug:
        _mongo_debug(call_id, db_name, collection_name)

    candidates: List[Dict[str, Any]] = []
    if call_ids_file:
        # File mode: force-resend every call_id listed, regardless of prior delivery.
        ids = _read_call_ids_from_file(call_ids_file)
        if not ids:
            logger.info("No call_ids found in file: %s", call_ids_file)
            return 0
        logger.info("Loaded %s call_id(s) from %s", len(ids), call_ids_file)
        for cid in ids:
            docs = _fetch_candidates(
                call_id=cid,
                limit=1,
                force=True,
                db_name=db_name,
                collection_name=collection_name,
                lookback_hours=lookback_hours,
                sort_by_timestamp=False,
                min_age_minutes=min_age_minutes,
            )
            if not docs:
                logger.warning("No call_details doc with cost_data for call_id=%s", cid)
                continue
            candidates.extend(docs)
    else:
        candidates = _fetch_candidates(
            call_id=call_id,
            limit=limit,
            force=force,
            db_name=db_name,
            collection_name=collection_name,
            lookback_hours=lookback_hours,
            sort_by_timestamp=sort_by_timestamp,
            min_age_minutes=min_age_minutes,
        )
    if not candidates:
        logger.info("No matching call records found.")
        return 0

    logger.info(f"Found {len(candidates)} call(s) to process.")
    success = 0
    failed = 0

    for doc in candidates:
        cid = str(doc.get("call_id") or "")
        sid = str(doc.get("session_id") or "")
        if not cid:
            logger.warning(f"Skipping record without call_id (session_id={sid}).")
            failed += 1
            continue

        try:
            logger.info(f"Re-sending cost webhooks for call_id={cid}, session_id={sid}")
            results = await _resend_for_record(doc, webhook_url=webhook_url)
            sent_ok = _all_sent(results)
            _update_results_in_calls(
                cid,
                sid,
                results,
                sent_ok,
                db_name=db_name,
                collection_name=collection_name,
            )
            if sent_ok:
                success += 1
                logger.info(f"SUCCESS: {cid}")
            else:
                failed += 1
                logger.warning(f"FAILED: {cid} | results={results}")
        except Exception as exc:
            failed += 1
            logger.exception(f"ERROR processing call {cid}: {exc}")

    logger.info(f"Done. success={success}, failed={failed}, total={len(candidates)}")
    return 0 if failed == 0 else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay cost webhooks from persisted call_details.cost_data")
    parser.add_argument("--call-id", default="", help="Single call_id to process")
    parser.add_argument("--limit", type=int, default=50, help="Max calls to process in batch mode")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Process all calls with cost_data, even if cost_webhooks_sent=true",
    )
    parser.add_argument("--db-name", default=os.getenv("MONGO_DB_NAME", "unleashx_calls"), help="Mongo database name")
    parser.add_argument("--collection-name", default=os.getenv("MONGO_CALLS_COLLECTION", "call_details"), help="Mongo calls collection name")
    parser.add_argument("--lookback-hours", type=int, default=24, help="Batch mode lookback window on timestamp")
    parser.add_argument(
        "--min-age-minutes",
        type=int,
        default=5,
        help=(
            "Batch mode: only resend for calls that COMPLETED at least this many "
            "minutes ago (end_time <= now_IST - min_age). Filters on the IST "
            "end_time (hangup) field, so still-running calls and just-finished "
            "calls whose cost_data is only partially synced are skipped. Set to "
            "0 to include calls that just ended."
        ),
    )
    parser.add_argument("--no-sort", action="store_true", help="Disable timestamp sort for faster batch scan")
    parser.add_argument("--debug", action="store_true", help="Print Mongo target and match counts")
    parser.add_argument(
        "--call-ids-file",
        default="",
        help="Path to a text file with one call_id per line. Each is force-resent regardless of prior delivery.",
    )
    args = parser.parse_args()

    if args.limit <= 0:
        logger.error("--limit must be > 0")
        return 1

    try:
        return asyncio.run(
            _run(
                call_id=args.call_id.strip(),
                limit=args.limit,
                force=args.force,
                db_name=args.db_name.strip() or "unleashx_calls",
                collection_name=args.collection_name.strip() or "call_details",
                lookback_hours=max(1, int(args.lookback_hours)),
                sort_by_timestamp=not args.no_sort,
                debug=args.debug,
                call_ids_file=args.call_ids_file.strip(),
                min_age_minutes=max(0, int(args.min_age_minutes)),
            )
        )
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

