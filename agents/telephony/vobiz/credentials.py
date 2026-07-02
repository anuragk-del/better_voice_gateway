"""Vobiz credential extraction from agent config (mirrors Plivo's helper)."""

from typing import Any, Dict, Optional, Tuple


def _read_creds(creds: Dict[str, Any]) -> Tuple[str, str]:
    """Return (auth_id, auth_token) from a single telephony_creds dict.

    Accepts multiple key conventions for robustness:
      - camelCase  : ``authId`` / ``authToken``  (Plivo-style)
      - snake_case : ``auth_id`` / ``auth_token``
      - Header form: ``X-Auth-ID`` / ``X-Auth-Token``  (Vobiz REST headers)
    """
    if not isinstance(creds, dict):
        return "", ""
    auth_id = str(
        creds.get("authId")
        or creds.get("auth_id")
        or creds.get("X-Auth-ID")
        or creds.get("x_auth_id")
        or ""
    ).strip()
    auth_token = str(
        creds.get("authToken")
        or creds.get("auth_token")
        or creds.get("X-Auth-Token")
        or creds.get("x_auth_token")
        or ""
    ).strip()
    return auth_id, auth_token


def extract_vobiz_creds_from_config(
    full_agent_config: Optional[dict],
    agent_config: Optional[dict] = None,
) -> Tuple[str, str]:
    """Extract Vobiz credentials from the agent config (no env fallback).

    Probes ``assistant.telephony_creds`` first since that's where the dashboard
    writes per-agent credentials, then falls back to ``callData.telephony_creds``
    and the top-level ``agent_config.telephony_creds`` for older payload shapes.
    Returns the first non-empty (auth_id, auth_token) pair found, else ("", "").
    """
    candidate_paths = []
    if isinstance(full_agent_config, dict):
        cd = full_agent_config.get("callData", {})
        if isinstance(cd, dict):
            candidate_paths.extend(
                [
                    cd.get("agent_details", {})
                    .get("assistant", {})
                    .get("telephony_creds", {}),
                    cd.get("metadata", {})
                    .get("agent_details", {})
                    .get("assistant", {})
                    .get("telephony_creds", {}),
                    cd.get("telephony_creds", {}),
                ]
            )
    if isinstance(agent_config, dict):
        candidate_paths.extend(
            [
                agent_config.get("assistant", {}).get("telephony_creds", {}),
                agent_config.get("telephony_creds", {}),
            ]
        )

    for creds in candidate_paths:
        auth_id, auth_token = _read_creds(creds)
        if auth_id and auth_token:
            return auth_id, auth_token

    return "", ""


def extract_vobiz_creds_from_call_info(call_info: Dict[str, Any]) -> Tuple[str, str]:
    """Extract Vobiz credentials from a transport ``_call_info`` block."""
    if not isinstance(call_info, dict):
        return "", ""
    candidate_configs = []
    full_cfg = call_info.get("full_agent_config")
    if isinstance(full_cfg, dict):
        candidate_configs.append(full_cfg)
    call_data = call_info.get("callData")
    if isinstance(call_data, dict):
        candidate_configs.append({"callData": call_data})

    for cfg in candidate_configs:
        auth_id, auth_token = extract_vobiz_creds_from_config(cfg, None)
        if auth_id and auth_token:
            return auth_id, auth_token

    return "", ""
