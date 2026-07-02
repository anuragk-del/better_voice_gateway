from typing import Any, Dict, Optional, Tuple


def _read_creds(creds: Dict[str, Any]) -> Tuple[str, str]:
    """Return (authId, authToken) from a single telephony_creds dict.

    Accepts both Plivo's camelCase (``authId``/``authToken``) and snake_case
    fallback (``auth_id``/``auth_token``) for robustness.
    """
    if not isinstance(creds, dict):
        return "", ""
    auth_id = str(
        creds.get("authId")
        or creds.get("auth_id")
        or ""
    ).strip()
    auth_token = str(
        creds.get("authToken")
        or creds.get("auth_token")
        or ""
    ).strip()
    return auth_id, auth_token


def extract_plivo_creds_from_config(
    full_agent_config: Optional[dict], agent_config: Optional[dict] = None
) -> Tuple[str, str]:
    """Extract Plivo credentials from payload config only (no env fallback)."""
    candidate_paths = []
    if isinstance(full_agent_config, dict):
        candidate_paths.extend(
            [
                full_agent_config.get("callData", {})
                .get("agent_details", {})
                .get("assistant", {})
                .get("telephony_creds", {}),
                full_agent_config.get("callData", {})
                .get("metadata", {})
                .get("agent_details", {})
                .get("assistant", {})
                .get("telephony_creds", {}),
                full_agent_config.get("callData", {}).get("telephony_creds", {}),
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


def extract_plivo_creds_from_call_info(call_info: Dict[str, Any]) -> Tuple[str, str]:
    """Extract Plivo credentials from call_info payload-derived config."""
    candidate_configs = []
    full_cfg = call_info.get("full_agent_config")
    if isinstance(full_cfg, dict):
        candidate_configs.append(full_cfg)
    call_data = call_info.get("callData")
    if isinstance(call_data, dict):
        candidate_configs.append({"callData": call_data})

    for cfg in candidate_configs:
        auth_id, auth_token = extract_plivo_creds_from_config(cfg, None)
        if auth_id and auth_token:
            return auth_id, auth_token

    return "", ""
