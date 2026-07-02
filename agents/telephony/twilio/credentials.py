from typing import Any, Dict, Optional, Tuple


def extract_twilio_creds_from_config(
    full_agent_config: Optional[dict], agent_config: Optional[dict] = None
) -> Tuple[str, str]:
    """Extract Twilio credentials from payload config only (no env fallback)."""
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
        if isinstance(creds, dict):
            account_sid = str(creds.get("account_sid", "") or "").strip()
            auth_token = str(creds.get("auth_token", "") or "").strip()
            if account_sid and auth_token:
                return account_sid, auth_token

    return "", ""


def extract_twilio_creds_from_call_info(call_info: Dict[str, Any]) -> Tuple[str, str]:
    """Extract Twilio credentials from call_info payload-derived config."""
    candidate_configs = []
    full_cfg = call_info.get("full_agent_config")
    if isinstance(full_cfg, dict):
        candidate_configs.append(full_cfg)
    call_data = call_info.get("callData")
    if isinstance(call_data, dict):
        candidate_configs.append({"callData": call_data})

    for cfg in candidate_configs:
        sid, token = extract_twilio_creds_from_config(cfg, None)
        if sid and token:
            return sid, token

    return "", ""
