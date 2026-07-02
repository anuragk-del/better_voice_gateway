"""Ozonetel telephony integration - triggers outbound calls via Ozonetel API."""

import os
import json
import uuid
from typing import Optional, Dict, Any
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loguru import logger

from agents.utils.http_client_pool import HTTPClientPool


# Ozonetel API configuration from environment variables
OZONETEL_API_KEY = os.getenv("OZONETEL_API_KEY", "")
OZONETEL_API_URL = os.getenv(
    "OZONETEL_API_URL",
    "https://in1-ccaas-api.ozonetel.com/ca_apis/AddCampaignData"
)
OZONETEL_CAMPAIGN_NAME = os.getenv("OZONETEL_CAMPAIGN_NAME", "UX_outbound")
OZONETEL_USER_NAME = os.getenv("OZONETEL_USER_NAME", "unleashx")

# Per-account credentials. Unleashx campaigns start with "UX_", Bajaj with "BJ_".
# UX vars fall back to the legacy OZONETEL_API_KEY/OZONETEL_USER_NAME for backward compat.
OZONETEL_UX_API_KEY = os.getenv("OZONETEL_UX_API_KEY", OZONETEL_API_KEY)
OZONETEL_UX_USER_NAME = os.getenv("OZONETEL_UX_USER_NAME", OZONETEL_USER_NAME)
OZONETEL_BJ_API_KEY = os.getenv("OZONETEL_BJ_API_KEY", "")
OZONETEL_BJ_USER_NAME = os.getenv("OZONETEL_BJ_USER_NAME", "")


def _resolve_account_credentials(campaign_name: Optional[str]) -> tuple[str, str, str, str]:
    """Pick (api_key, user_name, account_label, env_prefix) based on campaign name prefix.

    Bajaj campaigns start with "BJ_"; everything else uses Unleashx credentials.
    Match is case-insensitive to tolerate minor config typos.
    """
    prefix_source = (campaign_name or "").strip().upper()
    if prefix_source.startswith("BJ_"):
        return OZONETEL_BJ_API_KEY, OZONETEL_BJ_USER_NAME, "bajaj", "BJ"
    return OZONETEL_UX_API_KEY, OZONETEL_UX_USER_NAME, "unleashx", "UX"

# Control whether to use campaign name from config or always use default
# Set to "false" in env to always use OZONETEL_CAMPAIGN_NAME (ignoring config)
# Defaults to "true" to allow config campaign names
USE_CONFIG_CAMPAIGN_NAME = os.getenv("USE_CONFIG_CAMPAIGN_NAME", "true").lower() in ("true", "1", "yes")


async def trigger_ozonetel_call(
    phone_number: str,
    agent_config: Optional[Dict[str, Any]] = None,
    full_agent_config: Optional[Dict[str, Any]] = None,
    call_session_id: Optional[str] = None,
    campaign_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Trigger an outbound call via Ozonetel API.
    
    Args:
        phone_number: Phone number to call (without country code prefix, e.g., "917860722131")
        agent_config: Agent configuration dictionary
        full_agent_config: Full agent configuration with callData
        call_session_id: Optional call session ID to pass through to Asterisk (via "Name" field)
        campaign_name: Optional campaign name (if not provided, uses default from env)
        
    Returns:
        Dict with API response or error information
    """
    if not phone_number:
        error_msg = "Phone number is required"
        logger.error(f"❌ {error_msg}")
        return {"error": error_msg, "success": False}
    
    # Extract only the last 10 digits from phone number
    # Remove all non-digit characters first, then take last 10 digits
    digits_only = ''.join(filter(str.isdigit, phone_number))
    if len(digits_only) < 10:
        error_msg = f"Phone number must contain at least 10 digits, got {len(digits_only)}"
        logger.error(f"❌ {error_msg}")
        return {"error": error_msg, "success": False}
    
    phone_number_clean = digits_only[-10:]  # Take only last 10 digits
    logger.debug(f"📞 Original phone number: {phone_number}, cleaned (last 10 digits): {phone_number_clean}")
    
    # Use provided call_session_id or generate one
    # The call_session_id is passed in the "Name" field to Ozonetel
    # This allows Asterisk to extract it and match the call config
    if not call_session_id:
        call_session_id = f"ozonetel_{uuid.uuid4().hex}"
    
    # Determine campaign name based on USE_CONFIG_CAMPAIGN_NAME setting
    final_campaign_name = OZONETEL_CAMPAIGN_NAME  # Default
    
    if USE_CONFIG_CAMPAIGN_NAME:
        # Extract campaign_name from config if allowed and not directly provided
        if not campaign_name:
            if full_agent_config and "callData" in full_agent_config:
                campaign_name = full_agent_config["callData"].get("campaign_name")
            if not campaign_name and agent_config and "callData" in agent_config:
                campaign_name = agent_config["callData"].get("campaign_name")
        
        # Use config campaign name if found, otherwise use default
        if campaign_name:
            final_campaign_name = campaign_name
            logger.info(f"📋 Using campaign_name from config: {final_campaign_name}")
        else:
            logger.debug(f"📋 Using default campaign_name from env: {final_campaign_name}")
    else:
        # USE_CONFIG_CAMPAIGN_NAME is false - always use default from env
        logger.info(f"📋 USE_CONFIG_CAMPAIGN_NAME=false - using default campaign_name from env: {final_campaign_name}")
    
    # Resolve account credentials from campaign prefix (UX_ → unleashx, BJ_ → bajaj).
    api_key, user_name, account_label, env_prefix = _resolve_account_credentials(final_campaign_name)
    if not api_key or not user_name:
        error_msg = (
            f"Ozonetel credentials for account '{account_label}' not configured "
            f"(check OZONETEL_{env_prefix}_API_KEY / OZONETEL_{env_prefix}_USER_NAME env vars)"
        )
        logger.error(f"❌ {error_msg}")
        return {"error": error_msg, "success": False}

    # Prepare Ozonetel API payload
    # Pass call_session_id in "Name" field so it can be extracted by Asterisk
    payload = {
        "campaignName": final_campaign_name,
        "phoneNumber": phone_number_clean,
        "Name": call_session_id,  # Pass call_session_id for matching
        "action": "start",
        "userName": user_name,
    }

    logger.info(
        f"🚀 Triggering Ozonetel call with session_id: {call_session_id}, "
        f"campaign: {final_campaign_name}, account: {account_label}"
    )

    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "apiKey": api_key,
    }
    
    logger.info(f"🚀 Triggering Ozonetel outbound call to {phone_number}")
    logger.debug(f"📦 Ozonetel API payload: {json.dumps(payload)}")
    
    try:
        # Get HTTP client pool instance
        http_pool = await HTTPClientPool.get_instance()
        session = http_pool.get_aiohttp_session()
        
        # Make API call to Ozonetel
        async with session.post(
            OZONETEL_API_URL,
            json=payload,
            headers=headers,
            timeout=30.0,
        ) as response:
            response_text = await response.text()
            
            if response.status == 200:
                try:
                    response_data = await response.json()
                    logger.info(f"✅ Ozonetel call triggered successfully: {response_data}")
                    return {"success": True, "response": response_data}
                except json.JSONDecodeError:
                    logger.warning(f"⚠️ Ozonetel API returned non-JSON response: {response_text}")
                    return {"success": True, "response": {"raw": response_text}}
            else:
                error_msg = f"Ozonetel API returned status {response.status}: {response_text}"
                logger.error(f"❌ {error_msg}")
                return {"error": error_msg, "success": False, "status_code": response.status}
                
    except Exception as e:
        error_msg = f"Error calling Ozonetel API: {str(e)}"
        logger.error(f"❌ {error_msg}")
        import traceback
        logger.error(traceback.format_exc())
        return {"error": error_msg, "success": False}


def setup_ozonetel_routes(app: FastAPI):
    """Setup FastAPI routes for Ozonetel telephony integration.
    
    Args:
        app: FastAPI app instance
    
    Usage:
        In connection.py's setup_routes() method, add:
        
        from agents.telephony.ozonetel import setup_ozonetel_routes
        setup_ozonetel_routes(self.app)
    """
    
    @app.post("/ozonetel/trigger-call")
    async def ozonetel_trigger_call(request_data: dict):
        """Trigger an outbound call via Ozonetel API.
        
        Request Body:
            - phone_number (required): Phone number to call
            - agent_config (optional): Agent configuration
            - full_agent_config (optional): Full agent configuration with callData
        
        Returns:
            JSON response with call trigger result
        """
        try:
            # Extract phone number from request
            phone_number = request_data.get("phone_number")
            
            # Try to get phone number from agent config if not directly provided
            if not phone_number:
                full_agent_config = request_data.get("full_agent_config")
                if full_agent_config and "callData" in full_agent_config:
                    phone_number = full_agent_config["callData"].get("to_phone") or full_agent_config["callData"].get("phone_number")
                
                if not phone_number:
                    agent_config = request_data.get("agent_config")
                    if agent_config and "callData" in agent_config:
                        phone_number = agent_config["callData"].get("to_phone") or agent_config["callData"].get("phone_number")
            
            if not phone_number:
                return JSONResponse(
                    status_code=400,
                    content={"error": "phone_number is required (provide directly or in agent_config.callData)"}
                )
            
            # Get agent configs from request
            agent_config = request_data.get("agent_config")
            full_agent_config = request_data.get("full_agent_config")
            
            # Extract campaign_name from agent config (only if USE_CONFIG_CAMPAIGN_NAME is true)
            campaign_name = None
            if USE_CONFIG_CAMPAIGN_NAME:
                if full_agent_config and "callData" in full_agent_config:
                    campaign_name = full_agent_config["callData"].get("campaign_name")
                if not campaign_name and agent_config and "callData" in agent_config:
                    campaign_name = agent_config["callData"].get("campaign_name")
            
            # Trigger the call
            result = await trigger_ozonetel_call(
                phone_number=phone_number,
                agent_config=agent_config,
                full_agent_config=full_agent_config,
                campaign_name=campaign_name,
            )
            
            if result.get("success"):
                return JSONResponse(
                    status_code=200,
                    content={
                        "success": True,
                        "message": f"Ozonetel call triggered to {phone_number}",
                        "response": result.get("response"),
                    }
                )
            else:
                status_code = result.get("status_code", 500)
                return JSONResponse(
                    status_code=status_code,
                    content={
                        "success": False,
                        "error": result.get("error", "Unknown error"),
                    }
                )
                
        except Exception as e:
            logger.error(f"❌ Error in Ozonetel trigger call endpoint: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return JSONResponse(
                status_code=500,
                content={"error": f"Internal server error: {str(e)}"}
            )
    
    logger.info("✅ Ozonetel routes registered at /ozonetel/trigger-call")


async def handle_provider_8_call(
    request_data: dict,
    call_session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Handle provider 8 (Ozonetel) call trigger.
    
    This function is called from the main trigger-call endpoint when provider is 8.
    It extracts phone number and campaign_name from agent config and triggers Ozonetel API.
    
    Args:
        request_data: Request data dictionary with agent config and call details
        call_session_id: Optional call session ID to pass through to Asterisk
        
    Returns:
        Dict with trigger result
    """
    # Extract phone number from agent config
    phone_number = None
    
    # Try full_agent_config first
    full_agent_config = request_data.get("full_agent_config")
    if full_agent_config and "callData" in full_agent_config:
        phone_number = (
            full_agent_config["callData"].get("to_phone") 
            or full_agent_config["callData"].get("phone_number")
        )
    
    # Try agent_config as fallback
    if not phone_number:
        agent_config = request_data.get("agent_config")
        if agent_config and "callData" in agent_config:
            phone_number = (
                agent_config["callData"].get("to_phone") 
                or agent_config["callData"].get("phone_number")
            )
    
    # Try direct to_phone or phone_number from request
    if not phone_number:
        phone_number = request_data.get("to_phone") or request_data.get("phone_number")
    
    if not phone_number:
        error_msg = "Phone number not found in agent config (callData.to_phone or callData.phone_number)"
        logger.error(f"❌ {error_msg}")
        await _send_ozonetel_failure_log(
            agent_config=full_agent_config,
            error_reason=error_msg,
            from_phone=request_data.get("from_phone", "") or "",
            to_phone=phone_number or "",
            call_id=call_session_id,
        )
        return {"error": error_msg, "success": False}

    # Extract campaign_name from agent config (only if USE_CONFIG_CAMPAIGN_NAME is true)
    campaign_name = None
    if USE_CONFIG_CAMPAIGN_NAME:
        if full_agent_config and "callData" in full_agent_config:
            campaign_name = full_agent_config["callData"].get("campaign_name")
        if not campaign_name:
            agent_config = request_data.get("agent_config")
            if agent_config and "callData" in agent_config:
                campaign_name = agent_config["callData"].get("campaign_name")

    logger.info(f"📞 Provider 8 (Ozonetel) detected - triggering call to {phone_number}")
    if USE_CONFIG_CAMPAIGN_NAME and campaign_name:
        logger.info(f"📋 Using campaign_name from config: {campaign_name}")
    elif not USE_CONFIG_CAMPAIGN_NAME:
        logger.info(f"📋 USE_CONFIG_CAMPAIGN_NAME=false - will use default campaign_name")

    # Trigger Ozonetel call with call_session_id and campaign_name
    result = await trigger_ozonetel_call(
        phone_number=phone_number,
        agent_config=request_data.get("agent_config"),
        full_agent_config=full_agent_config,
        call_session_id=call_session_id,
        campaign_name=campaign_name,
    )

    if not result.get("success"):
        from_phone_for_log = request_data.get("from_phone", "") or ""
        if not from_phone_for_log and full_agent_config and "callData" in full_agent_config:
            from_phone_for_log = full_agent_config["callData"].get("from_phone", "") or ""
        await _send_ozonetel_failure_log(
            agent_config=full_agent_config,
            error_reason=result.get("error") or "Ozonetel API call failed",
            from_phone=from_phone_for_log,
            to_phone=phone_number,
            call_id=call_session_id,
        )

    return result


async def _send_ozonetel_failure_log(
    *,
    agent_config: Optional[Dict[str, Any]],
    error_reason: str,
    from_phone: str,
    to_phone: str,
    call_id: Optional[str] = None,
) -> None:
    """Best-effort wrapper around ``send_telephony_failure_log`` so a logging
    failure can never break the Ozonetel trigger's own error response."""
    try:
        from agents.services.call_logger import send_telephony_failure_log

        await send_telephony_failure_log(
            agent_config=agent_config,
            error_reason=error_reason,
            from_phone=from_phone,
            to_phone=to_phone,
            provider=8,
            call_id=call_id,
        )
    except Exception as log_err:
        logger.warning(f"⚠️ Ozonetel failure log dispatch failed: {log_err}")

