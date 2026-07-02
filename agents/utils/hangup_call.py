import asyncio
import os
from loguru import logger
from typing import Optional, Dict, Any

from agents.utils.http_client_pool import HTTPClientPool
from agents.telephony.twilio.credentials import extract_twilio_creds_from_call_info
from unleashx.frames.frames import TTSSpeakFrame, STTMuteFrame, EndFrame

# Default goodbye message sent before hanging up
DEFAULT_GOODBYE_MESSAGE = "Goodbye"


def _resolve_goodbye_message(transport) -> str:
    """Pick the goodbye message from agent config, falling back to the default.

    Reads `agent_terminate_settings.agent_terminate_messages` from the assistant
    config stored on the transport (set in agent.py as `transport._agent_config`).
    An empty / missing value falls back to DEFAULT_GOODBYE_MESSAGE.
    """
    if not transport:
        return DEFAULT_GOODBYE_MESSAGE
    try:
        agent_config = getattr(transport, "_agent_config", None) or {}
        assistant = agent_config.get("assistant", {}) if isinstance(agent_config, dict) else {}
        terminate_settings = assistant.get("agent_terminate_settings", {}) if isinstance(assistant, dict) else {}
        message = terminate_settings.get("agent_terminate_messages") if isinstance(terminate_settings, dict) else None
        if isinstance(message, str) and message.strip():
            return message.strip()
    except Exception as e:
        logger.debug(f"⚠️ Could not resolve goodbye message from agent config: {e}")
    return DEFAULT_GOODBYE_MESSAGE

# Hangup wait tuning: always wait for actual bot/audio completion instead of fixed sleep.
HANGUP_WAIT_TIMEOUT_SECONDS = float(os.getenv("HANGUP_WAIT_TIMEOUT_SECONDS", "30.0"))
HANGUP_WAIT_CONFIRMATION_SILENCE_SECONDS = float(
    os.getenv("HANGUP_WAIT_CONFIRMATION_SILENCE_SECONDS", "0.5")
)
HANGUP_WAIT_PLAYBACK_BUFFER_SECONDS = float(
    os.getenv("HANGUP_WAIT_PLAYBACK_BUFFER_SECONDS", "0.3")
)


async def wait_for_bot_to_finish_speaking(
    transport,
    timeout: float = 30.0,
    confirmation_silence: float = 0.1,
    telephony_playback_buffer: float = 0.1,
    ignore_interruptions: bool = False,
    require_bot_start: bool = True,
) -> bool:
    """Wait for the bot to finish speaking before hanging up.
    
    This function ensures that:
    1. All audio chunks are sent (queue and pending chunks are empty)
    2. Bot has stopped speaking (VAD detected silence)
    3. Additional buffer time for telephony provider to finish playing sent audio
    4. User has not interrupted (if user interrupts and ignore_interruptions=False, hangup is cancelled)
    
    Args:
        transport: The transport object containing audio handler
        timeout: Maximum time to wait in seconds (default: 30 seconds)
        confirmation_silence: Time to wait after silence detected to confirm no more speech (default: 3.0s)
        telephony_playback_buffer: Additional buffer time after all audio is sent to allow telephony 
                                   provider to finish playing (default: 2.0s)
        ignore_interruptions: If True, user interruptions will be ignored and hangup will proceed anyway.
                             Use this for terminal nodes where STT is muted and user input should be blocked.
                             (default: False)
        require_bot_start: If True, completion is only confirmed after the bot has been observed
                             speaking at least once (correct for cascade TTS, which has TTFB before
                             audio starts). Set False for speech-to-speech LLMs (e.g. Gemini Live):
                             there is no separate TTS, the model may have already spoken before the
                             hangup, and no new audio will start — so we just drain whatever is queued
                             and proceed. (default: True)

    Returns:
        True if bot finished speaking without interruption, False if interrupted or timed out
    """
    try:
        logger.info("🔄 Waiting for bot to finish speaking before hanging up...")
        
        # Get the audio handler from transport (supports both SAN and Asterisk)
        # Try SAN audio handler first (for SAN calls)
        san_audio_handler = getattr(transport, '_san_audio_handler', None)
        # Try audio pipeline (for Asterisk/Ozonetel calls)
        audio_pipeline = getattr(transport, '_audio_pipeline', None)
        
        if not san_audio_handler and not audio_pipeline:
            logger.warning("⚠️ No audio handler found (neither SAN nor Asterisk), proceeding with hangup immediately")
            return True
        
        # Get the input transport to check user speaking status (for interruption detection)
        input_transport = None
        if hasattr(transport, 'input'):
            input_transport = transport.input()
        
        # Get the output transport to check bot speaking status
        media_sender = None
        if hasattr(transport, 'output'):
            output = transport.output()
            # Access the default media sender (with key None)
            if hasattr(output, '_media_senders'):
                media_senders = getattr(output, '_media_senders', {})
                # Get the default media sender
                media_sender = media_senders.get(None, None)
                if not media_sender and media_senders:
                    # If no default sender, get the first one
                    media_sender = next(iter(media_senders.values()), None)
        
        max_wait_time = timeout
        poll_interval = 0.1  # Check every 100ms
        loop = asyncio.get_event_loop()
        start_time = loop.time()
        silence_start: Optional[float] = None
        all_audio_sent_time: Optional[float] = None
        # For speech-to-speech (require_bot_start=False) there is no separate TTS
        # to "start", and the model may have already finished speaking before the
        # hangup ran — so treat the bot-start gate as already satisfied and just
        # drain whatever audio is still queued.
        bot_started_speaking = not require_bot_start  # Track if bot has started speaking at least once
        max_wait_for_start = 5.0  # Maximum time to wait for bot to start speaking (5 seconds for TTS TTFB)
        
        while (loop.time() - start_time) < max_wait_time:
            # Check if user is speaking (interruption detected)
            # Only check for interruptions if not explicitly ignored (e.g., for terminal nodes)
            if not ignore_interruptions:
                user_speaking = False
                if input_transport:
                    user_speaking = getattr(input_transport, '_user_speaking', False)
                
                # If user interrupts while waiting for bot to finish, cancel hangup
                if user_speaking:
                    logger.warning("⚠️ User interrupted while waiting for bot to finish - cancelling hangup")
                    return False
            
            # Check if audio queue is empty (supports both SAN and Asterisk)
            queue_empty = True
            pending_empty = True
            
            if san_audio_handler:
                # SAN audio handler - uses internal AudioPipeline
                # SANAudioHandler has is_audio_queue_empty() method that delegates to internal pipeline
                queue_empty = san_audio_handler.is_audio_queue_empty()
                # AudioPipeline uses single queue without pending chunks
                pending_empty = True
            elif audio_pipeline:
                # Asterisk/Ozonetel audio pipeline
                queue_empty = audio_pipeline.is_audio_queue_empty()
                # AudioPipeline handles pending chunks internally, so we just check queue
                pending_empty = True
            
            # Check if bot is speaking
            bot_speaking = False
            if media_sender:
                bot_speaking = getattr(media_sender, '_bot_speaking', False)
            
            # Track if bot has started speaking (handles both cases:
            # 1. Bot is already speaking when function is called -> immediately set flag
            # 2. Bot starts speaking during wait -> flag will be set in next iteration)
            if bot_speaking:
                bot_started_speaking = True
            
            current_elapsed = loop.time() - start_time
            
            # CRITICAL: Don't consider bot finished until it has started speaking at least once
            # This prevents false positives when TTS hasn't started generating audio yet.
            # Handles two scenarios:
            # - Bot already speaking: bot_started_speaking will be True in first iteration, skip wait
            # - Bot not yet speaking: wait up to max_wait_for_start seconds for TTS to start
            if not bot_started_speaking:
                if current_elapsed < max_wait_for_start:
                    # Still waiting for bot to start speaking (TTS TTFB)
                    logger.debug(f"⏳ Waiting for bot to start speaking... ({current_elapsed:.2f}s elapsed)")
                    await asyncio.sleep(poll_interval)
                    continue
                else:
                    # Bot hasn't started speaking after max_wait_for_start seconds
                    # This might mean TTS failed or there's no audio to play
                    logger.warning(f"⚠️ Bot hasn't started speaking after {max_wait_for_start}s - may have no audio to play")
                    # Continue to check if everything is empty (no audio case)
            
            # All audio is sent when: queue is empty, pending is empty, and bot is not speaking
            # Note: We don't check audio_task status as it runs continuously waiting for chunks
            # Only check if bot has started speaking (or we've waited long enough for it to start)
            # CRITICAL: When ignore_interruptions=True, ignore bot_speaking state as it can be
            # affected by VAD/interruption detection even though interruptions are blocked.
            # We rely on queue emptiness instead.
            if ignore_interruptions:
                # When ignoring interruptions, only check queue state (not bot_speaking which can be unreliable)
                all_audio_sent = queue_empty and pending_empty and bot_started_speaking
            else:
                # Normal mode: check bot_speaking state as well
                all_audio_sent = queue_empty and pending_empty and not bot_speaking and bot_started_speaking
            
            # Track when all audio has been sent
            if all_audio_sent:
                if all_audio_sent_time is None:
                    all_audio_sent_time = loop.time()
                elif (loop.time() - all_audio_sent_time) >= telephony_playback_buffer:
                    logger.info(f"✅ Bot finished speaking - all audio sent and {telephony_playback_buffer}s buffer elapsed")
                    return True
            else:
                # Reset telephony playback buffer timer if audio started again
                if all_audio_sent_time is not None:
                    all_audio_sent_time = None
            
            # Track sustained silence as a fallback mechanism
            # This handles edge cases where queues might not be perfectly synchronized
            # but we've had sustained silence
            # Only check silence if bot has started speaking (or we've waited long enough)
            # CRITICAL: When ignore_interruptions=True, ignore bot_speaking state (same reason as above)
            if ignore_interruptions:
                silence_check = queue_empty and pending_empty and bot_started_speaking
            else:
                silence_check = queue_empty and pending_empty and not bot_speaking and bot_started_speaking
                
            if silence_check:
                if silence_start is None:
                    silence_start = loop.time()
                elif (loop.time() - silence_start) >= confirmation_silence:
                    # If we've had silence for confirmation period, start telephony playback buffer
                    # (if not already started by all_audio_sent check above)
                    if all_audio_sent_time is None:
                        all_audio_sent_time = loop.time()
                    # Check if telephony playback buffer has completed
                    elif (loop.time() - all_audio_sent_time) >= telephony_playback_buffer:
                        logger.info(f"✅ Bot finished speaking - sustained silence detected and {telephony_playback_buffer}s buffer elapsed")
                        return True
            else:
                silence_start = None
            
            # Wait a bit before checking again
            await asyncio.sleep(poll_interval)
        
        logger.warning(f"⚠️ Timeout waiting for bot to finish speaking ({timeout}s), proceeding with hangup anyway")
        return False
        
    except Exception as e:
        logger.error(f"❌ Error waiting for bot to finish speaking: {e}")
        import traceback
        logger.error(f"❌ Traceback: {traceback.format_exc()}")
        return False


def get_provider_config(provider: int = 3):
    """
    Get provider-specific configuration based on provider ID.
    
    Args:
        provider: Provider ID (3 for default SAN, 6 for BAJAJ)
        
    Returns:
        Dict with provider-specific configuration
    """
    # Provider 3 (Default SAN) configuration
    SAN_BASE_URL = os.getenv("SAN_BASE_URL", "https://dsanv14.sansoftwares.com")
    SAN_GENTOKEN_ENDPOINT = os.getenv("SAN_GENTOKEN_ENDPOINT", "/pbxadmin/sanpbxapi/gentoken")
    SAN_CALLDISCONNECT_ENDPOINT = os.getenv("SAN_CALLDISCONNECT_ENDPOINT", "/pbxadmin/sanpbxapi/calldisconnect")
    SAN_ACCESS_TOKEN = os.getenv("ACCESS_TOKEN", "a6538d2b564b068ef80cd14523aca9a3")
    SAN_ACCESS_KEY = os.getenv("ACCESS_KEY", "test")
    
    # Provider 6 (BAJAJ) configuration
    BAJAJ_SAN_BASE_URL = os.getenv("BAJAJ_SAN_BASE_URL", "https://call.bajajcapital.com")
    BAJAJ_SAN_GENTOKEN_ENDPOINT = os.getenv("BAJAJ_SAN_GENTOKEN_ENDPOINT", "/pbxadmin/sanpbxapi/gentoken")
    BAJAJ_SAN_CALLDISCONNECT_ENDPOINT = os.getenv("BAJAJ_SAN_CALLDISCONNECT_ENDPOINT", "/pbxadmin/sanpbxapi/calldisconnect")
    BAJAJ_SAN_ACCESS_TOKEN = os.getenv("BAJAJ_SAN_ACCESS_TOKEN", "7fa1f3086fc4ea0312ba8eaf59e4c7a2")
    BAJAJ_SAN_ACCESS_KEY = os.getenv("BAJAJ_SAN_ACCESS_KEY", "bajaj")
    
    if provider == 6:
        return {
            "base_url": BAJAJ_SAN_BASE_URL,
            "gentoken_url": f"{BAJAJ_SAN_BASE_URL.rstrip('/')}{BAJAJ_SAN_GENTOKEN_ENDPOINT}",
            "disconnect_url": f"{BAJAJ_SAN_BASE_URL.rstrip('/')}{BAJAJ_SAN_CALLDISCONNECT_ENDPOINT}",
            "access_token": BAJAJ_SAN_ACCESS_TOKEN,
            "access_key": BAJAJ_SAN_ACCESS_KEY
        }
    else:
        # Default to provider 3 (SAN)
        return {
            "base_url": SAN_BASE_URL,
            "gentoken_url": f"{SAN_BASE_URL.rstrip('/')}{SAN_GENTOKEN_ENDPOINT}",
            "disconnect_url": f"{SAN_BASE_URL.rstrip('/')}{SAN_CALLDISCONNECT_ENDPOINT}",
            "access_token": SAN_ACCESS_TOKEN,
            "access_key": SAN_ACCESS_KEY
        }


class SANCallDisconnect:
    """Handles SAN call disconnect operations."""
    
    def __init__(self, provider: int = 3):
        """
        Initialize SAN call disconnect with provider-specific configuration.
        
        Args:
            provider: Provider ID (3 for default SAN, 6 for BAJAJ). Defaults to 3.
        """
        provider_normalized = self._normalize_provider(provider)
        provider_config = get_provider_config(provider_normalized)
        self.provider = provider_normalized
        self.provider_name = "BAJAJ" if provider_normalized == 6 else "SAN"
        self.SAN_GENTOKEN_URL = provider_config["gentoken_url"]
        self.SAN_DISCONNECT_URL = provider_config["disconnect_url"]
        self.SAN_ACCESS_TOKEN = provider_config["access_token"]
        self.SAN_ACCESS_KEY = provider_config["access_key"]

    @staticmethod
    def _normalize_provider(provider: Any) -> int:
        """Normalize provider IDs that may come as strings from transport metadata."""
        if isinstance(provider, str):
            provider_clean = provider.strip().lower()
            provider_aliases = {
                "ozonetel": 8,
                "ozonetel_cpass": 9,
                "ozonetel-cpass": 9,
                "cpass": 9,
                "asterisk": 8,
                "twilio": 10,
                "plivo": 13,
                "san": 3,
                "bajaj": 6,
            }
            if provider_clean in provider_aliases:
                return provider_aliases[provider_clean]
        try:
            return int(provider)
        except (TypeError, ValueError):
            logger.warning(f"⚠️ Invalid provider '{provider}', defaulting to provider 3")
            return 3
    
    async def get_san_api_token(self) -> Optional[str]:
        """Fetch a fresh API token from SAN gentoken endpoint."""
        try:
            logger.info(f"🔑 Fetching fresh API token from {self.provider_name} for call disconnect...")
            
            http_pool = await HTTPClientPool.get_instance()
            session = http_pool.get_aiohttp_session()

            headers = {
                "Content-Type": "application/json",
                "Accesstoken": self.SAN_ACCESS_TOKEN
            }
            
            payload = {
                "access_key": self.SAN_ACCESS_KEY
            }
            
            async with session.post(self.SAN_GENTOKEN_URL, json=payload, headers=headers) as response:
                if response.status == 200:
                    result = await response.json()
                    
                    if result.get("status") == "success":
                        api_token = result.get("Apitoken")
                        expiry_time = result.get("expiry_time")
                        
                        logger.info(f"✅ API token fetched successfully from {self.provider_name} for disconnect. Expires at: {expiry_time}")
                        return api_token
                    else:
                        logger.error(f"❌ Failed to fetch API token from {self.provider_name} for disconnect: {result}")
                        return None
                else:
                    error_text = await response.text()
                    logger.error(f"❌ Failed to fetch API token from {self.provider_name} for disconnect: {response.status} - {error_text}")
                    return None
                        
        except Exception as e:
            logger.error(f"❌ Error fetching API token from {self.provider_name} for disconnect: {e}")
            return None
    
    async def disconnect_call(
        self, 
        call_id: str, 
        transport=None, 
        wait_for_bot: bool = True
    ) -> Dict[str, Any]:
        """Disconnect a SAN call using the call ID.
        
        Args:
            call_id: The SAN call ID to disconnect (e.g., "api-2-09810610735-1753248596606")
            transport: Optional transport object to wait for bot to finish speaking
            wait_for_bot: Whether to wait for bot to finish speaking before disconnecting (default: True)
            
        Returns:
            Dict containing success status and result information. After STT is muted and goodbye message is sent,
            the call will disconnect regardless of user interruptions (since STT is muted, user cannot interrupt).
        """
        try:
            logger.info(f"📞 Initiating call disconnect for call ID: {call_id}")
            
            # Speech-to-speech LLMs (e.g. Gemini Live) have no separate TTS: a
            # TTSSpeakFrame goodbye would be dropped, and the bot won't "start
            # speaking" again, which would otherwise hang the wait below until
            # timeout. The model speaks its own closing line before calling
            # hangup, so we skip the TTS goodbye and just drain any in-flight
            # audio.
            is_s2s = bool(getattr(transport, "_is_speech_to_speech", False))

            # Send goodbye message before hanging up
            if wait_for_bot and transport:
                try:
                    # Get task from transport to send TTS message
                    task = getattr(transport, '_task', None)
                    if task:
                        # Mute STT before sending goodbye message to prevent user interruptions
                        logger.info("🔇 Muting STT before sending goodbye message to prevent interruptions")
                        await task.queue_frame(STTMuteFrame(mute=True))
                        logger.info("✅ STT muted - user cannot interrupt hangup process")

                        if is_s2s:
                            logger.info(
                                "🎤 Speech-to-speech: skipping TTS goodbye (model speaks its own); "
                                "draining any in-flight audio before disconnect"
                            )
                        else:
                            goodbye_message = _resolve_goodbye_message(transport)
                            logger.info(f"👋 Sending goodbye message: {goodbye_message}")
                            await task.queue_frame(TTSSpeakFrame(text=goodbye_message))
                            logger.info("✅ Goodbye message sent to TTS")
                    else:
                        logger.warning("⚠️ No task found on transport, skipping goodbye message")
                except Exception as e:
                    logger.error(f"❌ Error sending goodbye message: {e}")
                    # Continue with hangup even if goodbye message fails

                # Wait for actual audio completion based on audio pipeline + bot speaking state.
                logger.info(
                    "🔄 Hangup: waiting for bot/audio completion "
                    f"(timeout={HANGUP_WAIT_TIMEOUT_SECONDS}s, "
                    f"silence={HANGUP_WAIT_CONFIRMATION_SILENCE_SECONDS}s, "
                    f"buffer={HANGUP_WAIT_PLAYBACK_BUFFER_SECONDS}s)"
                )
                wait_ok = await wait_for_bot_to_finish_speaking(
                    transport,
                    timeout=HANGUP_WAIT_TIMEOUT_SECONDS,
                    confirmation_silence=HANGUP_WAIT_CONFIRMATION_SILENCE_SECONDS,
                    telephony_playback_buffer=HANGUP_WAIT_PLAYBACK_BUFFER_SECONDS,
                    # STT is muted above; ignore VAD interruptions and finish playback first.
                    ignore_interruptions=True,
                    # S2S: no TTS will "start" — just drain queued audio and proceed.
                    require_bot_start=not is_s2s,
                )
                if wait_ok:
                    logger.info("✅ Bot/audio completion detected, proceeding with disconnect")
                else:
                    logger.warning("⚠️ Bot/audio wait timed out, proceeding with disconnect")
            
            # Provider 10 (Twilio WebSocket Media Streams) - terminate via Twilio REST API
            if self.provider == 10:
                import aiohttp as _aiohttp

                call_info = getattr(transport, '_call_info', {}) or {} if transport else {}
                call_sid = call_info.get("call_sid") or call_id
                account_sid = call_info.get("twilio_account_sid", "")
                auth_token = call_info.get("twilio_auth_token", "")
                if (not account_sid or not auth_token) and isinstance(call_info, dict):
                    extracted_sid, extracted_token = _extract_twilio_creds_from_call_info(call_info)
                    account_sid = account_sid or extracted_sid
                    auth_token = auth_token or extracted_token

                if not call_sid or not account_sid or not auth_token:
                    logger.warning(
                        f"Cannot hang up Twilio call: call_sid={bool(call_sid)}, "
                        f"account_sid={bool(account_sid)}, auth_token={bool(auth_token)}"
                    )
                    return {
                        "success": False,
                        "error": "Missing Twilio payload credentials or call_sid",
                        "call_id": call_id,
                    }

                endpoint = (
                    f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}"
                    f"/Calls/{call_sid}.json"
                )
                auth = _aiohttp.BasicAuth(account_sid, auth_token)
                try:
                    async with _aiohttp.ClientSession() as session:
                        async with session.post(
                            endpoint, auth=auth, data={"Status": "completed"}
                        ) as resp:
                            if resp.status == 200:
                                logger.info(f"✅ Twilio call {call_sid} terminated via REST API")
                                return {
                                    "success": True,
                                    "message": f"Twilio call {call_sid} terminated",
                                    "call_id": call_id,
                                    "method": "twilio_rest_api",
                                }
                            elif resp.status == 404:
                                logger.debug(f"Twilio call {call_sid} already ended (404)")
                                return {
                                    "success": True,
                                    "message": f"Twilio call {call_sid} already ended",
                                    "call_id": call_id,
                                    "method": "twilio_rest_api",
                                }
                            else:
                                error_text = await resp.text()
                                logger.error(
                                    f"Failed to terminate Twilio call {call_sid}: "
                                    f"{resp.status} - {error_text}"
                                )
                                return {
                                    "success": False,
                                    "error": f"Twilio API {resp.status}: {error_text}",
                                    "call_id": call_id,
                                }
                except Exception as twilio_err:
                    logger.error(f"❌ Error terminating Twilio call {call_sid}: {twilio_err}")
                    return {
                        "success": False,
                        "error": str(twilio_err),
                        "call_id": call_id,
                    }

            # Provider 13 (Plivo websocket) - request call termination via pipeline EndFrame.
            # Plivo serializer handles EndFrame by invoking Plivo REST hangup with call_id.
            if self.provider == 13:
                logger.info(f"📞 Provider 13 detected (Plivo) - sending EndFrame for call: {call_id}")
                try:
                    if transport:
                        pipeline_task = getattr(transport, "_task", None)
                        if pipeline_task and hasattr(pipeline_task, "queue_frame"):
                            await pipeline_task.queue_frame(EndFrame())
                            logger.info(f"✅ EndFrame queued for Plivo call: {call_id}")
                        else:
                            logger.warning("⚠️ No pipeline task found on transport for Plivo hangup")

                        # Close websocket client as fallback to ensure prompt teardown.
                        client = getattr(transport, "_client", None)
                        if client:
                            try:
                                await client.disconnect()
                                logger.info(f"✅ Websocket client closed for Plivo call: {call_id}")
                            except Exception as ws_err:
                                logger.debug(f"Plivo websocket close skipped: {ws_err}")
                    else:
                        logger.warning("⚠️ No transport provided for Plivo disconnect")

                    return {
                        "success": True,
                        "message": f"Plivo call {call_id} disconnect requested",
                        "call_id": call_id,
                        "method": "plivo_endframe"
                    }
                except Exception as e:
                    logger.error(f"❌ Error ending Plivo call {call_id}: {e}")
                    return {
                        "success": False,
                        "error": f"Error ending Plivo call: {str(e)}",
                        "call_id": call_id
                    }

            # Provider 12 (Vobiz websocket) - close media websocket to terminate streaming leg.
            if self.provider == 12:
                logger.info(f"📞 Provider 12 detected (Vobiz) - ending websocket stream for call: {call_id}")
                try:
                    if transport:
                        pipeline_task = getattr(transport, "_task", None)
                        if pipeline_task and hasattr(pipeline_task, "queue_frame"):
                            await pipeline_task.queue_frame(EndFrame())
                            logger.info(f"✅ EndFrame queued for Vobiz call: {call_id}")
                        else:
                            logger.warning("⚠️ No pipeline task found on transport for Vobiz hangup")

                        client = getattr(transport, "_client", None)
                        if client:
                            try:
                                await client.disconnect()
                                logger.info(f"✅ Websocket client closed for Vobiz call: {call_id}")
                            except Exception as ws_err:
                                logger.debug(f"Vobiz websocket close skipped: {ws_err}")
                    else:
                        logger.warning("⚠️ No transport provided for Vobiz disconnect")

                    return {
                        "success": True,
                        "message": f"Vobiz call {call_id} disconnect requested",
                        "call_id": call_id,
                        "method": "vobiz_endframe",
                    }
                except Exception as e:
                    logger.error(f"❌ Error ending Vobiz call {call_id}: {e}")
                    return {
                        "success": False,
                        "error": f"Error ending Vobiz call: {str(e)}",
                        "call_id": call_id
                    }

            # Check if this is a websocket-front call (web calling, not telephony)
            # Distinguish from SAN (has _san_audio_handler) and Asterisk (has _audio_pipeline or specific attributes)
            # For websocket-front, send "end_call" event instead of closing websocket or API call
            if transport:
                transport_type = type(transport).__name__
                # Check if transport is FastAPIWebsocketTransport
                if transport_type == "FastAPIWebsocketTransport":
                    # Check if it's NOT a SAN call (SAN calls have _san_audio_handler)
                    has_san_audio_handler = hasattr(transport, '_san_audio_handler') and getattr(transport, '_san_audio_handler', None) is not None
                    # Check if it's NOT an Asterisk call (Asterisk calls have _audio_pipeline)
                    has_audio_pipeline = hasattr(transport, '_audio_pipeline') and getattr(transport, '_audio_pipeline', None) is not None
                    
                    # If it's FastAPIWebsocketTransport but NOT SAN and NOT Asterisk, it's websocket-front
                    # Note: We check this regardless of provider value, as websocket-front can have any provider
                    if not has_san_audio_handler and not has_audio_pipeline:
                        # For websocket-front, call_id can be empty or a placeholder
                        # Use empty string if call_id is a placeholder
                        event_call_id = call_id if call_id and call_id != "websocket-front-call" else ""
                        logger.info(f"📞 WebSocket-front detected (provider={self.provider}) - sending 'end_call' event for call: {call_id or 'N/A'}")
                        try:
                            # Send "end_call" event through websocket
                            # Build event payload - only include callId if we have a real one
                            event_payload = {"event": "end_call"}
                            if event_call_id:
                                event_payload["callId"] = event_call_id
                            
                            if hasattr(transport, 'send_trigger'):
                                await transport.send_trigger(event_payload)
                                logger.info(f"✅ 'end_call' event sent successfully for call: {call_id or 'N/A'}")
                                return {
                                    "success": True,
                                    "message": f"Call disconnected successfully (end_call event sent)",
                                    "call_id": call_id or "",
                                    "method": "websocket_event"
                                }
                            else:
                                # Fallback: use output transport's send_text_message
                                output = getattr(transport, 'output', None)
                                if output and hasattr(output, 'send_text_message'):
                                    import json
                                    event_message = json.dumps(event_payload)
                                    await output.send_text_message(event_message)
                                    logger.info(f"✅ 'end_call' event sent via output transport for call: {call_id or 'N/A'}")
                                    return {
                                        "success": True,
                                        "message": f"Call disconnected successfully (end_call event sent)",
                                        "call_id": call_id or "",
                                        "method": "websocket_event"
                                    }
                                else:
                                    logger.error("❌ No method found to send end_call event")
                                    return {
                                        "success": False,
                                        "error": "No method found to send end_call event",
                                        "call_id": call_id or ""
                                    }
                        except Exception as e:
                            logger.error(f"❌ Error sending end_call event for websocket-front: {e}")
                            import traceback
                            logger.error(f"❌ Traceback: {traceback.format_exc()}")
                            return {
                                "success": False,
                                "error": f"Error sending end_call event: {str(e)}",
                                "call_id": call_id
                            }
            
            # Provider 8/9 (Ozonetel/Asterisk + Ozonetel CPaaS) - close websocket instead of API call
            # Only handle Ozonetel providers if it's NOT websocket-front (websocket-front is handled above)
            is_asterisk_transport = False
            if transport:
                is_asterisk_transport = (
                    hasattr(transport, "_audio_pipeline")
                    and getattr(transport, "_audio_pipeline", None) is not None
                    and hasattr(transport, "_client")
                    and getattr(transport, "_client", None) is not None
                )

            # Fallback to Asterisk/Ozonetel websocket close when transport clearly matches
            # telephony pipeline even if provider metadata is missing/wrong.
            is_ozonetel_provider = self.provider in (8, 9)
            should_use_asterisk_disconnect = (
                is_ozonetel_provider
                or (
                    is_asterisk_transport
                    and self.provider not in (10, 13)
                )
            )

            if should_use_asterisk_disconnect:
                # Double-check this is not websocket-front (which would have been handled above)
                is_websocket_front = False
                if transport:
                    transport_type = type(transport).__name__
                    if transport_type == "FastAPIWebsocketTransport":
                        has_san_audio_handler = hasattr(transport, '_san_audio_handler') and getattr(transport, '_san_audio_handler', None) is not None
                        has_audio_pipeline = hasattr(transport, '_audio_pipeline') and getattr(transport, '_audio_pipeline', None) is not None
                        is_websocket_front = not has_san_audio_handler and not has_audio_pipeline
                
                # Skip Ozonetel handler if it's websocket-front (already handled above)
                if is_websocket_front:
                    logger.info(
                        "📞 Ozonetel/websocket-front call already handled via end_call event "
                        f"(provider={self.provider})"
                    )
                    return {
                        "success": True,
                        "message": f"Call {call_id} disconnected successfully (end_call event sent)",
                        "call_id": call_id,
                        "method": "websocket_event"
                    }
                
                logger.info(
                    f"📞 Asterisk/Ozonetel disconnect path selected "
                    f"(provider={self.provider}, transport_detected={is_asterisk_transport}) "
                    f"- closing websocket connection for call: {call_id}"
                )
                try:
                    if transport:
                        # CRITICAL: Cancel pipeline task BEFORE closing websocket to stop processing
                        # This prevents LLM/TTS from continuing after hangup
                        # The task is stored as transport._task (PipelineTask)
                        pipeline_task = getattr(transport, '_task', None)
                        if pipeline_task:
                            try:
                                logger.info(f"🛑 Cancelling pipeline task before websocket close for call: {call_id}")
                                # Cancel the pipeline task to stop all processing
                                # PipelineTask has a cancel() method (may be async or sync)
                                if hasattr(pipeline_task, 'cancel'):
                                    cancel_method = pipeline_task.cancel
                                    # Try to call as async first (PipelineTask.cancel is async)
                                    try:
                                        if asyncio.iscoroutinefunction(cancel_method):
                                            await cancel_method()
                                        else:
                                            cancel_method()
                                    except TypeError:
                                        # If async check fails, try sync
                                        cancel_method()
                                    logger.info(f"✅ Pipeline task cancelled for call: {call_id}")
                                else:
                                    logger.warning(f"⚠️ Pipeline task does not have cancel method")
                            except Exception as cancel_err:
                                logger.warning(f"⚠️ Error cancelling pipeline task: {cancel_err}")
                                import traceback
                                logger.debug(f"Traceback: {traceback.format_exc()}")
                        else:
                            logger.debug(f"⚠️ No pipeline task found on transport (may have already completed)")
                        
                        # Get the websocket client from transport
                        client = getattr(transport, '_client', None)
                        if client:
                            logger.info("🔌 Closing websocket connection...")
                            await client.disconnect()
                            logger.info("✅ Websocket closed successfully")
                            return {
                                "success": True,
                                "message": f"Call {call_id} disconnected successfully (websocket closed)",
                                "call_id": call_id,
                                "method": "websocket_close"
                            }
                        else:
                            logger.warning("⚠️ No websocket client found in transport")
                            return {
                                "success": False,
                                "error": "No websocket client found in transport",
                                "call_id": call_id
                            }
                    else:
                        logger.warning(
                            f"⚠️ No transport provided for Ozonetel disconnect (provider={self.provider})"
                        )
                        return {
                            "success": False,
                            "error": f"Transport required for Ozonetel disconnect (provider={self.provider})",
                            "call_id": call_id
                        }
                except Exception as e:
                    logger.error(f"❌ Error closing websocket for Ozonetel provider {self.provider}: {e}")
                    import traceback
                    logger.error(f"❌ Traceback: {traceback.format_exc()}")
                    return {
                        "success": False,
                        "error": f"Error closing websocket: {str(e)}",
                        "call_id": call_id
                    }
            
            # Step 1: Get fresh API token
            api_token = await self.get_san_api_token()
            if not api_token:
                logger.error(f"❌ Failed to get API token from {self.provider_name} for call disconnect")
                return {
                    "success": False,
                    "error": f"Failed to authenticate with {self.provider_name} API",
                    "call_id": call_id
                }
            
            # Step 2: Make API call to disconnect the call
            http_pool = await HTTPClientPool.get_instance()
            session = http_pool.get_aiohttp_session()

            headers = {
                "Content-Type": "application/json",
                "Apitoken": api_token
            }
            
            payload = {
                "callid": call_id
            }
            
            logger.info(f"📞 Sending disconnect request for call: {call_id}")
            
            async with session.post(self.SAN_DISCONNECT_URL, json=payload, headers=headers) as response:
                if response.status == 200:
                    result = await response.json()
                    api_data = result.get("data", {}) if isinstance(result, dict) else {}
                    api_status = (
                        str(api_data.get("status", "")).strip().lower()
                        if isinstance(api_data, dict)
                        else ""
                    )
                    api_status_code = api_data.get("statusCode") if isinstance(api_data, dict) else None

                    # SAN can return HTTP 200 with business-level failure payload.
                    # Treat only explicit success payloads as successful disconnects.
                    is_success_payload = api_status == "success" and str(api_status_code) in {"200", "201"}

                    if is_success_payload:
                        logger.info(f"✅ Call disconnected successfully: {result}")
                        return {
                            "success": True,
                            "message": f"Call {call_id} disconnected successfully",
                            "call_id": call_id,
                            "api_response": result,
                        }

                    error_msg = ""
                    if isinstance(api_data, dict):
                        error_msg = str(api_data.get("msg", "")).strip()
                    if not error_msg:
                        error_msg = f"Unexpected disconnect response: {result}"

                    logger.error(
                        "❌ Disconnect API returned non-success payload for call {}: {}",
                        call_id,
                        result,
                    )
                    return {
                        "success": False,
                        "error": error_msg,
                        "call_id": call_id,
                        "api_response": result,
                    }
                else:
                    error_text = await response.text()
                    logger.error(f"❌ Failed to disconnect call: {response.status} - {error_text}")
                    
                    return {
                        "success": False,
                        "error": f"Failed to disconnect call: {error_text}",
                        "call_id": call_id,
                        "status_code": response.status
                    }
                        
        except Exception as e:
            logger.error(f"❌ Error disconnecting call {call_id}: {e}")
            return {
                "success": False,
                "error": f"Internal error disconnecting call: {str(e)}",
                "call_id": call_id
            }


# Global instance for easy access (default provider 3)
san_disconnect = SANCallDisconnect()


async def hangup_call(
    call_id: str, 
    transport=None, 
    wait_for_bot: bool = True, 
    provider: int = 3
) -> Dict[str, Any]:
    """Convenience function to hangup a SAN call.
    
    Args:
        call_id: The SAN call ID to disconnect
        transport: Optional transport object to wait for bot to finish speaking
        wait_for_bot: Whether to wait for bot to finish speaking before disconnecting (default: True)
        provider: Provider ID (3 for default SAN, 6 for BAJAJ). Defaults to 3.
        
    Returns:
        Dict containing success status and result information
    """
    # Create provider-specific disconnect instance
    disconnect_instance = SANCallDisconnect(provider=provider)
    return await disconnect_instance.disconnect_call(
        call_id, 
        transport=transport, 
        wait_for_bot=wait_for_bot
    )


# For backward compatibility and direct usage
async def disconnect_san_call(
    call_id: str, 
    transport=None, 
    wait_for_bot: bool = True, 
    provider: int = 3
) -> Dict[str, Any]:
    """Alternative function name for disconnecting SAN calls.
    
    Args:
        call_id: The SAN call ID to disconnect
        transport: Optional transport object to wait for bot to finish speaking
        wait_for_bot: Whether to wait for bot to finish speaking before disconnecting (default: True)
        provider: Provider ID (3 for default SAN, 6 for BAJAJ). Defaults to 3.
        
    Returns:
        Dict containing success status and result information
    """
    return await hangup_call(
        call_id, 
        transport=transport, 
        wait_for_bot=wait_for_bot, 
        provider=provider
    )
