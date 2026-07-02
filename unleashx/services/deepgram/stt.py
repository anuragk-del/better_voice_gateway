

"""Deepgram speech-to-text service implementation."""

from typing import AsyncGenerator, Dict, Optional

from loguru import logger

from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.stt_service import STTService
from unleashx.transcriptions.language import Language
from unleashx.utils.time import time_now_iso8601
from unleashx.utils.tracing.service_decorators import traced_stt

try:
    from deepgram import (
        AsyncListenWebSocketClient,
        DeepgramClient,
        DeepgramClientOptions,
        ErrorResponse,
        LiveOptions,
        LiveResultResponse,
        LiveTranscriptionEvents,
    )
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use Deepgram, you need to `pip install unleashx-ai[deepgram]`.")
    raise Exception(f"Missing module: {e}")


class DeepgramSTTService(STTService):
    """Deepgram speech-to-text service.

    Provides real-time speech recognition using Deepgram's WebSocket API.
    Supports configurable models, languages, VAD events, and various audio
    processing options.
    """

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "",
        base_url: str = "",
        sample_rate: Optional[int] = None,
        live_options: Optional[LiveOptions] = None,
        addons: Optional[Dict] = None,
        **kwargs,
    ):
        """Initialize the Deepgram STT service.

        Args:
            api_key: Deepgram API key for authentication.
            url: Custom Deepgram API base URL.

                .. deprecated:: 0.0.64
                    Parameter `url` is deprecated, use `base_url` instead.

            base_url: Custom Deepgram API base URL.
            sample_rate: Audio sample rate. If None, uses default or live_options value.
            live_options: Deepgram LiveOptions for detailed configuration.
            addons: Additional Deepgram features to enable.
            **kwargs: Additional arguments passed to the parent STTService.
        """
        sample_rate = sample_rate or (live_options.sample_rate if live_options else None)
        super().__init__(sample_rate=sample_rate, **kwargs)

        if url:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.warn(
                    "Parameter 'url' is deprecated, use 'base_url' instead.",
                    DeprecationWarning,
                )
            base_url = url

        default_options = LiveOptions(
            encoding="linear16",
            language=Language.EN,
            model="nova-3-general",
            channels=1,
            interim_results=True,
            smart_format=True,
            punctuate=True,
            profanity_filter=True,
            vad_events=False,
        )

        merged_options = default_options.to_dict()
        if live_options:
            default_model = default_options.model
            merged_options.update(live_options.to_dict())
            # NOTE(aleix): Fixes an in deepgram-sdk where `model` is initialized
            # to the string "None" instead of the value `None`.
            if "model" in merged_options and merged_options["model"] == "None":
                merged_options["model"] = default_model

        if "language" in merged_options and isinstance(merged_options["language"], Language):
            merged_options["language"] = merged_options["language"].value

        self.set_model_name(merged_options["model"])
        self._settings = merged_options
        self._addons = addons

        self._client = DeepgramClient(
            api_key,
            config=DeepgramClientOptions(
                url=base_url,
                options={
                    "keepalive": "true",
                    "ping_interval": "20",
                    "ping_timeout": "60",
                },  # verbose=logging.DEBUG
            ),
        )
        
        # Initialize connection tracking
        self._connection: Optional[AsyncListenWebSocketClient] = None
        self._request_id: Optional[str] = None  # Track Deepgram request_id for debugging
        self._startup_connect_task = None  # Background connect launched in start()

        # Local audio duration counter (cumulative across reconnects). Used as fallback
        # for cost when Deepgram's final-metadata duration never arrives (e.g. ws drop,
        # finish() recursion bug). When Deepgram reports a final duration, that value is
        # used (matches our local count in healthy calls).
        self._local_audio_duration_sec: float = 0.0
        # Largest segment duration seen from Deepgram final transcripts (per-final, not cumulative).
        self._max_segment_duration_sec: float = 0.0
        # True once Deepgram has emitted a final cumulative duration via metadata.
        # Service-lifetime flag — does not reset on reconnect.
        self._final_metadata_duration_received: bool = False

        if self.vad_enabled:
            self._register_event_handler("on_speech_started")
            self._register_event_handler("on_utterance_end")

    @property
    def vad_enabled(self):
        """Check if Deepgram VAD events are enabled.

        Returns:
            True if VAD events are enabled in the current settings.
        """
        return self._settings["vad_events"]
    
    @property
    def is_connected(self) -> bool:
        """Check if Deepgram connection is established and active.

        Returns:
            True if connection exists and is connected, False otherwise.
        """
        return self._connection is not None and self._connection.is_connected

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Deepgram service supports metrics generation.
        """
        return True

    async def set_model(self, model: str):
        """Set the Deepgram model and reconnect.

        Args:
            model: The Deepgram model name to use.
        """
        await super().set_model(model)
        logger.info(f"Switching STT model to: [{model}]")
        self._settings["model"] = model
        await self._disconnect()
        await self._connect()

    async def set_language(self, language: Language):
        """Set the recognition language and reconnect.

        Args:
            language: The language to use for speech recognition.
        """
        logger.info(f"Switching STT language to: [{language}]")
        self._settings["language"] = language
        await self._disconnect()
        await self._connect()

    async def start(self, frame: StartFrame):
        """Start the Deepgram STT service.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        self._settings["sample_rate"] = self.sample_rate
        # Connect in the background instead of blocking StartFrame propagation.
        # The greeting only needs TTS to be ready, not STT — and STT is muted
        # during the greeting anyway. Awaiting the Deepgram WebSocket handshake
        # here (~0.8s) would delay the greeting by that much. The audio path
        # (process_audio_frame) lazily reconnects if a frame arrives before this
        # background connect completes, so no caller audio is lost.
        self._startup_connect_task = self.create_task(self._connect())

    async def stop(self, frame: EndFrame):
        """Stop the Deepgram STT service.

        Args:
            frame: The end frame.
        """
        stop_msg = "🛑 Deepgram: stop() called - disconnecting"
        if self._request_id:
            stop_msg += f" (Request ID: {self._request_id})"
        logger.info(stop_msg)
        await self._cancel_startup_connect_task()
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Deepgram STT service.

        Args:
            frame: The cancel frame.
        """
        cancel_msg = "🛑 Deepgram: cancel() called - disconnecting"
        if self._request_id:
            cancel_msg += f" (Request ID: {self._request_id})"
        logger.info(cancel_msg)
        await self._cancel_startup_connect_task()
        await super().cancel(frame)
        await self._disconnect()

    async def _cancel_startup_connect_task(self):
        """Cancel the background connect task launched in start(), if still pending."""
        if self._startup_connect_task is not None:
            task = self._startup_connect_task
            self._startup_connect_task = None
            if not task.done():
                await self.cancel_task(task)

    async def cleanup(self):
        """Clean up the Deepgram STT service and ensure connection is closed.
        
        This is called when the processor is being cleaned up, ensuring that
        the Deepgram connection is properly closed even if stop() or cancel()
        weren't called explicitly.
        """
        cleanup_msg = "🧹 Deepgram: cleanup() called - ensuring connection is closed"
        if self._request_id:
            cleanup_msg += f" (Request ID: {self._request_id})"
        logger.info(cleanup_msg)
        await self._disconnect()
        await super().cleanup()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Send audio data to Deepgram for transcription.

        Args:
            audio: Raw audio bytes to transcribe.

        Yields:
            Frame: None (transcription results come via WebSocket callbacks).
        """
        if not audio or len(audio) == 0:
            logger.warning(f"⚠️ Deepgram: Received empty audio frame, skipping")
            yield None
            return
        
        # Check connection and retry if needed
        if not self._connection or not self._connection.is_connected:
            logger.warning(f"⚠️ Deepgram: Connection not established! Attempting to reconnect... Connection state: {self._connection.is_connected if self._connection else 'None'}")
            try:
                # Attempt to reconnect
                await self._connect()
                # Verify connection after reconnect attempt
                if not self._connection or not self._connection.is_connected:
                    logger.error(f"❌ Deepgram: Failed to reconnect! Dropping {len(audio)} bytes of audio. This may cause transcription issues.")
                    yield None
                    return
                logger.info(f"✅ Deepgram: Successfully reconnected, resuming audio transmission")
            except Exception as reconnect_error:
                logger.error(f"❌ Deepgram: Reconnection failed: {reconnect_error}. Dropping {len(audio)} bytes of audio. This may cause transcription issues.")
                yield None
                return
        
        try:
            await self._connection.send(audio)
            # 16-bit PCM = 2 bytes per sample. Track locally for duration comparison only.
            if self.sample_rate and self.sample_rate > 0:
                self._local_audio_duration_sec += len(audio) / (self.sample_rate * 2)
        except Exception as e:
            logger.error(f"❌ Deepgram: Error sending audio to Deepgram: {e}. Connection may be broken.")
            # Try to reconnect on send error
            try:
                logger.info(f"🔄 Deepgram: Attempting to reconnect after send error...")
                await self._connect()
            except Exception as reconnect_error:
                logger.error(f"❌ Deepgram: Reconnection after send error failed: {reconnect_error}")
        yield None

    async def _connect(self):
        """Connect to Deepgram with proper error handling and state management."""
        logger.info(f"🔌 Deepgram: Connecting to Deepgram (model: {self._settings.get('model', 'unknown')}, language: {self._settings.get('language', 'unknown')}, sample_rate: {self._settings.get('sample_rate', 'unknown')}, encoding: {self._settings.get('encoding', 'unknown')})")

        # Clean up existing connection if it exists (whether connected or not)
        # This ensures we don't create multiple connections
        if self._connection is not None:
            try:
                await self._disconnect()
            except Exception as e:
                logger.debug(f"Deepgram: Error cleaning up old connection: {e}")

        self._connection: AsyncListenWebSocketClient = self._client.listen.asyncwebsocket.v("1")

        # Register Metadata event handler to capture request_id on connection
        self._connection.on(
            LiveTranscriptionEvents(LiveTranscriptionEvents.Metadata), self._on_metadata
        )
        self._connection.on(
            LiveTranscriptionEvents(LiveTranscriptionEvents.Transcript), self._on_message
        )
        self._connection.on(LiveTranscriptionEvents(LiveTranscriptionEvents.Error), self._on_error)

        if self.vad_enabled:
            self._connection.on(
                LiveTranscriptionEvents(LiveTranscriptionEvents.SpeechStarted),
                self._on_speech_started,
            )
            self._connection.on(
                LiveTranscriptionEvents(LiveTranscriptionEvents.UtteranceEnd),
                self._on_utterance_end,
            )

        try:
            connection_result = await self._connection.start(options=self._settings, addons=self._addons)
            if not connection_result:
                logger.error(f"❌ {self}: Unable to connect to Deepgram - connection_result is False")
                # Try to extract request_id from connection_result if available
                if hasattr(connection_result, 'request_id'):
                    self._request_id = connection_result.request_id
                    logger.error(f"❌ Deepgram connection failed - Request ID: {self._request_id}")
                raise ConnectionError("Deepgram connection failed - connection_result is False")
            else:
                # Verify connection is actually established
                if not self._connection.is_connected:
                    logger.error(f"❌ {self}: Connection reported success but is_connected is False")
                    if self._request_id:
                        logger.error(f"❌ Deepgram connection failed - Request ID: {self._request_id}")
                    raise ConnectionError("Deepgram connection reported success but is not actually connected")
                # Log successful connection with request_id if available
                if self._request_id:
                    logger.info(f"✅ Deepgram: Successfully connected to Deepgram (is_connected: {self._connection.is_connected}, Request ID: {self._request_id})")
                else:
                    logger.info(f"✅ Deepgram: Successfully connected to Deepgram (is_connected: {self._connection.is_connected}, Request ID: pending)")
        except Exception as e:
            # Try to extract request_id from exception or response headers if available
            if hasattr(e, 'response') and hasattr(e.response, 'headers'):
                headers = e.response.headers
                if 'dg-request-id' in headers:
                    self._request_id = headers['dg-request-id']
                    logger.error(f"❌ {self}: Exception during Deepgram connection - Request ID: {self._request_id}, Error: {e}")
                else:
                    logger.error(f"❌ {self}: Exception during Deepgram connection: {e}")
            elif hasattr(e, 'headers'):
                # Check if exception itself has headers
                if 'dg-request-id' in e.headers:
                    self._request_id = e.headers['dg-request-id']
                    logger.error(f"❌ {self}: Exception during Deepgram connection - Request ID: {self._request_id}, Error: {e}")
                else:
                    logger.error(f"❌ {self}: Exception during Deepgram connection: {e}")
            else:
                logger.error(f"❌ {self}: Exception during Deepgram connection: {e}")
            raise

    async def _disconnect(self):
        """Disconnect from Deepgram and clean up the connection.
        
        Safely closes the WebSocket connection if it exists and is connected,
        with proper error handling to ensure cleanup even if errors occur.
        This method sends a CloseStream message to Deepgram before closing
        to ensure proper connection termination and prevent "Pending" status
        in Deepgram dashboard.
        """
        if self._connection is None:
            logger.debug("🔌 Deepgram: No connection to disconnect")
            if self._request_id:
                logger.info(f"🔌 Deepgram: Disconnected (Request ID: {self._request_id})")
            return
        
        connection_was_connected = False
        try:
            # Check connection state before attempting disconnect
            if hasattr(self._connection, 'is_connected'):
                connection_was_connected = self._connection.is_connected
            else:
                # If is_connected attribute doesn't exist, assume it's connected
                connection_was_connected = True
            
            if connection_was_connected:
                logger.info("🔌 Deepgram: Disconnecting from Deepgram (connection is active)")
                try:
                    # Send CloseStream message to Deepgram before closing
                    # This ensures Deepgram processes remaining audio and properly closes the stream
                    # Without this, connections show as "Pending" in the Deepgram dashboard
                    import json
                    close_stream_sent = False
                    try:
                        close_stream_message = json.dumps({"type": "CloseStream"})
                        # Try to send CloseStream message as text WebSocket frame
                        # The Deepgram SDK's send() method accepts bytes for audio, but we need
                        # to send CloseStream as a text message. Try multiple approaches:
                        
                        # Approach 1: Try to access underlying websocket connection
                        # Common attribute names in WebSocket libraries
                        ws_attrs = ['_websocket', 'websocket', '_ws', 'ws', '_connection', 'connection', '_socket', 'socket']
                        ws = None
                        for attr in ws_attrs:
                            if hasattr(self._connection, attr):
                                ws = getattr(self._connection, attr)
                                if ws and (hasattr(ws, 'send') or hasattr(ws, 'send_text')):
                                    break
                                ws = None
                        
                        if ws:
                            # Found websocket connection, try to send text message
                            try:
                                if hasattr(ws, 'send_text'):
                                    await ws.send_text(close_stream_message)
                                elif hasattr(ws, 'send'):
                                    # Try sending as string first (text frame)
                                    try:
                                        await ws.send(close_stream_message)
                                    except (TypeError, AttributeError):
                                        # If that fails, some websocket libraries need explicit text mode
                                        # or the send method might accept both
                                        pass
                                close_stream_sent = True
                                logger.info("🔌 Deepgram: CloseStream message sent via underlying websocket")
                            except Exception as ws_error:
                                logger.debug(f"Deepgram: Error sending via websocket: {ws_error}")
                        
                        # Approach 2: Try SDK's send_text method if available
                        if not close_stream_sent and hasattr(self._connection, 'send_text'):
                            try:
                                await self._connection.send_text(close_stream_message)
                                close_stream_sent = True
                                logger.info("🔌 Deepgram: CloseStream message sent via send_text()")
                            except Exception as send_text_error:
                                logger.debug(f"Deepgram: Error with send_text: {send_text_error}")
                        
                        # Approach 3: Try SDK's send() method with string (might work)
                        if not close_stream_sent and hasattr(self._connection, 'send'):
                            try:
                                # Some SDKs might accept strings for control messages
                                await self._connection.send(close_stream_message)
                                close_stream_sent = True
                                logger.info("🔌 Deepgram: CloseStream message sent via send()")
                            except (TypeError, AttributeError, ValueError) as send_error:
                                # send() likely only accepts bytes, which won't work for CloseStream
                                logger.debug(f"Deepgram: send() doesn't accept strings: {send_error}")
                    except Exception as close_stream_error:
                        # If sending CloseStream fails, log but continue with disconnect
                        logger.warning(f"⚠️ Deepgram: Failed to send CloseStream message: {close_stream_error}. Proceeding with disconnect.")
                    
                    if not close_stream_sent:
                        logger.warning("⚠️ Deepgram: Could not send CloseStream message - connection may show as 'Pending' in dashboard. "
                                     "This might be due to Deepgram SDK limitations. Consider updating the SDK or checking documentation.")
                    
                    # Call finish() to properly close the WebSocket connection
                    await self._connection.finish()
                    if self._request_id:
                        logger.info(f"✅ Deepgram: Successfully disconnected from Deepgram (Request ID: {self._request_id})")
                    else:
                        logger.info("✅ Deepgram: Successfully disconnected from Deepgram")
                except AttributeError:
                    # If finish() doesn't exist, try alternative methods
                    logger.warning("⚠️ Deepgram: finish() method not available, trying alternative disconnect")
                    if hasattr(self._connection, 'close'):
                        await self._connection.close()
                    elif hasattr(self._connection, 'disconnect'):
                        await self._connection.disconnect()
                except Exception as finish_error:
                    logger.warning(f"⚠️ Deepgram: Error calling finish(): {finish_error}, trying alternative methods")
                    # Try alternative disconnect methods if finish() fails
                    try:
                        if hasattr(self._connection, 'close'):
                            await self._connection.close()
                        elif hasattr(self._connection, 'disconnect'):
                            await self._connection.disconnect()
                    except Exception as alt_error:
                        logger.error(f"❌ Deepgram: All disconnect methods failed: {alt_error}")
            else:
                logger.debug("🔌 Deepgram: Connection already disconnected or not connected")
        except Exception as e:
            logger.error(f"❌ Deepgram: Unexpected error during disconnect: {e}")
            import traceback
            logger.debug(f"Deepgram disconnect traceback: {traceback.format_exc()}")
        finally:
            # Always clear the connection reference, even if disconnect failed
            # This prevents memory leaks and ensures we can create a new connection
            if self._request_id:
                logger.info(f"🔌 Deepgram: Connection closed (Request ID: {self._request_id})")
            # Log local-counted duration vs max segment duration on disconnect.
            # Useful when final-metadata duration didn't arrive (e.g. ws drop, finish() failure).
            logger.info(
                f"📏 Deepgram duration comparison on disconnect | local-counted: {self._local_audio_duration_sec:.3f}s "
                f"| max_segment_duration: {self._max_segment_duration_sec:.3f}s "
                f"| final_metadata_received: {self._final_metadata_duration_received}"
            )
            # Fallback for cost: if Deepgram never sent a final cumulative duration
            # (e.g. ws 1011 drop, finish() recursion bug), emit our locally-counted
            # cumulative audio duration so cost doesn't get stuck on max-segment.
            # Cost tracker uses max() so this is safe to emit even on mid-call reconnects.
            if not self._final_metadata_duration_received and self._local_audio_duration_sec > 0:
                logger.info(
                    f"📏 Deepgram: emitting local-counted duration as cost fallback: "
                    f"{self._local_audio_duration_sec:.3f}s"
                )
                try:
                    await self.start_stt_usage_metrics(self._local_audio_duration_sec)
                except Exception as fallback_err:
                    logger.warning(f"⚠️ Deepgram: fallback duration emit failed: {fallback_err}")
            self._connection = None
            self._request_id = None  # Clear request_id when connection is cleared
            logger.debug("🔌 Deepgram: Connection reference cleared")

    async def start_metrics(self):
        """Start TTFB and processing metrics collection."""
        await self.start_ttfb_metrics()
        await self.start_processing_metrics()

    async def _on_metadata(self, *args, **kwargs):
        """Handle Metadata event from Deepgram.
        
        Used to capture request_id and, on final metadata after CloseStream,
        the total processed audio duration for accurate cost tracking.
        """
        try:
            metadata = kwargs.get("metadata")
            if metadata:
                # Capture request_id if present
                if hasattr(metadata, "request_id"):
                    self._request_id = getattr(metadata, "request_id")
                    logger.info(f"🔗 Deepgram: Session metadata - Request ID: {self._request_id}")
                elif isinstance(metadata, dict) and "request_id" in metadata:
                    self._request_id = metadata["request_id"]
                    logger.info(f"🔗 Deepgram: Session metadata - Request ID: {self._request_id}")

                # Capture total audio duration from final metadata after CloseStream
                total_duration = None
                if hasattr(metadata, "duration"):
                    total_duration = getattr(metadata, "duration")
                elif isinstance(metadata, dict) and "duration" in metadata:
                    total_duration = metadata["duration"]

                # Deepgram docs: metadata.duration after CloseStream is the total processed audio duration.
                if total_duration is not None:
                    try:
                        duration_sec = float(total_duration)
                        # Ignore zero/negative values (e.g., initial metadata); use positive as final total.
                        if duration_sec > 0:
                            local_sec = self._local_audio_duration_sec
                            diff = duration_sec - local_sec
                            logger.info(
                                f"🎤 Deepgram: Final metadata total audio duration for cost: {duration_sec:.3f}s "
                                f"| local-counted: {local_sec:.3f}s | diff (dg-local): {diff:+.3f}s "
                                f"| max_segment_duration: {self._max_segment_duration_sec:.3f}s"
                            )
                            # Send a final STT usage metric with the authoritative total duration.
                            await self.start_stt_usage_metrics(duration_sec)
                            self._final_metadata_duration_received = True
                    except (TypeError, ValueError):
                        logger.debug(
                            f"Deepgram: Invalid duration value in metadata: {total_duration!r}"
                        )
        except Exception as e:
            logger.debug(f"Deepgram: Error extracting request_id from metadata: {e}")

    async def _on_error(self, *args, **kwargs):
        error: ErrorResponse = kwargs["error"]
        error_msg = f"❌ {self} Deepgram connection error: {error}"
        if self._request_id:
            error_msg += f" (Request ID: {self._request_id})"
        logger.error(f"{error_msg}. Attempting to reconnect...")
        await self.push_error(ErrorFrame(f"Deepgram connection error: {error}"))
        await self.stop_all_metrics()
        # NOTE(aleix): we don't disconnect (i.e. call finish on the connection)
        # because this triggers more errors internally in the Deepgram SDK. So,
        # we just forget about the previous connection and create a new one.
        try:
            await self._connect()
            reconnect_msg = f"✅ {self} Successfully reconnected to Deepgram after error"
            if self._request_id:
                reconnect_msg += f" (Request ID: {self._request_id})"
            logger.info(reconnect_msg)
        except Exception as reconnect_error:
            reconnect_fail_msg = f"❌ {self} Failed to reconnect to Deepgram after error: {reconnect_error}"
            if self._request_id:
                reconnect_fail_msg += f" (Request ID: {self._request_id})"
            logger.error(reconnect_fail_msg)
            # Push error frame to notify pipeline of connection failure
            await self.push_error(ErrorFrame(f"Deepgram reconnection failed: {reconnect_error}", fatal=False))

    async def _on_speech_started(self, *args, **kwargs):
        await self.start_metrics()
        await self._call_event_handler("on_speech_started", *args, **kwargs)

    async def _on_utterance_end(self, *args, **kwargs):
        await self._call_event_handler("on_utterance_end", *args, **kwargs)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Optional[Language] = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _on_message(self, *args, **kwargs):
        result: LiveResultResponse = kwargs["result"]
        
        # Extract request_id from result metadata if available
        if hasattr(result, 'metadata') and result.metadata:
            if hasattr(result.metadata, 'request_id'):
                request_id = result.metadata.request_id
                if request_id and request_id != self._request_id:
                    # Update request_id if it's different (shouldn't happen, but log it)
                    logger.debug(f"🎤 Deepgram: Request ID updated from message: {request_id} (was: {self._request_id})")
                    self._request_id = request_id
                elif not self._request_id:
                    # Set request_id if we don't have it yet
                    self._request_id = request_id
                    logger.info(f"🎤 Deepgram: Request ID captured from message: {self._request_id}")
        
        if len(result.channel.alternatives) == 0:
            logger.debug(f"🎤 Deepgram: Received result with no alternatives")
            return
        is_final = result.is_final
        transcript = result.channel.alternatives[0].transcript
        language = None
        if result.channel.alternatives[0].languages:
            language = result.channel.alternatives[0].languages[0]
            language = Language(language)
        if len(transcript) > 0:
            logger.info(f"🎤 Deepgram: Received transcription (final={is_final}): '{transcript}' (language: {language})")
            await self.stop_ttfb_metrics()
            if is_final:
                await self.push_frame(
                    TranscriptionFrame(
                        transcript,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=result,
                    )
                )
                await self._handle_transcription(transcript, is_final, language)
                await self.stop_processing_metrics()
                
                # Track STT audio duration from Deepgram result (segment duration for this final)
                if hasattr(result, 'duration') and result.duration is not None:
                    try:
                        seg = float(result.duration)
                        if seg > self._max_segment_duration_sec:
                            self._max_segment_duration_sec = seg
                    except (TypeError, ValueError):
                        pass
                    await self.start_stt_usage_metrics(result.duration)
            else:
                # For interim transcriptions, just push the frame without tracing
                logger.debug(f"🎤 Deepgram: Interim transcription: '{transcript}'")
                await self.push_frame(
                    InterimTranscriptionFrame(
                        transcript,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=result,
                    )
                )
        else:
            logger.debug(f"🎤 Deepgram: Received result with empty transcript (final={is_final})")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames with Deepgram-specific handling.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame) and not self.vad_enabled:
            # Start metrics if Deepgram VAD is disabled & pipeline VAD has detected speech
            await self.start_metrics()
        # NOTE: Do not call self._connection.finalize() on UserStoppedSpeakingFrame.
        # Pipeline VAD (Silero) treats short mid-utterance pauses as utterance end,
        # and forcing finalize() on those fragments caused Deepgram to commit a tiny
        # buffer (e.g. interim "Anywhere" for "Any will work") and then emit empty
        # finals — losing the rest of the utterance. Deepgram's own server-side
        # endpointing emits finals reliably without an explicit force-flush.
