import io
import os
import time
import wave
import asyncio
import datetime
from datetime import datetime, timezone
from typing import Optional, Any, Dict
import os as _os

import aiofiles
from loguru import logger

# Import Frame for type hints
from unleashx.frames.frames import Frame
from unleashx.audio.utils import mix_audio


async def save_audio_to_wav(
    base_name: str,
    audio_bytes: bytes,
    sample_rate: int,
    num_channels: int,
    local_recording_dir: Optional[str] = None,
    recording_type: str = "mixed",
) -> Optional[str]:
    """Save raw PCM16 bytes to a WAV file and return its path.

    Returns None if audio_bytes is empty.
    If local_recording_dir is provided, saves to that directory.
    Otherwise saves to current directory.
    """
    if not audio_bytes:
        logger.info("🎙️ No audio bytes to save; skipping WAV creation")
        return None

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{base_name}_{recording_type}_recording_{timestamp}.wav"
    
    # Use local recording directory if provided
    if local_recording_dir:
        os.makedirs(local_recording_dir, exist_ok=True)
        filepath = os.path.join(local_recording_dir, filename)
    else:
        filepath = filename

    try:
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wav_file:
                wav_file.setsampwidth(2)
                wav_file.setnchannels(num_channels)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_bytes)

            async with aiofiles.open(filepath, "wb") as f:
                await f.write(buffer.getvalue())

        logger.info(f"💾 Saved {recording_type} audio WAV locally: {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"💥 Failed to save {recording_type} WAV file: {e}")
        return None


async def save_audio_and_upload(
    call_logger: any,
    server_name: str,
    audio: bytes,
    sample_rate: int,
    num_channels: int,
    local_recording_dir: Optional[str] = None,
    recording_type: str = "mixed",
) -> Optional[str]:
    """Save audio locally and upload to cloud storage using call_logger helper.

    Returns the recording link if uploaded successfully, otherwise None.
    Falls back to local storage if cloud upload fails.
    """
    try:
        logger.info(f"☁️ Preparing to save and upload {recording_type} call recording")
        wav_path = await save_audio_to_wav(server_name, audio, sample_rate, num_channels, local_recording_dir, recording_type)
        if wav_path is None:
            if hasattr(call_logger, "recording_uploaded"):
                call_logger.recording_uploaded = True
            logger.info(f"☁️ Skipping {recording_type} upload: no WAV file available")
            return None

        upload_url = None
        if hasattr(call_logger, "upload_recording_to_azure"):
            logger.info(f"☁️ Uploading {recording_type} WAV to Azure Blob Storage...")
            upload_url = await call_logger.upload_recording_to_azure(wav_path)

        if upload_url:
            logger.info(f"☁️ Uploaded {recording_type} recording to Azure: {upload_url}")
            # Cleanup local file after successful upload
            try:
                os.remove(wav_path)
                logger.info(f"🧹 Deleted local {recording_type} WAV after successful upload: {wav_path}")
            except Exception as e:
                logger.debug(f"🧹 Failed to delete local {recording_type} WAV {wav_path}: {e}")
        else:
            logger.warning(f"☁️ {recording_type} recording upload did not return a URL - keeping local file")
            # Keep local file if upload fails
            if local_recording_dir:
                logger.info(f"💾 {recording_type} recording saved locally in: {local_recording_dir}")

        # Mark uploaded
        if hasattr(call_logger, "recording_uploaded"):
            call_logger.recording_uploaded = True

        return upload_url
    except Exception as e:
        logger.error(f"💥 save_audio_and_upload failed for {recording_type}: {e}")
        try:
            if hasattr(call_logger, "recording_uploaded"):
                call_logger.recording_uploaded = True
        except Exception:
            pass
        return None


async def save_audio(audio: bytes, sample_rate: int, num_channels: int, filename: str = None, recording_type: str = "mixed"):
    """Save audio bytes to WAV file using the simple approach from reference code."""
    if len(audio) > 0:
        if not filename:
            filename = f"{recording_type}_recording_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wf:
                wf.setsampwidth(2)
                wf.setnchannels(num_channels)
                wf.setframerate(sample_rate)
                wf.writeframes(audio)
            async with aiofiles.open(filename, "wb") as file:
                await file.write(buffer.getvalue())
        logger.info(f"🎙️ {recording_type} audio saved to {filename}")
        return filename
    else:
        logger.info(f"🎙️ No {recording_type} audio data to save")
        return None


class RecordingService:
    """Audio recording service using AudioBufferProcessor - corrected version with proper timing and separate recordings.

    Usage:
        rs = RecordingService(sample_rate=16000, num_channels=1)
        await rs.start()
        # Audio is captured automatically during call
        await rs.stop()
        await rs.upload_all_recordings(call_logger, server_name)
    """

    def __init__(
        self, 
        *, 
        sample_rate: int, 
        num_channels: int = 1, 
        recording_config: Optional[Dict[str, Any]] = None,
        local_recording_dir: Optional[str] = None
    ):
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._recording_config = recording_config or {}
        self._local_recording_dir = local_recording_dir or "recordings"
        # Temporarily disable recording service by default.
        # Set recording_service_enabled=true in recording_config to re-enable.
        self._service_enabled = bool(self._recording_config.get("recording_service_enabled", False))
        self.processor = None
        
        # Separate audio buffers for different recording types
        self._mixed_audio_bytes = bytearray()      # Mixed conversation
        self._human_audio_bytes = bytearray()      # Human only
        self._assistant_audio_bytes = bytearray()  # Assistant only
        
        # Track interruption state to stop bot audio when interrupted
        self._bot_interrupted = False
        self._bot_should_record = True
        
        # Track the last valid position in mixed recording before interruption
        # This allows us to truncate mixed recording at interruption point if needed
        self._last_valid_mixed_position = 0
        
        self._ready_event: asyncio.Event = asyncio.Event()
        
        # Ensure local recording directory exists
        if self._local_recording_dir:
            os.makedirs(self._local_recording_dir, exist_ok=True)
        if not self._service_enabled:
            logger.info("🎙️ RecordingService is disabled (recording_service_enabled=false)")
            return
        
        # Create AudioBufferProcessor with optimized settings to reduce artificial gaps
        from unleashx.processors.audio.audio_buffer_processor import AudioBufferProcessor
        from unleashx.frames.frames import StartInterruptionFrame, BotStoppedSpeakingFrame, BotStartedSpeakingFrame, StopInterruptionFrame, OutputAudioRawFrame
        
        # Use a small buffer_size to trigger handlers periodically
        # This ensures audio is captured incrementally, not just at the end
        # buffer_size of 16000 bytes = 0.5 seconds at 16kHz (32000 bytes per second)
        buffer_size_bytes = sample_rate * 2  # 1 second of audio (2 bytes per sample)
        
        self.processor = AudioBufferProcessor(
            sample_rate=sample_rate,
            num_channels=num_channels,
            buffer_size=buffer_size_bytes,  # Call handlers every ~1 second
            name="AudioBufferProcessor",
        )
        
        # Note: With periodic buffer_size, handlers are called frequently
        # This allows us to capture audio incrementally and filter bot audio in real-time
        
        # Wrap AudioBufferProcessor's _process_recording to prevent bot audio buffering when interrupted
        # This ensures pending chunks (like those discarded in stop_sending_audio) are also not recorded
        original_process_recording = self.processor._process_recording
        
        async def intercepted_process_recording(frame: Frame):
            """Intercept _process_recording to prevent bot audio from being buffered when interrupted."""
            # Skip bot audio frames when interrupted - this matches stop_sending_audio behavior
            if isinstance(frame, OutputAudioRawFrame) and not self._bot_should_record:
                logger.debug(f"🎙️ INTERRUPTION: Preventing OutputAudioRawFrame ({len(frame.audio)} bytes) from being buffered - matching stop_sending_audio")
                return  # Don't process this frame - skip buffering bot audio (same as discarding chunk)
            
            # Process normally for user audio or when bot is not interrupted
            await original_process_recording(frame)
        
        # Replace the _process_recording method
        self.processor._process_recording = intercepted_process_recording

        @self.processor.event_handler("on_audio_data")
        async def on_audio_data(processor, merged_audio: bytes, sample_rate: int, num_channels: int):
            # Don't use the pre-mixed audio from AudioBufferProcessor
            # We'll reconstruct mixed audio from separate tracks to handle interruptions correctly
            # This handler is effectively disabled - we build mixed audio from tracks
            pass

        @self.processor.event_handler("on_track_audio_data")
        async def on_track_audio_data(processor, user_audio: bytes, bot_audio: bytes, sample_rate: int, num_channels: int):
            try:
                # Always record user audio
                self._human_audio_bytes.extend(user_audio)
                
                # Only record bot audio if not interrupted
                if self._bot_should_record:
                    self._assistant_audio_bytes.extend(bot_audio)
                    # Mix user + bot for mixed recording
                    mixed_chunk = mix_audio(user_audio, bot_audio)
                    self._mixed_audio_bytes.extend(mixed_chunk)
                else:
                    # Bot is interrupted - DO NOT record bot audio at all
                    # This bot_audio might be from AudioBufferProcessor's buffer that was flushed
                    # after interruption - we must discard it completely
                    if len(bot_audio) > 0:
                        logger.info(f"🎙️ INTERRUPTION: Discarding {len(bot_audio)} bytes of bot audio from on_track_audio_data - bot was interrupted")
                        # Do NOT add to assistant buffer
                        # For mixed recording: use only user audio (bot is silent during interruption)
                        # Use silence padding matching bot_audio length to maintain timing
                        bot_silence = b'\x00' * len(bot_audio)
                        mixed_chunk = mix_audio(user_audio, bot_silence)
                        self._mixed_audio_bytes.extend(mixed_chunk)
                    else:
                        # No bot audio to process - just use user audio
                        self._mixed_audio_bytes.extend(user_audio)
                    
                logger.debug(
                    f"🎙️ Track audio: user={len(user_audio)}B, bot={len(bot_audio) if self._bot_should_record else 0}B, "
                    f"recording_bot={self._bot_should_record}, interrupted={self._bot_interrupted}"
                )
                self._ready_event.set()
            except Exception as e:
                logger.error(f"Track audio handler error: {e}")
        
        # Hook into processor's frame processing to detect interruptions
        # We need to intercept frames to track interruption state and prevent bot audio buffering
        from unleashx.frames.frames import StartInterruptionFrame, BotStoppedSpeakingFrame, BotStartedSpeakingFrame, StopInterruptionFrame
        from unleashx.processors.frame_processor import FrameDirection
        
        original_process_frame = self.processor.process_frame
        
        async def intercepted_process_frame(frame: Frame, direction: FrameDirection):
            """Intercept frames to detect interruptions and bot state changes.
            
            This intercepts frames to track interruption state and clear buffers
            when interruptions occur. The key insight is that interruptions work by
            canceling queued frames, but our recording service buffers audio separately,
            so we need to handle the state properly at the audio buffer level.
            """
            # Handle interruption frames first - update state before processing
            if isinstance(frame, StartInterruptionFrame):
                self._bot_interrupted = True
                self._bot_should_record = False
                
                # Clear AudioBufferProcessor's bot buffer to discard pending chunks
                # This matches the behavior in connection.py's stop_sending_audio
                # which discards pending chunks when interruption occurs
                if hasattr(self.processor, '_bot_audio_buffer'):
                    cleared_bot_buffer = len(self.processor._bot_audio_buffer)
                    if cleared_bot_buffer > 0:
                        self.processor._bot_audio_buffer.clear()
                        logger.info(f"🎙️ INTERRUPTION: Discarded {cleared_bot_buffer} bytes from AudioBufferProcessor bot buffer (pending chunks - matching stop_sending_audio)")
                
                logger.info("🎙️ Bot interrupted - stopping bot audio recording immediately (discarded pending chunks)")
                
            elif isinstance(frame, StopInterruptionFrame):
                self._bot_interrupted = False
                logger.debug("🎙️ Interruption ended")
                
            elif isinstance(frame, BotStoppedSpeakingFrame):
                # Don't change recording state on normal stop - keep current state
                # Only interruptions should stop recording, not natural stops
                logger.debug("🎙️ Bot stopped speaking (keeping recording state)")
                
            elif isinstance(frame, BotStartedSpeakingFrame):
                # Always resume recording when bot starts speaking (unless explicitly interrupted)
                if not self._bot_interrupted:
                    self._bot_should_record = True
                    logger.debug("🎙️ Bot started speaking - enabling recording")
            
            # Intercept OutputAudioRawFrame to prevent bot audio from being buffered when interrupted
            from unleashx.frames.frames import OutputAudioRawFrame
            if isinstance(frame, OutputAudioRawFrame) and not self._bot_should_record:
                # Skip processing bot audio frames when interrupted
                # This prevents AudioBufferProcessor from buffering audio that shouldn't be recorded
                # We need to process the frame for other processors, but skip AudioBufferProcessor's recording
                logger.debug(f"🎙️ INTERRUPTION: OutputAudioRawFrame ({len(frame.audio)} bytes) received but bot is interrupted - skipping recording")
                # Process frame normally (for other processors), but AudioBufferProcessor's _process_recording
                # will check _recording flag, and our track handler will filter bot audio
                # The key is that we've already set _bot_should_record = False, so track handler will skip it
            
            # Call original processor - it will process the frame
            # The track handler will filter bot audio based on _bot_should_record
            await original_process_frame(frame, direction)
        
        # Replace the process_frame method
        self.processor.process_frame = intercepted_process_frame

    async def start(self):
        """Start recording audio."""
        if not self._service_enabled or self.processor is None:
            logger.info("🎙️ RecordingService start skipped (service disabled)")
            return
        try:
            # Reset interruption state when starting a new recording
            self._bot_interrupted = False
            self._bot_should_record = True
            await self.processor.start_recording()
            logger.info("🎙️ Recording initialized via RecordingService")
        except Exception as e:
            logger.warning(f"Failed to start recording: {e}")

    async def stop(self):
        """Stop recording audio."""
        if not self._service_enabled or self.processor is None:
            logger.info("🎙️ RecordingService stop skipped (service disabled)")
            return
        try:
            await self.processor.stop_recording()
            logger.info("🎙️ Recording stopped and flushed via RecordingService")
        except Exception as e:
            logger.debug(f"RecordingService stop failed: {e}")

    def get_mixed_bytes(self) -> bytes:
        """Get mixed conversation audio as bytes."""
        return bytes(self._mixed_audio_bytes)
    
    def get_human_bytes(self) -> bytes:
        """Get human-only audio as bytes."""
        return bytes(self._human_audio_bytes)
    
    def get_assistant_bytes(self) -> bytes:
        """Get assistant-only audio as bytes."""
        return bytes(self._assistant_audio_bytes)
    
    def _reduce_silence_gaps(self, audio_bytes: bytes, sample_rate: int) -> bytes:
        """Reduce artificial silence gaps in audio to match real conversation timing.
        
        This method attempts to reduce the artificial gaps that can be introduced
        by the audio processing pipeline, making the recording timing more accurate
        to the real conversation.
        
        NOTE: This method is currently disabled by default to prevent cracking sounds.
        The AudioBufferProcessor handles timing internally, so additional processing
        can cause artifacts.
        """
        # Disabled by default - the AudioBufferProcessor handles timing correctly
        # Additional processing can cause cracking/artifacts
        return audio_bytes
        
        # Original implementation (disabled to prevent cracking):
        # if not audio_bytes:
        #     return audio_bytes
        #     
        # # Check if silence reduction is enabled in config
        # reduce_silence = self._recording_config.get("reduce_silence_gaps", False)  # Default False
        # if not reduce_silence:
        #     return audio_bytes
        #     
        # # Convert to numpy array for processing
        # import numpy as np
        # 
        # # Convert bytes to numpy array (16-bit PCM)
        # audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
        # 
        # # Get configurable parameters
        # silence_threshold = self._recording_config.get("silence_threshold", 500)
        # max_silence_duration = self._recording_config.get("max_silence_duration_seconds", 0.5)
        # silence_reduction_factor = self._recording_config.get("silence_reduction_factor", 4)
        # 
        # # Find non-silent regions
        # non_silent = np.abs(audio_array) > silence_threshold
        # 
        # if not np.any(non_silent):
        #     # If entire chunk is silent, return as is
        #     return audio_bytes
        #     
        # # Find start and end of non-silent regions
        # silent_regions = ~non_silent
        # 
        # # Reduce very long silence gaps
        # max_silence_samples = int(max_silence_duration * sample_rate)
        # 
        # # Find consecutive silent samples
        # silent_changes = np.diff(np.concatenate(([False], silent_regions, [False])).astype(int))
        # silent_starts = np.where(silent_changes == 1)[0]
        # silent_ends = np.where(silent_changes == -1)[0]
        # 
        # # Process each silent region
        # processed_audio = audio_array.copy()
        # 
        # for start, end in zip(silent_starts, silent_ends):
        #     silence_length = end - start
        #     
        #     if silence_length > max_silence_samples:
        #         # Reduce long silence to maximum allowed
        #         # Keep some silence but reduce it significantly
        #         reduced_silence_length = min(silence_length // silence_reduction_factor, max_silence_samples)
        #         
        #         # Replace long silence with shorter silence
        #         processed_audio[start:end] = 0
        #         processed_audio[start:start + reduced_silence_length] = 0
        #         
        # return processed_audio.tobytes()
    
    async def save_local_recordings(self, server_name: str) -> Dict[str, Optional[str]]:
        """Save all three types of recordings locally."""
        if not self._service_enabled:
            logger.info("🎙️ RecordingService save_local_recordings skipped (service disabled)")
            return {"mixed": None, "human": None, "assistant": None}
        results = {}
        
        # Wait a short time to ensure any final chunks are captured
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=0.5)
        except Exception:
            pass
        
        # Save mixed recording
        mixed_audio = self.get_mixed_bytes()
        if len(mixed_audio) > 0:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{server_name}_mixed_recording_{timestamp}.wav"
            filepath = os.path.join(self._local_recording_dir, filename) if self._local_recording_dir else filename
            results['mixed'] = await save_audio(mixed_audio, self._sample_rate, self._num_channels, filepath, "mixed")
        else:
            results['mixed'] = None
            
        # Save human-only recording
        human_audio = self.get_human_bytes()
        if len(human_audio) > 0:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{server_name}_human_recording_{timestamp}.wav"
            filepath = os.path.join(self._local_recording_dir, filename) if self._local_recording_dir else filename
            results['human'] = await save_audio(human_audio, self._sample_rate, self._num_channels, filepath, "human")
        else:
            results['human'] = None
            
        # Save assistant-only recording
        assistant_audio = self.get_assistant_bytes()
        if len(assistant_audio) > 0:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{server_name}_assistant_recording_{timestamp}.wav"
            filepath = os.path.join(self._local_recording_dir, filename) if self._local_recording_dir else filename
            results['assistant'] = await save_audio(assistant_audio, self._sample_rate, self._num_channels, filepath, "assistant")
        else:
            results['assistant'] = None
            
        return results

    async def upload_all_recordings(self, call_logger: Any, server_name: str) -> Dict[str, Optional[str]]:
        """Upload all three types of recordings to cloud storage."""
        if not self._service_enabled:
            logger.info("🎙️ RecordingService upload skipped (service disabled)")
            return {"mixed": None, "human": None, "assistant": None}
        # Wait a short time to ensure any final chunks are captured
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=0.5)
        except Exception:
            pass
        
        # Log buffer sizes for debugging
        mixed_size = len(self._mixed_audio_bytes)
        human_size = len(self._human_audio_bytes)
        assistant_size = len(self._assistant_audio_bytes)
        logger.info(f"🎙️ Recording buffer sizes: mixed={mixed_size}B, human={human_size}B, assistant={assistant_size}B")
            
        # Check if recording is disabled
        is_recording = bool(self._recording_config.get("is_recording", True))
        if not is_recording:
            logger.info("🎙️ Recording disabled by config; skipping upload")
            return {"mixed": None, "human": None, "assistant": None}

        cloud = (self._recording_config.get("recording_cloud") or "s3").lower()
        credentials = self._recording_config.get("recording_credential")

        results = {"mixed": None, "human": None, "assistant": None}
        
        # Upload mixed recording
        mixed_audio = self.get_mixed_bytes()
        if len(mixed_audio) > 0:
            logger.info(f"🎙️ Mixed recording ready: collected {len(mixed_audio)} bytes of PCM16 audio")
            results["mixed"] = await self._upload_single_recording(
                call_logger, server_name, mixed_audio, "mixed", cloud, credentials
            )
        else:
            logger.warning("🎙️ No mixed audio captured; skipping upload")
            
        # Upload human-only recording
        human_audio = self.get_human_bytes()
        if len(human_audio) > 0:
            logger.info(f"🎙️ Human recording ready: collected {len(human_audio)} bytes of PCM16 audio")
            results["human"] = await self._upload_single_recording(
                call_logger, server_name, human_audio, "human", cloud, credentials
            )
        else:
            logger.warning("🎙️ No human audio captured; skipping upload")
            
        # Upload assistant-only recording
        assistant_audio = self.get_assistant_bytes()
        if len(assistant_audio) > 0:
            logger.info(f"🎙️ Assistant recording ready: collected {len(assistant_audio)} bytes of PCM16 audio")
            results["assistant"] = await self._upload_single_recording(
                call_logger, server_name, assistant_audio, "assistant", cloud, credentials
            )
        else:
            logger.warning("🎙️ No assistant audio captured; skipping upload")
            
        return results

    async def _upload_single_recording(
        self, 
        call_logger: Any, 
        server_name: str, 
        audio_bytes: bytes, 
        recording_type: str,
        cloud: str,
        credentials: Optional[Dict[str, Any]]
    ) -> Optional[str]:
        """Upload a single recording type to cloud storage."""
        
        if cloud == "aws" or cloud == "s3":
            return await self._upload_to_s3(call_logger, server_name, audio_bytes, recording_type, credentials)
        elif cloud == "azure":
            return await self._upload_to_azure(call_logger, server_name, audio_bytes, recording_type, credentials)
        else:
            logger.warning(f"Unknown recording cloud '{cloud}'; saving locally")
            # Save locally as fallback
            local_file = await self._save_single_local_recording(server_name, audio_bytes, recording_type)
            if local_file:
                logger.info(f"💾 {recording_type} recording saved locally: {local_file}")
            return None

    async def _upload_to_s3(
        self, 
        call_logger: Any, 
        server_name: str, 
        audio_bytes: bytes, 
        recording_type: str,
        credentials: Optional[Dict[str, Any]]
    ) -> Optional[str]:
        """Upload recording to S3."""
        wav_path = await save_audio_to_wav(server_name, audio_bytes, self._sample_rate, self._num_channels, self._local_recording_dir, recording_type)
        if wav_path is None:
            return None
            
        try:
            import boto3
            
            # Get S3 credentials from environment variables or config
            aws_access_key_id = (credentials or {}).get("aws_access_key_id") or _os.getenv("S3_ACCESS_KEY")
            aws_secret_access_key = (credentials or {}).get("aws_secret_access_key") or _os.getenv("S3_SECRET")
            region_name = (credentials or {}).get("region") or _os.getenv("AWS_REGION")
            bucket = (credentials or {}).get("bucket") or _os.getenv("S3_BUCKET")
            
            if not all([aws_access_key_id, aws_secret_access_key, region_name, bucket]):
                logger.warning(f"S3 credentials not found for {recording_type}; keeping local file")
                logger.info(f"💾 {recording_type} recording saved locally in: {self._local_recording_dir}")
                return None
            
            s3 = boto3.client(
                "s3",
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                region_name=region_name,
            )
            prefix = (credentials or {}).get("prefix", "recordings/")
            key = f"{prefix}{server_name}_{recording_type}_{int(time.time())}.wav"
            
            with open(wav_path, "rb") as f:
                s3.upload_fileobj(f, bucket, key)
            
            # Use CloudFront URL if available, otherwise use S3 URL
            cloudfront_url = _os.getenv("REC_CLOUDFRONT")
            if cloudfront_url:
                # Remove trailing slash if present
                cloudfront_url = cloudfront_url.rstrip('/')
                recording_url = f"{cloudfront_url}/{key}"
            else:
                # Fall back to S3 URL
                url_style = (credentials or {}).get("url_style", "virtual_hosted")
                if url_style == "path":
                    recording_url = f"https://s3.{region_name}.amazonaws.com/{bucket}/{key}"
                else:
                    recording_url = f"https://{bucket}.s3.{region_name}.amazonaws.com/{key}"
            
            # Cleanup local file after successful upload
            try:
                os.remove(wav_path)
                logger.info(f"🧹 Deleted local {recording_type} WAV after successful S3 upload: {wav_path}")
            except Exception:
                pass
            
            # Set recording link in call_logger
            if hasattr(call_logger, f"{recording_type}_recording_link"):
                setattr(call_logger, f"{recording_type}_recording_link", recording_url)
            elif hasattr(call_logger, "recording_link"):
                call_logger.recording_link = recording_url
                
            if hasattr(call_logger, "recording_uploaded"):
                call_logger.recording_uploaded = True
                
            logger.info(f"☁️ Uploaded {recording_type} recording: {recording_url}")
            return recording_url
            
        except Exception as e:
            logger.error(f"S3 upload failed for {recording_type}: {e}")
            # Save locally as fallback
            local_file = await self._save_single_local_recording(server_name, audio_bytes, recording_type)
            if local_file:
                logger.info(f"💾 {recording_type} recording saved locally as fallback: {local_file}")
            return None

    async def _upload_to_azure(
        self, 
        call_logger: Any, 
        server_name: str, 
        audio_bytes: bytes, 
        recording_type: str,
        credentials: Optional[Dict[str, Any]]
    ) -> Optional[str]:
        """Upload recording to Azure Blob Storage."""
        wav_path = await save_audio_to_wav(server_name, audio_bytes, self._sample_rate, self._num_channels, self._local_recording_dir, recording_type)
        if wav_path is None:
            return None
            
        try:
            from azure.storage.blob import BlobServiceClient

            # Prefer credentials from config, else fall back to envs
            conn_str = None
            container = None
            if isinstance(credentials, dict):
                conn_str = credentials.get("connection_string") or credentials.get("AZURE_STORAGE_CONNECTION_STRING")
                container = credentials.get("container") or credentials.get("AZURE_STORAGE_CONTAINER")
            if not conn_str:
                conn_str = _os.getenv("AZURE-STORAGE-CONNECTION-STRING") or _os.getenv("AZURE_STORAGE_CONNECTION_STRING")
            if not container:
                container = _os.getenv("AZURE-STORAGE-CONTAINER") or _os.getenv("AZURE_STORAGE_CONTAINER") or "call-recordings"
            if not conn_str:
                logger.warning(f"Azure Storage connection string not found for {recording_type}; keeping local file")
                logger.info(f"💾 {recording_type} recording saved locally in: {self._local_recording_dir}")
                return None

            blob_service_client = BlobServiceClient.from_connection_string(conn_str)
            blob_name = f"recordings/{server_name}_{recording_type}_{int(time.time())}.wav"
            
            with open(wav_path, "rb") as data:
                blob_client = blob_service_client.get_blob_client(container=container, blob=blob_name)
                blob_client.upload_blob(data, overwrite=True)
                
            recording_url = f"https://{blob_service_client.account_name}.blob.core.windows.net/{container}/{blob_name}"
            
            # Cleanup local file after successful upload
            try:
                os.remove(wav_path)
                logger.info(f"🧹 Deleted local {recording_type} WAV after successful Azure upload: {wav_path}")
            except Exception:
                pass
            
            # Set recording link in call_logger
            if hasattr(call_logger, f"{recording_type}_recording_link"):
                setattr(call_logger, f"{recording_type}_recording_link", recording_url)
            elif hasattr(call_logger, "recording_link"):
                call_logger.recording_link = recording_url
                
            if hasattr(call_logger, "recording_uploaded"):
                call_logger.recording_uploaded = True
                
            logger.info(f"☁️ Uploaded {recording_type} recording to Azure: {recording_url}")
            return recording_url
            
        except Exception as e:
            logger.error(f"Azure upload failed for {recording_type}: {e}")
            # Save locally as fallback
            local_file = await self._save_single_local_recording(server_name, audio_bytes, recording_type)
            if local_file:
                logger.info(f"💾 {recording_type} recording saved locally as fallback: {local_file}")
            return None

    async def _save_single_local_recording(self, server_name: str, audio_bytes: bytes, recording_type: str) -> Optional[str]:
        """Save a single recording type locally."""
        if len(audio_bytes) > 0:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{server_name}_{recording_type}_recording_{timestamp}.wav"
            
            # Use local recording directory if specified
            if self._local_recording_dir:
                filepath = os.path.join(self._local_recording_dir, filename)
            else:
                filepath = filename
            
            return await save_audio(audio_bytes, self._sample_rate, self._num_channels, filepath, recording_type)
        return None

    async def upload_with_logger(self, call_logger: Any, server_name: str) -> Optional[str]:
        """Backward compatibility method - uploads mixed recording only.
        
        This method maintains backward compatibility with existing code that expects
        a single recording URL to be returned.
        """
        results = await self.upload_all_recordings(call_logger, server_name)
        return results.get("mixed")  # Return only the mixed recording URL for backward compatibility


def create_recording_service(
    sample_rate: int,
    num_channels: int = 1,
    recording_config: Optional[Dict[str, Any]] = None,
    local_recording_dir: Optional[str] = None,
) -> RecordingService:
    """Factory function to create a RecordingService instance.
    
    Args:
        sample_rate: Audio sample rate
        num_channels: Number of audio channels
        recording_config: Configuration for recording settings
        local_recording_dir: Directory to save recordings locally (defaults to "recordings")
    
    Returns:
        RecordingService instance
    """
    return RecordingService(
        sample_rate=sample_rate,
        num_channels=num_channels,
        recording_config=recording_config,
        local_recording_dir=local_recording_dir,
    )