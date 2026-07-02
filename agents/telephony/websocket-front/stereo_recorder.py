"""Single stereo recording for web (websocket-front) calls.

This is a Python port of the ``CallRecorder`` in
``agents/telephony/asterisk_audiosocket/audiosocket_adapter.js``. For telephony
calls the Node AudioSocket adapter captures caller audio (Asterisk -> AI) and AI
audio (AI -> Asterisk), interleaves them into a single stereo WAV (left =
caller, right = AI), and uploads it to S3 with a deterministic key
``{S3_PREFIX}{session_id}.wav``. The Python side then puts that deterministic URL
in the webhook.

Web calls have no Node adapter — the browser sends/receives raw 8 kHz PCM16
directly over the FastAPI WebSocket — so we replicate the same recorder here,
capturing audio at the WebSocket I/O boundary (``websocket.receive_bytes`` /
``websocket.send_bytes``) and uploading to the exact same deterministic key so
the existing webhook plumbing (``CallLogger.set_san_recording_url``) works
unchanged.

Stereo only: unlike the JS adapter we do not emit the separate ``_human`` /
``_assistant`` mono files.
"""

import io
import os
import wave
import asyncio
import boto3
import numpy as np
from loguru import logger

# S3 / CDN configuration — keep these env-var names identical to the Node
# AudioSocket adapter so web-call recordings land in the same bucket/prefix/CDN.
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY")
S3_SECRET = os.getenv("S3_SECRET")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET = os.getenv("S3_BUCKET")
REC_CLOUDFRONT = os.getenv("REC_CLOUDFRONT")
S3_PREFIX = os.getenv("S3_PREFIX", "recordings/")

# PCM16 => 2 bytes per sample.
_SAMPLE_WIDTH = 2


def s3_is_configured() -> bool:
    """Return True when enough S3 config is present to upload recordings."""
    return bool(S3_ACCESS_KEY and S3_SECRET and S3_BUCKET)


class WebCallStereoRecorder:
    """Capture caller + AI PCM16 and build a single interleaved stereo WAV.

    The caller (browser microphone) stream is the continuous master clock,
    mirroring how the AudioSocket adapter treats the Asterisk caller stream:
    every caller chunk advances the timeline, and AI audio is placed at the
    current caller position so gaps where the bot is silent become silence on
    the right channel.
    """

    def __init__(self, session_id: str, sample_rate: int = 8000):
        self.session_id = session_id
        self._sample_rate = sample_rate
        self.closed = False

        # Left channel (caller) and right channel (AI) PCM16 byte buffers.
        self._caller_buf = bytearray()
        self._ai_buf = bytearray()
        # Byte position where the next AI chunk should be written. Kept >= the
        # current caller length so AI audio stays time-aligned to "now".
        self._ai_pos = 0

    def write_caller_audio(self, pcm: bytes) -> None:
        """Record caller (browser mic) audio. Advances the master timeline."""
        if self.closed or not pcm:
            return
        self._caller_buf.extend(pcm)
        # Keep the AI write pointer from trailing the caller timeline (mirrors
        # ``nextAIFrameIndex`` keeping pace with ``currentFrameIndex`` in JS).
        if self._ai_pos < len(self._caller_buf):
            self._ai_pos = len(self._caller_buf)

    def write_ai_audio(self, pcm: bytes) -> None:
        """Record AI (bot/TTS) audio at the current point in the timeline."""
        if self.closed or not pcm:
            return
        # Pad the AI buffer with silence up to the current write position, then
        # append this chunk (mirrors ``aiFrames.set(nextAIFrameIndex, ...)``).
        if len(self._ai_buf) < self._ai_pos:
            self._ai_buf.extend(b"\x00" * (self._ai_pos - len(self._ai_buf)))
        self._ai_buf.extend(pcm)
        self._ai_pos = len(self._ai_buf)

    def _build_stereo_wav(self) -> bytes:
        """Interleave caller (left) + AI (right) into a single stereo WAV."""
        left = np.frombuffer(bytes(self._caller_buf), dtype="<i2")
        right = np.frombuffer(bytes(self._ai_buf), dtype="<i2")

        # Pad the shorter channel with silence so both channels are equal length.
        n = max(len(left), len(right))
        if len(left) < n:
            left = np.concatenate([left, np.zeros(n - len(left), dtype="<i2")])
        if len(right) < n:
            right = np.concatenate([right, np.zeros(n - len(right), dtype="<i2")])

        # Interleave samples: [L0, R0, L1, R1, ...].
        stereo = np.empty(n * 2, dtype="<i2")
        stereo[0::2] = left
        stereo[1::2] = right

        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wav_file:
                wav_file.setsampwidth(_SAMPLE_WIDTH)
                wav_file.setnchannels(2)
                wav_file.setframerate(self._sample_rate)
                wav_file.writeframes(stereo.tobytes())
            return buffer.getvalue()

    def _recording_url(self, key: str) -> str:
        if REC_CLOUDFRONT:
            base_url = REC_CLOUDFRONT.rstrip("/")
        else:
            base_url = f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com"
        return f"{base_url}/{key}"

    async def close(self) -> str | None:
        """Build the stereo WAV and upload it to S3. Best-effort.

        Returns the deterministic recording URL on success, else None. The URL
        matches ``{S3_PREFIX}{session_id}.wav`` so it agrees with the URL the
        webhook already carries (set via ``set_san_recording_url`` early in the
        call).
        """
        if self.closed:
            return None
        self.closed = True

        if not self.session_id:
            logger.warning("🎙️ Web-call recorder has no session_id; skipping upload")
            return None

        try:
            wav_bytes = self._build_stereo_wav()
        except Exception as e:
            logger.error(f"🎙️ Failed to build web-call stereo WAV: {e}")
            return None

        duration_sec = (len(self._caller_buf) / _SAMPLE_WIDTH) / self._sample_rate
        logger.info(
            f"🎙️ Web-call stereo recording built: {len(wav_bytes)} bytes, "
            f"~{duration_sec:.1f}s (caller={len(self._caller_buf)}B, ai={len(self._ai_buf)}B)"
        )
        # Free the buffers now that the WAV is built.
        self._caller_buf = bytearray()
        self._ai_buf = bytearray()

        if not s3_is_configured():
            logger.info("🎙️ S3 not configured; web-call stereo recording not uploaded")
            return None

        key = f"{S3_PREFIX}{self.session_id}.wav"
        try:
            await asyncio.to_thread(self._upload_to_s3, key, wav_bytes)
        except Exception as e:
            logger.error(f"🎙️ Failed to upload web-call stereo recording to S3: {e}")
            return None

        url = self._recording_url(key)
        logger.info(f"☁️ Web-call stereo recording uploaded to S3: {url}")
        return url

    def _upload_to_s3(self, key: str, wav_bytes: bytes) -> None:
        

        s3 = boto3.client(
            "s3",
            aws_access_key_id=S3_ACCESS_KEY,
            aws_secret_access_key=S3_SECRET,
            region_name=AWS_REGION,
        )
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=wav_bytes,
            ContentType="audio/wav",
        )
