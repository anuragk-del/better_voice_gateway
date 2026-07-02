"""Env-driven Hecttor SDK wrapper for streaming int16 PCM audio.

This module keeps Hecttor integration optional and safe:
- Disabled by default unless env flags enable it.
- Gracefully bypasses audio if SDK is missing or initialization fails.
- Processes audio in exact SDK chunk sizes with internal buffering.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np
from loguru import logger


_HECTTOR_COUNTERS = defaultdict(int)
_HECTTOR_SDK_READY: Optional[bool] = None
_HECTTOR_DEFAULT_MODEL = "crest-1.0"
_HECTTOR_MACHINE_BINDING_HINTS = (
    "bound to a different machine",
    "installation id file is bound",
    "failed to load installation id",
)


def _inc_counter(name: str) -> None:
    _HECTTOR_COUNTERS[name] += 1


def get_hecttor_metrics_snapshot() -> dict:
    """Return a shallow copy of internal Hecttor counters."""
    return dict(_HECTTOR_COUNTERS)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_progress_log_every_chunks(direction: str) -> int:
    """Return chunk interval for periodic HECTTOR progress logs (0 disables)."""
    base = _env_int("HECTTOR_PROGRESS_LOG_EVERY_CHUNKS", 200)
    specific_key = f"HECTTOR_{direction.upper()}_PROGRESS_LOG_EVERY_CHUNKS"
    specific = _env_int(specific_key, base)
    return max(0, specific)


def _env_clear_activation_on_boot() -> bool:
    return _env_bool("HECTTOR_CLEAR_ACTIVATION_ON_BOOT", True)


def _env_auto_retry_machine_mismatch() -> bool:
    return _env_bool("HECTTOR_AUTO_RETRY_ON_MACHINE_MISMATCH", True)


def _is_machine_binding_error(message: Optional[str]) -> bool:
    if not message:
        return False
    lower = str(message).lower()
    return any(hint in lower for hint in _HECTTOR_MACHINE_BINDING_HINTS)


def _activation_state_paths() -> list[Path]:
    configured = os.getenv("HECTTOR_ACTIVATION_PATHS", "").strip()
    if configured:
        parts = [p.strip() for p in configured.split(",") if p.strip()]
        return [Path(p).expanduser() for p in parts]

    return [
        Path.home() / ".cache" / "hecttor",
        Path.home() / ".config" / "hecttor",
        Path.home() / ".hecttor",
        Path("/tmp/hecttor"),
        Path("/tmp/.hecttor"),
    ]


def clear_hecttor_activation_state(reason: str = "manual") -> int:
    """Remove local Hecttor activation/cache state and return removed-path count."""
    removed = 0
    for raw_path in _activation_state_paths():
        path = raw_path.expanduser()
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
            elif path.exists():
                path.unlink(missing_ok=True)
                removed += 1
        except Exception as exc:  # noqa: BLE001
            logger.debug("HECTTOR: failed to clear activation path {}: {}", path, exc)

    if removed > 0:
        logger.warning("HECTTOR: cleared {} activation/cache path(s) ({})", removed, reason)
    else:
        logger.info("HECTTOR: no local activation/cache paths found to clear ({})", reason)
    return removed


def hecttor_is_enabled() -> bool:
    """Return True when inbound Hecttor enhancement is enabled."""
    master_enabled = _env_bool("HECTTOR_ENABLED", False)
    if not master_enabled:
        return False

    inbound_enabled = _env_bool("HECTTOR_INBOUND_ENABLED", master_enabled)
    return inbound_enabled


def hecttor_startup_bootstrap_enabled() -> bool:
    """Return True when startup should prepare the optional SDK once for the service."""
    preload_enabled = _env_bool("HECTTOR_PRELOAD_ON_STARTUP", True)
    if not preload_enabled:
        return False

    if os.getenv("HECTTOR_WHEEL_PATH", "").strip():
        return True
    if os.getenv("HECTTOR_WHEEL_URL", "").strip():
        return True
    return _find_bundled_hecttor_wheel() is not None


def _current_python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _find_bundled_hecttor_wheel() -> Optional[Path]:
    wheel_dir = _repo_root() / "wheels"
    if not wheel_dir.exists():
        return None

    # python_tag = _current_python_tag()
    # platform_tag = _current_platform_tag()
    wheels = sorted(wheel_dir.glob("hecttor_sdk-*.whl"))
    return wheels[0] if wheels else None


def _download_hecttor_wheel(wheel_url: str) -> Optional[Path]:
    parsed = urlparse(wheel_url)
    filename = Path(parsed.path).name or f"hecttor_sdk-{_current_python_tag()}.whl"
    cache_dir = Path(os.getenv("HECTTOR_WHEEL_CACHE_DIR", str(Path.home() / ".cache" / "hecttor" / "wheels")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / filename

    try:
        logger.info("HECTTOR: downloading SDK wheel from {}", wheel_url)
        with urlopen(wheel_url, timeout=60) as response, target_path.open("wb") as target_file:
            shutil.copyfileobj(response, target_file)
        return target_path
    except Exception as exc:  # noqa: BLE001
        logger.warning("HECTTOR: failed to download wheel from {}: {}", wheel_url, exc)
        return None


def _resolve_hecttor_wheel_path() -> Optional[Path]:
    configured_path = os.getenv("HECTTOR_WHEEL_PATH", "").strip()
    if configured_path:
        wheel_path = Path(configured_path).expanduser().resolve()
        if wheel_path.exists():
            return wheel_path
        logger.warning("HECTTOR: configured wheel path does not exist: {}", wheel_path)

    wheel_url = os.getenv("HECTTOR_WHEEL_URL", "").strip()
    if wheel_url:
        return _download_hecttor_wheel(wheel_url)

    bundled_wheel = _find_bundled_hecttor_wheel()
    if bundled_wheel is not None:
        return bundled_wheel

    return None


def ensure_hecttor_sdk_ready() -> bool:
    """Ensure the optional Hecttor SDK can be imported before audio processing starts."""
    global _HECTTOR_SDK_READY

    if _HECTTOR_SDK_READY is not None:
        return _HECTTOR_SDK_READY

    if _env_clear_activation_on_boot():
        clear_hecttor_activation_state("startup")

    if not hecttor_startup_bootstrap_enabled():
        logger.debug("HECTTOR: startup bootstrap skipped because no startup source is configured")
        _HECTTOR_SDK_READY = False
        return _HECTTOR_SDK_READY

    try:
        import hecttor_sdk  # type: ignore  # noqa: F401

        logger.info("HECTTOR: SDK already available")
        _HECTTOR_SDK_READY = True
        return _HECTTOR_SDK_READY
    except Exception as exc:  # noqa: BLE001
        logger.info("HECTTOR: SDK import failed at startup: {}", exc)

    wheel_path = _resolve_hecttor_wheel_path()
    if wheel_path is None:
        logger.warning(
            "HECTTOR: no compatible wheel found. Set HECTTOR_WHEEL_PATH or HECTTOR_WHEEL_URL to bootstrap the SDK."
        )
        _HECTTOR_SDK_READY = False
        return _HECTTOR_SDK_READY

    logger.info("HECTTOR: installing SDK from {}", wheel_path)
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        str(wheel_path),
    ]

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        details = stderr or stdout or "unknown pip error"
        logger.warning("HECTTOR: pip install failed: {}", details)
        _HECTTOR_SDK_READY = False
        return _HECTTOR_SDK_READY

    importlib.invalidate_caches()
    try:
        import hecttor_sdk  # type: ignore  # noqa: F401

        logger.info("HECTTOR: SDK ready after wheel installation")
        _HECTTOR_SDK_READY = True
        return _HECTTOR_SDK_READY
    except Exception as exc:  # noqa: BLE001
        logger.warning("HECTTOR: install completed but import still failed: {}", exc)
        _HECTTOR_SDK_READY = False
        return _HECTTOR_SDK_READY


class HecttorEnhancer:
    """Thin stateful wrapper around Hecttor SDK for inbound stream enhancement."""

    def __init__(self, direction: str, overrides: Optional[dict] = None):
        if direction != "inbound":
            raise ValueError("only 'inbound' direction is supported")

        self._direction = direction
        self._enabled = False
        self._chunk_ms = 16
        self._api_key = ""
        self._model = _HECTTOR_DEFAULT_MODEL

        self._enhancer = None
        self._chunk_size_samples = 0
        self._sample_rate: Optional[int] = None
        self._buffer = np.empty(0, dtype=np.float32)
        self._bypassed = False
        self._progress_log_every_chunks = _env_progress_log_every_chunks(direction)
        self._next_progress_log_at = 0

        self._configure(overrides)

    def _configure(self, overrides: Optional[dict]) -> None:
        master_enabled = _env_bool("HECTTOR_ENABLED", False)
        enabled = _env_bool("HECTTOR_INBOUND_ENABLED", master_enabled) and master_enabled
        chunk_ms = _env_int("HECTTOR_INBOUND_CHUNK_MS", 16)

        api_key = os.getenv("HECTTOR_API_KEY", "").strip()
        model = os.getenv(
            f"HECTTOR_{self._direction.upper()}_MODEL", _HECTTOR_DEFAULT_MODEL
        ).strip() or _HECTTOR_DEFAULT_MODEL

        # Optional per-call overrides. Master env switch false always wins.
        if overrides:
            if isinstance(overrides.get("api_key"), str) and overrides["api_key"].strip():
                api_key = overrides["api_key"].strip()
            if "enabled" in overrides:
                enabled = bool(overrides["enabled"]) and master_enabled
            if "chunk_size_ms" in overrides:
                try:
                    chunk_ms = int(overrides["chunk_size_ms"])
                except Exception:
                    pass

        if chunk_ms <= 0 or chunk_ms % 16 != 0:
            logger.warning(
                f"HECTTOR {self._direction}: invalid chunk size {chunk_ms}ms, falling back to 16ms"
            )
            chunk_ms = 16

        self._enabled = enabled
        self._chunk_ms = chunk_ms
        self._api_key = api_key
        self._model = model

    def apply_overrides(self, overrides: Optional[dict]) -> None:
        """Apply per-call overrides and reset enhancer state for re-init."""
        self._configure(overrides)
        self._enhancer = None
        self._chunk_size_samples = 0
        self._sample_rate = None
        self._buffer = np.empty(0, dtype=np.float32)
        self._bypassed = False

    @property
    def enabled(self) -> bool:
        # HECTTOR_ENABLED is the authoritative kill switch — if it's off in
        # env, the enhancer is off regardless of per-call overrides or any
        # stale state from earlier configuration. Read at access time so a
        # runtime env change (e.g. for a restart-less rollout) takes effect
        # without needing to re-construct the enhancer.
        if not _env_bool("HECTTOR_ENABLED", False):
            return False
        return self._enabled and not self._bypassed

    @property
    def sample_rate(self) -> Optional[int]:
        return self._sample_rate

    def _disable(self, reason: str) -> None:
        if not self._bypassed:
            logger.warning(f"HECTTOR {self._direction}: bypassing enhancer - {reason}")
            _inc_counter(f"{self._direction}_bypass")
        self._bypassed = True
        self._enhancer = None
        self._chunk_size_samples = 0
        self._buffer = np.empty(0, dtype=np.float32)

    def _initialize(self, sample_rate: int) -> bool:
        if not self._enabled:
            return False

        if not self._api_key:
            self._disable("HECTTOR_API_KEY is missing")
            return False

        try:
            from hecttor_sdk import ASRSpeechEnhancer  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency path
            self._disable(f"hecttor_sdk import failed: {exc}")
            return False

        try:
            enhancer = ASRSpeechEnhancer()
            success, error = enhancer.initialize(
                api_key=self._api_key,
                model=self._model,
                chunk_size_ms=self._chunk_ms,
                sample_rate=sample_rate,
            )

            if (not success) and _env_auto_retry_machine_mismatch() and _is_machine_binding_error(error):
                logger.warning(
                    "HECTTOR {}: machine-binding initialization mismatch detected, clearing activation state and retrying once",
                    self._direction,
                )
                clear_hecttor_activation_state("initialize_machine_mismatch")
                enhancer = ASRSpeechEnhancer()
                success, error = enhancer.initialize(
                    api_key=self._api_key,
                    model=self._model,
                    chunk_size_ms=self._chunk_ms,
                    sample_rate=sample_rate,
                )

            if not success:
                _inc_counter(f"{self._direction}_init_failure")
                self._disable(f"initialize failed: {error}")
                return False

            chunk_size_samples = int(enhancer.get_chunk_size_samples())
            if chunk_size_samples <= 0:
                self._disable("invalid chunk size returned by SDK")
                return False

            enhancer.reset_caches()
            self._enhancer = enhancer
            self._sample_rate = sample_rate
            self._chunk_size_samples = chunk_size_samples
            self._buffer = np.empty(0, dtype=np.float32)
            logger.info(
                f"HECTTOR {self._direction}: enabled at {sample_rate}Hz, "
                f"model={self._model}, chunk_ms={self._chunk_ms}, chunk_samples={self._chunk_size_samples}"
            )
            _inc_counter(f"{self._direction}_init_success")
            if self._progress_log_every_chunks > 0:
                processed_total = int(_HECTTOR_COUNTERS[f"{self._direction}_processed_chunks"])
                # Log first processed chunk quickly, then continue at configured interval.
                self._next_progress_log_at = processed_total + 1
            return True
        except Exception as exc:
            _inc_counter(f"{self._direction}_init_exception")
            self._disable(f"initialization exception: {exc}")
            return False

    def process_pcm16(self, audio_bytes: bytes, sample_rate: int) -> bytes:
        """Process mono PCM16 bytes and return processed PCM16 bytes.

        Returns passthrough bytes when disabled/bypassed.
        """
        if not self.enabled or not audio_bytes:
            return audio_bytes

        if sample_rate <= 0:
            return audio_bytes

        if self._enhancer is None or self._sample_rate != sample_rate:
            if not self._initialize(sample_rate):
                return audio_bytes

        if len(audio_bytes) % 2 != 0:
            # PCM16 requires 2 bytes per sample. Keep passthrough if malformed.
            return audio_bytes

        try:
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            if audio_int16.size == 0:
                return b""

            audio_f32 = np.ascontiguousarray(audio_int16.astype(np.float32) / 32768.0)
            if self._buffer.size == 0:
                buffer = audio_f32
            else:
                buffer = np.concatenate((self._buffer, audio_f32))

            processed_chunks = []
            chunk_size = self._chunk_size_samples
            idx = 0
            while idx + chunk_size <= buffer.size:
                chunk = np.ascontiguousarray(buffer[idx : idx + chunk_size])
                enhanced, error = self._enhancer.process_chunk(chunk)
                if enhanced is None:
                    _inc_counter(f"{self._direction}_process_error")
                    self._disable(f"process_chunk failed: {error}")
                    return audio_bytes
                processed_chunks.append(np.ascontiguousarray(enhanced, dtype=np.float32))
                _inc_counter(f"{self._direction}_processed_chunks")
                if self._progress_log_every_chunks > 0:
                    processed_total = int(_HECTTOR_COUNTERS[f"{self._direction}_processed_chunks"])
                    if processed_total >= self._next_progress_log_at:
                        logger.info(
                            f"HECTTOR {self._direction}: processed_chunks_total={processed_total}"
                        )
                        while processed_total >= self._next_progress_log_at:
                            self._next_progress_log_at += self._progress_log_every_chunks
                idx += chunk_size

            self._buffer = np.ascontiguousarray(buffer[idx:])

            if not processed_chunks:
                # Intentional buffering until we have a full chunk.
                return b""

            output = np.concatenate(processed_chunks)
            output_i16 = np.clip(output, -1.0, 1.0)
            output_i16 = (output_i16 * 32767.0).astype(np.int16)
            return output_i16.tobytes()
        except Exception as exc:
            _inc_counter(f"{self._direction}_process_exception")
            self._disable(f"processing exception: {exc}")
            return audio_bytes

    def flush_tail_pcm16(self) -> bytes:
        """Flush remaining buffered samples using zero-padding and trim back.

        If enhancer is disabled or no buffered audio exists, returns empty bytes.
        """
        if not self.enabled or self._enhancer is None or self._buffer.size == 0:
            return b""

        try:
            remainder_len = int(self._buffer.size)
            pad_len = self._chunk_size_samples - remainder_len
            padded = np.pad(self._buffer, (0, pad_len))
            padded = np.ascontiguousarray(padded, dtype=np.float32)
            enhanced, error = self._enhancer.process_chunk(padded)
            if enhanced is None:
                _inc_counter(f"{self._direction}_flush_error")
                self._disable(f"flush process_chunk failed: {error}")
                return b""

            trimmed = np.ascontiguousarray(enhanced[:remainder_len], dtype=np.float32)
            output_i16 = np.clip(trimmed, -1.0, 1.0)
            output_i16 = (output_i16 * 32767.0).astype(np.int16)
            self._buffer = np.empty(0, dtype=np.float32)
            logger.info(
                f"HECTTOR {self._direction}: flushed_tail_samples={remainder_len}"
            )
            return output_i16.tobytes()
        except Exception as exc:
            _inc_counter(f"{self._direction}_flush_exception")
            self._disable(f"flush exception: {exc}")
            return b""


def extract_hecttor_overrides(agent_config: Optional[dict], direction: str) -> Optional[dict]:
    """Extract per-call Hecttor overrides from agent assistant config.

    Supports shape: assistant.hecttor.{enabled,inbound,api_key}.
    Hecttor is only enabled when assistant.enable_noise_reduction is true.
    """
    if direction != "inbound":
        return None
    if not isinstance(agent_config, dict):
        return {"enabled": False}

    assistant = agent_config.get("assistant")
    if not isinstance(assistant, dict):
        return {"enabled": False}

    if assistant.get("enable_noise_reduction") is not True:
        return {"enabled": False}

    hecttor = assistant.get("hecttor")
    if not isinstance(hecttor, dict):
        return None

    out = {}
    if "enabled" in hecttor:
        out["enabled"] = bool(hecttor.get("enabled"))
    if isinstance(hecttor.get("api_key"), str) and hecttor.get("api_key", "").strip():
        out["api_key"] = hecttor["api_key"].strip()

    direction_cfg = hecttor.get(direction)
    if isinstance(direction_cfg, dict):
        if "enabled" in direction_cfg:
            out["enabled"] = bool(direction_cfg.get("enabled"))
        if "chunk_size_ms" in direction_cfg:
            out["chunk_size_ms"] = direction_cfg.get("chunk_size_ms")

    return out or None
