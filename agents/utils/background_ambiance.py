"""
Background Ambiance Manager

Handles background ambiance audio playback during calls.
Fetches configuration from environment variables.
"""

import os
from typing import Optional, Dict
from loguru import logger
from dotenv import load_dotenv

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# Mapping of ambiance file names to actual file names
AMBIANCE_FILE_MAP: Dict[str, str] = {
    "office_busy_typewriters": "office_busy_typewriters_telephones.mp3",
    "office_long_chair": "office_long_chair_sequence.mp3",
    "office_walking_drawer": "office_with_walking_and_drawer.mp3",
    "slow_day_office": "slow_day_at_office.mp3",
    "ambient_office_1": "ambient_office_1.mp3",
    "ambient_office_2": "ambient_office_2.mp3",
}


class BackgroundAmbianceConfig:
    """Configuration for background ambiance."""
    
    def __init__(self):
        # Enable/disable background ambiance
        self.enabled = os.getenv("BACKGROUND_AMBIANCE_ENABLED", "false").lower() in ["true", "1", "yes"]
        
        # Get file name or path from env
        ambiance_file_name = os.getenv("BACKGROUND_AMBIANCE_FILE", "").strip()
        
        # If it's a mapped name, get the actual filename
        if ambiance_file_name in AMBIANCE_FILE_MAP:
            actual_filename = AMBIANCE_FILE_MAP[ambiance_file_name]
            # Build path relative to background_audio folder
            background_audio_dir = os.path.join(os.path.dirname(__file__), "background_audio")
            self.file_path = os.path.join(background_audio_dir, actual_filename)
            logger.debug(f"🎵 Mapped ambiance name '{ambiance_file_name}' to file: {actual_filename}")
        elif ambiance_file_name:
            # Use as direct path
            self.file_path = ambiance_file_name
        else:
            # Default to first available file if no file specified
            background_audio_dir = os.path.join(os.path.dirname(__file__), "background_audio")
            # Use ambient_office_1 as default
            default_file = "ambient_office_1.mp3"
            self.file_path = os.path.join(background_audio_dir, default_file)
            logger.debug(f"🎵 No ambiance file specified, using default: {default_file}")
        
        # Volume level (0.0 to 1.0)
        try:
            volume = float(os.getenv("BACKGROUND_AMBIANCE_VOLUME", "0.05"))
            self.volume = max(0.0, min(1.0, volume))  # Clamp between 0.0 and 1.0
        except ValueError:
            logger.warning("⚠️ Invalid BACKGROUND_AMBIANCE_VOLUME, using default 0.05")
            self.volume = 0.05
        
        # Silence threshold (seconds of silence before playing ambiance)
        try:
            self.silence_threshold = float(os.getenv("BACKGROUND_AMBIANCE_SILENCE_THRESHOLD", "0.5"))
        except ValueError:
            logger.warning("⚠️ Invalid BACKGROUND_AMBIANCE_SILENCE_THRESHOLD, using default 0.5")
            self.silence_threshold = 0.5
        
        # Send interval (milliseconds between ambiance chunks)
        try:
            self.send_interval_ms = int(os.getenv("BACKGROUND_AMBIANCE_SEND_INTERVAL_MS", "40"))
        except ValueError:
            logger.warning("⚠️ Invalid BACKGROUND_AMBIANCE_SEND_INTERVAL_MS, using default 40")
            self.send_interval_ms = 40
        
        # Queue size (max chunks in queue)
        try:
            self.queue_size = int(os.getenv("BACKGROUND_AMBIANCE_QUEUE_SIZE", "3"))
        except ValueError:
            logger.warning("⚠️ Invalid BACKGROUND_AMBIANCE_QUEUE_SIZE, using default 3")
            self.queue_size = 3
    
    def __repr__(self):
        return (
            f"BackgroundAmbianceConfig("
            f"enabled={self.enabled}, "
            f"file={self.file_path}, "
            f"volume={self.volume}, "
            f"silence_threshold={self.silence_threshold}s, "
            f"send_interval={self.send_interval_ms}ms, "
            f"queue_size={self.queue_size})"
        )


def get_ambiance_config() -> BackgroundAmbianceConfig:
    """Get background ambiance configuration from environment variables."""
    return BackgroundAmbianceConfig()


def find_ambiance_file(file_path: str) -> Optional[str]:
    """Find ambiance file in multiple possible locations.
    
    Args:
        file_path: File path or file name
        
    Returns:
        Path to file if found, None otherwise
    """
    # Check if the provided path exists
    if os.path.exists(file_path):
        return file_path
    
    # If it's just a filename, try to find it in background_audio folder
    filename = os.path.basename(file_path)
    
    # Try alternative paths
    alternative_paths = [
        file_path,  # Original path
        os.path.join(os.path.dirname(__file__), "background_audio", filename),
        f"/app/agents/utils/background_audio/{filename}",
        f"app/agents/utils/background_audio/{filename}",
    ]
    
    for path in alternative_paths:
        if os.path.exists(path):
            logger.debug(f"🎵 Found ambiance file at: {path}")
            return path
    
    logger.warning(f"⚠️ Ambiance file not found at any location: {file_path}")
    return None


def get_available_ambiance_files() -> Dict[str, str]:
    """Get list of available ambiance files with their mapped names.
    
    Returns:
        Dictionary mapping ambiance names to file paths
    """
    background_audio_dir = os.path.join(os.path.dirname(__file__), "background_audio")
    available = {}
    
    for name, filename in AMBIANCE_FILE_MAP.items():
        file_path = os.path.join(background_audio_dir, filename)
        if os.path.exists(file_path):
            available[name] = file_path
    
    return available

