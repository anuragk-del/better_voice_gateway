# Common Audio Pipeline

This module provides a unified audio queue and transmission system for telephony providers (SAN, Asterisk, Ozonetel).

## Overview

The audio pipeline handles:
- Audio chunking and buffering
- Queue management (pending + main queue)
- Background sender task with precise timing
- Provider-specific formatting via `AudioChunkFormatter`
- Interruption handling
- Connection state checking

## Architecture

### Core Components

1. **AudioPipeline**: Main pipeline class that manages audio queue and transmission
2. **AudioPipelineConfig**: Configuration for pipeline settings (sample rate, chunk size, etc.)
3. **AudioChunkFormatter**: Abstract base class for provider-specific formatting
4. **SANChunkFormatter**: Formatter for SAN provider (JSON with base64 audio)
5. **AsteriskChunkFormatter**: Formatter for Asterisk AudioSocket (raw PCM bytes)

### Usage

#### For SAN Provider

```python
from core.audio_pipeline import AudioPipeline, AudioPipelineConfig, SANChunkFormatter

# Create configuration
config = AudioPipelineConfig(
    chunk_duration_ms=20,
    send_interval_ms=17,
    queue_maxsize=20000,
    sample_rate=16000,
    bytes_per_sample=2
)

# Create formatter
formatter = SANChunkFormatter()

# Create send callback
async def send_callback(chunk_data: str):
    await websocket.send_text(chunk_data)

# Create pipeline
pipeline = AudioPipeline(
    call_id="call_123",
    formatter=formatter,
    send_callback=send_callback,
    config=config,
    connection_checker=lambda: websocket.is_connected()
)

# Start pipeline
await pipeline.start()

# Send audio
await pipeline.send_audio(audio_bytes, sample_rate=16000)

# Stop pipeline
await pipeline.stop()
```

#### For Asterisk Provider

```python
from core.audio_pipeline import AudioPipeline, AudioPipelineConfig, AsteriskChunkFormatter

# Create configuration (8kHz for Asterisk)
config = AudioPipelineConfig(
    chunk_duration_ms=20,
    send_interval_ms=17,
    queue_maxsize=20000,
    sample_rate=8000,  # Asterisk uses 8kHz
    bytes_per_sample=2
)

# Create formatter
formatter = AsteriskChunkFormatter()

# Create send callback
async def send_callback(chunk_data: bytes):
    await websocket.send_bytes(chunk_data)

# Create pipeline
pipeline = AudioPipeline(
    call_id="call_123",
    formatter=formatter,
    send_callback=send_callback,
    config=config
)

# Start pipeline
await pipeline.start()

# Send audio
await pipeline.send_audio(audio_bytes, sample_rate=8000)

# Stop pipeline
await pipeline.stop()
```

## Integration

### SAN Integration

The `SANAudioHandler` class in `agents/connection.py` now uses the common pipeline:

- Replaced custom queue logic with `AudioPipeline`
- Uses `SANChunkFormatter` for JSON/base64 formatting
- Maintains ambiance functionality (SAN-specific)

### Asterisk Integration

The `handle_asterisk_websocket` function in `agents/telephony/asterisk_audiosocket/connect.py` now uses the common pipeline:

- Overrides transport's `write_audio_frame` to use `AudioPipeline`
- Uses `AsteriskChunkFormatter` for raw PCM formatting
- Configured for 8kHz sample rate (Asterisk standard)

## Benefits

1. **Code Reusability**: Single implementation for all providers
2. **Consistency**: Same queue management and timing logic across providers
3. **Maintainability**: Bug fixes and optimizations benefit all providers
4. **Extensibility**: Easy to add new providers by creating new formatters
5. **Performance**: Optimized queue processing and timing for concurrent calls

## Configuration

Key configuration parameters:

- `chunk_duration_ms`: Duration of each audio chunk (default: 20ms)
- `send_interval_ms`: Interval between sending chunks (default: 17ms)
- `queue_maxsize`: Maximum queue size (default: 20000 chunks ≈ 400 seconds)
- `sample_rate`: Audio sample rate (16000 for SAN, 8000 for Asterisk)
- `bytes_per_sample`: Bytes per sample (2 for PCM16)

## Future Enhancements

- Add Ozonetel formatter
- Support for variable bitrate audio
- Adaptive queue sizing based on network conditions
- Metrics and monitoring integration

