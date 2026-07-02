# Asterisk AudioSocket Integration

Simple and clean WebSocket integration for Asterisk AudioSocket protocol with dynamic agents.

## Architecture

```
Asterisk → AudioSocket (TCP:9019) → Node.js Adapter → WebSocket → Python Agent
```

## Files

- `connect.py` - FastAPI WebSocket handler that integrates with dynamic agent system
- `audiosocket_adapter.js` - Node.js adapter that bridges AudioSocket TCP protocol to WebSocket

## Setup

### 1. Install Node.js Dependencies

```bash
cd agents/telephony/asterisk_audiosocket
npm install ws
```

### 2. Configure Environment Variables

For the Node.js adapter (`audiosocket_adapter.js`):
- `AUDIO_PORT` - TCP port for AudioSocket (default: 9019)
- `AI_WS_URL` - WebSocket URL to Python agent (default: `ws://localhost:8000/asterisk/ws`)

### 3. Register Routes

In your FastAPI application (e.g., `connection.py`):

```python
from agents.telephony.asterisk_audiosocket import setup_asterisk_routes

# In TelephonyConnection.setup_routes() method:
setup_asterisk_routes(self.app)
```

### 4. Start the AudioSocket Adapter

```bash
node agents/telephony/asterisk_audiosocket/audiosocket_adapter.js
```

### 5. Configure Asterisk

Configure Asterisk to use AudioSocket on port 9019 (or your configured port).

## Usage

### Basic Usage (Default Agent Config)

The WebSocket endpoint accepts connections without any configuration. It will use default settings:

```
ws://localhost:8000/asterisk/ws
```

### With Agent Configuration

To use a pre-configured agent, pass the `agent_config_key` query parameter:

```
ws://localhost:8000/asterisk/ws?agent_config_key=my_agent_key&call_id=unique_call_123
```

The `agent_config_key` should match a key in the `agent_configs` dictionary (from `agents.services.agent_config`).

### Agent Configuration Requirements

For AudioSocket (8kHz), ensure your agent configuration specifies 8kHz sample rates:

```json
{
  "assistant": {
    "stt": {
      "service": "deepgram",
      "sample_rate": 8000
    },
    "tts": {
      "service": "elevenlabs",
      "sample_rate": 8000,
      "output_format": "pcm_8000"
    }
  }
}
```

## Audio Specifications

- **Sample Rate**: 8kHz (Asterisk standard)
- **Format**: PCM16 (16-bit signed integers)
- **Channels**: Mono (1 channel)
- **Frame Size**: 320 bytes (20ms @ 8kHz)
- **Protocol**: AudioSocket TCP protocol

## Concurrency

This implementation supports 100+ concurrent calls. FastAPI handles WebSocket connections efficiently, and each call runs in its own async task.

## Differences from SAN Integration

This AudioSocket integration is simpler and more straightforward than the SAN integration:

1. **No complex audio queue management** - Direct passthrough
2. **8kHz audio** - Standard Asterisk rate (vs 16kHz for SAN)
3. **No text messages** - Pure audio streaming
4. **Simple query params** - Optional agent config key

## Troubleshooting

### Audio Quality Issues

- Ensure STT/TTS services are configured for 8kHz
- Check that AudioSocket adapter is sending correct frame sizes (320 bytes)
- Verify no sample rate conversion issues

### Connection Issues

- Verify AudioSocket adapter is running and listening on correct port
- Check WebSocket URL in adapter configuration
- Ensure FastAPI server is accessible from adapter

### Agent Configuration Not Found

- Verify `agent_config_key` exists in `agent_configs` dictionary
- Check that agent config has proper structure with `assistant.stt` and `assistant.tts` sections

