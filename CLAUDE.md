# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A real-time **voice gateway** that runs AI agents over phone calls (outbound and inbound). A call's audio streams over a WebSocket through a STT → LLM → TTS pipeline so the agent can converse in real time. It supports multiple telephony providers and many swappable AI vendors, and can run scripted conversation graphs ("flow builder").

The system is built on **`unleashx/`** — a vendored, Pipecat-style frame-based async pipeline framework (imported as the top-level `unleashx` package). Treat it as a library: `agents/` is the application; `unleashx/` is the engine.

## Architecture (three layers)

1. **`agents/connection.py`** — the main process (`python agents/connection.py`). A FastAPI + uvicorn server (default port **8000**) that owns telephony and transport: HTTP endpoints to trigger calls and receive provider webhooks, WebSocket endpoints that carry call audio, per-provider dial/answer logic, `active_calls` tracking, VAD + DeepFilterNet noise reduction, and the audio send/receive loop. The huge `TelephonyConnection` class lives here. On an answered call it builds an `unleashx` transport and calls `run_bot(...)`.

2. **`agents/agent.py`** — `async run_bot(call_id, custom_transport, enable_interruptions, agent_config, call_info, unique_call_key)` is the pipeline orchestrator. It reads the per-call `agent_config`, instantiates STT/TTS/LLM services via the factories, and assembles the `unleashx` Pipeline. Rough pipeline order (non-speech-to-speech):
   `transport.input → RTVI/interruptions → STT → STT-mute-until-greeting → user context aggregator → KB prefetch → call-start router (IVR/screening) → LLM → gatekeeper → TTS injector → TTS → transport.output`.
   Speech-to-speech models (e.g. Gemini Live) bypass STT/TTS and the LLM handles audio directly.

3. **`unleashx/`** — the framework. Core abstractions: **Frame** (immutable event: audio/text/control), **FrameProcessor** (async transform that pushes frames up/downstream), **Pipeline** (chain of processors), **PipelineRunner/Task** (lifecycle), **Transport** (`unleashx/transports/` — `network/fastapi_websocket.py`, `local/audio.py`), and vendor **Services** under `unleashx/services/` (each of deepgram, openai, anthropic, google, azure, aws, elevenlabs, cartesia, sarvam, soniox, smallest, minimax, grok, cerebras, vllm, assemblyai is a FrameProcessor wrapping a vendor API). Frames flow bidirectionally; SystemFrames (Start/End/Cancel/Interruption) are prioritized over data frames.

### Service selection is config-driven, not hardcoded
The `agent_config` dict (shape `{"assistant": {...}}`) chosen per call decides which vendor is used. Factories resolve provider + API keys (config → env):
`agents/services/stt_service_factory.py`, `tts_service_factory.py`, `llm_service_factory.py`. When adding a vendor, wire it in the factory *and* add the corresponding `unleashx/services/<vendor>/` processor.

### Flow builder
A graph state machine in `agent_config["assistant"]["flow"]` (`{start_node, nodes: {id: {prompt, type, next_nodes, ...}}}`). It is only activated when **`prompt_type == 2` AND a `flow` is present** (see `agents/agent.py:1822`). Logic lives in `agents/processors/flow_builder.py`: it rewrites the LLM prompt per node, and the LLM navigates by calling a registered `transition_to_node()` function. `agents/example_flow_config.json` and `test_call.json` are sample payloads.

### Telephony providers
Each provider has its own package under `agents/telephony/` (`plivo/`, `twilio/`, `ozonetel/`, `vobiz/`, `asterisk_audiosocket/`, plus SAN handled inline in `connection.py`) with `inbound`/`outbound`/`webhook`/`credentials` modules. Provider is selected from the incoming config (`...callData.provider`, default **3 = SAN**). Numeric IDs seen in code: 3=SAN, 6=Bajaj (SAN variant), 8=Ozonetel, 9=Ozonetel CPaaS, 10=Twilio, 12=Vobiz. nginx routes each provider's media-stream/webhook path to the connection containers (see `nginx.prod.conf`). Asterisk uses a separate AudioSocket TCP adapter (Node bridge in `agents/telephony/asterisk_audiosocket/`, container `audiosocket-adapter` on port 9019). The shared audio queue/formatter layer for all providers is `core/audio_pipeline/`.

### Cross-container state
Production runs **multiple `connection` containers** behind nginx, so a call can land on any of them. Shared state is coordinated by **`agent-api`** (`agents/services/agent_config.py`, port **5656**) — a separate FastAPI service exposing `/agent-config` and `/internal/*` endpoints used to store/fetch per-call config and webhook data across containers. `active_calls` cleanup is additionally propagated via **Redis pub/sub** (`agents/utils/active_calls_sync.py`); Redis is best-effort — if it's down, containers fall back to a local sweeper and nothing on the call path breaks.

## Running

Everything is Docker-first. There is no package install / `pyproject.toml`; `PYTHONPATH=/app` (repo root) is what makes both `unleashx` and the `agents/` modules importable. Note `connection.py` does `from agent import run_bot` — it relies on `agents/` being on `sys.path` (Python adds the script dir when you run `python agents/connection.py`).

```bash
# Full production-like stack: nginx + 9 connection containers + agent-api + redis + otel + dashboards
docker compose up -d

# Dev: single connection container
docker compose -f docker-compose.dev.yml up -d

# Bare-metal (see DEPLOYMENT_GUIDE.md): venv on Python 3.10/3.11, then
pip install -r requirements.txt        # heavy: torch, onnxruntime, faiss, transformers
export PYTHONPATH=$(pwd)
python agents/services/agent_config.py # the config/state API (port 5656)
python agents/connection.py            # the call server (port 8000)
```

Logs in production are journald/`docker logs`. Health: `GET /health` on 8000 (connection) and 5656 (agent-api).

### Ports
- **8000** — WebSocket call endpoints (`/outbound` SAN, `/twilio-media-stream`, `/plivo-media-stream`, `/vobiz-media-stream`, `/asterisk/ws`, `/ws` browser test) — load-balanced across connection containers by nginx.
- **80** — HTTP control/webhooks (`/trigger-call`, `/calls`, `/san-status-webhook`, `/ozonetel/webhook`, `/twilio/*`, `/plivo/*`, ...).
- **5656** agent-api · **8080** websocket-front (browser testing) · **8090** metrics-dashboard · **9019** Asterisk AudioSocket · **4317** OTEL collector.

## Testing

There is **no automated test suite / pytest config**. Validation is manual:
- `test_flow_terminal.py` — drives a flow over a local WebSocket using your microphone (PyAudio).
- `frontend/*.html` — browser test clients (served by the `websocket-front` container).
- `DEPLOYMENT_GUIDE.md` §9 has a copy-paste `curl` against `/trigger-call` to place a real test call.
- `agents/scripts/resend_cost_webhooks.py` (also copied at repo root) replays failed cost webhooks from MongoDB records.

## Deploy

Push to `master` triggers `.github/workflows/build-and-push-ecr.yml`: builds the root `Dockerfile`, pushes to ECR (`ap-south-1`), and `kubectl rollout restart` of the `voice-gateway` deployment on EKS (`voice-calling-eks`). There are separate per-service Dockerfiles (`Dockerfile.connection`, `Dockerfile.api`, `Dockerfile.audiosocket`, `Dockerfile.metrics-dashboard`, `Dockerfile.websocket-front`) used by docker-compose; the root `Dockerfile` runs both the API and connection service in one image for k8s.

## Conventions & gotchas

- **`.env` lives at `agents/.env`** (gitignored). All `load_dotenv()` calls and docker `env_file` point there. API keys, provider credentials, MongoDB URI, `WEBHOOK_BASE_URL`, embedding/LLM/STT/TTS provider selection all come from here. `agents/config.py` holds non-secret server defaults — but note it currently also contains a hardcoded `SAN_TOKEN`; prefer env vars and don't add secrets there.
- **Call-scoped logging**: `agents/utils/call_context.py` binds `call_id` into loguru. When tracing a single call, filter logs by its `call_id`.
- **Observability**: `agents/detailed_latency_observer.py` (EOU / LLM TTFT / TTS streaming latencies) and `agents/interruption_recovery_observer.py` (barge-in / failed-STT recovery) are `unleashx` observers attached to the pipeline; metrics flow to `CallLogger` → MongoDB → cost webhooks.
- **Don't block the event loop.** Audio is sent on a strict ~20ms cadence; heavy/sync work (noise reduction, embeddings) must go through the existing worker/queue helpers (`agents/utils/deepfilternet_worker.py`, `core/audio_pipeline/`). The docker logging is configured non-blocking specifically because log floods were causing audio cadence slips.
- `connection.py`, `agent.py`, and `agents/telephony/asterisk_audiosocket/connect.py` are very large (100KB–350KB). Navigate by grepping for endpoint decorators (`@app.`), `def run_bot`, class names, or provider names rather than reading whole files.
