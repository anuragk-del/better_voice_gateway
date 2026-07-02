"""
Production configuration for telephony bot.
Update these values for your deployment.
"""

# Server Configuration
SERVER_IP = "35.244.39.69"  # Your public server IP
SERVER_PORT = 8000

# SAN Provider Configuration
SAN_API_URL = "https://aidev.tryunleashx.com/api/v1/call-services/trigger-call"
SAN_TOKEN = "eyJhbGciOiJIUzUxMiIsInR5cCI6IkpXVCIsImtpZCI6IjhmYTUxYjNhLTEwNTAtNDJiOS04YWRmLTAzZGIyNmI4MjA2ZCJ9.eyJjYWxsYmFja191cmwiOiJodHRwczovL3RyeXVubGVhc2h4LmNvbS8iLCJzZXJ2aWNlIjoiQWNjb3VudCIsInJlbW90ZV9hZGRyIjoiMTQuMTk1LjE5MS4xMTQiLCJkZXZpY2UiOiJXZWIiLCJkZXZpY2VfdHlwZSI6IldlYiIsInNhbHQiOiI4ZGVhNWE0NS03NGM1LTRhYmMtYjE4OS1lM2Y3ZjU0MjQyMzMiLCJpYXQiOjE3NTc5MTc1NjJ9.zhI5NhNqgSohmx04w1ZYjwLVPIvC3NnmfruRCo9bxN8ZHQlH8qspQRpSiuoV15qdwbn6yzoI-sh3qDerweIibA"

# Telephony Settings
PROVIDER_ID = 3  # SAN provider ID
AGENT_ID = "1008"

# Audio Configuration for Telephony
PHONE_RATE = 16000
CHUNK_MS = 20
FADE_OUT_MS = 150
BYTES_PER_SAMPLE = 2
CHUNK_SIZE = int(PHONE_RATE * CHUNK_MS / 1000 * BYTES_PER_SAMPLE)

# WebSocket Endpoint (automatically generated - NO SSL, IP/host only, no port)
def get_websocket_url():
    return f"ws://{SERVER_IP}/outbound"

# API Endpoints (IP/host only, no port)
def get_trigger_url():
    return f"http://{SERVER_IP}/trigger-call"

def get_health_url():
    return f"http://{SERVER_IP}/health"

def get_calls_url():
    return f"http://{SERVER_IP}/calls"
