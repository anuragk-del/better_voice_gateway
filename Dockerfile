# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install langfuse==2.60.2

# Copy the entire application
COPY . .

# Set Python path to include the unleashx directory
ENV PYTHONPATH=/app:$PYTHONPATH

# Expose API and Agent service ports
EXPOSE 5656 8000

# Create a startup script that runs both services
RUN cat <<'EOF' > /app/start.sh
#!/bin/bash
set -e

echo "================================="
echo "Starting UnleashX Services..."
echo "================================="

echo "EMBEDDING_PROVIDER: ${EMBEDDING_PROVIDER:-<unset>}"
echo "EMBEDDING_MODEL_NAME: ${EMBEDDING_MODEL_NAME:-<unset>}"

python - <<'PY'
import sys
from agents.utils.embedding_factory import warmup_embedding_backend, EmbeddingSettings

settings = EmbeddingSettings()
provider = (settings.embedding_provider or "aws").lower()
model_name = settings.embedding_model_name or "(default)"

print(f"[Warmup] Resolved embedding provider: {provider}")
print(f"[Warmup] Resolved embedding model: {model_name}")

try:
    warmup_embedding_backend()
    print("[Warmup] Embedding backend ready.")
except Exception as exc:  # noqa: BLE001
    print(f"[Warmup] Failed to warm embedding backend: {exc}")
    sys.exit(1)
PY

echo "Starting Agent Configuration & Call Log API on port 5656..."
python agents/services/agent_config.py &
API_PID=$!
echo "Combined API started with PID: $API_PID"

sleep 2

echo "Starting Agent Connection Service on port 8000..."
python agents/connection.py

# Cleanup: kill background API process when main service exits
kill $API_PID 2>/dev/null || true
EOF
RUN chmod +x /app/start.sh

# Run the startup script
CMD ["/app/start.sh"]
