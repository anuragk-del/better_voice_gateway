# Complete Deployment Guide - Voice Gateway with Flow Builder

This guide will help you deploy the voice gateway with flow builder to a new server.

## Prerequisites

- **Server**: Ubuntu 20.04+ or similar Linux distribution
- **Python**: 3.10 or 3.11 (3.12 may have compatibility issues)
- **RAM**: Minimum 4GB (8GB+ recommended)
- **Storage**: At least 20GB free space
- **Network**: Public IP address with ports 8000 (and optionally 443) open
- **Root/Sudo access** to the server

## Step 1: Initial Server Setup

### 1.1 Update System
```bash
sudo apt update
sudo apt upgrade -y
```

### 1.2 Install Python and Essential Tools
```bash
sudo apt install -y python3.10 python3.10-venv python3-pip git curl build-essential
sudo apt install -y ffmpeg  # Required for audio processing
```

### 1.3 Create Application User (Optional but Recommended)
```bash
sudo useradd -m -s /bin/bash voicegateway
sudo su - voicegateway
```

## Step 2: Deploy Code

### 2.1 Clone or Upload Code
```bash
# Option A: If using Git
git clone <your-repo-url> voice_gateway
cd voice_gateway

# Option B: If uploading via SCP/SFTP
# Upload the entire voice_gateway directory to /home/voicegateway/voice_gateway
```

### 2.2 Create Virtual Environment
```bash
cd voice_gateway
python3.10 -m venv venv
source venv/bin/activate
```

## Step 3: Install Dependencies

### 3.1 Upgrade pip
```bash
pip install --upgrade pip setuptools wheel
```

### 3.2 Install Python Dependencies
```bash
pip install -r requirements.txt
```

**Note**: This may take 10-15 minutes. If you encounter errors:
- For `torch` installation issues, try: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`
- For `onnxruntime` issues, ensure you have the correct Python version

## Step 4: Configure Environment Variables

### 4.1 Create .env File
```bash
cd /home/voicegateway/voice_gateway
nano agents/.env
```

### 4.2 Add Required Environment Variables

```bash
# ============================================
# SERVER CONFIGURATION
# ============================================
SERVER_IP=YOUR_SERVER_PUBLIC_IP
SERVER_PORT=8000
WEBHOOK_BASE_URL=http://YOUR_SERVER_PUBLIC_IP:8000

# ============================================
# SAN PROVIDER CONFIGURATION (Provider 3 - Default SAN)
# ============================================
SAN_BASE_URL=https://dsanv14.sansoftwares.com
SAN_GENTOKEN_ENDPOINT=/pbxadmin/sanpbxapi/gentoken
SAN_DIALCALL_ENDPOINT=/pbxadmin/sanpbxapi/dialcall
SAN_APP_ID=9
ACCESS_TOKEN=your_san_access_token
ACCESS_KEY=your_san_access_key

# ============================================
# BAJAJ PROVIDER CONFIGURATION (Provider 6 - Optional)
# ============================================
BAJAJ_SAN_BASE_URL=https://call.bajajcapital.com
BAJAJ_SAN_GENTOKEN_ENDPOINT=/pbxadmin/sanpbxapi/gentoken
BAJAJ_SAN_DIALCALL_ENDPOINT=/pbxadmin/sanpbxapi/dialcall
BAJAJ_SAN_DEFAULT_APP_ID=1
BAJAJ_SAN_ACCESS_TOKEN=your_bajaj_access_token
BAJAJ_SAN_ACCESS_KEY=your_bajaj_access_key

# ============================================
# AI SERVICE API KEYS
# ============================================
# OpenAI (for LLM)
OPENAI_API_KEY=your_openai_api_key

# Deepgram (for Speech-to-Text)
DEEPGRAM_API_KEY=your_deepgram_api_key

# ElevenLabs (for Text-to-Speech)
ELEVENLABS_API_KEY=your_elevenlabs_api_key

# ============================================
# OPTIONAL: AWS (if using AWS Bedrock for LLM/Embeddings)
# ============================================
# AWS_REGION=us-east-1
# AWS_ACCESS_KEY_ID=your_aws_access_key
# AWS_SECRET_ACCESS_KEY=your_aws_secret_key

# ============================================
# OPTIONAL: MongoDB (if using for call logs)
# ============================================
# MONGODB_URI=mongodb://localhost:27017/voicegateway

# ============================================
# OPTIONAL: Langfuse (for observability)
# ============================================
# LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
# LANGFUSE_SECRET_KEY=your_langfuse_secret_key
# LANGFUSE_HOST=https://cloud.langfuse.com

# ============================================
# OPTIONAL: S3 (for recording storage)
# ============================================
# AWS_S3_BUCKET=your-bucket-name
# AWS_S3_REGION=us-east-1
```

**Important**: Replace all placeholder values with your actual credentials:
- `YOUR_SERVER_PUBLIC_IP`: Your server's public IP address
- `your_san_access_token` and `your_san_access_key`: Your SAN provider credentials
- API keys for OpenAI, Deepgram, ElevenLabs, etc.

### 4.3 Secure the .env File
```bash
chmod 600 agents/.env
```

## Step 5: Test Installation

### 5.1 Test Python Environment
```bash
cd /home/voicegateway/voice_gateway
source venv/bin/activate
python --version  # Should show Python 3.10 or 3.11
python -c "import fastapi; print('FastAPI installed')"
```

### 5.2 Test Server Startup (Manual)
```bash
cd /home/voicegateway/voice_gateway
source venv/bin/activate
export PYTHONPATH=/home/voicegateway/voice_gateway:$PYTHONPATH
python agents/connection.py
```

Press `Ctrl+C` to stop. If it starts without errors, you're good to go!

## Step 6: Create Systemd Service (Recommended)

### 6.1 Create Service File
```bash
sudo nano /etc/systemd/system/voice-gateway.service
```

### 6.2 Add Service Configuration
```ini
[Unit]
Description=Voice Gateway Service with Flow Builder
After=network.target

[Service]
Type=simple
User=voicegateway
WorkingDirectory=/home/voicegateway/voice_gateway
Environment="PATH=/home/voicegateway/voice_gateway/venv/bin"
Environment="PYTHONPATH=/home/voicegateway/voice_gateway"
ExecStart=/home/voicegateway/voice_gateway/venv/bin/python agents/connection.py
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### 6.3 Enable and Start Service
```bash
sudo systemctl daemon-reload
sudo systemctl enable voice-gateway
sudo systemctl start voice-gateway
```

### 6.4 Check Service Status
```bash
sudo systemctl status voice-gateway
sudo journalctl -u voice-gateway -f  # Follow logs
```

## Step 7: Configure Firewall

### 7.1 Allow Required Ports
```bash
sudo ufw allow 8000/tcp
# If using HTTPS, also allow:
# sudo ufw allow 443/tcp
sudo ufw enable
```

## Step 8: Verify Deployment

### 8.1 Check Health Endpoint
```bash
curl http://YOUR_SERVER_IP:8000/health
```

Expected response:
```json
{"status": "healthy"}
```

### 8.2 Check Server Logs
```bash
sudo journalctl -u voice-gateway -n 50
```

Look for:
- ✅ Server started successfully
- ✅ No import errors
- ✅ SAN credentials loaded (if configured)

## Step 9: Test Flow Builder with SAN Call

### 9.1 Trigger a Test Call
```bash
curl -X POST http://YOUR_SERVER_IP:8000/trigger-call \
  -H "Content-Type: application/json" \
  -d '{
    "to_phone": "YOUR_PHONE_NUMBER",
    "from_phone": "YOUR_CALLER_ID",
    "unique_call_key": "test_flow_001",
    "agent_config": {
      "assistant": {
        "prompt": "You are a helpful banking assistant.",
        "flow": {
          "start_node": "greeting",
          "nodes": {
            "greeting": {
              "prompt": "Greet the user warmly and ask how you can help them today.",
              "next_nodes": ["understand_intent"]
            },
            "understand_intent": {
              "prompt": "Listen carefully to what the user wants.",
              "next_nodes": ["check_balance", "transfer_money", "end"]
            },
            "check_balance": {
              "prompt": "Help the user check their account balance.",
              "next_nodes": ["anything_else", "end"]
            },
            "transfer_money": {
              "prompt": "Guide the user through transferring money.",
              "next_nodes": ["end"]
            },
            "anything_else": {
              "prompt": "Ask if there is anything else you can help with.",
              "next_nodes": ["understand_intent", "end"]
            },
            "end": {
              "prompt": "Thank the user and end the conversation gracefully.",
              "is_terminal": true,
              "next_nodes": []
            }
          }
        }
      }
    }
  }'
```

### 9.2 Monitor Call Logs
```bash
sudo journalctl -u voice-gateway -f | grep -E "FlowBuilder|transition|node"
```

## Step 10: Troubleshooting

### 10.1 Service Won't Start
```bash
# Check logs
sudo journalctl -u voice-gateway -n 100

# Common issues:
# - Missing .env file: Create agents/.env with required variables
# - Python path issues: Verify PYTHONPATH in service file
# - Port already in use: Change SERVER_PORT in .env
```

### 10.2 Import Errors
```bash
# Reinstall dependencies
source venv/bin/activate
pip install -r requirements.txt --force-reinstall
```

### 10.3 SAN Connection Issues
```bash
# Verify SAN credentials in .env
# Test SAN API manually:
curl -X POST https://dsanv14.sansoftwares.com/pbxadmin/sanpbxapi/gentoken \
  -H "Content-Type: application/json" \
  -d '{"access_token": "YOUR_ACCESS_TOKEN", "access_key": "YOUR_ACCESS_KEY"}'
```

### 10.4 Flow Builder Not Working
- Verify `agent_config["assistant"]["flow"]` is included in your trigger-call request
- Check logs for "Flow builder enabled" message
- Ensure `transition_to_node` function is registered (check logs)

## Step 11: Maintenance

### 11.1 Update Code
```bash
cd /home/voicegateway/voice_gateway
git pull  # If using git
# Or upload new files via SCP/SFTP

# Restart service
sudo systemctl restart voice-gateway
```

### 11.2 View Logs
```bash
# Real-time logs
sudo journalctl -u voice-gateway -f

# Last 100 lines
sudo journalctl -u voice-gateway -n 100

# Logs from today
sudo journalctl -u voice-gateway --since today
```

### 11.3 Restart Service
```bash
sudo systemctl restart voice-gateway
```

## Quick Reference

### Service Management
```bash
sudo systemctl start voice-gateway      # Start
sudo systemctl stop voice-gateway       # Stop
sudo systemctl restart voice-gateway    # Restart
sudo systemctl status voice-gateway     # Status
```

### Important Files
- Service config: `/etc/systemd/system/voice-gateway.service`
- Application: `/home/voicegateway/voice_gateway`
- Environment: `/home/voicegateway/voice_gateway/agents/.env`
- Logs: `sudo journalctl -u voice-gateway`

### Key Endpoints
- Health: `http://YOUR_SERVER_IP:8000/health`
- Trigger Call: `http://YOUR_SERVER_IP:8000/trigger-call`
- Active Calls: `http://YOUR_SERVER_IP:8000/calls`
- WebSocket: `ws://YOUR_SERVER_IP:8000/outbound`

## Security Recommendations

1. **Use HTTPS**: Set up nginx reverse proxy with SSL certificates
2. **Firewall**: Only open necessary ports (8000, 443)
3. **.env Security**: Keep `.env` file permissions at 600
4. **API Keys**: Rotate API keys regularly
5. **Updates**: Keep system and dependencies updated

## Support

If you encounter issues:
1. Check service logs: `sudo journalctl -u voice-gateway -n 100`
2. Verify environment variables are set correctly
3. Test health endpoint: `curl http://YOUR_SERVER_IP:8000/health`
4. Verify SAN credentials are correct

---

**Deployment Complete!** Your voice gateway with flow builder is now running on your server. 🎉

