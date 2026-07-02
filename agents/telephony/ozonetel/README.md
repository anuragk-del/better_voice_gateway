# Ozonetel Telephony Integration

Integration for triggering outbound calls via Ozonetel API. When provider is 8, calls are triggered through Ozonetel, which then connects to Asterisk when the user answers.

## Architecture

```
Trigger Call → Ozonetel API → Ozonetel calls user → User answers → 
Ozonetel connects to Asterisk → Asterisk connects to AudioSocket adapter → Python Agent
```

## Configuration

Set the following environment variables:

- `OZONETEL_API_KEY` - Your Ozonetel API key (required)
- `OZONETEL_API_URL` - Ozonetel API endpoint (default: `https://in1-ccaas-api.ozonetel.com/ca_apis/AddCampaignData`)
- `OZONETEL_CAMPAIGN_NAME` - Campaign name for outbound calls (default: `Voicebot_outbound`)
- `OZONETEL_USER_NAME` - Username for Ozonetel API (default: `unleashx`)

## Usage

### Automatic Integration (Recommended)

When `provider: 8` is set in the agent configuration's `callData`, the `/trigger-call` endpoint automatically routes to Ozonetel:

```json
{
  "full_agent_config": {
    "callData": {
      "provider": 8,
      "to_phone": "917860722131",
      "phone_number": "917860722131"
    }
  }
}
```

### Direct API Call

You can also call the Ozonetel endpoint directly:

```bash
curl -X POST http://localhost:8000/ozonetel/trigger-call \
  -H "Content-Type: application/json" \
  -d '{
    "phone_number": "917860722131",
    "full_agent_config": { ... }
  }'
```

## Call Flow

1. **Trigger**: Call is triggered via `/trigger-call` endpoint with `provider: 8`
2. **Ozonetel API**: System calls Ozonetel `AddCampaignData` API
3. **Ozonetel calls user**: Ozonetel initiates call to the phone number
4. **User answers**: When user picks up, Ozonetel connects to your Asterisk server
5. **Asterisk → AudioSocket**: Asterisk connects to AudioSocket adapter (port 9019)
6. **AudioSocket → Agent**: AudioSocket adapter connects to `/asterisk/ws` WebSocket endpoint
7. **Agent handles call**: Dynamic agent processes the call with full functionality

## Phone Number Extraction

The phone number is extracted in the following order:

1. Direct `phone_number` in request
2. `full_agent_config.callData.to_phone`
3. `full_agent_config.callData.phone_number`
4. `agent_config.callData.to_phone`
5. `agent_config.callData.phone_number`
6. Request `to_phone` field (for provider 8 handler)

## Integration with Connection.py

The integration is automatically handled in `connection.py`'s `/trigger-call` endpoint:

```python
# Provider 8 is automatically detected and routed to Ozonetel
if provider == 8:
    from agents.telephony.ozonetel.connect import handle_provider_8_call
    result = await handle_provider_8_call(request_data)
    # ... handle result
```

## Multiple Concurrent Calls

The integration supports multiple concurrent calls:

- Each call trigger is independent
- Uses shared HTTP client pool for API calls
- Ozonetel handles call routing
- Asterisk/AudioSocket adapter handles concurrent WebSocket connections

## Error Handling

- **Missing API Key**: Returns error if `OZONETEL_API_KEY` is not set
- **Missing Phone Number**: Returns 400 error if phone number cannot be extracted
- **API Errors**: Logs and returns Ozonetel API error responses
- **Network Errors**: Handles timeouts and connection errors gracefully

## Notes

- Ozonetel calls connect through Asterisk, so ensure Asterisk is properly configured
- The AudioSocket adapter must be running and accessible from Asterisk
- Phone numbers should include country code (e.g., "917860722131" for India)
- Campaign name must be configured in Ozonetel before use

