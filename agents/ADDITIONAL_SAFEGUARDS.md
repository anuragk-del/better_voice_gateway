# Additional Safeguards for 100% Transcript Reliability

## Current Protection: ~99% (3 layers of retry + final safeguard)
## Remaining Risk: ~1% (upstream failures, task crashes)

## Recommended Additional Safeguards:

### 1. Monitor Transcript Capture Task Health
**Location**: `agents/agent.py` line 413-459

**Add Health Check**:
```python
async def capture_transcript_updates():
    try:
        current_length = len(context.messages) if hasattr(context, 'messages') else 0
        logger.info(f"📝 Starting transcript capture for context with {current_length} initial messages")
        
        # ADD: Health check counter
        health_check_counter = 0
        last_activity_time = datetime.now(timezone.utc)
        
        while True:
            try:
                health_check_counter += 1
                
                # ADD: Log health every 10 iterations
                if health_check_counter % 10 == 0:
                    logger.debug(f"📝 Transcript capture task health check #{health_check_counter}, last_activity: {last_activity_time}")
                
                if len(context.messages) > current_length:
                    # Process new messages...
                    last_activity_time = datetime.now(timezone.utc)  # UPDATE
                
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"❌ Error in transcript capture loop iteration {health_check_counter}: {e}")
                # CONTINUE instead of crashing
                await asyncio.sleep(1)
    except Exception as e:
        logger.critical(f"❌ CRITICAL: Transcript capture task crashed: {e}")
        # ALERT: This should trigger monitoring alert
```

### 2. Add STT Failure Detection
**Location**: During audio processing

**Monitor STT Response Times**:
```python
# In STT service
async def transcribe(audio):
    start_time = time.time()
    try:
        result = await stt_service.transcribe(audio)
        latency = time.time() - start_time
        
        # ADD: Alert if STT too slow or failing
        if latency > 2.0:
            logger.warning(f"⚠️ STT slow response: {latency:.2f}s")
        
        if not result or not result.text:
            logger.error(f"❌ STT returned empty result")
            # INCREMENT failure counter
        
        return result
    except Exception as e:
        logger.error(f"❌ STT service failed: {e}")
        # INCREMENT failure counter
        return None
```

### 3. Add Transcript Validation Before Send
**Location**: `agents/services/call_logger.py` in `_prepare_webhook_payload()`

**Validate Transcript Matches Duration**:
```python
def _prepare_webhook_payload(self):
    # ... existing code ...
    
    # ADD: Validate transcript for answered calls
    if is_answered_call and duration > 10:
        transcript_count = len(self.transcript) if self.transcript else 0
        
        # Expected: At least 1 transcript entry per 10 seconds of call
        expected_min_entries = max(1, duration // 10)
        
        if transcript_count < expected_min_entries:
            logger.error(
                f"❌ TRANSCRIPT VALIDATION FAILED: "
                f"Call {self.call_id} lasted {duration}s but only has {transcript_count} transcript entries. "
                f"Expected at least {expected_min_entries} entries. "
                f"This indicates STT or capture issues."
            )
            # COULD: Trigger retry or alert
```

### 4. Implement Transcript Recovery Job
**New Background Job**: Runs periodically to fix missing transcripts

```python
async def transcript_recovery_job():
    """Background job to find and fix calls with missing transcripts"""
    
    while True:
        try:
            # Find answered calls from last hour with empty transcript
            from datetime import datetime, timedelta, timezone
            from agents.services.call_details import call_details_service
            
            one_hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
            
            # Query MongoDB for problematic calls
            calls = call_details_service.calls_collection.find({
                "timestamp": {"$gte": one_hour_ago},
                "call_status": {"$in": ["user-ended", "system-ended", "agent-ended"]},
                "duration": {"$gt": 10},  # Calls longer than 10s
                "$or": [
                    {"transcript": {"$size": 0}},  # Empty array
                    {"transcript": {"$exists": False}},  # Missing field
                    {"transcript": None}  # Null value
                ]
            })
            
            for call in calls:
                call_id = call.get("call_id")
                session_id = call.get("session_id")
                duration = call.get("duration")
                
                logger.warning(
                    f"🔄 RECOVERY: Found call {call_id} (session: {session_id}) "
                    f"with {duration}s duration but missing transcript. Attempting recovery..."
                )
                
                # TRY: Reconstruct transcript from other sources
                # - Check if chat field has data (can convert back to transcript)
                # - Check if conversation field has data (can parse)
                # - Check recording and re-transcribe (expensive but possible)
                
                chat = call.get("chat")
                if chat and isinstance(chat, list) and len(chat) > 0:
                    # Reconstruct transcript from chat
                    transcript = []
                    for entry in chat:
                        transcript.append({
                            "timestamp": entry.get("timestamp"),
                            "speaker": entry.get("speaker"),
                            "text": entry.get("text")
                        })
                    
                    # Update MongoDB
                    await store_complete_transcript(call_id, transcript)
                    logger.info(f"✅ RECOVERY: Restored {len(transcript)} transcript entries for {call_id} from chat")
                    
                    # Resend webhook with corrected transcript
                    # ...
            
            # Run every 5 minutes
            await asyncio.sleep(300)
            
        except Exception as e:
            logger.error(f"❌ Error in transcript recovery job: {e}")
            await asyncio.sleep(60)
```

### 5. Add Rate Limiting for Bulk Calls
**Location**: Call initiation endpoint

```python
from asyncio import Semaphore

# Limit concurrent MongoDB writes
transcript_write_semaphore = Semaphore(50)  # Max 50 concurrent writes

async def store_complete_transcript_with_limit(call_id, transcript, chat, chars_used):
    """Store transcript with rate limiting"""
    async with transcript_write_semaphore:
        return await store_complete_transcript(call_id, transcript, chat, chars_used)
```

### 6. Add MongoDB Connection Pooling
**Location**: MongoDB connection setup

```python
# In call_details.py
client = MongoClient(
    mongo_uri,
    maxPoolSize=100,  # Increase pool size for bulk calls
    minPoolSize=10,
    maxIdleTimeMS=30000,
    serverSelectionTimeoutMS=5000,
    socketTimeoutMS=10000,
    # Add retry writes for reliability
    retryWrites=True,
    retryReads=True
)
```

## Priority Implementation Order:

1. **HIGH PRIORITY** (Do First):
   - ✅ Transcript Capture Task Health Check
   - ✅ STT Failure Detection
   - ✅ Transcript Validation Before Send

2. **MEDIUM PRIORITY** (Do Soon):
   - ⚠️ Rate Limiting for Bulk Calls
   - ⚠️ MongoDB Connection Pooling

3. **LOW PRIORITY** (Nice to Have):
   - 📋 Transcript Recovery Job (runs periodically)
   - 📋 Automated alerts for failure patterns

## Monitoring Dashboard Recommendations:

Track these metrics:
- `transcript_capture_task_failures` - Count of task crashes
- `stt_failure_rate` - Percentage of STT failures
- `transcript_missing_rate` - Percentage of answered calls without transcript
- `transcript_recovery_success_rate` - Percentage of recoveries successful
- `mongodb_write_latency` - Time to store transcript

## Alert Thresholds:

- Alert if `transcript_missing_rate > 1%` in last hour
- Critical if `transcript_missing_rate > 5%` in last hour
- Alert if `stt_failure_rate > 10%` in last 10 minutes
- Alert if `mongodb_write_latency > 2s` average

