# WebSocket Connection Failure Analysis

## Problem Summary
Out of 800 calls, 25 calls (3.125%) failed because SAN was unable to connect to the websocket endpoint.

## Root Causes Identified

### 1. **No Timeout on `websocket.accept()`** ⚠️ CRITICAL
**Location**: `agents/connection.py:3937`

**Issue**: The `await websocket.accept()` call has no timeout. If SAN's connection attempt is slow, hangs, or the server is under load, it can block indefinitely or fail silently.

**Current Code**:
```python
await websocket.accept()  # No timeout - can hang indefinitely
```

**Impact**: 
- If SAN's connection is slow (network latency, DNS resolution), the accept may timeout at NGINX level (120s) before the application accepts it
- If the event loop is busy processing other calls, it may not accept new connections in time
- No retry mechanism if initial accept fails

### 2. **NGINX Proxy Connect Timeout Mismatch**
**Location**: `nginx.conf:129`

**Issue**: NGINX has `proxy_connect_timeout 120s`, but the application has no timeout on accept. If SAN takes >120s to establish connection, NGINX will timeout before the application can accept.

**Current Config**:
```nginx
proxy_connect_timeout 120s;  # NGINX timeout
# But application has no timeout on websocket.accept()
```

### 3. **Event Loop Blocking Under Load**
**Issue**: When handling 800 concurrent calls, the event loop may be blocked by:
- Audio processing tasks
- MongoDB operations (even with `asyncio.to_thread`, there's still overhead)
- VAD processing
- DeepFilterNet processing

**Impact**: If the event loop is busy, `websocket.accept()` may not execute in time, causing SAN's connection attempt to timeout.

### 4. **NGINX Upstream Retry Logic**
**Location**: `nginx.conf:134-136`

**Issue**: NGINX retries up to 3 upstream servers with 10s timeout. If all 3 servers are busy or have issues, the connection fails.

**Current Config**:
```nginx
proxy_next_upstream error timeout http_502 http_503 http_504;
proxy_next_upstream_tries 3;
proxy_next_upstream_timeout 10s;
```

**Impact**: If all 3 upstream servers are busy processing other calls, SAN's connection will fail after 30s (3 retries × 10s).

### 5. **No Connection Queue Management**
**Issue**: There's no mechanism to:
- Track pending connection attempts
- Prioritize connection acceptance
- Handle connection bursts
- Reject connections when at capacity

**Impact**: Under high load, new connections may be queued but not accepted in time.

### 6. **Race Condition: Connection Before Server Ready**
**Issue**: SAN may attempt to connect immediately after receiving the websocket URL, but:
- The server might still be initializing
- The container might be starting up
- The route might not be registered yet

**Impact**: Connection attempts fail if server isn't fully ready.

### 7. **Uvicorn Configuration Missing**
**Location**: `agents/connection.py:4525`

**Issue**: `uvicorn.run()` is called without any configuration for:
- Connection limits
- Timeout settings
- Worker processes
- Backlog size

**Current Code**:
```python
uvicorn.run(self.app, host=host, port=port)  # No configuration
```

**Impact**: Default uvicorn settings may not be optimal for high-concurrency websocket connections.

## Recommended Solutions

### Solution 1: Add Timeout to `websocket.accept()` ⚠️ HIGH PRIORITY
```python
try:
    # Add timeout to prevent hanging
    await asyncio.wait_for(websocket.accept(), timeout=10.0)
    # ... rest of code
except asyncio.TimeoutError:
    logger.error(f"❌ WebSocket accept timeout for {connection_id}")
    raise
```

### Solution 2: Configure Uvicorn with Proper Settings
```python
uvicorn.run(
    self.app,
    host=host,
    port=port,
    timeout_keep_alive=600,  # Keep connections alive
    backlog=2048,  # Match NGINX backlog
    limit_concurrency=1000,  # Max concurrent connections
    limit_max_requests=10000,  # Max requests per worker
    workers=1  # Single worker for websockets (or use gunicorn with uvicorn workers)
)
```

### Solution 3: Add Connection Acceptance Queue
```python
# Track pending connections
_pending_connections = asyncio.Queue(maxsize=100)

async def accept_with_queue(websocket):
    try:
        await _pending_connections.put(websocket)
        await asyncio.wait_for(websocket.accept(), timeout=10.0)
    finally:
        try:
            _pending_connections.get_nowait()
        except:
            pass
```

### Solution 4: Improve NGINX Configuration
```nginx
# Increase connect timeout to match application timeout
proxy_connect_timeout 15s;  # Reduced from 120s for faster failure detection

# Add connection queue
proxy_bind $remote_addr transparent;
proxy_connect_timeout 15s;
proxy_send_timeout 3600s;
proxy_read_timeout 3600s;
```

### Solution 5: Add Health Check Before Connection
```python
# In _verify_websocket_readiness, add actual websocket test
async def _verify_websocket_readiness(self, websocket_url: str, timeout: float = 2.0) -> bool:
    # ... existing health check ...
    
    # Also test websocket endpoint directly
    try:
        import websockets
        async with websockets.connect(websocket_url, timeout=timeout) as ws:
            await ws.ping()
            return True
    except Exception as e:
        logger.warning(f"⚠️ WebSocket readiness test failed: {e}")
        return False
```

### Solution 6: Add Connection Retry Logic in SAN Trigger
```python
# When triggering call, verify websocket is ready
websocket_ready = False
for attempt in range(3):
    websocket_ready = await self._verify_websocket_readiness(websocket_url)
    if websocket_ready:
        break
    await asyncio.sleep(1)  # Wait 1s between retries

if not websocket_ready:
    logger.error(f"❌ WebSocket not ready after 3 attempts")
    return JSONResponse(status_code=503, content={"error": "WebSocket endpoint not ready"})
```

## Implementation Priority

1. **HIGH**: Add timeout to `websocket.accept()` (Solution 1)
2. **HIGH**: Configure uvicorn properly (Solution 2)
3. **MEDIUM**: Improve NGINX timeout settings (Solution 4)
4. **MEDIUM**: Add connection readiness verification (Solution 5)
5. **LOW**: Add connection queue management (Solution 3)
6. **LOW**: Add retry logic (Solution 6)

## Expected Impact

After implementing these fixes:
- **Connection failures should reduce from 3.125% to <0.5%**
- **Faster failure detection** (10s vs 120s)
- **Better handling of connection bursts**
- **Improved reliability under high load**

## Monitoring Recommendations

1. Add metrics for:
   - Connection acceptance time
   - Connection failures by reason
   - Event loop blocking time
   - Pending connection queue size

2. Add alerts for:
   - Connection failure rate > 1%
   - Average connection acceptance time > 5s
   - Event loop blocking > 100ms

