// @ts-nocheck
// Load environment variables from .env file
require("dotenv").config({ path: require("path").join(__dirname, "../../.env") });

const net = require("net");
const WebSocket = require("ws");
const fs = require("fs");
const path = require("path");
const { S3Client, PutObjectCommand } = require("@aws-sdk/client-s3");

const AUDIO_PORT = process.env.AUDIO_PORT || 9019;
const AI_WS_URL  = process.env.AI_WS_URL || "ws://127.0.0.1:8000/asterisk/ws";
const RECORDING_DIR = process.env.RECORDING_DIR || "./recordings";

// AWS S3 configuration
const S3_ACCESS_KEY = process.env.S3_ACCESS_KEY;
const S3_SECRET = process.env.S3_SECRET;
const AWS_REGION = process.env.AWS_REGION || "ap-south-1";
const S3_BUCKET = process.env.S3_BUCKET;
const REC_CLOUDFRONT = process.env.REC_CLOUDFRONT;
const S3_PREFIX = process.env.S3_PREFIX || "recordings/";

const SAMPLE_RATE = 8000;
const FRAME_TIME_MS = 20;
const FRAME_SAMPLES = SAMPLE_RATE * FRAME_TIME_MS / 1000; // 160
const FRAME_SIZE = FRAME_SAMPLES * 2; // 320 bytes PCM16

const MSG_HANGUP = 0x00;
const MSG_UUID   = 0x01;
const MSG_AUDIO  = 0x10;

const SILENCE = Buffer.alloc(FRAME_SIZE, 0);

// Create recordings directory if it doesn't exist
if (!fs.existsSync(RECORDING_DIR)) {
  fs.mkdirSync(RECORDING_DIR, { recursive: true });
  console.log(`📁 Created recordings directory: ${RECORDING_DIR}`);
}

function makeAudioFrame(pcm) {
  const header = Buffer.alloc(3);
  header.writeUInt8(MSG_AUDIO, 0);
  header.writeUInt16BE(pcm.length, 1);
  return Buffer.concat([header, pcm]);
}

// AudioSocket "terminate" frame (type 0x00, zero-length payload).
// Sending this to Asterisk makes the AudioSocket() application return so the
// dialplan continues to Hangup(), terminating the carrier leg. Relying on a
// passive socket.end() (TCP FIN) alone does NOT reliably do this, which is why
// bot-initiated hangups (max-call-duration / user-idle) left the call up until
// the customer hung up. See agents/utils/max_duration_watcher.py and user_idle.py.
function makeHangupFrame() {
  const header = Buffer.alloc(3);
  header.writeUInt8(MSG_HANGUP, 0);
  header.writeUInt16BE(0, 1);
  return header;
}

// Send the AudioSocket terminate frame (best-effort) then close the TCP socket.
// Used whenever the bot side ends the call (websocket close/error).
function hangupAsterisk(socket) {
  try {
    if (socket && !socket.destroyed && socket.writable) {
      socket.write(makeHangupFrame());
    }
  } catch (e) {
    console.warn(`⚠️ Failed to send AudioSocket terminate frame: ${e.message}`);
  }
  try {
    if (socket && !socket.destroyed) socket.end();
  } catch (e) {
    console.warn(`⚠️ Failed to end Asterisk socket: ${e.message}`);
  }
}

function parseFrames(buffer) {
  let offset = 0;
  const frames = [];

  while (buffer.length - offset >= 3) {
    const type = buffer.readUInt8(offset);
    const len  = buffer.readUInt16BE(offset + 1);
    if (buffer.length - offset < 3 + len) break;

    frames.push({
      type,
      payload: buffer.slice(offset + 3, offset + 3 + len)
    });
    offset += 3 + len;
  }

  return { frames, remaining: buffer.slice(offset) };
}

// Create WAV file header for stereo 8kHz 16-bit PCM
function createWavHeader(dataSize, numChannels = 2) {
  const header = Buffer.alloc(44);
  
  // RIFF chunk descriptor
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + dataSize, 4); // File size - 8
  header.write('WAVE', 8);
  
  // fmt sub-chunk
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16); // Subchunk1Size (16 for PCM)
  header.writeUInt16LE(1, 20);  // AudioFormat (1 for PCM)
  header.writeUInt16LE(numChannels, 22);  // NumChannels (2 for stereo)
  header.writeUInt32LE(SAMPLE_RATE, 24); // SampleRate
  header.writeUInt32LE(SAMPLE_RATE * numChannels * 2, 28); // ByteRate
  header.writeUInt16LE(numChannels * 2, 32);  // BlockAlign
  header.writeUInt16LE(16, 34); // BitsPerSample
  
  // data sub-chunk
  header.write('data', 36);
  header.writeUInt32LE(dataSize, 40);
  
  return header;
}

class CallRecorder {
  constructor(callId) {
    this.callId = callId;  // From Asterisk UUI (initial)
    this.sessionId = null; // Set by Python when resolved (e.g. ozonetel_inbound_xxx, Twilio CallSid)
    this.timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    this.idForFile = callId; // Used in filename: session_id when set, else Asterisk UUI
    this.filename = path.join(RECORDING_DIR, `call_${this.timestamp}_${this.idForFile}.wav`);
    this.closed = false;
    
    // Use Maps to store frames at specific positions
    this.callerFrames = new Map();
    this.aiFrames = new Map();
    
    // Track current frame position (timeline)
    this.currentFrameIndex = 0;
    
    // Track the next available position for AI audio to avoid overwrites
    this.nextAIFrameIndex = 0;
    
    console.log(`🎙️  Recording started: ${this.filename}`);
  }

  /** Set session_id from Python (provider-specific: OzonTel generated id, Twilio CallSid, etc.). Used in filename. */
  setSessionId(sessionId) {
    if (sessionId && typeof sessionId === 'string' && sessionId.trim()) {
      this.sessionId = sessionId.trim();
      this.idForFile = this.sessionId;
      this.filename = path.join(RECORDING_DIR, `call_${this.timestamp}_${this.idForFile}.wav`);
      console.log(`📎 Recording session_id set: ${this.sessionId}`);
    }
  }
  
  // Write audio from caller (Asterisk → AI)
  writeCallerAudio(pcmData) {
    if (this.closed) return;
    this.callerFrames.set(this.currentFrameIndex, Buffer.from(pcmData));
    this.currentFrameIndex++;
    
    // Ensure AI index keeps pace with caller timeline
    if (this.nextAIFrameIndex < this.currentFrameIndex) {
      this.nextAIFrameIndex = this.currentFrameIndex;
    }
  }
  
  // Write audio from AI (AI → Asterisk)
  writeAIAudio(pcmData) {
    if (this.closed) return;
    // Write AI audio at the next available position, never overwriting
    this.aiFrames.set(this.nextAIFrameIndex, Buffer.from(pcmData));
    this.nextAIFrameIndex++;
  }
  
  // Finalize recording and write stereo WAV file
  async close() {
    if (this.closed) return;
    this.closed = true;
    
    try {
      const maxFrameIndex = Math.max(
        this.callerFrames.size > 0 ? Math.max(...this.callerFrames.keys()) : 0,
        this.aiFrames.size > 0 ? Math.max(...this.aiFrames.keys()) : 0
      );
      
      console.log(`📊 Recording stats: Caller frames=${this.callerFrames.size}, AI frames=${this.aiFrames.size}, Total frames=${maxFrameIndex + 1}`);
      
      // Interleave stereo samples: [L1, R1, L2, R2, L3, R3, ...]
      // Left channel = Caller, Right channel = AI
      const stereoBuffers = [];
      let totalBytes = 0;
      
      for (let i = 0; i <= maxFrameIndex; i++) {
        // Get frame or silence
        const callerFrame = this.callerFrames.get(i) || SILENCE;
        const aiFrame = this.aiFrames.get(i) || SILENCE;
        
        // Interleave samples (each frame has 160 samples of 2 bytes each)
        const interleavedFrame = Buffer.alloc(FRAME_SIZE * 2); // Double size for stereo
        
        for (let j = 0; j < FRAME_SAMPLES; j++) {
          const sampleOffset = j * 2;
          // Left channel (caller)
          interleavedFrame[j * 4] = callerFrame[sampleOffset];
          interleavedFrame[j * 4 + 1] = callerFrame[sampleOffset + 1];
          // Right channel (AI)
          interleavedFrame[j * 4 + 2] = aiFrame[sampleOffset];
          interleavedFrame[j * 4 + 3] = aiFrame[sampleOffset + 1];
        }
        
        stereoBuffers.push(interleavedFrame);
        totalBytes += interleavedFrame.length;
      }
      
      // Concatenate all stereo frames
      const audioData = Buffer.concat(stereoBuffers);
      
      // Extract separate mono channels: Left (caller/human) and Right (AI/assistant)
      const humanAudio = Buffer.alloc(audioData.length / 2); // Mono = half size
      const assistantAudio = Buffer.alloc(audioData.length / 2);
      
      for (let i = 0; i < audioData.length; i += 4) {
        // Left channel (caller/human) - every 4th byte starting at 0
        humanAudio[i / 2] = audioData[i];
        humanAudio[i / 2 + 1] = audioData[i + 1];
        // Right channel (AI/assistant) - every 4th byte starting at 2
        assistantAudio[i / 2] = audioData[i + 2];
        assistantAudio[i / 2 + 1] = audioData[i + 3];
      }
      
      // Create WAV headers for mono files
      const stereoWavHeader = createWavHeader(audioData.length, 2);
      const monoWavHeader = createWavHeader(humanAudio.length, 1);
      
      // Write stereo WAV file (mixed)
      const wavFile = Buffer.concat([stereoWavHeader, audioData]);
      fs.writeFileSync(this.filename, wavFile);
      
      // Write separate mono WAV files
      const humanFilename = this.filename.replace('.wav', '_human.wav');
      const assistantFilename = this.filename.replace('.wav', '_assistant.wav');
      const humanWavFile = Buffer.concat([monoWavHeader, humanAudio]);
      const assistantWavFile = Buffer.concat([monoWavHeader, assistantAudio]);
      fs.writeFileSync(humanFilename, humanWavFile);
      fs.writeFileSync(assistantFilename, assistantWavFile);
      
      const durationSec = ((maxFrameIndex + 1) * FRAME_TIME_MS / 1000).toFixed(2);
      console.log(`✅ Recording saved: ${this.filename} (${durationSec}s, ${(totalBytes / 1024).toFixed(1)}KB, stereo)`);
      console.log(`✅ Human recording saved: ${humanFilename} (${durationSec}s, ${(humanAudio.length / 1024).toFixed(1)}KB, mono)`);
      console.log(`✅ Assistant recording saved: ${assistantFilename} (${durationSec}s, ${(assistantAudio.length / 1024).toFixed(1)}KB, mono)`);
      
      // Clear buffers to free memory
      this.callerFrames.clear();
      this.aiFrames.clear();
      
      // Upload to S3 if credentials are configured
      await this.uploadToS3(wavFile, humanWavFile, assistantWavFile);
    } catch (err) {
      console.error(`❌ Error saving recording: ${err.message}`);
    }
  }
  
  // Upload recording to AWS S3
  async uploadToS3(wavFile, humanWavFile, assistantWavFile) {
    if (!S3_ACCESS_KEY || !S3_SECRET || !S3_BUCKET) {
      console.log(`💾 S3 credentials not configured - keeping local files`);
      return;
    }
    
    try {
      const s3Client = new S3Client({
        region: AWS_REGION,
        credentials: {
          accessKeyId: S3_ACCESS_KEY,
          secretAccessKey: S3_SECRET,
        },
      });
      
      // Generate S3 keys: prefix + session_id (or Asterisk UUI) - no timestamp for reliable reconstruction
      const baseKey = `${S3_PREFIX}${this.idForFile}`;
      const mixedKey = `${baseKey}.wav`;
      const humanKey = `${baseKey}_human.wav`;
      const assistantKey = `${baseKey}_assistant.wav`;
      
      // Upload all three files to S3
      const uploadPromises = [
        s3Client.send(new PutObjectCommand({
          Bucket: S3_BUCKET,
          Key: mixedKey,
          Body: wavFile,
          ContentType: "audio/wav",
        })),
        s3Client.send(new PutObjectCommand({
          Bucket: S3_BUCKET,
          Key: humanKey,
          Body: humanWavFile,
          ContentType: "audio/wav",
        })),
        s3Client.send(new PutObjectCommand({
          Bucket: S3_BUCKET,
          Key: assistantKey,
          Body: assistantWavFile,
          ContentType: "audio/wav",
        }))
      ];
      
      await Promise.all(uploadPromises);
      
      // Construct URLs
      const baseUrl = REC_CLOUDFRONT 
        ? REC_CLOUDFRONT.replace(/\/$/, '')
        : `https://${S3_BUCKET}.s3.${AWS_REGION}.amazonaws.com`;
      
      const mixedUrl = `${baseUrl}/${mixedKey}`;
      const humanUrl = `${baseUrl}/${humanKey}`;
      const assistantUrl = `${baseUrl}/${assistantKey}`;
      
      console.log(`☁️  Mixed recording uploaded to S3: ${mixedUrl}`);
      console.log(`☁️  Human recording uploaded to S3: ${humanUrl}`);
      console.log(`☁️  Assistant recording uploaded to S3: ${assistantUrl}`);
      
      // Cleanup local files after successful upload
      try {
        fs.unlinkSync(this.filename);
        fs.unlinkSync(this.filename.replace('.wav', '_human.wav'));
        fs.unlinkSync(this.filename.replace('.wav', '_assistant.wav'));
        console.log(`🧹 Deleted local recordings after S3 upload`);
      } catch (err) {
        console.warn(`⚠️  Failed to delete local recordings: ${err.message}`);
      }
    } catch (err) {
      console.error(`❌ Error uploading recordings to S3: ${err.message}`);
      console.log(`💾 Keeping local files`);
    }
  }
}

net.createServer((socket) => {
  console.log("📞 Call connected (AudioSocket)");

  // Enable TCP_NODELAY to prevent Nagle's algorithm from batching small audio frames
  // This ensures each 320-byte audio frame is sent immediately to Asterisk
  socket.setNoDelay(true);

  let running = true;
  let tcpBuffer = Buffer.alloc(0);
  let callUUI = null;
  let ws = null;
  let aiReady = false;
  let waitingForUUI = true;
  let audioFramesQueue = [];
  let recorder = null;
  // Set when the AI signals a call transfer (Ozonetel IVRTransfer). Once a
  // transfer is in flight, the carrier (Ozonetel) owns the call and is bridging
  // it elsewhere. We must NOT send the MSG_HANGUP terminate frame when our
  // websocket closes — doing so drops the just-transferred call. Let the
  // carrier tear the AudioSocket leg down on its own.
  let transferInProgress = false;
  const UUI_WAIT_TIMEOUT = 100;

  // AI → Asterisk playback queue and pacing timer
  // Instead of writing AI audio frames to the TCP socket immediately (which causes
  // burst/silence patterns), we queue them and send at a steady 20ms cadence
  let aiPlaybackQueue = [];
  let playbackTimer = null;

  function startPlaybackTimer() {
    if (playbackTimer) return; // Already running
    playbackTimer = setInterval(() => {
      if (aiPlaybackQueue.length > 0 && running) {
        const pcm = aiPlaybackQueue.shift();
        socket.write(makeAudioFrame(pcm));
      }
    }, FRAME_TIME_MS);
  }

  function stopPlaybackTimer() {
    if (playbackTimer) {
      clearInterval(playbackTimer);
      playbackTimer = null;
    }
  }

  function connectWebSocket() {
    let wsUrl = AI_WS_URL;
    if (callUUI) {
      const separator = AI_WS_URL.includes('?') ? '&' : '?';
      wsUrl = `${AI_WS_URL}${separator}call_session_id=${encodeURIComponent(callUUI)}`;
      console.log(`📞 Connecting websocket with UUI: ${callUUI}`);
    } else {
      console.log(`⚠️ Connecting websocket without UUI - time-based matching will be used (risky for concurrent calls)`);
    }

    // Initialize recorder with call ID
    const recordingId = callUUI || `unknown_${Date.now()}`;
    recorder = new CallRecorder(recordingId);

    ws = new WebSocket(wsUrl, {
      perMessageDeflate: false
    });

    // Disable Nagle on the WS -> Python TCP socket as soon as it's available.
    // Same rationale as the Asterisk-side socket.setNoDelay(true) above:
    // 320-byte audio frames at 20ms cadence are exactly what Nagle batches,
    // which the listener hears as bursts/gaps in the bot's audio.
    // 'upgrade' fires before 'open' and exposes the raw socket for tuning.
    ws.on("upgrade", (res) => {
      try {
        if (res && res.socket && typeof res.socket.setNoDelay === "function") {
          res.socket.setNoDelay(true);
        }
      } catch (e) {
        console.warn(`⚠️ TCP_NODELAY on AI WS not set: ${e.message}`);
      }
    });

    ws.on("open", () => {
      aiReady = true;
      // Belt-and-braces: also try on 'open', in case 'upgrade' didn't surface
      // a settable socket on the ws library version in use.
      try {
        const sock = ws._socket;
        if (sock && typeof sock.setNoDelay === "function") sock.setNoDelay(true);
      } catch (_) { /* non-fatal */ }
      console.log(`🤖 AI WebSocket connected${callUUI ? ` with UUI: ${callUUI}` : ''}`);

      // Pace the initial queue flush: send queued frames in small batches
      // instead of dumping all at once which overwhelms the AI pipeline
      if (audioFramesQueue.length > 0) {
        const queueLen = audioFramesQueue.length;
        console.log(`📤 Draining ${queueLen} queued caller frames to AI (paced)`);
        let idx = 0;
        const drainInterval = setInterval(() => {
          // Send up to 5 frames per tick (1ms interval = ~5ms per batch)
          const batch = Math.min(5, audioFramesQueue.length);
          for (let b = 0; b < batch && audioFramesQueue.length > 0; b++) {
            const frame = audioFramesQueue.shift();
            if (aiReady && ws) {
              ws.send(frame);
              if (recorder) recorder.writeCallerAudio(frame);
            }
            idx++;
          }
          if (audioFramesQueue.length === 0) {
            clearInterval(drainInterval);
            console.log(`📤 Finished draining ${queueLen} queued frames to AI`);
          }
        }, 1);
      }
    });

    /* AI → ASTERISK (paced via playback queue) */
    ws.on("message", (data) => {
      // Control message from Python: session_id for recording filename (OzonTel, Twilio, etc.)
      // Accept both string and Buffer (some WS stacks deliver text as binary)
      let controlStr = null;
      if (typeof data === 'string') {
        controlStr = data;
      } else if (Buffer.isBuffer(data) && data.length < 512 && data[0] === 0x7b) {
        // Short buffer starting with '{' - likely JSON control message
        controlStr = data.toString('utf8');
      }
      if (controlStr) {
        let obj = null;
        try { obj = JSON.parse(controlStr); } catch (e) { /* ignore */ }
        if (obj && obj.type === 'session_id' && obj.session_id && recorder) {
          recorder.setSessionId(obj.session_id);
          return; // Handled control message, don't process as audio
        }
        if (obj && obj.type === 'transfer') {
          // The call is being transferred by the carrier. Suppress the hangup
          // terminate frame on websocket close so we don't drop the bridged call.
          transferInProgress = true;
          console.log(`📞 Transfer signaled by AI — will NOT hang up the Asterisk/Ozonetel leg on close`);
          return; // Handled control message, don't process as audio
        }
        // If it was a string message but not a known control message, don't process as audio
        if (typeof data === 'string') return;
      }
      if (!Buffer.isBuffer(data) || !running) return;

      // Queue AI audio frames for paced playback instead of writing immediately
      for (let i = 0; i < data.length; i += FRAME_SIZE) {
        const frame = data.slice(i, i + FRAME_SIZE);
        const pcm = frame.length === FRAME_SIZE
          ? frame
          : Buffer.concat([frame, SILENCE.slice(frame.length)]);

        // Record AI audio at queue time (maintains timeline alignment)
        if (recorder) recorder.writeAIAudio(pcm);

        aiPlaybackQueue.push(pcm);
      }

      // Ensure playback timer is running
      startPlaybackTimer();
    });

    ws.on("close", async () => {
      running = false;
      stopPlaybackTimer();
      if (transferInProgress) {
        // Carrier is bridging this call elsewhere; sending a terminate frame
        // would drop it. Leave the leg for Ozonetel to tear down.
        console.log(`📞 Transfer in progress — skipping AudioSocket hangup so the bridged call survives`);
      } else {
        // Bot side ended (hangup tool / max-call-duration / user-idle). Explicitly
        // terminate the AudioSocket so Asterisk's dialplan reaches Hangup() and the
        // carrier leg actually drops, instead of lingering until the customer hangs up.
        hangupAsterisk(socket);
      }
      if (recorder) await recorder.close();
    });

    ws.on("error", async () => {
      running = false;
      stopPlaybackTimer();
      if (transferInProgress) {
        console.log(`📞 Transfer in progress — skipping AudioSocket hangup on ws error so the bridged call survives`);
      } else {
        hangupAsterisk(socket);
      }
      if (recorder) await recorder.close();
    });
  }

  /* ASTERISK → AI */
  socket.on("data", (chunk) => {
    tcpBuffer = Buffer.concat([tcpBuffer, chunk]);
    const parsed = parseFrames(tcpBuffer);
    tcpBuffer = parsed.remaining;

    let audioFrameCount = 0;

    for (const frame of parsed.frames) {
      if (frame.type === MSG_UUID && waitingForUUI) {
        try {
          const rawHex = frame.payload.toString('hex');
          console.log(`📞 Raw UUI payload (hex): ${rawHex} (length: ${frame.payload.length} bytes)`);
          
          if (frame.payload.length === 16) {
            const uuidHex = frame.payload.toString('hex');
            const uuidString = `${uuidHex.substring(0, 8)}-${uuidHex.substring(8, 12)}-${uuidHex.substring(12, 16)}-${uuidHex.substring(16, 20)}-${uuidHex.substring(20, 32)}`;
            const uuidHexNoDashes = uuidHex;
            
            console.log(`📞 Detected binary UUID: ${uuidString} (hex: ${uuidHexNoDashes})`);
            callUUI = uuidHexNoDashes;
          } else {
            let rawUUI = null;
            let extractionMethod = '';
            
            try {
              rawUUI = frame.payload.toString('utf8').trim();
              extractionMethod = 'utf8';
            } catch (e) {
              try {
                rawUUI = frame.payload.toString('ascii').trim();
                extractionMethod = 'ascii';
              } catch (e2) {
                try {
                  rawUUI = frame.payload.toString('latin1').trim();
                  extractionMethod = 'latin1';
                } catch (e3) {
                  rawUUI = frame.payload.toString('hex');
                  extractionMethod = 'hex';
                }
              }
            }
            
            callUUI = rawUUI.replace(/[\x00-\x1F\x7F-\x9F]/g, '').trim();
            
            if (!callUUI) {
              console.warn(`⚠️ UUI extracted but empty after sanitization (original length: ${rawUUI.length}, method: ${extractionMethod})`);
              waitingForUUI = false;
              if (!ws) {
                connectWebSocket();
              }
              continue;
            }
            
            console.log(`📞 Extracted UUI as string: ${callUUI} (method: ${extractionMethod})`);
          }
          
          console.log(`📞 Final UUI for matching: ${callUUI}`);
          waitingForUUI = false;
          
          if (!ws) {
            connectWebSocket();
          }
          continue;
        } catch (e) {
          console.error(`❌ Error extracting UUI: ${e}`);
          console.error(`❌ Payload length: ${frame.payload.length}, hex: ${frame.payload.toString('hex')}`);
          waitingForUUI = false;
          if (!ws) {
            connectWebSocket();
          }
        }
      }

      if (frame.type === MSG_HANGUP) {
        running = false;
        stopPlaybackTimer();
        aiPlaybackQueue = [];
        if (ws) ws.close();
        if (recorder) {
          recorder.close().catch(err => {
            console.error(`❌ Error closing recorder: ${err.message}`);
          });
        }
        socket.end();
        return;
      }

      if (frame.type === MSG_AUDIO) {
        audioFrameCount++;
        
        if (waitingForUUI && audioFrameCount >= UUI_WAIT_TIMEOUT) {
          console.log(`⚠️ No UUI received after ${UUI_WAIT_TIMEOUT} audio frames - connecting without UUI`);
          waitingForUUI = false;
          if (!ws) {
            connectWebSocket();
          }
        }
        
        if (aiReady && ws) {
          ws.send(frame.payload);
          // Record caller audio - advances timeline
          if (recorder) recorder.writeCallerAudio(frame.payload);
        } else {
          audioFramesQueue.push(frame.payload);
          if (audioFramesQueue.length > 200 && !ws) {
            console.log(`⚠️ Audio queue too large - connecting websocket immediately`);
            waitingForUUI = false;
            connectWebSocket();
          }
        }
      }
    }
  });

  socket.on("close", async () => {
    running = false;
    stopPlaybackTimer();
    aiPlaybackQueue = [];
    if (ws) ws.close();
    if (recorder) {
      await recorder.close().catch(err => {
        console.error(`❌ Error closing recorder: ${err.message}`);
      });
    }
    console.log("📴 Call closed");
  });

  socket.on("error", async () => {
    running = false;
    stopPlaybackTimer();
    aiPlaybackQueue = [];
    if (ws) ws.close();
    if (recorder) {
      await recorder.close().catch(err => {
        console.error(`❌ Error closing recorder: ${err.message}`);
      });
    }
  });

}).listen(AUDIO_PORT, () => {
  console.log(`🎧 AudioSocket adapter listening on ${AUDIO_PORT}`);
  console.log(`📁 Recordings will be saved to: ${RECORDING_DIR}`);
});