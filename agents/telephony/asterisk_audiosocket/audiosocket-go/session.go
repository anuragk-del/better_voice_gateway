package main

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"log/slog"
	"net"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
)

// session bridges a single Asterisk AudioSocket TCP connection to the Python
// agent WebSocket, in both directions, and drives call recording.
//
// Goroutines per call (each call gets its own, so the server scales across all
// CPU cores instead of a single Node event loop):
//   - readLoop   (the run goroutine): Asterisk TCP -> parse frames -> AI / buffer
//   - wsWriter:   drains wsOut -> WebSocket (gorilla requires a single writer)
//   - wsReader:   WebSocket -> control messages / AI audio -> playback queue
//   - playbackLoop: 20 ms ticker -> one queued AI frame -> Asterisk TCP
//   - ctxWatcher: server-shutdown signal -> graceful teardown
type session struct {
	id      uint64
	conn    *net.TCPConn
	reader  *frameReader
	cfg     *Config
	s3      *s3Uploader
	metrics *metrics
	log     *slog.Logger

	writeMu sync.Mutex // serializes all writes to the Asterisk TCP socket

	stateMu sync.Mutex // guards ws + ticker (set in connect, read in shutdown)
	ws      *websocket.Conn
	ticker  *time.Ticker

	wsOut    chan []byte // caller audio -> AI (single consumer: wsWriter)
	playback chan []byte // AI audio -> Asterisk (single consumer: playbackLoop)

	rec *recorder // set once in connect, before the ws goroutines start

	uui                string
	transferInProgress atomic.Bool // AI signalled a carrier transfer; suppress terminate frame

	quit      chan struct{}
	closeOnce sync.Once
	wg        sync.WaitGroup // tracks wsWriter / wsReader / playbackLoop
}

func newSession(id uint64, conn *net.TCPConn, cfg *Config, s3u *s3Uploader, m *metrics, base *slog.Logger) *session {
	return &session{
		id:       id,
		conn:     conn,
		reader:   newFrameReader(bufio.NewReaderSize(conn, 8*1024)),
		cfg:      cfg,
		s3:       s3u,
		metrics:  m,
		log:      base.With("call_id", id, "remote", conn.RemoteAddr().String()),
		wsOut:    make(chan []byte, cfg.WSOutBuffer),
		playback: make(chan []byte, cfg.PlaybackBuffer),
		quit:     make(chan struct{}),
	}
}

// run owns the call from accept to teardown. It returns only after the call has
// fully closed and its recording has been finalized (so the server's shutdown
// drain can wait on it).
func (s *session) run(ctx context.Context) {
	s.metrics.callStarted()
	defer s.metrics.callEnded()

	_ = s.conn.SetNoDelay(true) // 320-byte frames at 20 ms is exactly what Nagle would batch
	s.log.Info("call connected")

	go s.ctxWatcher(ctx)

	s.readLoop()      // returns when the TCP side ends / hangup / connect fails
	s.shutdown(false) // idempotent; first caller decides whether to send a terminate frame
	s.wg.Wait()       // let the ws goroutines finish

	if s.rec != nil {
		fctx, cancel := context.WithTimeout(context.Background(), s.cfg.RecordingFinalizeTimeout)
		s.rec.close(fctx)
		cancel()
	}
	s.log.Info("call finished")
}

// readLoop decodes Asterisk frames and forwards caller audio to the AI. It is
// the sole owner of the connection-state bookkeeping, so those flags need no
// synchronization.
func (s *session) readLoop() {
	connected := false
	waitingForUUI := true
	audioCount := 0
	pre := make([][]byte, 0, 256) // caller frames buffered until the ws is up

	// tryConnect dials the AI ws (once) and flushes any buffered caller frames.
	tryConnect := func() (ok bool) {
		if connected {
			return true
		}
		if err := s.connect(); err != nil {
			s.log.Error("AI websocket connect failed; ending call", "err", err)
			return false
		}
		connected = true
		if len(pre) > 0 {
			s.log.Info("draining preconnect caller frames", "count", len(pre))
			for _, f := range pre {
				s.sendToAI(f)
			}
			pre = pre[:0]
		}
		return true
	}

	for {
		fr, err := s.reader.readFrame()
		if err != nil {
			// TCP side closed (customer/carrier hangup or network error).
			return
		}

		switch fr.typ {
		case msgUUID:
			if waitingForUUI {
				s.uui = parseUUI(fr.payload, s.log)
				waitingForUUI = false
				s.log.Info("UUI received", "uui", s.uui)
				if !tryConnect() {
					return
				}
			}

		case msgHangup:
			// Asterisk is tearing the call down itself; do not echo a terminate frame.
			s.log.Info("asterisk sent hangup frame")
			return

		case msgAudio:
			audioCount++
			if waitingForUUI && audioCount >= s.cfg.UUIWaitFrames {
				s.log.Warn("no UUI after audio threshold; connecting without it", "frames", audioCount)
				waitingForUUI = false
				if !tryConnect() {
					return
				}
			}
			if connected {
				s.sendToAI(fr.payload)
			} else {
				pre = append(pre, fr.payload)
				if len(pre) > s.cfg.PreconnectQueueLimit {
					s.log.Warn("preconnect audio queue overflow; connecting now", "len", len(pre))
					waitingForUUI = false
					if !tryConnect() {
						return
					}
				}
			}
		}
	}
}

// connect dials the AI WebSocket, creates the recorder, and starts the ws/playback
// goroutines. Called exactly once, from readLoop.
func (s *session) connect() error {
	u := s.cfg.AIWSURL
	if s.uui != "" {
		sep := "?"
		if strings.Contains(u, "?") {
			sep = "&"
		}
		u += sep + "call_session_id=" + url.QueryEscape(s.uui)
	} else {
		s.log.Warn("connecting AI websocket without UUI (time-based matching is risky for concurrent calls)")
	}

	dialer := websocket.Dialer{
		HandshakeTimeout:  s.cfg.WSDialTimeout,
		EnableCompression: false, // perMessageDeflate off, same as the Node adapter
	}
	dialCtx, cancel := context.WithTimeout(context.Background(), s.cfg.WSDialTimeout)
	defer cancel()

	ws, _, err := dialer.DialContext(dialCtx, u, nil)
	if err != nil {
		return err
	}
	// Disable Nagle on the adapter -> Python socket for the same reason as the
	// Asterisk side: steady 20 ms / 320-byte frames must hit the wire immediately.
	if tc, ok := ws.UnderlyingConn().(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}

	rec, recErr := newRecorder(s.cfg, s.id, s.uui, s.s3, s.log)
	if recErr != nil {
		s.log.Error("recorder init failed; continuing without recording", "err", recErr)
		rec = nil
	}
	ticker := time.NewTicker(FrameTimeMs * time.Millisecond)

	s.stateMu.Lock()
	s.ws = ws
	s.ticker = ticker
	s.stateMu.Unlock()
	s.rec = rec // happens-before the goroutines below via the `go` statements

	s.log.Info("AI websocket connected", "uui", s.uui)
	s.wg.Add(3)
	go s.wsWriter(ws)
	go s.wsReader(ws)
	go s.playbackLoop(ticker)
	return nil
}

// sendToAI records the caller frame and enqueues it for the ws writer.
func (s *session) sendToAI(pcm []byte) {
	if s.rec != nil {
		s.rec.writeCaller(pcm)
	}
	select {
	case s.wsOut <- pcm:
	case <-s.quit:
	}
}

// wsWriter is the only goroutine that writes to the WebSocket.
func (s *session) wsWriter(ws *websocket.Conn) {
	defer s.wg.Done()
	for {
		select {
		case <-s.quit:
			return
		case b := <-s.wsOut:
			_ = ws.SetWriteDeadline(time.Now().Add(s.cfg.WSWriteTimeout))
			if err := ws.WriteMessage(websocket.BinaryMessage, b); err != nil {
				s.log.Debug("ws write failed", "err", err)
				s.shutdown(!s.transferInProgress.Load())
				return
			}
		}
	}
}

// wsReader handles messages from the AI side: JSON control messages, and binary
// audio which is split into 20 ms frames, recorded, and queued for paced playback.
func (s *session) wsReader(ws *websocket.Conn) {
	defer s.wg.Done()
	for {
		mt, data, err := ws.ReadMessage()
		if err != nil {
			s.log.Debug("ws read ended", "err", err)
			// A ws close/error is the bot side ending the call: send the terminate
			// frame (unless a transfer is in flight, where the carrier owns teardown).
			s.shutdown(!s.transferInProgress.Load())
			return
		}
		if s.handleControl(mt, data) {
			continue
		}
		if mt != websocket.BinaryMessage {
			continue
		}
		for off := 0; off < len(data); off += FrameSize {
			end := off + FrameSize
			if end > len(data) {
				end = len(data)
			}
			// Copy: gorilla reuses the read buffer on the next ReadMessage, and we
			// retain this slice in both the recorder and the playback channel.
			frame := make([]byte, FrameSize)
			copy(frame, data[off:end])
			if s.rec != nil {
				s.rec.writeAI(frame)
			}
			select {
			case s.playback <- frame:
			case <-s.quit:
				return
			}
		}
	}
}

// handleControl interprets a possible JSON control message from the AI side.
// It returns true when the message was control (and must not be played as audio).
//
// Matches the Node semantics precisely: text frames are always control-or-dropped;
// a binary frame is only inspected when it is short and starts with '{', and an
// unrecognized binary-JSON-ish frame falls through to audio.
func (s *session) handleControl(mt int, data []byte) bool {
	isText := mt == websocket.TextMessage
	var raw []byte
	switch {
	case isText:
		raw = data
	case len(data) > 0 && len(data) < 512 && data[0] == '{':
		raw = data
	default:
		return false
	}

	var msg struct {
		Type      string `json:"type"`
		SessionID string `json:"session_id"`
	}
	if err := json.Unmarshal(raw, &msg); err == nil {
		switch msg.Type {
		case "session_id":
			if msg.SessionID != "" && s.rec != nil {
				s.rec.setSessionID(msg.SessionID)
			}
			return true
		case "transfer":
			// Carrier (e.g. Ozonetel IVRTransfer) is bridging the call elsewhere.
			// Suppress the terminate frame on ws close so we don't drop the bridged
			// leg; let the carrier tear the AudioSocket leg down on its own.
			s.transferInProgress.Store(true)
			s.log.Info("transfer signalled by AI; will not hang up the Asterisk leg on close")
			return true
		}
	}

	// Unknown control: text -> drop; binary-JSON-ish -> treat as audio (fall through).
	return isText
}

// playbackLoop paces AI audio to Asterisk at a steady 20 ms cadence, sending one
// queued frame per tick (and nothing when the queue is empty, leaving natural gaps).
func (s *session) playbackLoop(ticker *time.Ticker) {
	defer s.wg.Done()
	for {
		select {
		case <-s.quit:
			return
		case <-ticker.C:
			select {
			case pcm := <-s.playback:
				if err := s.writeTCP(encodeAudioFrame(pcm)); err != nil {
					s.log.Debug("playback tcp write failed", "err", err)
				}
			default:
				// queue empty this tick
			}
		}
	}
}

// writeTCP serializes all writes to the Asterisk socket (playback audio and the
// terminate frame can race otherwise).
func (s *session) writeTCP(b []byte) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	_ = s.conn.SetWriteDeadline(time.Now().Add(s.cfg.TCPWriteTimeout))
	_, err := s.conn.Write(b)
	return err
}

// ctxWatcher triggers a graceful teardown when the server is shutting down.
func (s *session) ctxWatcher(ctx context.Context) {
	select {
	case <-ctx.Done():
		s.shutdown(!s.transferInProgress.Load())
	case <-s.quit:
	}
}

// shutdown tears the call down exactly once. sendTerminate controls whether we
// emit the AudioSocket terminate frame so Asterisk's dialplan reaches Hangup():
//   - ws close/error or server shutdown (bot/server initiated) => true (unless transfer)
//   - TCP read end or explicit MSG_HANGUP (Asterisk initiated)  => false
//
// The first caller wins, which yields the same effective behavior as the Node
// adapter's first-handler-to-run.
func (s *session) shutdown(sendTerminate bool) {
	s.closeOnce.Do(func() {
		close(s.quit)

		s.stateMu.Lock()
		ws := s.ws
		ticker := s.ticker
		s.stateMu.Unlock()

		if ticker != nil {
			ticker.Stop()
		}
		if sendTerminate {
			// Best-effort; flushed before the FIN because the socket is TCP_NODELAY.
			_ = s.writeTCP(encodeHangupFrame())
		}
		_ = s.conn.Close() // unblocks readLoop's blocking ReadFull
		if ws != nil {
			_ = ws.Close() // unblocks wsReader/wsWriter
		}
		s.log.Info("call closing", "send_terminate", sendTerminate, "transfer", s.transferInProgress.Load())
	})
}

// parseUUI extracts the call identifier from an AudioSocket UUID frame.
//   - 16-byte payload: a binary UUID, returned as 32 lowercase hex chars (no dashes).
//   - otherwise: the payload as a string, trimmed and stripped of control characters.
func parseUUI(payload []byte, log *slog.Logger) string {
	if len(payload) == 16 {
		return hex.EncodeToString(payload)
	}
	s := strings.TrimSpace(string(payload))
	s = strings.Map(func(r rune) rune {
		if r <= 0x1f || (r >= 0x7f && r <= 0x9f) {
			return -1
		}
		return r
	}, s)
	s = strings.TrimSpace(s)
	if s == "" {
		log.Warn("UUI payload empty after sanitization", "len", len(payload))
	}
	return s
}
