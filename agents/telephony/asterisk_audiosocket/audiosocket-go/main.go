// Command audiosocket-adapter bridges the Asterisk AudioSocket TCP protocol to
// the Python voice-agent WebSocket, in both directions, with stereo call
// recording and S3 upload.
//
// It is a drop-in replacement for the original Node implementation
// (../audiosocket_adapter.js). The wire contract on both sides is identical:
//   - Asterisk side: AudioSocket framing on TCP AUDIO_PORT (8 kHz PCM16, 20 ms).
//   - AI side: binary audio over a WebSocket to AI_WS_URL, plus JSON control
//     messages ({"type":"session_id",...} / {"type":"transfer"}).
package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"os"
	"os/signal"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

func main() {
	cfg := loadConfig()
	log := setupLogger(cfg)

	if err := os.MkdirAll(cfg.RecordingDir, 0o755); err != nil {
		log.Error("could not create recording dir", "dir", cfg.RecordingDir, "err", err)
		os.Exit(1)
	}

	// Build a single shared S3 uploader up front. If the bucket is unset, or init
	// fails, recordings simply stay local (same fallback as the Node adapter).
	var s3u *s3Uploader
	if cfg.S3Bucket != "" {
		u, err := newS3Uploader(context.Background(), cfg)
		if err != nil {
			log.Error("S3 init failed; recordings will stay local", "err", err)
		} else {
			s3u = u
			log.Info("S3 uploads enabled", "bucket", cfg.S3Bucket, "region", cfg.AWSRegion)
		}
	} else {
		log.Info("S3 bucket not configured; recordings will stay local")
	}

	m := newMetrics()

	// Signals -> ctx cancellation. Active calls watch ctx and tear down gracefully.
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	healthSrv := startHealthServer(cfg.HealthAddr, m, log)

	ln, err := net.Listen("tcp", fmt.Sprintf(":%d", cfg.AudioPort))
	if err != nil {
		log.Error("failed to listen", "port", cfg.AudioPort, "err", err)
		os.Exit(1)
	}
	log.Info("AudioSocket adapter listening",
		"port", cfg.AudioPort,
		"ai_ws_url", cfg.AIWSURL,
		"recordings", cfg.RecordingDir,
		"max_calls", cfg.MaxCalls,
	)

	var (
		serverWG sync.WaitGroup
		idGen    atomic.Uint64
	)

	go acceptLoop(ctx, ln, cfg, s3u, m, log, &serverWG, &idGen)

	<-ctx.Done()
	log.Info("shutdown signal received; draining active calls", "active", m.activeCount())
	_ = ln.Close() // stop accepting new connections

	// Sessions self-terminate via their ctxWatcher; wait for them (including
	// recording mux + S3 upload) up to the drain budget.
	drained := make(chan struct{})
	go func() {
		serverWG.Wait()
		close(drained)
	}()
	select {
	case <-drained:
		log.Info("all calls drained cleanly")
	case <-time.After(cfg.ShutdownTimeout):
		log.Warn("shutdown timeout reached; exiting with calls still draining",
			"active", m.activeCount(), "timeout", cfg.ShutdownTimeout)
	}

	if healthSrv != nil {
		shutCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		_ = healthSrv.Shutdown(shutCtx)
		cancel()
	}
	log.Info("audiosocket adapter stopped")
}

func acceptLoop(
	ctx context.Context,
	ln net.Listener,
	cfg *Config,
	s3u *s3Uploader,
	m *metrics,
	log *slog.Logger,
	serverWG *sync.WaitGroup,
	idGen *atomic.Uint64,
) {
	for {
		conn, err := ln.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return // listener closed during shutdown
			}
			log.Warn("accept error", "err", err)
			continue
		}

		tcp, ok := conn.(*net.TCPConn)
		if !ok {
			log.Warn("non-TCP connection rejected")
			_ = conn.Close()
			continue
		}

		// Soft concurrency cap to protect memory under overload.
		if cfg.MaxCalls > 0 && m.activeCount() >= int64(cfg.MaxCalls) {
			log.Warn("max concurrent calls reached; rejecting connection", "max", cfg.MaxCalls)
			_ = tcp.Close()
			continue
		}

		id := idGen.Add(1)
		s := newSession(id, tcp, cfg, s3u, m, log)
		serverWG.Add(1)
		go func() {
			defer serverWG.Done()
			s.run(ctx)
		}()
	}
}
