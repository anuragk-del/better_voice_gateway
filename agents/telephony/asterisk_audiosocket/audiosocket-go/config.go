package main

import (
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/joho/godotenv"
)

// Config holds all runtime configuration, resolved from environment variables.
// Every value mirrors a knob from the original Node adapter, plus a handful of
// new production-oriented controls (health endpoint, timeouts, buffer sizes,
// concurrency cap).
type Config struct {
	// Core bridge
	AudioPort int    // AUDIO_PORT  (TCP port Asterisk AudioSocket connects to)
	AIWSURL   string // AI_WS_URL   (WebSocket URL of the Python agent)

	// Recording / S3
	RecordingDir  string // RECORDING_DIR
	S3AccessKey   string // S3_ACCESS_KEY
	S3Secret      string // S3_SECRET
	AWSRegion     string // AWS_REGION
	S3Bucket      string // S3_BUCKET (empty => recordings stay local)
	RecCloudfront string // REC_CLOUDFRONT
	S3Prefix      string // S3_PREFIX

	// Observability
	HealthAddr string // HEALTH_ADDR (e.g. ":9020"; empty disables the HTTP server)
	LogLevel   string // LOG_LEVEL  (debug|info|warn|error)
	LogFormat  string // LOG_FORMAT (json|text)

	// Tuning / robustness
	WSDialTimeout            time.Duration // WS_DIAL_TIMEOUT_MS
	WSWriteTimeout           time.Duration // WS_WRITE_TIMEOUT_MS
	TCPWriteTimeout          time.Duration // TCP_WRITE_TIMEOUT_MS
	ShutdownTimeout          time.Duration // SHUTDOWN_TIMEOUT_SEC (drain budget on SIGTERM)
	RecordingFinalizeTimeout time.Duration // RECORDING_FINALIZE_TIMEOUT_SEC (per-call mux+upload budget)
	MaxCalls                 int           // MAX_CALLS (0 = unlimited)
	UUIWaitFrames            int           // UUI_WAIT_FRAMES (connect anyway after N audio frames w/o UUID)
	PreconnectQueueLimit     int           // PRECONNECT_QUEUE_LIMIT (connect anyway once this many caller frames buffer)
	WSOutBuffer              int           // WS_OUT_BUFFER (caller->AI channel depth, in frames)
	PlaybackBuffer           int           // PLAYBACK_BUFFER (AI->Asterisk channel depth, in frames)
}

func loadConfig() *Config {
	loadDotenv()

	return &Config{
		AudioPort: envInt("AUDIO_PORT", 9019),
		AIWSURL:   env("AI_WS_URL", "ws://127.0.0.1:8000/asterisk/ws"),

		RecordingDir:  env("RECORDING_DIR", "./recordings"),
		S3AccessKey:   env("S3_ACCESS_KEY", ""),
		S3Secret:      env("S3_SECRET", ""),
		AWSRegion:     env("AWS_REGION", "ap-south-1"),
		S3Bucket:      env("S3_BUCKET", ""),
		RecCloudfront: env("REC_CLOUDFRONT", ""),
		S3Prefix:      env("S3_PREFIX", "recordings/"),

		HealthAddr: env("HEALTH_ADDR", ":9020"),
		LogLevel:   env("LOG_LEVEL", "info"),
		LogFormat:  env("LOG_FORMAT", "json"),

		WSDialTimeout:            time.Duration(envInt("WS_DIAL_TIMEOUT_MS", 5000)) * time.Millisecond,
		WSWriteTimeout:           time.Duration(envInt("WS_WRITE_TIMEOUT_MS", 5000)) * time.Millisecond,
		TCPWriteTimeout:          time.Duration(envInt("TCP_WRITE_TIMEOUT_MS", 2000)) * time.Millisecond,
		ShutdownTimeout:          time.Duration(envInt("SHUTDOWN_TIMEOUT_SEC", 20)) * time.Second,
		RecordingFinalizeTimeout: time.Duration(envInt("RECORDING_FINALIZE_TIMEOUT_SEC", 30)) * time.Second,
		MaxCalls:                 envInt("MAX_CALLS", 0),
		UUIWaitFrames:            envInt("UUI_WAIT_FRAMES", 100),
		PreconnectQueueLimit:     envInt("PRECONNECT_QUEUE_LIMIT", 200),
		WSOutBuffer:              envInt("WS_OUT_BUFFER", 512),
		PlaybackBuffer:           envInt("PLAYBACK_BUFFER", 8192),
	}
}

// loadDotenv mirrors the Node adapter's `dotenv.config({ path: "../../.env" })`
// but is tolerant: it tries a few likely locations and silently continues when
// none exist (in Docker/compose the environment is injected directly).
func loadDotenv() {
	var candidates []string
	if p := os.Getenv("ENV_FILE"); p != "" {
		candidates = append(candidates, p)
	}
	candidates = append(candidates,
		".env",
		filepath.Join("agents", ".env"),
		filepath.Join("..", "..", ".env"),
		filepath.Join("..", "..", "..", ".env"),
	)
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			_ = godotenv.Load(c)
			return
		}
	}
}

func env(key, def string) string {
	if v, ok := os.LookupEnv(key); ok && strings.TrimSpace(v) != "" {
		return v
	}
	return def
}

func envInt(key string, def int) int {
	if v, ok := os.LookupEnv(key); ok {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return n
		}
	}
	return def
}

func setupLogger(cfg *Config) *slog.Logger {
	var lvl slog.Level
	switch strings.ToLower(cfg.LogLevel) {
	case "debug":
		lvl = slog.LevelDebug
	case "warn", "warning":
		lvl = slog.LevelWarn
	case "error":
		lvl = slog.LevelError
	default:
		lvl = slog.LevelInfo
	}
	opts := &slog.HandlerOptions{Level: lvl}
	var h slog.Handler
	if strings.ToLower(cfg.LogFormat) == "text" {
		h = slog.NewTextHandler(os.Stdout, opts)
	} else {
		h = slog.NewJSONHandler(os.Stdout, opts)
	}
	return slog.New(h)
}
