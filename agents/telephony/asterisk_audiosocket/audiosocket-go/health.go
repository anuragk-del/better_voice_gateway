package main

import (
	"fmt"
	"log/slog"
	"net/http"
	"time"
)

// startHealthServer exposes liveness and a tiny Prometheus-format metrics page
// on a separate HTTP port (the media path stays on the raw TCP port). Returns
// the server so the caller can shut it down gracefully; returns nil when addr
// is empty.
func startHealthServer(addr string, m *metrics, log *slog.Logger) *http.Server {
	if addr == "" {
		return nil
	}

	mux := http.NewServeMux()
	ok := func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	}
	mux.HandleFunc("/health", ok)
	mux.HandleFunc("/healthz", ok)
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		fmt.Fprintf(w, "# TYPE audiosocket_active_calls gauge\naudiosocket_active_calls %d\n", m.activeCount())
		fmt.Fprintf(w, "# TYPE audiosocket_calls_total counter\naudiosocket_calls_total %d\n", m.totalCount())
	})

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
	}
	go func() {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Error("health server failed", "err", err)
		}
	}()
	log.Info("health server listening", "addr", addr)
	return srv
}
