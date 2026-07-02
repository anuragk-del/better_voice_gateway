package main

import "sync/atomic"

// metrics holds lightweight, lock-free counters shared across all calls and
// exposed via the health server.
type metrics struct {
	active atomic.Int64
	total  atomic.Int64
}

func newMetrics() *metrics { return &metrics{} }

func (m *metrics) callStarted() {
	m.active.Add(1)
	m.total.Add(1)
}

func (m *metrics) callEnded() { m.active.Add(-1) }

func (m *metrics) activeCount() int64 { return m.active.Load() }
func (m *metrics) totalCount() int64  { return m.total.Load() }
