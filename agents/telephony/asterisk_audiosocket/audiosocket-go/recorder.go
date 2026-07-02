package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// recorder captures both legs of a call and, on close, writes a stereo WAV
// (left = caller/human, right = AI/assistant) plus two mono WAVs, then uploads
// them to S3.
//
// Memory model — the key difference from the Node implementation, which held
// every frame of both legs in in-RAM Maps until the call ended (tens of MB per
// long call, multiplied by concurrency). Here each leg is streamed to a temp
// PCM file using positioned writes (WriteAt at frameIndex*FrameSize). Gaps in
// the timeline read back as zero bytes (silence) thanks to POSIX sparse-file
// semantics, so memory stays O(1) per call regardless of duration. At close the
// two temp files are muxed in a single streaming pass.
//
// Timeline alignment matches the original exactly:
//   - each caller frame advances the shared timeline (callerIdx++),
//   - AI frames are placed at nextAIIdx, which is pulled forward to the caller
//     timeline whenever it falls behind (so the bot's audio lands roughly where
//     it was produced relative to the caller).
type recorder struct {
	mu sync.Mutex

	dir       string
	tsLabel   string // timestamp embedded in local filenames
	uui       string // initial Asterisk UUI
	idForFile string // session_id once resolved, else the UUI; used in filenames + S3 keys

	callerPCM  *os.File
	aiPCM      *os.File
	callerPath string
	aiPath     string

	callerIdx int64 // next caller frame position (also the live timeline head)
	aiIdx     int64 // next AI frame position
	closed    bool

	s3  *s3Uploader // nil => keep recordings local
	log *slog.Logger
}

func newRecorder(cfg *Config, sessionID uint64, uui string, s3u *s3Uploader, log *slog.Logger) (*recorder, error) {
	idForFile := uui
	if idForFile == "" {
		idForFile = fmt.Sprintf("unknown_%d", time.Now().UnixMilli())
	}
	tsLabel := strings.NewReplacer(":", "-", ".", "-").
		Replace(time.Now().UTC().Format("2006-01-02T15:04:05.000Z"))

	callerPath := filepath.Join(cfg.RecordingDir, fmt.Sprintf(".tmp_rec_%d_caller.pcm", sessionID))
	aiPath := filepath.Join(cfg.RecordingDir, fmt.Sprintf(".tmp_rec_%d_ai.pcm", sessionID))

	cf, err := os.OpenFile(callerPath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return nil, fmt.Errorf("open caller temp: %w", err)
	}
	af, err := os.OpenFile(aiPath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		cf.Close()
		os.Remove(callerPath)
		return nil, fmt.Errorf("open ai temp: %w", err)
	}

	log.Info("recording started", "id", idForFile, "caller_tmp", callerPath)
	return &recorder{
		dir:        cfg.RecordingDir,
		tsLabel:    tsLabel,
		uui:        uui,
		idForFile:  idForFile,
		callerPCM:  cf,
		aiPCM:      af,
		callerPath: callerPath,
		aiPath:     aiPath,
		s3:         s3u,
		log:        log,
	}, nil
}

// setSessionID adopts a provider-specific id (Ozonetel generated id, Twilio
// CallSid, ...) supplied by the Python side, used for stable filenames / S3 keys.
func (r *recorder) setSessionID(id string) {
	id = strings.TrimSpace(id)
	if id == "" {
		return
	}
	r.mu.Lock()
	r.idForFile = id
	r.mu.Unlock()
	r.log.Info("recording session_id set", "session_id", id)
}

// writeCaller records one caller (Asterisk -> AI) frame and advances the timeline.
func (r *recorder) writeCaller(pcm []byte) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	if _, err := r.callerPCM.WriteAt(normalizeFrame(pcm), r.callerIdx*FrameSize); err != nil {
		r.log.Debug("recorder caller write failed", "err", err)
		return
	}
	r.callerIdx++
	if r.aiIdx < r.callerIdx {
		r.aiIdx = r.callerIdx
	}
}

// writeAI records one AI (AI -> Asterisk) frame at the next AI position.
func (r *recorder) writeAI(pcm []byte) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	if _, err := r.aiPCM.WriteAt(normalizeFrame(pcm), r.aiIdx*FrameSize); err != nil {
		r.log.Debug("recorder ai write failed", "err", err)
		return
	}
	r.aiIdx++
}

// close finalizes the recording: mux temp PCM -> WAV files, upload to S3, clean
// up. Safe to call once; subsequent calls are no-ops. Long-running work (mux +
// upload) happens outside the lock.
func (r *recorder) close(ctx context.Context) {
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return
	}
	r.closed = true
	callerIdx, aiIdx := r.callerIdx, r.aiIdx
	idForFile := r.idForFile
	tsLabel := r.tsLabel
	callerF, aiF := r.callerPCM, r.aiPCM
	r.mu.Unlock()

	// Always clean up the temp PCM files and fds.
	defer func() {
		if callerF != nil {
			callerF.Close()
		}
		if aiF != nil {
			aiF.Close()
		}
		os.Remove(r.callerPath)
		os.Remove(r.aiPath)
	}()

	total := callerIdx
	if aiIdx > total {
		total = aiIdx
	}
	if total <= 0 {
		r.log.Info("recording empty; nothing to save")
		return
	}

	stereoPath := filepath.Join(r.dir, fmt.Sprintf("call_%s_%s.wav", tsLabel, sanitizeFilename(idForFile)))
	humanPath := strings.TrimSuffix(stereoPath, ".wav") + "_human.wav"
	assistantPath := strings.TrimSuffix(stereoPath, ".wav") + "_assistant.wav"

	if err := muxStereo(callerF, aiF, total, stereoPath, humanPath, assistantPath); err != nil {
		r.log.Error("failed to write recording", "err", err)
		return
	}
	durSec := float64(total) * FrameTimeMs / 1000.0
	r.log.Info("recording saved", "file", stereoPath, "duration_sec", fmt.Sprintf("%.2f", durSec))

	if r.s3 == nil {
		r.log.Info("S3 not configured; keeping local recordings")
		return
	}
	if err := r.uploadAll(ctx, idForFile, stereoPath, humanPath, assistantPath); err != nil {
		r.log.Error("S3 upload failed; keeping local files", "err", err)
		return
	}
	os.Remove(stereoPath)
	os.Remove(humanPath)
	os.Remove(assistantPath)
	r.log.Info("recordings uploaded to S3; local copies removed")
}

func (r *recorder) uploadAll(ctx context.Context, idForFile, stereoPath, humanPath, assistantPath string) error {
	// S3 keys use the raw id (no timestamp) so the path is reconstructable from
	// the call id alone — matching the Node adapter's scheme.
	base := r.s3.prefix + idForFile
	jobs := []struct{ key, path string }{
		{base + ".wav", stereoPath},
		{base + "_human.wav", humanPath},
		{base + "_assistant.wav", assistantPath},
	}

	errs := make([]error, len(jobs))
	var wg sync.WaitGroup
	for i, j := range jobs {
		wg.Add(1)
		go func(i int, key, path string) {
			defer wg.Done()
			errs[i] = r.s3.upload(ctx, key, path)
		}(i, j.key, j.path)
	}
	wg.Wait()

	for i := range jobs {
		if errs[i] != nil {
			return fmt.Errorf("upload %s: %w", jobs[i].key, errs[i])
		}
	}
	for _, j := range jobs {
		r.log.Info("uploaded to S3", "url", r.s3.url(j.key))
	}
	return nil
}

// muxStereo reads both temp PCM legs frame-by-frame and writes three WAV files
// in a single pass with constant memory:
//   - stereoPath:    L = caller, R = AI
//   - humanPath:     caller only (mono)
//   - assistantPath: AI only (mono)
func muxStereo(callerF, aiF *os.File, total int64, stereoPath, humanPath, assistantPath string) (err error) {
	stereoData := int(total) * FrameSize * 2
	monoData := int(total) * FrameSize

	sf, err := os.Create(stereoPath)
	if err != nil {
		return err
	}
	defer closeWith(sf, &err)
	hf, err := os.Create(humanPath)
	if err != nil {
		return err
	}
	defer closeWith(hf, &err)
	af, err := os.Create(assistantPath)
	if err != nil {
		return err
	}
	defer closeWith(af, &err)

	sw := bufio.NewWriterSize(sf, 64*1024)
	hw := bufio.NewWriterSize(hf, 64*1024)
	aw := bufio.NewWriterSize(af, 64*1024)

	if _, err = sw.Write(wavHeader(stereoData, 2)); err != nil {
		return err
	}
	if _, err = hw.Write(wavHeader(monoData, 1)); err != nil {
		return err
	}
	if _, err = aw.Write(wavHeader(monoData, 1)); err != nil {
		return err
	}

	stereo := make([]byte, FrameSize*2)
	for i := int64(0); i < total; i++ {
		cf := readFrameAt(callerF, i) // 320 bytes, zero-filled on holes/EOF
		ai := readFrameAt(aiF, i)
		for j := 0; j < FrameSamples; j++ {
			so := j * 2
			stereo[j*4+0] = cf[so]   // L low  (caller)
			stereo[j*4+1] = cf[so+1] // L high
			stereo[j*4+2] = ai[so]   // R low  (AI)
			stereo[j*4+3] = ai[so+1] // R high
		}
		if _, err = sw.Write(stereo); err != nil {
			return err
		}
		if _, err = hw.Write(cf); err != nil {
			return err
		}
		if _, err = aw.Write(ai); err != nil {
			return err
		}
	}

	if err = sw.Flush(); err != nil {
		return err
	}
	if err = hw.Flush(); err != nil {
		return err
	}
	return aw.Flush()
}

// readFrameAt returns exactly FrameSize bytes from f at the given frame index,
// zero-filling any portion past EOF or within a sparse hole (i.e. silence).
func readFrameAt(f *os.File, idx int64) []byte {
	buf := make([]byte, FrameSize)
	if f == nil {
		return buf
	}
	// ReadAt fills what it can; io.EOF on a short/absent tail is expected and the
	// remaining bytes stay zero (silence). Other errors fall through as silence.
	_, _ = f.ReadAt(buf, idx*FrameSize)
	return buf
}

// normalizeFrame returns a FrameSize-length copy of pcm (truncating if longer,
// zero-padding if shorter) so positioned writes stay frame-aligned.
func normalizeFrame(pcm []byte) []byte {
	if len(pcm) == FrameSize {
		return pcm
	}
	out := make([]byte, FrameSize)
	copy(out, pcm)
	return out
}

// sanitizeFilename strips path separators and control characters so an
// attacker-influenced UUI / session_id can't escape the recordings directory.
// (S3 keys intentionally use the raw id; only local filenames are sanitized.)
func sanitizeFilename(s string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r == '/' || r == '\\' || r == os.PathSeparator:
			return '_'
		case r < 0x20 || r == 0x7f:
			return -1
		default:
			return r
		}
	}, s)
}

// closeWith closes c, recording the close error into *errp only if no earlier
// error was set (so a write error isn't masked by a successful close).
func closeWith(c io.Closer, errp *error) {
	if cerr := c.Close(); cerr != nil && *errp == nil {
		*errp = cerr
	}
}
