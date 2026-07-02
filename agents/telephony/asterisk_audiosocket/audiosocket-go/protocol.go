package main

import (
	"encoding/binary"
	"io"
)

// AudioSocket protocol constants.
//
// Wire format (Asterisk <-> adapter, TCP): each message is
//
//	[ type : 1 byte ][ length : 2 bytes big-endian ][ payload : length bytes ]
//
// Audio is 8 kHz, mono, signed 16-bit little-endian PCM. A 20 ms frame is 160
// samples = 320 bytes.
const (
	SampleRate   = 8000
	FrameTimeMs  = 20
	FrameSamples = SampleRate * FrameTimeMs / 1000 // 160
	FrameSize    = FrameSamples * 2                // 320 bytes (PCM16)

	msgHangup = 0x00 // terminate: tell AudioSocket() to return so the dialplan hits Hangup()
	msgUUID   = 0x01 // call identifier (16 binary bytes, or an opaque string)
	msgAudio  = 0x10 // PCM16 audio payload
)

// audioSocketFrame is a single parsed AudioSocket message.
type audioSocketFrame struct {
	typ     byte
	payload []byte
}

// frameReader incrementally decodes AudioSocket frames from a byte stream.
// Wrapping the connection in a bufio.Reader (done by the caller) makes the
// per-frame io.ReadFull calls cheap, and replaces the manual buffer-accumulation
// the Node implementation had to do by hand.
type frameReader struct {
	r   io.Reader
	hdr [3]byte
}

func newFrameReader(r io.Reader) *frameReader {
	return &frameReader{r: r}
}

// readFrame blocks until a full frame is available, or returns an error
// (io.EOF / a closed connection) when the stream ends.
func (fr *frameReader) readFrame() (audioSocketFrame, error) {
	if _, err := io.ReadFull(fr.r, fr.hdr[:]); err != nil {
		return audioSocketFrame{}, err
	}
	typ := fr.hdr[0]
	n := int(binary.BigEndian.Uint16(fr.hdr[1:3]))
	var payload []byte
	if n > 0 {
		payload = make([]byte, n)
		if _, err := io.ReadFull(fr.r, payload); err != nil {
			return audioSocketFrame{}, err
		}
	}
	return audioSocketFrame{typ: typ, payload: payload}, nil
}

// encodeAudioFrame wraps a PCM payload in an AudioSocket audio message
// (type 0x10) for delivery to Asterisk.
func encodeAudioFrame(pcm []byte) []byte {
	out := make([]byte, 3+len(pcm))
	out[0] = msgAudio
	binary.BigEndian.PutUint16(out[1:3], uint16(len(pcm)))
	copy(out[3:], pcm)
	return out
}

// encodeHangupFrame builds the zero-length terminate message (type 0x00).
//
// Sending this to Asterisk makes the AudioSocket() application return so the
// dialplan continues to Hangup(), dropping the carrier leg. A passive TCP FIN
// alone does NOT reliably do this, which is why bot-initiated hangups
// (max-call-duration / user-idle) must send this frame explicitly. See
// agents/utils/max_duration_watcher.py and agents/utils/user_idle.py.
func encodeHangupFrame() []byte {
	return []byte{msgHangup, 0x00, 0x00}
}
