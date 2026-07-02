package main

import "encoding/binary"

// wavHeader returns a 44-byte canonical PCM WAV header for the given data size
// (in bytes) and channel count, fixed at 8 kHz / 16-bit to match the AudioSocket
// stream. dataSize must equal the number of PCM bytes that follow the header.
func wavHeader(dataSize, numChannels int) []byte {
	h := make([]byte, 44)

	// RIFF chunk descriptor
	copy(h[0:4], "RIFF")
	binary.LittleEndian.PutUint32(h[4:8], uint32(36+dataSize)) // file size - 8
	copy(h[8:12], "WAVE")

	// fmt sub-chunk
	copy(h[12:16], "fmt ")
	binary.LittleEndian.PutUint32(h[16:20], 16) // Subchunk1Size (16 for PCM)
	binary.LittleEndian.PutUint16(h[20:22], 1)  // AudioFormat (1 = PCM)
	binary.LittleEndian.PutUint16(h[22:24], uint16(numChannels))
	binary.LittleEndian.PutUint32(h[24:28], uint32(SampleRate))
	binary.LittleEndian.PutUint32(h[28:32], uint32(SampleRate*numChannels*2)) // ByteRate
	binary.LittleEndian.PutUint16(h[32:34], uint16(numChannels*2))            // BlockAlign
	binary.LittleEndian.PutUint16(h[34:36], 16)                               // BitsPerSample

	// data sub-chunk
	copy(h[36:40], "data")
	binary.LittleEndian.PutUint32(h[40:44], uint32(dataSize))

	return h
}
