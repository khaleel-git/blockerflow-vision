package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
)

// Protocol v2, chosen by starting the helper with "--protocol 2" (Blockerflow for Windows 1.0.12). Without
// the flag the helper speaks v1 unchanged (Blockerflow for Mac). Little-endian, fixed sizes:
//
//	hello   (helper to client, once): as v1, with version 2
//	request (client to helper):       uint8 kind, then Side*Side*3 bytes, RGB, row-major
//	  KindLook   reply: uint8 status; StatusOK: classes float32 scores, then classes*4 float32 boxes
//	             (centre x, centre y, width, height in model pixels: where each class scored best)
//	  KindSecond reply: uint8 status; StatusOK: 4 float32, the second model's safe, questionable, racy
//	             and explicit probabilities for the same picture
//	  StatusError: uint32 n + n bytes of message (an unknown kind too; the helper carries on)
const (
	Version2   = 2
	KindLook   = 'L'
	KindSecond = 'S'
)

type lookScorer interface {
	Look(rgb []byte) (scores, boxes []float32, err error)
	Second(rgb []byte) ([]float32, error)
}

func writeHelloVersion(w io.Writer, version uint32, accel byte) error {
	var buf bytesWriter
	if err := writeHello(&buf, accel); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(buf.b[len(Magic):], version)
	_, err := w.Write(buf.b)
	return err
}

type bytesWriter struct{ b []byte }

func (w *bytesWriter) Write(p []byte) (int, error) { w.b = append(w.b, p...); return len(p), nil }

// serve2 answers v2 requests until in ends, like serve.
func serve2(in io.Reader, out io.Writer, m lookScorer) error {
	br := bufio.NewReaderSize(in, RequestLen+1)
	bw := bufio.NewWriter(out)
	req := make([]byte, RequestLen)
	for {
		kind, err := br.ReadByte()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if n, err := io.ReadFull(br, req); err != nil {
			return fmt.Errorf("request cut short after %d of %d bytes: %w", n, RequestLen, err)
		}
		var values []float32
		switch kind {
		case KindLook:
			scores, boxes, e := m.Look(req)
			if e == nil && (len(scores) != len(Labels) || len(boxes) != 4*len(Labels)) {
				e = fmt.Errorf("model gave %d scores and %d box values, want %d and %d", len(scores), len(boxes), len(Labels), 4*len(Labels))
			}
			values, err = append(scores, boxes...), e
		case KindSecond:
			p, e := m.Second(req)
			if e == nil && len(p) != SecondClasses {
				e = fmt.Errorf("second model gave %d values, want %d", len(p), SecondClasses)
			}
			values, err = p, e
		default:
			err = fmt.Errorf("unknown request kind %d", kind)
		}
		if err != nil {
			msg := err.Error()
			bw.WriteByte(StatusError)
			binary.Write(bw, binary.LittleEndian, uint32(len(msg)))
			bw.WriteString(msg)
		} else {
			bw.WriteByte(StatusOK)
			binary.Write(bw, binary.LittleEndian, values)
		}
		if err := bw.Flush(); err != nil {
			return errors.Join(errors.New("cannot answer"), err)
		}
	}
}
