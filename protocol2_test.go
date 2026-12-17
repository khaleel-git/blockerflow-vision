package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

type fakeLooker struct{ looks, seconds int }

func (f *fakeLooker) Look(rgb []byte) ([]float32, []float32, error) {
	f.looks++
	s := make([]float32, len(Labels))
	s[3] = 0.75
	b := make([]float32, 4*len(Labels))
	b[12], b[13], b[14], b[15] = 100, 120, 40, 50
	return s, b, nil
}

func (f *fakeLooker) Second(rgb []byte) ([]float32, error) {
	f.seconds++
	return []float32{0.7, 0.1, 0.15, 0.05}, nil
}

func TestDecoderKeepsEachClassesBestBox(t *testing.T) {
	// 3 anchors, 2 classes, fields first: class 0 best at anchor 1, class 1 at anchor 0.
	a := []float32{
		10, 20, 30, // x
		11, 21, 31, // y
		12, 22, 32, // w
		13, 23, 33, // h
		0.1, 0.9, 0.3,
		0.5, 0.2, 0.4,
	}
	s, b, err := MaxPerClassWithBoxes(a, []int64{1, 6, 3}, 2)
	if err != nil || s[0] != 0.9 || s[1] != 0.5 {
		t.Fatalf("scores %v %v", s, err)
	}
	if want := []float32{20, 21, 22, 23, 10, 11, 12, 13}; !equal(b, want) {
		t.Fatalf("fields first boxes %v, want %v", b, want)
	}
	// the same, anchors first
	c := []float32{
		10, 11, 12, 13, 0.1, 0.5,
		20, 21, 22, 23, 0.9, 0.2,
		30, 31, 32, 33, 0.3, 0.4,
	}
	s, b, err = MaxPerClassWithBoxes(c, []int64{1, 3, 6}, 2)
	if err != nil || s[0] != 0.9 || s[1] != 0.5 || !equal(b, []float32{20, 21, 22, 23, 10, 11, 12, 13}) {
		t.Fatalf("anchors first: %v %v %v", s, b, err)
	}
	if _, _, err := MaxPerClassWithBoxes(make([]float32, 100), []int64{1, 10, 10}, 2); err == nil {
		t.Error("a shape with no axis of 4+classes must be refused")
	}
}

func equal(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestProtocol2HelloSaysVersion2(t *testing.T) {
	var out bytes.Buffer
	if err := writeHelloVersion(&out, Version2, AccelCPU); err != nil {
		t.Fatal(err)
	}
	version, side, classes, names, _ := readHello(t, &out)
	if version != 2 || side != Side || classes != 18 || len(names) != 18 {
		t.Fatalf("hello: version %d side %d classes %d", version, side, classes)
	}
}

func TestProtocol2AnswersLooksAndSecondOpinions(t *testing.T) {
	var in bytes.Buffer
	pic := make([]byte, RequestLen)
	for _, k := range []byte{KindLook, KindSecond, 'Z', KindLook} {
		in.WriteByte(k)
		in.Write(pic)
	}
	var out bytes.Buffer
	f := &fakeLooker{}
	if err := serve2(&in, &out, f); err != nil {
		t.Fatal(err)
	}
	if f.looks != 2 || f.seconds != 1 {
		t.Fatalf("looks %d seconds %d", f.looks, f.seconds)
	}
	read := func(n int) []float32 {
		if st, _ := out.ReadByte(); st != StatusOK {
			t.Fatalf("status %d", st)
		}
		v := make([]float32, n)
		binary.Read(&out, binary.LittleEndian, v)
		return v
	}
	look := read(5 * len(Labels))
	if look[3] != 0.75 || look[len(Labels)+12] != 100 || look[len(Labels)+15] != 50 {
		t.Fatalf("look reply %v", look)
	}
	if p := read(SecondClasses); p[0] != 0.7 || p[3] != 0.05 {
		t.Fatalf("second reply %v", p)
	}
	if st, _ := out.ReadByte(); st != StatusError {
		t.Fatalf("unknown kind: status %d", st)
	}
	var n uint32
	binary.Read(&out, binary.LittleEndian, &n)
	out.Next(int(n))
	read(5 * len(Labels))
	if out.Len() != 0 {
		t.Fatalf("%d bytes left over", out.Len())
	}
}

func TestSecondModelGetsImageNetNormalisedPixels(t *testing.T) {
	// Android ContextRulesTest.theSecondModelGetsImageNetNormalisedPixels
	out := make([]float32, 3*SecondSide*SecondSide)
	white := bytes.Repeat([]byte{255}, RequestLen)
	toSecondInput(white, out)
	if d := out[0] - (1-0.485)/0.229; math.Abs(float64(d)) > 1e-3 {
		t.Fatalf("red plane %v", out[0])
	}
	if d := out[len(out)-1] - (1-0.406)/0.225; math.Abs(float64(d)) > 1e-3 {
		t.Fatalf("blue plane %v", out[len(out)-1])
	}
}
