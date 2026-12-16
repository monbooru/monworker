// Package onnxtest writes a small ONNX model for tests.
package onnxtest

import (
	"encoding/binary"
	"math"
)

type message []byte

func (m message) number(field, v int64) message {
	m = binary.AppendUvarint(m, uint64(field)<<3)
	return binary.AppendUvarint(m, uint64(v))
}

func (m message) bytes(field int64, b []byte) message {
	m = binary.AppendUvarint(m, uint64(field)<<3|2)
	m = binary.AppendUvarint(m, uint64(len(b)))
	return append(m, b...)
}

func (m message) text(field int64, s string) message { return m.bytes(field, []byte(s)) }

// A side of 0 is one of any size.
func tensorInfo(name string, side int64) message {
	dim := message{}.number(1, side)
	if side == 0 {
		dim = message{}.text(2, "side")
	}
	shape := message{}.bytes(1, message{}.number(1, 1)).bytes(1, message{}.number(1, 3)).bytes(1, dim).bytes(1, dim)
	return message{}.text(1, name).bytes(2, message{}.bytes(1, message{}.number(1, 1).bytes(2, shape)))
}

// Upscaler is a model that repeats each pixel scale times both ways, for a
// side px square, or any size at 0.
func Upscaler(scale int, side int64) []byte {
	var scales []byte
	for _, s := range []float32{1, 1, float32(scale), float32(scale)} {
		scales = binary.LittleEndian.AppendUint32(scales, math.Float32bits(s))
	}
	graph := message{}.
		bytes(1, message{}.text(1, "input").text(1, "scales").text(2, "output").text(4, "Upsample").
			bytes(5, message{}.text(1, "mode").text(4, "nearest").number(20, 3))).
		text(2, "upscaler").
		bytes(5, message{}.number(1, 4).number(2, 1).text(8, "scales").bytes(9, scales)).
		bytes(11, tensorInfo("input", side)).
		bytes(12, tensorInfo("output", side*int64(scale)))
	return message{}.number(1, 4).bytes(7, graph).bytes(8, message{}.number(2, 9))
}

func output(name string, dims ...int64) message {
	var shape message
	for _, d := range dims {
		dim := message{}.number(1, d)
		if d == 0 {
			dim = message{}.text(2, "n")
		}
		shape = shape.bytes(1, dim)
	}
	return message{}.text(1, name).bytes(2, message{}.bytes(1, message{}.number(1, 1).bytes(2, shape)))
}

// Tagger is a model whose three scores are the mean of each channel of a side
// px square; its second output is their double. Both declare width outputs, or
// no width at 0.
func Tagger(side, width int64) []byte {
	graph := message{}.
		bytes(1, message{}.text(1, "input").text(2, "mean").text(4, "GlobalAveragePool")).
		bytes(1, message{}.text(1, "mean").text(2, "scores").text(4, "Flatten")).
		bytes(1, message{}.text(1, "scores").text(1, "scores").text(2, "double").text(4, "Add")).
		text(2, "tagger").
		bytes(11, tensorInfo("input", side)).
		bytes(12, output("scores", 1, width)).
		bytes(12, output("double", 1, width))
	return message{}.number(1, 4).bytes(7, graph).bytes(8, message{}.number(2, 9))
}
