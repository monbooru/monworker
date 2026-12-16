package models

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"
)

func int64Tensor(vals []int64, packed bool) pb {
	t := pb{}.varint(1, int64(len(vals))).varint(2, 7).str(8, "shape")
	var data []byte
	for _, v := range vals {
		if packed {
			data = binary.AppendUvarint(data, uint64(v))
		} else {
			data = binary.LittleEndian.AppendUint64(data, uint64(v))
		}
	}
	if packed {
		return t.bytes(7, data)
	}
	return t.bytes(9, data)
}

func reshapeModel(shape pb, allowZero int64) []byte {
	graph := pb{}.
		bytes(1, pb{}.str(1, "x").str(1, "shape").str(2, "y").str(4, "Reshape").
			bytes(5, pb{}.str(1, "allowzero").varint(3, allowZero).varint(20, 2))).
		str(2, "g").bytes(5, shape).
		bytes(11, valueInfo("x", 2, 3, 4)).bytes(12, valueInfo("y", 6, 4))
	return pb{}.varint(1, 10).bytes(7, graph)
}

func TestAllowZeroOffsetsPointAtTheFlagOfAReshapeTheEPMishandles(t *testing.T) {
	outside := pb{}.varint(1, 2).varint(2, 7).str(8, "shape").
		bytes(13, pb{}.str(1, "location").str(2, "model.onnx.data")).varint(14, 1)
	for _, tc := range []struct {
		name      string
		shape     pb
		allowZero int64
		want      bool
	}{
		{"a raw -1", int64Tensor([]int64{-1, 4}, false), 1, true},
		{"a packed -1", int64Tensor([]int64{-1, 4}, true), 1, true},
		{"a 0 beside the -1", int64Tensor([]int64{2, 0, -1}, false), 1, false},
		{"no -1", int64Tensor([]int64{6, 4}, false), 1, false},
		{"allowzero off", int64Tensor([]int64{-1, 4}, false), 0, false},
		{"a shape outside the file", outside, 1, false},
	} {
		model := reshapeModel(tc.shape, tc.allowZero)
		var want []int64
		if tc.want {
			flag := pb{}.str(1, "allowzero").varint(3, 1)
			want = []int64{int64(bytes.Index(model, flag) + len(flag) - 1)}
		}
		got, err := allowZeroOffsets(bytes.NewReader(model), int64(len(model)))
		if err != nil || !slices.Equal(got, want) {
			t.Errorf("%s: %v, %v, want %v", tc.name, got, err, want)
		}
	}
}
