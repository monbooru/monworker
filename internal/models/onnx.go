package models

import (
	"encoding/binary"
	"errors"
	"io"
	"os"
	"slices"
)

// Port is an input or an output of a model; a dimension it does not fix
// reads -1.
type Port struct {
	Name string
	Dims []int64
}

// Ports reads a model's first graph input that is not an initializer, as
// the runtime lists its inputs, and its outputs, without loading the weights.
func Ports(path string) (input Port, outputs []Port, err error) {
	f, err := os.Open(path)
	if err != nil {
		return input, nil, err
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil {
		return input, nil, err
	}
	var inputs []Port
	initializers := map[string]bool{}
	err = eachField(f, 0, fi.Size(), func(m pbField) error {
		if m.num != 7 || m.wire != 2 { // ModelProto.graph
			return nil
		}
		return eachField(f, m.start, m.end, func(g pbField) error {
			if g.wire != 2 {
				return nil
			}
			switch g.num {
			case 5: // GraphProto.initializer
				return eachField(f, g.start, g.end, func(t pbField) error {
					if t.num != 8 || t.wire != 2 { // TensorProto.name
						return nil
					}
					name, err := readString(f, t)
					initializers[name] = true
					return err
				})
			case 11: // GraphProto.input
				p, err := readPort(f, g)
				inputs = append(inputs, p)
				return err
			case 12: // GraphProto.output
				p, err := readPort(f, g)
				outputs = append(outputs, p)
				return err
			}
			return nil
		})
	})
	if err != nil {
		return input, nil, err
	}
	i := slices.IndexFunc(inputs, func(p Port) bool { return !initializers[p.Name] })
	if i < 0 || len(outputs) == 0 {
		return input, nil, errors.New("the onnx model has no input or output")
	}
	return inputs[i], outputs, nil
}

func readPort(r io.ReaderAt, vi pbField) (p Port, err error) {
	sub := func(f pbField, num int, fn func(pbField) error) error {
		return eachField(r, f.start, f.end, func(g pbField) error {
			if g.num == num && g.wire == 2 {
				return fn(g)
			}
			return nil
		})
	}
	err = eachField(r, vi.start, vi.end, func(f pbField) error {
		var err error
		switch {
		case f.num == 1 && f.wire == 2:
			p.Name, err = readString(r, f)
		case f.num == 2 && f.wire == 2:
			err = sub(f, 1, func(tensor pbField) error {
				return sub(tensor, 2, func(shape pbField) error {
					return sub(shape, 1, func(dim pbField) error {
						d := int64(-1)
						err := eachField(r, dim.start, dim.end, func(v pbField) error {
							if v.num == 1 && v.wire == 0 {
								d = int64(v.val)
							}
							return nil
						})
						p.Dims = append(p.Dims, d)
						return err
					})
				})
			})
		}
		return err
	})
	return p, err
}

// pbField is one protobuf field: a varint's value, or the byte range of a
// length-delimited payload (for a varint, the range of the value itself).
type pbField struct {
	num, wire  int
	val        uint64
	start, end int64
}

var errBadProto = errors.New("malformed onnx protobuf")

func eachField(r io.ReaderAt, start, end int64, fn func(pbField) error) error {
	for off := start; off < end; {
		key, next, err := readVarint(r, off)
		if err != nil {
			return err
		}
		f := pbField{num: int(key >> 3), wire: int(key & 7), start: next}
		// No field is number 0, which a run of zeros would read as for ever.
		if f.num == 0 {
			return errBadProto
		}
		switch f.wire {
		case 0:
			f.val, f.end, err = readVarint(r, next)
		case 1:
			f.end = next + 8
		case 2:
			var n uint64
			n, f.start, err = readVarint(r, next)
			f.end = f.start + int64(n)
		case 5:
			f.end = next + 4
		default:
			return errBadProto
		}
		if err != nil {
			return err
		}
		if f.end > end || f.end < f.start {
			return errBadProto
		}
		if err := fn(f); err != nil {
			return err
		}
		off = f.end
	}
	return nil
}

func readVarint(r io.ReaderAt, off int64) (uint64, int64, error) {
	var buf [binary.MaxVarintLen64]byte
	n, _ := r.ReadAt(buf[:], off)
	v, k := binary.Uvarint(buf[:n])
	if k <= 0 {
		return 0, 0, errBadProto
	}
	return v, off + int64(k), nil
}

func readPayload(r io.ReaderAt, f pbField) ([]byte, error) {
	b := make([]byte, f.end-f.start)
	if n, err := r.ReadAt(b, f.start); n < len(b) {
		return nil, err
	}
	return b, nil
}

func readString(r io.ReaderAt, f pbField) (string, error) {
	b, err := readPayload(r, f)
	return string(b), err
}

func inputSize(dims []int64, layout string) int {
	if len(dims) != 4 {
		return 0
	}
	var d int64
	switch layout {
	case "nhwc":
		d = dims[1]
	case "nchw":
		d = dims[2]
	default:
		return 0
	}
	if d <= 0 {
		return 0
	}
	return int(d)
}

// camieDefaultFill is the padding colour of Camie's onnx_inference.py.
var camieDefaultFill = [3]uint8{124, 116, 104}

func Fill(profile Profile) [3]uint8 {
	switch {
	case profile.Pad == "white_square":
		return [3]uint8{0xff, 0xff, 0xff}
	case profile.FillColor != nil:
		return *profile.FillColor
	}
	return camieDefaultFill
}
