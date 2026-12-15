package infer

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/onnxtest"
	ort "github.com/yalue/onnxruntime_go"
)

func TestReadPictureClampsAndOrdersTheChannels(t *testing.T) {
	nan := float32(math.NaN())
	planes := []float32{0, 1, -0.2, 1.3, 0.5, 0.25, nan, 0.1, 1, 0, 0.75, 0.002}
	packed := make([]float32, 12)
	for c := range 3 {
		for i := range 4 {
			packed[3*i+c] = planes[4*c+i]
		}
	}
	rgb := []byte{0, 128, 255, 255, 64, 0, 0, 0, 191, 255, 26, 1}
	bgr := []byte{255, 128, 0, 0, 64, 255, 191, 0, 0, 1, 26, 255}
	for _, tc := range []struct {
		layout, channels string
		shape            ort.Shape
		data             []float32
		want             []byte
	}{
		{"nchw", "rgb", ort.NewShape(1, 3, 2, 2), planes, rgb},
		{"nhwc", "rgb", ort.NewShape(1, 2, 2, 3), packed, rgb},
		{"nchw", "bgr", ort.NewShape(1, 3, 2, 2), planes, bgr},
	} {
		got, err := readPicture(tc.shape, tc.data, 2, models.Profile{Layout: tc.layout, Channels: tc.channels, Normalize: "div255"})
		if err != nil || !bytes.Equal(got, tc.want) {
			t.Errorf("%s %s = %v, %v, want %v", tc.layout, tc.channels, got, err, tc.want)
		}
	}
	if _, err := readPicture(ort.NewShape(1, 3, 4, 4), make([]float32, 48), 2, models.Profile{Layout: "nchw"}); err == nil {
		t.Error("an output of another size was read")
	}
}

func installUpscaler(t *testing.T, dir, name string, scale int, model []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, name), 0o755); err != nil {
		t.Fatal(err)
	}
	for file, data := range map[string][]byte{"model.onnx": model, "model.json": fmt.Appendf(nil, `{"version": 1, "kind": "upscaler", "scale": %d}`, scale)} {
		if err := os.WriteFile(filepath.Join(dir, name, file), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestUpscaleRunsAModelOfAnyOrOneSize(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installUpscaler(t, dir, "any", 4, onnxtest.Upscaler(4, 0))
	installUpscaler(t, dir, "fixed", 2, onnxtest.Upscaler(2, 96))
	installUpscaler(t, dir, "wrong", 4, onnxtest.Upscaler(2, 96))
	e := New(Config{ModelsDir: dir, Slots: 4, Threads: 4})
	defer e.ReleaseIdle(0)
	ctx := context.Background()
	for _, tc := range []struct {
		model       string
		side, scale int
	}{{"any", 576, 4}, {"fixed", 96, 2}} {
		tile := make([]byte, 3*tc.side*tc.side)
		for i := range tile {
			tile[i] = byte(i * 31)
		}
		resp, err := e.Upscale(ctx, ipc.UpscaleRequest{Model: tc.model, Size: tc.side, Tile: tile})
		if err != nil {
			t.Fatalf("%s: %v", tc.model, err)
		}
		out := tc.side * tc.scale
		for y := range out {
			for x := range out {
				got, want := resp.Pix[3*(y*out+x):][:3], tile[3*(y/tc.scale*tc.side+x/tc.scale):][:3]
				if !bytes.Equal(got, want) {
					t.Fatalf("%s at %d,%d: %v, want %v", tc.model, x, y, got, want)
				}
			}
		}
	}
	for _, tc := range []struct{ model, why string }{{"wrong", "the output is"}, {"fixed", "takes 96 px"}} {
		side := 96
		if tc.model == "fixed" {
			side = 64
		}
		if _, err := e.Upscale(ctx, ipc.UpscaleRequest{Model: tc.model, Size: side, Tile: make([]byte, 3*side*side)}); err == nil || !strings.Contains(err.Error(), tc.why) {
			t.Errorf("%s at %d px: %v", tc.model, side, err)
		}
	}
	if _, err := e.Run(ctx, ipc.RunRequest{Models: []string{"any"}, Size: 576, Frames: [][]byte{make([]byte, 3*576*576)}}); err == nil || !strings.Contains(err.Error(), "its kind is upscaler") {
		t.Errorf("tagging with an upscaler: %v", err)
	}
	if got := e.Status().Loaded; len(got) != 3 {
		t.Errorf("loaded = %v", got)
	}
}
