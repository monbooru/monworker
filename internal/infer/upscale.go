package infer

import (
	"context"
	"fmt"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/shared/worker"
	ort "github.com/yalue/onnxruntime_go"
)

func (e *Engine) Upscale(ctx context.Context, req ipc.UpscaleRequest) (ipc.UpscaleResponse, error) {
	if err := e.lostDevice(nil); err != nil {
		return ipc.UpscaleResponse{}, err
	}
	run, done, err := e.hold(ctx, []string{req.Model}, worker.KindUpscaler, req.Size, req.Interactive)
	if err != nil {
		return ipc.UpscaleResponse{}, err
	}
	defer done()
	if err := ctx.Err(); err != nil {
		return ipc.UpscaleResponse{}, err
	}
	s := run[0]
	var pix []byte
	err = s.run(req.Tile, func(shape ort.Shape, data []float32) error {
		pix, err = readPicture(shape, data, s.size*s.scale, s.profile)
		return err
	})
	if lost := e.lostDevice(err); lost != nil {
		return ipc.UpscaleResponse{}, lost
	}
	if err != nil {
		return ipc.UpscaleResponse{}, fmt.Errorf("model %q: %w", req.Model, err)
	}
	return ipc.UpscaleResponse{Pix: pix}, nil
}

func readPicture(shape ort.Shape, data []float32, side int, profile models.Profile) ([]byte, error) {
	want := ort.NewShape(1, 3, int64(side), int64(side))
	pixel, channel := 1, side*side
	if profile.Layout == "nhwc" {
		want = ort.NewShape(1, int64(side), int64(side), 3)
		pixel, channel = 3, 1
	}
	if !shape.Equals(want) {
		return nil, fmt.Errorf("the output is %v, not %v", shape, want)
	}
	scale := float32(255)
	if profile.Normalize == "none" {
		scale = 1
	}
	out := make([]byte, 3*side*side)
	for c := range 3 {
		src := c
		if profile.Channels == "bgr" {
			src = 2 - c
		}
		plane := data[src*channel:]
		for i := range side * side {
			// Also what a NaN reads as.
			var v byte
			if f := plane[i*pixel]*scale + 0.5; f >= 255 {
				v = 255
			} else if f > 0 {
				v = byte(f)
			}
			out[3*i+c] = v
		}
	}
	return out, nil
}
