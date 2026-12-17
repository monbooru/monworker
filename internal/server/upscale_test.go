package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/infer"
	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

func newUpscaler(t *testing.T, b Backend, set func(*Server)) (*worker.Client, *Server) {
	t.Helper()
	var srv *Server
	c, _, dir := newWorkerWith(t, b, func(s *Server) {
		s.queue, srv = newQueue(1, 0), s
		if set != nil {
			set(s)
		}
	})
	addUpscaler(t, dir, "up")
	return c, srv
}

func picture(t *testing.T, w, h int) (*image.RGBA, []byte) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			copy(img.Pix[img.PixOffset(x, y):], []byte{byte(x * 7), byte(y * 5), byte(x/3 + y), 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return img, buf.Bytes()
}

func until(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(time.Minute); !ok(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("not within a minute: %s", what)
		}
	}
}

func progress(t *testing.T, c *worker.Client, id string) worker.UpscaleProgress {
	t.Helper()
	p, err := c.UpscaleProgress(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func resultOf(t *testing.T, c *worker.Client, id string) *image.RGBA {
	t.Helper()
	until(t, "the upscale is done", func() bool {
		p := progress(t, c, id)
		if p.Error != "" {
			t.Fatal(p.Error)
		}
		return p.Done == p.Total
	})
	body, size, err := c.UpscaleResult(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = body.Close() }()
	data, err := io.ReadAll(body)
	if err != nil || int64(len(data)) != size {
		t.Fatalf("%d bytes of %d, %v", len(data), size, err)
	}
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return img.(*image.RGBA)
}

func TestEachTileOfAnInteractiveUpscaleSaysSo(t *testing.T) {
	b := &fakeBackend{}
	c, _ := newUpscaler(t, b, nil)
	_, frame := picture(t, 1000, 700)
	job, err := c.Upscale(context.Background(), worker.UpscaleRequest{Model: "up", Priority: worker.PriorityInteractive}, frame)
	if err != nil {
		t.Fatal(err)
	}
	resultOf(t, c, job.ID)
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.tiles) < 2 || slices.ContainsFunc(b.tiles, func(r ipc.UpscaleRequest) bool { return !r.Interactive }) {
		t.Errorf("%d tiles, not all interactive", len(b.tiles))
	}
}

func TestAnUpscaleJoinsTheCoresOfItsTiles(t *testing.T) {
	b := &fakeBackend{}
	c, s := newUpscaler(t, b, nil)
	src, frame := picture(t, 1000, 700)
	job, err := c.Upscale(context.Background(), worker.UpscaleRequest{Model: "up", Priority: worker.PriorityBatch}, frame)
	if err != nil {
		t.Fatal(err)
	}
	out := resultOf(t, c, job.ID)
	if out.Bounds() != image.Rect(0, 0, 4000, 2800) {
		t.Fatalf("result of %v", out.Bounds())
	}
	for y := range 2800 {
		for x := range 4000 {
			if out.RGBAAt(x, y) != src.RGBAAt(x/4, y/4) {
				t.Fatalf("at %d,%d: %v, want %v", x, y, out.RGBAAt(x, y), src.RGBAAt(x/4, y/4))
			}
		}
	}
	if len(b.tiles) != 4 || progress(t, c, job.ID).Total != 4 {
		t.Fatalf("%d tiles for 1000 x 700", len(b.tiles))
	}
	for i, at := range []image.Point{{}, {X: 512}, {Y: 512}, {X: 512, Y: 512}} {
		tile := b.tiles[i]
		if tile.Model != "up" || tile.Size != 576 {
			t.Fatalf("tile %d: %s at %d px", i, tile.Model, tile.Size)
		}
		for _, p := range []image.Point{{}, {X: 32, Y: 32}, {X: 575}, {Y: 575}, {X: 575, Y: 575}, {X: 543, Y: 300}} {
			want := src.RGBAAt(min(max(at.X+p.X-32, 0), 999), min(max(at.Y+p.Y-32, 0), 699))
			if got := tile.Tile[3*(p.Y*576+p.X):][:3]; !bytes.Equal(got, []byte{want.R, want.G, want.B}) {
				t.Errorf("tile %d at %v: %v, want its neighbour's or the edge's %v", i, p, got, want)
			}
		}
	}
	if fi, err := os.Stat(filepath.Join(s.cfg.Cache, ".upscale-cache", job.ID+".png")); err != nil || !fi.Mode().IsRegular() {
		t.Errorf("the result is not in the cache folder: %v", err)
	}
	small, frame := picture(t, 3, 2)
	if job, err = c.Upscale(context.Background(), worker.UpscaleRequest{Model: "up"}, frame); err != nil {
		t.Fatal(err)
	}
	if out := resultOf(t, c, job.ID); out.Bounds() != image.Rect(0, 0, 12, 8) || out.RGBAAt(11, 7) != small.RGBAAt(2, 1) {
		t.Errorf("a frame smaller than the padding: %v", out.Bounds())
	}
}

func TestATagCallRunsBetweenTheTilesOfAnUpscale(t *testing.T) {
	b := &fakeBackend{step: make(chan error)}
	c, s := newUpscaler(t, b, nil)
	_, frame := picture(t, 1500, 10)
	ctx := context.Background()
	job, err := c.Upscale(ctx, worker.UpscaleRequest{Model: "up", Priority: worker.PriorityBatch}, frame)
	if err != nil {
		t.Fatal(err)
	}
	tiles := func() int {
		b.mu.Lock()
		defer b.mu.Unlock()
		return len(b.tiles)
	}
	until(t, "the first tile runs", func() bool { return tiles() == 1 })
	if _, _, err := c.UpscaleResult(ctx, job.ID); codeOf(err) != worker.CodeNotDone {
		t.Errorf("the result of a running upscale: %v", err)
	}
	tagged := make(chan error, 1)
	go func() {
		_, err := c.Tag(ctx, worker.TagRequest{Models: []string{"wd"}, Priority: worker.PriorityBatch, Frames: worker.FrameSpec{Size: 8}}, frames(1))
		tagged <- err
	}()
	until(t, "the tag call waits", s.queue.busy)
	select {
	case err := <-tagged:
		t.Fatalf("the tag call ran beside the tile on one slot: %v", err)
	default:
	}
	b.step <- nil
	if err := <-tagged; err != nil {
		t.Fatal(err)
	}
	for done := 1; done < 3; done++ {
		until(t, "done rises", func() bool { return progress(t, c, job.ID) == worker.UpscaleProgress{Done: done, Total: 3} })
		b.step <- nil
	}
	if out := resultOf(t, c, job.ID); out.Bounds() != image.Rect(0, 0, 6000, 40) {
		t.Errorf("result of %v", out.Bounds())
	}
}

func TestAnInteractiveUpscalePassesABatchOne(t *testing.T) {
	b := &fakeBackend{step: make(chan error)}
	c, _ := newUpscaler(t, b, nil)
	ctx := context.Background()
	var jobs []string
	start := func(w int, priority string) {
		t.Helper()
		_, frame := picture(t, w, 10)
		job, err := c.Upscale(ctx, worker.UpscaleRequest{Model: "up", Priority: priority}, frame)
		if err != nil {
			t.Fatal(err)
		}
		jobs = append(jobs, job.ID)
	}
	tiles := func() int {
		b.mu.Lock()
		defer b.mu.Unlock()
		return len(b.tiles)
	}
	start(1500, worker.PriorityBatch)
	start(1200, worker.PriorityBatch)
	until(t, "the first tile runs", func() bool { return tiles() == 1 })
	start(10, worker.PriorityInteractive)
	time.Sleep(20 * time.Millisecond)
	b.step <- nil
	until(t, "a second tile runs", func() bool { return tiles() == 2 })
	b.mu.Lock()
	second := b.tiles[1].Tile
	b.mu.Unlock()
	_, small := picture(t, 10, 10)
	pix, w, h, _ := worker.DecodeUpscale(small, 4)
	if want := (tiler{pix: pix, width: w, height: h, side: 576, scale: 4}).cut(image.Point{}); !bytes.Equal(second, want) {
		t.Error("the second tile is not the interactive upscale's")
	}
	for range 6 {
		b.step <- nil
	}
	for _, id := range jobs {
		resultOf(t, c, id)
	}
}

func codeOf(err error) string {
	var se *worker.StatusError
	if errors.As(err, &se) {
		return se.Code
	}
	return ""
}

func TestDeletingAnUpscaleStopsIt(t *testing.T) {
	b := &fakeBackend{step: make(chan error)}
	c, s := newUpscaler(t, b, nil)
	_, frame := picture(t, 1500, 10)
	ctx := context.Background()
	job, err := c.Upscale(ctx, worker.UpscaleRequest{Model: "up"}, frame)
	if err != nil {
		t.Fatal(err)
	}
	b.step <- nil
	until(t, "a tile is done", func() bool { return progress(t, c, job.ID).Done == 1 })
	if err := c.DeleteModel(ctx, "up"); codeOf(err) != worker.CodeInUse {
		t.Errorf("removing the model it runs: %v", err)
	}
	if err := c.DeleteUpscale(ctx, job.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := c.UpscaleProgress(ctx, job.ID); codeOf(err) != worker.CodeJobGone {
		t.Errorf("its progress: %v", err)
	}
	until(t, "the model is free again", func() bool { return c.DeleteModel(ctx, "up") == nil })
	b.mu.Lock()
	ran := len(b.tiles)
	b.mu.Unlock()
	if ran > 2 {
		t.Errorf("%d tiles ran", ran)
	}
	if err := s.queue.admit(ctx, false); err != nil || s.queue.in != 1 {
		t.Errorf("the slot was not given back: %v", err)
	}
	files, _ := os.ReadDir(filepath.Join(s.cfg.Cache, ".upscale-cache"))
	if len(files) != 0 {
		t.Errorf("left in the cache folder: %v", files)
	}
}

func TestAnUpscaleIsItsTokensAloneAndGoesWithTimeOrARestart(t *testing.T) {
	c, s := newUpscaler(t, &fakeBackend{}, func(s *Server) { s.upscales.kept = 150 * time.Millisecond })
	if fresh := newUpscales(t.TempDir()); fresh.kept != 10*time.Minute {
		t.Errorf("a result is kept %s", fresh.kept)
	}
	ctx := context.Background()
	_, frame := picture(t, 10, 10)
	start := func() string {
		t.Helper()
		job, err := c.Upscale(ctx, worker.UpscaleRequest{Model: "up"}, frame)
		if err != nil {
			t.Fatal(err)
		}
		resultOf(t, c, job.ID)
		return job.ID
	}
	gone := func(what string, c *worker.Client, id string) {
		t.Helper()
		_, err := c.UpscaleProgress(ctx, id)
		_, _, errResult := c.UpscaleResult(ctx, id)
		for _, err := range []error{err, errResult, c.DeleteUpscale(ctx, id)} {
			var se *worker.StatusError
			if !errors.As(err, &se) || se.Status != http.StatusNotFound || se.Code != worker.CodeJobGone {
				t.Errorf("%s: %v", what, err)
			}
		}
	}
	id := start()
	path := s.upscales.path(id)
	other := &worker.Client{BaseURL: c.BaseURL, Token: "run-secret"}
	gone("another token", other, id)
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("another token's DELETE took the result: %v", err)
	}
	until(t, "the result goes with time", func() bool { _, err := os.Stat(path); return errors.Is(err, os.ErrNotExist) })
	gone("once its time is over", c, id)

	s.upscales.kept = time.Hour
	id = start()
	again := httptest.NewServer(New(s.cfg, "v1.0.0", &fakeBackend{}, s.store, models.NewDigests("")))
	defer again.Close()
	gone("after a restart", &worker.Client{BaseURL: again.URL, Token: "paired"}, id)
	if _, err := os.Stat(s.upscales.path(id)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a restart left the result: %v", err)
	}
}

func TestAnUpscaleIsRefused(t *testing.T) {
	c, s := newUpscaler(t, &fakeBackend{}, nil)
	_, ok := picture(t, 4, 4)
	_, wide := picture(t, 2049, 1)
	mustWrite(t, filepath.Join(s.cfg.Models, "empty", "model.json"), `{"version": 1, "kind": "upscaler", "scale": 4}`)
	for _, tc := range []struct {
		name, model string
		frame       []byte
		status      int
		code        string
	}{
		{"over the limit", "up", wide, http.StatusRequestEntityTooLarge, worker.CodeTooLarge},
		{"no PNG", "up", []byte("x"), http.StatusBadRequest, worker.CodeBadRequest},
		{"a tagger", "wd", ok, http.StatusNotFound, worker.CodeUnknownModel},
		{"a name that leaves the folder", "../up", ok, http.StatusNotFound, worker.CodeUnknownModel},
		{"no such model", "nope", ok, http.StatusNotFound, worker.CodeUnknownModel},
		{"a model without its file", "empty", ok, http.StatusConflict, worker.CodeNotReady},
	} {
		var se *worker.StatusError
		if _, err := c.Upscale(context.Background(), worker.UpscaleRequest{Model: tc.model}, tc.frame); !errors.As(err, &se) || se.Status != tc.status || se.Code != tc.code {
			t.Errorf("%s: %v, want %d %s", tc.name, err, tc.status, tc.code)
		}
	}
	if len(s.use.calls) != 0 || len(s.upscales.jobs) != 0 {
		t.Errorf("a refused call left %v in use and %d jobs", s.use.calls, len(s.upscales.jobs))
	}
	if _, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"up"}, Frames: worker.FrameSpec{Size: 8}}, frames(1)); codeOf(err) != worker.CodeBadRequest {
		t.Errorf("tagging with an upscaler: %v", err)
	}
	if _, _, err := c.Labels(context.Background(), "up", ""); codeOf(err) != worker.CodeUnknownModel {
		t.Errorf("an upscaler's labels: %v", err)
	}
	if _, err := (&worker.Client{BaseURL: c.BaseURL, Token: "nope"}).Upscale(context.Background(), worker.UpscaleRequest{Model: "up"}, ok); codeOf(err) != worker.CodeUnauthorized {
		t.Errorf("a token of no pairing: %v", err)
	}
}

func TestAFailedUpscaleSaysWhy(t *testing.T) {
	b := &fakeBackend{step: make(chan error, 1)}
	b.step <- errors.New("out of memory")
	c, _ := newUpscaler(t, b, nil)
	_, frame := picture(t, 4, 4)
	job, err := c.Upscale(context.Background(), worker.UpscaleRequest{Model: "up"}, frame)
	if err != nil {
		t.Fatal(err)
	}
	until(t, "it fails", func() bool { return progress(t, c, job.ID).Error == "out of memory" })
	if _, _, err := c.UpscaleResult(context.Background(), job.ID); codeOf(err) != worker.CodeNotDone || !strings.Contains(err.Error(), "out of memory") {
		t.Errorf("the result of a failed upscale: %v", err)
	}
	if err := c.DeleteUpscale(context.Background(), job.ID); err != nil {
		t.Errorf("freeing it: %v", err)
	}
}

func TestAnUpscaleThatCannotKeepItsResultRunsNoTile(t *testing.T) {
	b := &fakeBackend{}
	c, _ := newUpscaler(t, b, func(s *Server) { s.upscales.dir = filepath.Join(os.DevNull, "results") })
	_, frame := picture(t, 4, 4)
	job, err := c.Upscale(context.Background(), worker.UpscaleRequest{Model: "up"}, frame)
	if err != nil {
		t.Fatal(err)
	}
	until(t, "it fails", func() bool { return progress(t, c, job.ID).Error != "" })
	if len(b.tiles) != 0 {
		t.Errorf("%d tiles ran", len(b.tiles))
	}
}

func TestAnUpscalerInstallsThroughTheReceiveRouteAndRuns(t *testing.T) {
	c, priv, _ := serveReceived(t)
	ctx := context.Background()
	at := time.Now().UTC().Truncate(time.Second)
	model := string(onnxtest.Upscaler(4, 0))
	sent := map[string]string{"plugins/viewer.json": fmt.Sprintf(
		`{"format":2,"models":[{"name":"sent-x4","kind":"upscaler","scale":4,"description":"sent","files":[{"url":"https://example.org/m.onnx","filename":"model.onnx","size":%d,"sha256":%q}]}]}`, len(model), sha(model))}
	if err := c.PutRegistry(ctx, signBundle(t, priv, at, sent)); err != nil {
		t.Fatal(err)
	}
	if status, code := statusOf(put(c, "sent-x4", "model.onnx", int64(len(model)), strings.Repeat("x", len(model)))); status != http.StatusUnprocessableEntity || code != worker.CodeBadHash {
		t.Errorf("a wrong hash: %d %s", status, code)
	}
	if err := put(c, "sent-x4", "model.onnx", int64(len(model)), model); err != nil {
		t.Fatal(err)
	}
	if m := readyModel(t, c, "sent-x4"); m.Kind != worker.KindUpscaler {
		t.Errorf("model = %+v", m)
	}
	_, frame := picture(t, 4, 4)
	job, err := c.Upscale(ctx, worker.UpscaleRequest{Model: "sent-x4", Priority: worker.PriorityInteractive}, frame)
	if err != nil {
		t.Fatal(err)
	}
	if out := resultOf(t, c, job.ID); out.Bounds() != image.Rect(0, 0, 16, 16) {
		t.Errorf("result of %v", out.Bounds())
	}
	if status, code := statusOf(put(c, "sent-x4", "model.onnx", 3, "abc")); status != http.StatusBadRequest || code != worker.CodeBadRequest {
		t.Errorf("a wrong length: %d %s", status, code)
	}
	if status, code := statusOf(c.PutRegistry(ctx, signBundle(t, priv, at, map[string]string{"plugins/x.json": "{}"}))); status != http.StatusBadRequest || code != worker.CodeBadRequest {
		t.Errorf("a plugin that declares no model: %d %s", status, code)
	}
}

type engineBackend struct{ *infer.Engine }

func (b engineBackend) Unload(_ context.Context, model string) error {
	b.Engine.Unload(model)
	return nil
}

func TestTheSeamsOfARealUpscaleDoNotShow(t *testing.T) {
	dir := os.Getenv("MONWORKER_TEST_MODELS")
	if _, err := os.Stat(filepath.Join(dir, "realesrgan-x4", "model.onnx")); dir == "" || err != nil {
		t.Skip("MONWORKER_TEST_MODELS holds no realesrgan-x4")
	}
	weights, err := os.ReadFile(filepath.Join(dir, "realesrgan-x4", "model.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	modelsDir := t.TempDir()
	for name, side := range map[string]int{"whole": 264, "tiles": 160} {
		mustWrite(t, filepath.Join(modelsDir, name, "model.onnx"), string(weights))
		mustWrite(t, filepath.Join(modelsDir, name, "model.json"), `{"version": 1, "kind": "upscaler", "scale": 4}`)
		mustWrite(t, filepath.Join(modelsDir, name, "tagger.json"), fmt.Sprintf(`{"version": 1, "profile": {"input_size": %d}}`, side))
	}
	e := infer.New(infer.Config{ModelsDir: modelsDir, Slots: 1, Threads: 8})
	defer e.ReleaseIdle(0)
	c, _, _ := newWorkerWith(t, engineBackend{e}, func(s *Server) { s.cfg.Models = modelsDir })
	img := image.NewRGBA(image.Rect(0, 0, 200, 140))
	for y := range 140 {
		for x := range 200 {
			v := 128 + 90*math.Sin(float64(x*x+3*y*y)/900) + float64((x/9+y/7)%2*30)
			copy(img.Pix[img.PixOffset(x, y):], []byte{byte(v), byte(v / 2), byte(255 - v), 255})
		}
	}
	var frame bytes.Buffer
	if err := png.Encode(&frame, img); err != nil {
		t.Fatal(err)
	}
	var out []*image.RGBA
	for _, name := range []string{"whole", "tiles"} {
		job, err := c.Upscale(context.Background(), worker.UpscaleRequest{Model: name}, frame.Bytes())
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, resultOf(t, c, job.ID))
	}
	if out[0].Bounds() != image.Rect(0, 0, 800, 560) || out[1].Bounds() != out[0].Bounds() {
		t.Fatalf("results of %v and %v", out[0].Bounds(), out[1].Bounds())
	}
	worst, sum := 0, 0
	for i, v := range out[0].Pix {
		d := int(v) - int(out[1].Pix[i])
		d = max(d, -d)
		worst, sum = max(worst, d), sum+d
	}
	mean := float64(sum) / float64(len(out[0].Pix))
	t.Logf("largest difference %d of 255, mean %.3f", worst, mean)
	if worst > 48 || mean > 0.1 {
		t.Errorf("the tiles differ from the whole frame by %d at most, %.3f on average", worst, mean)
	}
}
