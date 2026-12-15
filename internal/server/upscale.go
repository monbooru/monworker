package server

import (
	"cmp"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/shared/contract"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/worker"
)

// upscales holds the jobs by id, in memory, and their results in dir.
type upscales struct {
	mu   sync.Mutex
	jobs map[string]*upscaleJob
	dir  string
	kept time.Duration
	// One job of each priority runs at a time, as an upscaled frame takes up
	// to 256 MB until it is written, and one tile, which takes gigabytes.
	batch, interactive, tile *queue
}

type upscaleJob struct {
	token    string
	progress worker.UpscaleProgress
	stop     context.CancelFunc
}

// newUpscales empties dir: what it holds is of jobs a restart lost.
func newUpscales(dir string) *upscales {
	if err := os.RemoveAll(dir); err != nil {
		logx.Warnf("upscale: %v", err)
	}
	return &upscales{jobs: map[string]*upscaleJob{}, dir: dir, kept: worker.UpscaleKept, batch: newQueue(1), interactive: newQueue(1), tile: newQueue(1)}
}

func (u *upscales) path(id string) string { return filepath.Join(u.dir, id+".png") }

// of returns the progress of the job id that token started.
func (u *upscales) of(id, token string) (worker.UpscaleProgress, bool) {
	u.mu.Lock()
	defer u.mu.Unlock()
	job, ok := u.jobs[id]
	if !ok || job.token != token {
		return worker.UpscaleProgress{}, false
	}
	return job.progress, true
}

func (u *upscales) step(id string, done int) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if job, ok := u.jobs[id]; ok {
		job.progress.Done = done
	}
}

// finish ends the job with its result written, or with err, and forgets it
// once it was kept long enough.
func (u *upscales) finish(id string, err error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	job, ok := u.jobs[id]
	if !ok {
		_ = os.Remove(u.path(id))
		return
	}
	job.stop()
	if err != nil {
		job.progress.Error = err.Error()
	} else {
		job.progress.Done = job.progress.Total
	}
	time.AfterFunc(u.kept, func() { u.drop(id) })
}

// drop stops the job and removes its result.
func (u *upscales) drop(id string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if job, ok := u.jobs[id]; ok {
		job.stop()
		delete(u.jobs, id)
		_ = os.Remove(u.path(id))
	}
}

func (s *Server) postUpscale(w http.ResponseWriter, r *http.Request) {
	req, frame, err := worker.ReadUpscale(r)
	if err != nil {
		writeFrameError(w, err)
		return
	}
	if models.ValidateName(req.Model) != nil {
		contract.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, "no upscaler "+req.Model)
		return
	}
	names := []string{req.Model}
	if _, ok := s.use.call(names); !ok {
		contract.WriteError(w, http.StatusConflict, worker.CodeNotReady, req.Model+" is being installed or removed")
		return
	}
	started := false
	defer func() {
		if !started {
			s.use.done(names)
		}
	}()
	f := models.Open(s.cfg.Models, req.Model)
	if f.Kind != worker.KindUpscaler {
		contract.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, "no upscaler "+req.Model)
		return
	}
	side := 0
	if err = f.Err; err == nil {
		side, err = f.InputSide()
	}
	if err != nil {
		contract.WriteError(w, http.StatusConflict, worker.CodeNotReady, req.Model+": "+err.Error())
		return
	}
	pix, width, height, err := worker.DecodeUpscale(frame, f.Scale)
	if err != nil {
		writeFrameError(w, err)
		return
	}
	t := tiler{pix: pix, width: width, height: height, side: side, scale: f.Scale}
	ctx, stop := context.WithCancel(context.Background())
	id := rand.Text()
	s.upscales.mu.Lock()
	s.upscales.jobs[id] = &upscaleJob{token: bearer(r), progress: worker.UpscaleProgress{Total: len(t.tiles())}, stop: stop}
	s.upscales.mu.Unlock()
	started = true
	go func() {
		defer s.use.done(names)
		start := time.Now()
		err := s.upscale(ctx, id, req.Model, t, req.Priority == worker.PriorityInteractive)
		s.upscales.finish(id, err)
		switch {
		case errors.Is(err, context.Canceled):
			logx.Infof("upscale: %dx%d with %s stopped", width, height, req.Model)
		case err != nil:
			logx.Warnf("upscale: %dx%d with %s: %v", width, height, req.Model, err)
		default:
			logx.Infof("upscale: %dx%d with %s in %s", width, height, req.Model, time.Since(start).Round(100*time.Millisecond))
		}
	}()
	contract.WriteJSON(w, http.StatusAccepted, worker.UpscaleJob{ID: id})
}

func writeFrameError(w http.ResponseWriter, err error) {
	if errors.Is(err, worker.ErrTooLarge) {
		contract.WriteError(w, http.StatusRequestEntityTooLarge, worker.CodeTooLarge, err.Error())
		return
	}
	contract.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, err.Error())
}

// upscale runs t's tiles one after the other, each a call of its own in the
// queue, and writes the result.
func (s *Server) upscale(ctx context.Context, id, model string, t tiler, interactive bool) error {
	turn := s.upscales.batch
	if interactive {
		turn = s.upscales.interactive
	}
	if err := turn.admit(ctx, false); err != nil {
		return err
	}
	defer turn.done()
	out := image.NewRGBA(image.Rect(0, 0, t.width*t.scale, t.height*t.scale))
	tiles := t.tiles()
	for i, at := range tiles {
		pix, err := s.upscaleTile(ctx, ipc.UpscaleRequest{Model: model, Size: t.side, Tile: t.cut(at)}, interactive)
		if err != nil {
			return err
		}
		if err := t.paste(out, at, pix); err != nil {
			return err
		}
		if i < len(tiles)-1 {
			s.upscales.step(id, i+1)
		}
	}
	return writePNG(s.upscales.path(id), out)
}

func (s *Server) upscaleTile(ctx context.Context, req ipc.UpscaleRequest, interactive bool) ([]byte, error) {
	if err := s.upscales.tile.admit(ctx, interactive); err != nil {
		return nil, err
	}
	defer s.upscales.tile.done()
	if err := s.queue.admit(ctx, interactive); err != nil {
		return nil, err
	}
	defer s.queue.done()
	s.calls.Add(1)
	defer s.calls.Add(-1)
	resp, err := s.backend.Upscale(ctx, req)
	return resp.Pix, err
}

func writePNG(path string, img image.Image) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	err = (&png.Encoder{CompressionLevel: png.BestSpeed}).Encode(f, img)
	if err = cmp.Or(err, f.Close()); err != nil {
		_ = os.Remove(path)
	}
	return err
}

func (s *Server) getUpscale(w http.ResponseWriter, r *http.Request) {
	p, ok := s.upscales.of(r.PathValue("id"), bearer(r))
	if !ok {
		jobGone(w)
		return
	}
	contract.WriteJSON(w, http.StatusOK, p)
}

func (s *Server) getUpscaleResult(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	p, ok := s.upscales.of(id, bearer(r))
	switch {
	case !ok:
		jobGone(w)
		return
	case p.Error != "":
		contract.WriteError(w, http.StatusConflict, worker.CodeNotDone, "the upscale failed: "+p.Error)
		return
	case p.Done < p.Total:
		contract.WriteError(w, http.StatusConflict, worker.CodeNotDone, fmt.Sprintf("the upscale is at tile %d of %d", p.Done, p.Total))
		return
	}
	f, err := os.Open(s.upscales.path(id))
	if err != nil {
		jobGone(w)
		return
	}
	defer func() { _ = f.Close() }()
	w.Header().Set("Content-Type", "image/png")
	http.ServeContent(w, r, "", time.Time{}, f)
}

func (s *Server) deleteUpscale(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if _, ok := s.upscales.of(id, bearer(r)); !ok {
		jobGone(w)
		return
	}
	s.upscales.drop(id)
	w.WriteHeader(http.StatusNoContent)
}

func jobGone(w http.ResponseWriter) {
	contract.WriteError(w, http.StatusNotFound, worker.CodeJobGone, "no such upscale: deleted, expired, or lost with a restart")
}

// tiler cuts an RGB8 frame into squares of side px, each showing
// models.TilePad px of its neighbours, or the frame's edge repeated past it.
type tiler struct {
	pix                        []byte
	width, height, side, scale int
}

func (t tiler) core() int { return t.side - 2*models.TilePad }

// tiles are the top left corners of the tiles' cores.
func (t tiler) tiles() []image.Point {
	var out []image.Point
	for y := 0; y < t.height; y += t.core() {
		for x := 0; x < t.width; x += t.core() {
			out = append(out, image.Pt(x, y))
		}
	}
	return out
}

func (t tiler) cut(at image.Point) []byte {
	out := make([]byte, 3*t.side*t.side)
	for y := range t.side {
		row := t.pix[3*t.width*min(max(at.Y+y-models.TilePad, 0), t.height-1):][:3*t.width]
		dst := out[3*t.side*y:][:3*t.side]
		for x := range t.side {
			copy(dst[3*x:], row[3*min(max(at.X+x-models.TilePad, 0), t.width-1):][:3])
		}
	}
	return out
}

// paste puts the core of the upscaled tile pix in out.
func (t tiler) paste(out *image.RGBA, at image.Point, pix []byte) error {
	side, pad := t.side*t.scale, models.TilePad*t.scale
	if len(pix) != 3*side*side {
		return fmt.Errorf("a tile of %d bytes, not %d px a side", len(pix), side)
	}
	width, height := min(t.core(), t.width-at.X)*t.scale, min(t.core(), t.height-at.Y)*t.scale
	for y := range height {
		src := pix[3*(side*(pad+y)+pad):][:3*width]
		dst := out.Pix[out.PixOffset(at.X*t.scale, at.Y*t.scale+y):][:4*width]
		for i, j := 0, 0; i < len(src); i, j = i+3, j+4 {
			dst[j], dst[j+1], dst[j+2], dst[j+3] = src[i], src[i+1], src[i+2], 0xFF
		}
	}
	return nil
}
