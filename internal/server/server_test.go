package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/config"
	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/shared/worker"
)

type fakeBackend struct {
	mu       sync.Mutex
	calls    []ipc.RunRequest
	block    chan struct{}
	tiles    []ipc.UpscaleRequest
	step     chan error
	unloaded []string
	fail     error
}

func (b *fakeBackend) Run(ctx context.Context, req ipc.RunRequest) (ipc.RunResponse, error) {
	b.mu.Lock()
	b.calls = append(b.calls, req)
	block, fail := b.block, b.fail
	b.mu.Unlock()
	if fail != nil {
		return ipc.RunResponse{}, fail
	}
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return ipc.RunResponse{}, ctx.Err()
		}
	}
	resp := ipc.RunResponse{}
	for range req.Models {
		frames := make([]ipc.FrameScores, len(req.Frames))
		for i := range frames {
			frames[i] = ipc.FrameScores{I: []int32{1}, S: []float32{0.7}}
		}
		resp.Results = append(resp.Results, frames)
	}
	return resp, nil
}

func (b *fakeBackend) Upscale(ctx context.Context, req ipc.UpscaleRequest) (ipc.UpscaleResponse, error) {
	b.mu.Lock()
	b.tiles = append(b.tiles, req)
	step := b.step
	b.mu.Unlock()
	if step != nil {
		select {
		case err := <-step:
			if err != nil {
				return ipc.UpscaleResponse{}, err
			}
		case <-ctx.Done():
			return ipc.UpscaleResponse{}, ctx.Err()
		}
	}
	side := 4 * req.Size
	pix := make([]byte, 3*side*side)
	for y := range side {
		for x := range side {
			copy(pix[3*(y*side+x):], req.Tile[3*(y/4*req.Size+x/4):][:3])
		}
	}
	return ipc.UpscaleResponse{Pix: pix}, nil
}
func (b *fakeBackend) Status() ipc.Status               { return ipc.Status{Loaded: []string{"wd"}} }
func (b *fakeBackend) ReleaseIdle(_ time.Duration) bool { return false }
func (b *fakeBackend) Unload(_ context.Context, model string) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.unloaded = append(b.unloaded, model)
	return nil
}

func mustWrite(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func newWorker(t *testing.T, b Backend) (*worker.Client, *config.Store) {
	t.Helper()
	c, store, _ := newWorkerWith(t, b, nil)
	return c, store
}

func newWorkerWith(t *testing.T, b Backend, set func(*Server)) (*worker.Client, *config.Store, string) {
	t.Helper()
	dir := t.TempDir()
	mustWrite(t, filepath.Join(dir, "models", "wd", "model.onnx"), "weights")
	mustWrite(t, filepath.Join(dir, "models", "wd", "tags.csv"), "id,name,category\n0,1girl,0\n1,hatsune miku,4\n")
	mustWrite(t, filepath.Join(dir, "models", "wd", "tagger.json"), `{"version": 1, "profile": {"input_size": 8}}`)
	store, err := config.Load(filepath.Join(dir, "monworker.toml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Put(config.Pairing{URL: "http://nas:8455", Token: "mb", PeerToken: "paired"}); err != nil {
		t.Fatal(err)
	}
	cfg := config.Config{Name: "gpu-box", Models: filepath.Join(dir, "models"), Cache: dir, Provider: "cpu", Threads: 4, Parallel: 2, Token: "run-secret"}
	s := New(cfg, "v1.0.0", b, store, models.NewDigests(""))
	if set != nil {
		set(s)
	}
	srv := httptest.NewServer(s)
	t.Cleanup(srv.Close)
	return &worker.Client{BaseURL: srv.URL, Token: "paired"}, store, cfg.Models
}

func frames(n int) [][]byte {
	out := make([][]byte, n)
	for i := range out {
		out[i] = make([]byte, 8*8*3)
	}
	return out
}

func TestEveryRouteButHealthWantsAToken(t *testing.T) {
	c, _ := newWorker(t, &fakeBackend{})
	resp, err := http.Get(c.BaseURL + "/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("health: %v %v", resp, err)
	}
	_ = resp.Body.Close()
	for _, route := range []string{
		"GET " + worker.PathInfo, "GET " + worker.PathModels, "GET " + worker.PathModels + "/wd/labels",
		"PUT " + worker.PathModelFile("wd", "model.onnx"), "DELETE " + worker.PathModel("wd"),
		"GET " + worker.PathCatalog, "PUT " + worker.PathRegistry, "POST " + worker.PathTag, "POST " + worker.PathUpscale,
		"GET " + worker.PathUpscaleJob("x"), "GET " + worker.PathUpscaleResult("x"), "DELETE " + worker.PathUpscaleJob("x"),
		"POST /api/v1/pair/remove",
	} {
		method, path, _ := strings.Cut(route, " ")
		for _, tok := range []string{"", "nope"} {
			req, _ := http.NewRequest(method, c.BaseURL+path, nil)
			if tok != "" {
				req.Header.Set("Authorization", "Bearer "+tok)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil || resp.StatusCode != http.StatusUnauthorized {
				t.Fatalf("%s, token %q: %v %v", route, tok, resp, err)
			}
			_ = resp.Body.Close()
		}
	}
	for _, tok := range []string{"paired", "run-secret"} {
		if _, err := (&worker.Client{BaseURL: c.BaseURL, Token: tok}).Info(context.Background()); err != nil {
			t.Errorf("token %q: %v", tok, err)
		}
	}
}

func TestModelsAndLabelsDescribeTheFolder(t *testing.T) {
	c, _ := newWorker(t, &fakeBackend{})
	ctx := context.Background()
	var ms []worker.Model
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		var err error
		if ms, err = c.Models(ctx); err != nil {
			t.Fatal(err)
		}
		if len(ms) == 1 && ms[0].Ready {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if len(ms) != 1 || !ms[0].Ready || ms[0].Digest == "" || ms[0].Input.Size != 8 || ms[0].Labels != 2 {
		t.Fatalf("models = %+v", ms)
	}
	l, changed, err := c.Labels(ctx, "wd", "")
	if err != nil || !changed || l.Labels[1].Name != "hatsune miku" || l.Labels[1].CategoryID != 4 || l.ETag != ms[0].LabelsETag {
		t.Fatalf("labels = %+v, %v, %v", l, changed, err)
	}
	if _, changed, err := c.Labels(ctx, "wd", l.ETag); err != nil || changed {
		t.Errorf("labels by etag: changed %v, %v", changed, err)
	}
	var se *worker.StatusError
	if _, _, err := c.Labels(ctx, "..", ""); !errors.As(err, &se) || se.Status != http.StatusNotFound {
		t.Errorf("a name that leaves the folder: %v", err)
	}
	info, err := c.Info(ctx)
	if err != nil || info.Name != "gpu-box" || info.Slots != 2 || len(info.Loaded) != 1 || filepath.Base(info.ModelsDir) != "models" || !filepath.IsAbs(info.ModelsDir) {
		t.Errorf("info = %+v, %v", info, err)
	}
}

func TestTagAnswersPerModelAndFrame(t *testing.T) {
	b := &fakeBackend{}
	c, _ := newWorker(t, b)
	resp, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Priority: worker.PriorityBatch, Frames: worker.FrameSpec{Size: 8}}, frames(3))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Results[0].Model != "wd" || len(resp.Results[0].Frames) != 3 || resp.Results[0].Frames[2].S[0] != 0.7 {
		t.Errorf("resp = %+v", resp)
	}
	if len(b.calls) != 1 || b.calls[0].Size != 8 || len(b.calls[0].Frames) != 3 {
		t.Errorf("backend got %+v", b.calls)
	}
	var se *worker.StatusError
	if _, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Frames: worker.FrameSpec{Size: 4}}, [][]byte{make([]byte, 48)}); !errors.As(err, &se) || se.Status != http.StatusBadRequest {
		t.Errorf("frames of the wrong size: %v", err)
	}
	if _, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"nope"}, Frames: worker.FrameSpec{Size: 8}}, frames(1)); !errors.As(err, &se) || se.Code != worker.CodeNotReady {
		t.Errorf("a model the worker lacks: %v", err)
	}
}

func TestTagTakesPNGFramesAsTheSamePixels(t *testing.T) {
	b := &fakeBackend{}
	c, _ := newWorker(t, b)
	info, err := c.Info(context.Background())
	if err != nil || !slices.Contains(info.Formats, worker.FormatPNG) || !slices.Contains(info.Formats, worker.FormatRGB8) {
		t.Fatalf("formats = %v, %v", info.Formats, err)
	}
	sent := frames(2)
	for _, format := range []string{worker.FormatRGB8, worker.FormatPNG} {
		c.Format = format
		if _, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Frames: worker.FrameSpec{Size: 8}}, sent); err != nil {
			t.Fatalf("%s: %v", format, err)
		}
	}
	if len(b.calls) != 2 || !slices.EqualFunc(b.calls[0].Frames, b.calls[1].Frames, bytes.Equal) || !slices.EqualFunc(b.calls[1].Frames, sent, bytes.Equal) {
		t.Errorf("the backend did not get the same pixels raw and as PNG")
	}
}

func TestAGatewaysKeyLeavesTheTokenToItsHeader(t *testing.T) {
	c, _ := newWorker(t, &fakeBackend{})
	behind := &worker.Client{BaseURL: c.BaseURL, Token: "paired", Gateway: "the-gateway-key"}
	if _, err := behind.Info(context.Background()); err != nil {
		t.Errorf("the worker's token in its header, a gateway key as the bearer: %v", err)
	}
	var se *worker.StatusError
	wrong := &worker.Client{BaseURL: c.BaseURL, Token: "nope", Gateway: "paired"}
	if _, err := wrong.Info(context.Background()); !errors.As(err, &se) || se.Status != http.StatusUnauthorized {
		t.Errorf("a wrong token in the header beside a bearer that would open: %v", err)
	}
}

func TestTheCallsPriorityReachesTheChild(t *testing.T) {
	b := &fakeBackend{}
	c, _ := newWorker(t, b)
	for _, p := range []string{worker.PriorityBatch, worker.PriorityInteractive} {
		if _, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Priority: p, Frames: worker.FrameSpec{Size: 8}}, frames(1)); err != nil {
			t.Fatal(err)
		}
	}
	if len(b.calls) != 2 || b.calls[0].Interactive || !b.calls[1].Interactive {
		t.Errorf("backend got %+v", b.calls)
	}
}

func TestQueueLetsAnInteractiveCallPassTheBatch(t *testing.T) {
	q := newQueue(1, 0)
	ctx := context.Background()
	if err := q.admit(ctx, false); err != nil {
		t.Fatal(err)
	}
	order := make(chan string, 2)
	var wg sync.WaitGroup
	wg.Go(func() {
		_ = q.admit(ctx, false)
		order <- "batch"
		q.done()
	})
	time.Sleep(20 * time.Millisecond)
	wg.Go(func() {
		_ = q.admit(ctx, true)
		order <- "interactive"
		q.done()
	})
	time.Sleep(20 * time.Millisecond)
	q.done()
	wg.Wait()
	if first := <-order; first != "interactive" {
		t.Errorf("first served: %s", first)
	}
}

func TestQueueLetsAnInteractiveCallPastAFullBatch(t *testing.T) {
	q := newQueue(1, 1)
	ctx := context.Background()
	if err := q.admit(ctx, false); err != nil {
		t.Fatal(err)
	}
	fits, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	if err := q.admit(fits, true); err != nil {
		t.Fatalf("an interactive call waited for the batch: %v", err)
	}
	order := make(chan string, 2)
	var wg sync.WaitGroup
	wg.Go(func() {
		_ = q.admit(ctx, false)
		order <- "batch"
		q.done()
	})
	time.Sleep(20 * time.Millisecond)
	wg.Go(func() {
		_ = q.admit(ctx, true)
		order <- "interactive"
		q.done()
	})
	time.Sleep(20 * time.Millisecond)
	select {
	case got := <-order:
		t.Fatalf("%s went in past slots and extra", got)
	default:
	}
	q.done()
	if first := <-order; first != "interactive" {
		t.Errorf("first served: %s", first)
	}
	q.done()
	wg.Wait()
	if q.in != 0 || q.busy() {
		t.Errorf("%d calls in, busy %v, once every call is done", q.in, q.busy())
	}
}

func TestACancelledWaiterLeavesItsSlotToTheNext(t *testing.T) {
	q := newQueue(1, 0)
	if err := q.admit(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	gone, next := make(chan error, 1), make(chan error, 1)
	go func() { gone <- q.admit(ctx, false) }()
	time.Sleep(20 * time.Millisecond)
	go func() { next <- q.admit(context.Background(), false) }()
	time.Sleep(20 * time.Millisecond)
	cancel()
	if err := <-gone; !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled waiter: %v", err)
	}
	q.done()
	if err := <-next; err != nil {
		t.Error(err)
	}
	q.done()
	if q.in != 0 || q.busy() {
		t.Errorf("%d calls in, busy %v, once every call is done", q.in, q.busy())
	}
}

func TestAFailedTagCallIsA500AndGivesItsSlotBack(t *testing.T) {
	b := &fakeBackend{fail: errors.New("out of memory")}
	c, _ := newWorker(t, b)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	tag := func() error {
		_, err := c.Tag(ctx, worker.TagRequest{Models: []string{"wd"}, Frames: worker.FrameSpec{Size: 8}}, frames(1))
		return err
	}
	for range 3 {
		if status, _ := statusOf(tag()); status != http.StatusInternalServerError {
			t.Errorf("status = %d, want 500", status)
		}
	}
	b.mu.Lock()
	b.fail = nil
	b.mu.Unlock()
	if err := tag(); err != nil {
		t.Errorf("the call after: %v", err)
	}
}

func TestRemoveForgetsThePairingAndItsToken(t *testing.T) {
	c, store := newWorker(t, &fakeBackend{})
	req, _ := http.NewRequest(http.MethodPost, c.BaseURL+"/api/v1/pair/remove", nil)
	req.Header.Set("Authorization", "Bearer paired")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusNoContent {
		t.Fatalf("remove: %v %v", resp, err)
	}
	_ = resp.Body.Close()
	if len(store.Pairings()) != 0 {
		t.Errorf("pairings left: %+v", store.Pairings())
	}
	if _, err := c.Info(context.Background()); err == nil {
		t.Error("the removed token still opens the worker")
	}
}

func TestAClientThatLeavesIsNoticedWhenItsLastBytesCameApart(t *testing.T) {
	b := &fakeBackend{block: make(chan struct{})}
	defer close(b.block)
	var s *Server
	c, _, _ := newWorkerWith(t, b, func(srv *Server) { s = srv })
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	part, _ := mw.CreateFormField("request")
	_, _ = part.Write([]byte(`{"models":["wd"],"frames":{"format":"rgb8","size":8,"count":1}}`))
	part, _ = mw.CreateFormFile("frames", "frames")
	_, _ = part.Write(frames(1)[0])
	_ = mw.Close()
	conn, err := net.Dial("tcp", strings.TrimPrefix(c.BaseURL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = fmt.Fprintf(conn, "POST %s HTTP/1.1\r\nHost: w\r\nAuthorization: Bearer paired\r\nContent-Type: %s\r\nContent-Length: %d\r\n\r\n", worker.PathTag, mw.FormDataContentType(), body.Len())
	_, _ = conn.Write(body.Bytes()[:body.Len()-2])
	time.Sleep(50 * time.Millisecond)
	_, _ = conn.Write(body.Bytes()[body.Len()-2:])
	until(t, "the call to start", func() bool { b.mu.Lock(); defer b.mu.Unlock(); return len(b.calls) == 1 })
	_ = conn.Close()
	until(t, "the call to stop", func() bool { s.queue.mu.Lock(); defer s.queue.mu.Unlock(); return s.queue.in == 0 })
}
