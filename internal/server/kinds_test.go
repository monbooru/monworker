package server

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

func addUpscaler(t *testing.T, modelsDir, name string) {
	t.Helper()
	mustWrite(t, filepath.Join(modelsDir, name, "model.onnx"), string(onnxtest.Upscaler(4, 0)))
	mustWrite(t, filepath.Join(modelsDir, name, "model.json"), `{"version": 1, "kind": "upscaler", "scale": 4, "description": "test", "files": [{"url": "https://example.org/b.onnx", "filename": "b.onnx"}]}`)
}

func raw(t *testing.T, c *worker.Client, path string) string {
	t.Helper()
	req, _ := http.NewRequest(http.MethodGet, c.BaseURL+path, nil)
	req.Header.Set("Authorization", "Bearer paired")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return fmt.Sprint(resp.StatusCode, resp.Header.Get("Content-Type"), string(body))
}

type loadedBackend struct {
	fakeBackend
	loaded []string
}

func (b *loadedBackend) Status() ipc.Status { return ipc.Status{Loaded: b.loaded} }

func TestWithoutKindsTheAnswersAreThoseOfAWorkerWithoutTheUpscaler(t *testing.T) {
	b := &loadedBackend{loaded: []string{"wd"}}
	c, _, dir := newWorkerWith(t, b, func(s *Server) {
		s.free = func(string) (int64, error) { return 1 << 40, nil }
	})
	readyModel(t, c, "wd")
	paths := []string{worker.PathInfo, worker.PathModels, worker.PathCatalog}
	before := map[string]string{}
	for _, p := range paths {
		before[p] = raw(t, c, p)
	}
	b.loaded = []string{"up", "wd"}
	addUpscaler(t, dir, "up")
	readyModel(t, c, "up")
	for _, p := range paths {
		if got := raw(t, c, p); got != before[p] {
			t.Errorf("%s:\n got %s\nwant %s", p, got, before[p])
		}
		if strings.Contains(before[p], "upscale") {
			t.Errorf("%s names an upscaler: %s", p, before[p])
		}
	}
	ctx := context.Background()
	info, err := c.Info(ctx)
	if err != nil || !slices.Contains(info.Tasks, worker.TaskUpscale) || !slices.Equal(info.Loaded, []string{"up", "wd"}) {
		t.Errorf("info asked for kinds = %+v, %v", info, err)
	}
	cat, err := c.Catalog(ctx)
	if i := slices.IndexFunc(cat, func(e worker.CatalogEntry) bool { return e.Name == "up" }); err != nil || i < 0 || cat[i].Kind != worker.KindUpscaler || cat[i].Scale != 4 || cat[i].Command == "" {
		t.Errorf("the catalog asked for kinds: %+v, %v", cat, err)
	}
	if m := readyModel(t, c, "up"); m.Kind != worker.KindUpscaler || m.Scale != 4 || m.Input.Size != 576 {
		t.Errorf("the upscaler = %+v", m)
	}
}

type releasedBackend struct{ loadedBackend }

func (b *releasedBackend) ReleaseIdle(time.Duration) bool { return true }

func TestTheIdleReleaseSaysModelsUnloadedOnlyWhenSomeWere(t *testing.T) {
	var out bytes.Buffer
	log.SetOutput(&out)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	for _, loaded := range [][]string{nil, {"wd"}} {
		out.Reset()
		s := &Server{backend: &releasedBackend{loadedBackend{loaded: loaded}}}
		s.releaseIdle(time.Minute)
		if said := strings.Contains(out.String(), "models unloaded after 1m0s idle"); said != (len(loaded) > 0) {
			t.Errorf("loaded %v: %q", loaded, out.String())
		}
	}
}
