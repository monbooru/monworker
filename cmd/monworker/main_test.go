package main

import (
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/monbooru/monworker/internal/config"
)

func TestStartCreatesTheModelsFolder(t *testing.T) {
	dir := t.TempDir()
	models := filepath.Join(dir, "data", "models")
	cfg := config.Config{File: filepath.Join(dir, "monworker.toml"), Cache: dir, Models: models, Listen: "127.0.0.1:-1", Parallel: 1, Threads: 1}
	if err := run(cfg); err == nil {
		t.Fatal("listened on port -1")
	}
	if fi, err := os.Stat(models); err != nil || !fi.IsDir() {
		t.Errorf("models folder: %v", err)
	}
}

func TestASecondStartLeavesTheFilesOfTheFirst(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	dir := t.TempDir()
	kept := []string{filepath.Join(dir, "models", "wd", ".model.onnx.12"), filepath.Join(dir, ".upscale-cache", "x.png")}
	for _, p := range kept {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfg := config.Config{File: filepath.Join(dir, "monworker.toml"), Cache: dir, Models: filepath.Join(dir, "models"), Listen: ln.Addr().String(), Parallel: 1, Threads: 1}
	if err := run(cfg); err == nil {
		t.Fatal("listened on a port in use")
	}
	for _, p := range kept {
		if _, err := os.Stat(p); err != nil {
			t.Error(err)
		}
	}
}

func TestHealthcheckAsksTheAddressTheWorkerListensOn(t *testing.T) {
	for listen, dial := range map[string]string{"127.0.0.1:0": "127.0.0.1:", "127.0.0.2:0": "127.0.0.2:", "0.0.0.0:0": "0.0.0.0:", ":0": ":"} {
		ln, err := net.Listen("tcp4", listen)
		if err != nil {
			t.Skip(err)
		}
		srv := &http.Server{Handler: http.HandlerFunc(func(http.ResponseWriter, *http.Request) {})}
		go func() { _ = srv.Serve(ln) }()
		_, port, _ := net.SplitHostPort(ln.Addr().String())
		check := func() int {
			return healthcheck(func(k string) string { return map[string]string{"MONWORKER_LISTEN": dial + port}[k] })
		}
		if got := check(); got != 0 {
			t.Errorf("%s: %d while it listens", listen, got)
		}
		_ = srv.Close()
		if got := check(); got != 1 {
			t.Errorf("%s: %d once stopped", listen, got)
		}
	}
}
