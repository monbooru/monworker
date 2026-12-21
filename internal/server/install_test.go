package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/shared/worker"
)

const newWeights = "new weights"

func sha(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func installer(t *testing.T, b *fakeBackend, free int64) (*worker.Client, string) {
	t.Helper()
	weights := worker.CatalogFile{Filename: "model.onnx", Size: int64(len(newWeights)), SHA256: sha(newWeights)}
	catalog := map[string]worker.CatalogEntry{
		"wd":    {Name: "wd", Files: []worker.CatalogFile{weights, {Filename: "tags.csv"}}},
		"fresh": {Name: "fresh", Files: []worker.CatalogFile{weights, {Filename: "../evil.onnx", Size: weights.Size, SHA256: weights.SHA256}}},
	}
	c, _, dir := newWorkerWith(t, b, func(s *Server) {
		s.catalog = func(name string) (worker.CatalogEntry, bool) {
			e, ok := catalog[name]
			return e, ok
		}
		s.free = func(string) (int64, error) { return free, nil }
	})
	return c, dir
}

func statusOf(err error) (int, string) {
	var se *worker.StatusError
	if errors.As(err, &se) {
		return se.Status, se.Code
	}
	return 0, fmt.Sprint(err)
}

func put(c *worker.Client, model, file string, size int64, body string) error {
	return c.PutModelFile(context.Background(), model, file, size, strings.NewReader(body))
}

func filesIn(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		out = append(out, e.Name())
	}
	return out
}

func TestPutRefusesWhatTheCatalogDoesNotVouchFor(t *testing.T) {
	c, dir := installer(t, &fakeBackend{}, 1<<40)
	size := int64(len(newWeights))
	for _, tc := range []struct {
		name        string
		model, file string
		size        int64
		body        string
		status      int
		code        string
	}{
		{"a model out of the catalog", "nope", "model.onnx", size, newWeights, http.StatusNotFound, worker.CodeUnknownModel},
		{"a file out of its entry", "wd", "other.onnx", size, newWeights, http.StatusNotFound, worker.CodeUnknownFile},
		{"a file the catalog has no hash for", "wd", "tags.csv", size, newWeights, http.StatusNotFound, worker.CodeUnknownFile},
		{"a file outside the model's folder", "fresh", "../evil.onnx", size, newWeights, http.StatusNotFound, worker.CodeUnknownFile},
		{"a wrong length", "fresh", "model.onnx", size - 1, newWeights[1:], http.StatusBadRequest, worker.CodeBadRequest},
		{"a wrong hash", "fresh", "model.onnx", size, strings.ToUpper(newWeights), http.StatusUnprocessableEntity, worker.CodeBadHash},
		{"a wrong hash over a model in place", "wd", "model.onnx", size, strings.ToUpper(newWeights), http.StatusUnprocessableEntity, worker.CodeBadHash},
	} {
		if status, code := statusOf(put(c, tc.model, tc.file, tc.size, tc.body)); status != tc.status || code != tc.code {
			t.Errorf("%s: %d %s, want %d %s", tc.name, status, code, tc.status, tc.code)
		}
	}
	if got := filesIn(t, filepath.Join(dir, "fresh")); got != nil {
		t.Errorf("a refused model left %v", got)
	}
	if got := filesIn(t, dir); slices.Contains(got, "evil.onnx") {
		t.Errorf("a file left its model's folder: %v", got)
	}
	if got := filesIn(t, filepath.Join(dir, "wd")); !slices.Equal(got, []string{"model.onnx", "tagger.json", "tags.csv"}) {
		t.Errorf("wd holds %v after a refused file", got)
	}
	if data, _ := os.ReadFile(filepath.Join(dir, "wd", "model.onnx")); string(data) != "weights" {
		t.Errorf("a refused file replaced the weights with %q", data)
	}
}

func TestPutNeedsTheSizeAndAMarginFree(t *testing.T) {
	size := int64(len(newWeights))
	c, dir := installer(t, &fakeBackend{}, size+worker.FreeMargin-1)
	if status, code := statusOf(put(c, "fresh", "model.onnx", size, newWeights)); status != http.StatusInsufficientStorage || code != worker.CodeNoSpace {
		t.Errorf("too little space: %d %s", status, code)
	}
	if got := filesIn(t, filepath.Join(dir, "fresh")); got != nil {
		t.Errorf("a refused model left %v", got)
	}
	c, _ = installer(t, &fakeBackend{}, size+worker.FreeMargin)
	if err := put(c, "fresh", "model.onnx", size, newWeights); err != nil {
		t.Errorf("the size and the margin free: %v", err)
	}
}

func TestPutUnloadsTheModelThenKeepsTheWholeFile(t *testing.T) {
	b := &fakeBackend{}
	c, dir := installer(t, b, 1<<40)
	if err := put(c, "wd", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(filepath.Join(dir, "wd", "model.onnx")); string(data) != newWeights {
		t.Errorf("wd/model.onnx = %q", data)
	}
	if fi, err := os.Stat(filepath.Join(dir, "wd", "model.onnx")); err != nil {
		t.Error(err)
	} else if runtime.GOOS != "windows" && fi.Mode().Perm() != 0o644 {
		t.Errorf("wd/model.onnx is %v", fi.Mode())
	}
	if got := filesIn(t, filepath.Join(dir, "wd")); !slices.Equal(got, []string{"model.onnx", "tagger.json", "tags.csv"}) {
		t.Errorf("wd holds %v", got)
	}
	if !slices.Equal(b.unloaded, []string{"wd"}) {
		t.Errorf("unloaded %v", b.unloaded)
	}
	if err := put(c, "fresh", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(filepath.Join(dir, "fresh", "model.onnx")); string(data) != newWeights {
		t.Errorf("fresh/model.onnx = %q", data)
	}
}

func TestACutLeavesNoFileInPlace(t *testing.T) {
	c, dir := installer(t, &fakeBackend{}, 1<<40)
	u, _ := url.Parse(c.BaseURL)
	conn, err := net.Dial("tcp", u.Host)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(conn, "PUT %s HTTP/1.1\r\nHost: %s\r\nAuthorization: Bearer %s\r\nContent-Length: %d\r\n\r\n%s",
		worker.PathModelFile("fresh", "model.onnx"), u.Host, c.Token, len(newWeights), newWeights[:4])
	until(t, "the part to be written", func() bool { return len(filesIn(t, filepath.Join(dir, "fresh"))) == 1 })
	_ = conn.Close()
	until(t, "the part to be removed", func() bool { return filesIn(t, filepath.Join(dir, "fresh")) == nil })
}

func TestAReceiveRemovesTheTemporaryFilesAStoppedWorkerLeft(t *testing.T) {
	c, dir := installer(t, &fakeBackend{}, 1<<40)
	fresh := filepath.Join(dir, "fresh")
	if err := os.Mkdir(fresh, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{".model.onnx.2141747267", ".tags.csv.7", ".notes", ".model.onnx.bak"} {
		if err := os.WriteFile(filepath.Join(fresh, n), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := put(c, "fresh", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Fatal(err)
	}
	if got := filesIn(t, fresh); !slices.Equal(got, []string{".model.onnx.bak", ".notes", "model.onnx"}) {
		t.Errorf("fresh holds %v", got)
	}
}

func TestPutAndDeleteWaitForTheTagCallOnTheModel(t *testing.T) {
	b := &fakeBackend{block: make(chan struct{})}
	c, dir := installer(t, b, 1<<40)
	tagged := make(chan error, 1)
	go func() {
		_, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Frames: worker.FrameSpec{Size: 8}}, frames(1))
		tagged <- err
	}()
	until(t, "the tag call to run", func() bool {
		b.mu.Lock()
		defer b.mu.Unlock()
		return len(b.calls) == 1
	})
	if status, code := statusOf(put(c, "wd", "model.onnx", int64(len(newWeights)), newWeights)); status != http.StatusConflict || code != worker.CodeInUse {
		t.Errorf("a put during the call: %d %s", status, code)
	}
	if status, code := statusOf(c.DeleteModel(context.Background(), "wd")); status != http.StatusConflict || code != worker.CodeInUse {
		t.Errorf("a delete during the call: %d %s", status, code)
	}
	if err := put(c, "fresh", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Errorf("a put of another model during the call: %v", err)
	}
	b.mu.Lock()
	unloaded := slices.Clone(b.unloaded)
	b.mu.Unlock()
	if !slices.Equal(unloaded, []string{"fresh"}) {
		t.Errorf("unloaded during the call: %v", unloaded)
	}
	close(b.block)
	if err := <-tagged; err != nil {
		t.Fatal(err)
	}
	if err := put(c, "wd", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Errorf("a put after the call: %v", err)
	}
	if err := c.DeleteModel(context.Background(), "wd"); err != nil {
		t.Errorf("a delete after the call: %v", err)
	}
	if !slices.Equal(b.unloaded, []string{"fresh", "wd", "wd"}) {
		t.Errorf("unloaded %v", b.unloaded)
	}
	if got := filesIn(t, filepath.Join(dir, "wd")); got != nil {
		t.Errorf("wd still holds %v", got)
	}
}

func TestATagCallOnAModelBeingReceivedIsRefused(t *testing.T) {
	b := &fakeBackend{}
	c, dir := installer(t, b, 1<<40)
	pr, pw := io.Pipe()
	sent := make(chan error, 1)
	go func() { sent <- c.PutModelFile(context.Background(), "wd", "model.onnx", int64(len(newWeights)), pr) }()
	_, _ = pw.Write([]byte(newWeights[:4]))
	until(t, "the part to be written", func() bool { return len(filesIn(t, filepath.Join(dir, "wd"))) == 4 })
	_, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Frames: worker.FrameSpec{Size: 8}}, frames(1))
	if status, code := statusOf(err); status != http.StatusConflict || code != worker.CodeNotReady {
		t.Errorf("a tag call during the put: %d %s", status, code)
	}
	_, _ = pw.Write([]byte(newWeights[4:]))
	_ = pw.Close()
	if err := <-sent; err != nil {
		t.Fatal(err)
	}
	if _, err := c.Tag(context.Background(), worker.TagRequest{Models: []string{"wd"}, Frames: worker.FrameSpec{Size: 8}}, frames(1)); err != nil {
		t.Errorf("a tag call after the put: %v", err)
	}
}

func TestDeleteKeepsToAFolderOfTheModelsDirectory(t *testing.T) {
	c, dir := installer(t, &fakeBackend{}, 1<<40)
	outside := filepath.Join(filepath.Dir(dir), "x")
	mustWrite(t, filepath.Join(outside, "model.onnx"), "keep")
	mustWrite(t, filepath.Join(dir, "afile"), "keep")
	for _, name := range []string{"..%2Fx", "nope", "afile"} {
		req, _ := http.NewRequest(http.MethodDelete, c.BaseURL+worker.PathModel(name), nil)
		req.Header.Set("Authorization", "Bearer "+c.Token)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("delete %s: %d", name, resp.StatusCode)
		}
	}
	if _, err := os.Stat(filepath.Join(outside, "model.onnx")); err != nil {
		t.Errorf("a folder beside the models directory: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "afile")); err != nil {
		t.Errorf("a file of the models directory: %v", err)
	}
}

func TestInfoSaysTheFreeSpaceAndWhetherModelsCanBeWritten(t *testing.T) {
	c, dir := installer(t, &fakeBackend{}, 12345)
	long := time.Now().Add(-time.Hour)
	if err := os.Chtimes(dir, long, long); err != nil {
		t.Fatal(err)
	}
	info, err := c.Info(context.Background())
	if fi, _ := os.Stat(dir); runtime.GOOS != "windows" && time.Since(fi.ModTime()) < time.Minute {
		t.Error("the info wrote in the models folder")
	}
	if err != nil || info.FreeBytes == nil || *info.FreeBytes != 12345 || !info.ModelsWritable {
		t.Fatalf("info = %+v, %v", info, err)
	}
	if got := filesIn(t, dir); !slices.Equal(got, []string{"wd"}) {
		t.Errorf("the check left %v", got)
	}
	if info.ProvidersOff != nil {
		t.Errorf("no reader of the providers, yet %v", info.ProvidersOff)
	}
	c, _, _ = newWorkerWith(t, &fakeBackend{}, func(s *Server) {
		s.cfg.Models = filepath.Join(t.TempDir(), "missing")
		s.free = freeSpace
		s.ProvidersOff = func() map[string]string { return map[string]string{"cuda": "needs its library"} }
	})
	if info, err = c.Info(context.Background()); err != nil || info.FreeBytes != nil || info.ModelsWritable {
		t.Errorf("a models folder that is not there: %+v, %v", info, err)
	}
	if info.ProvidersOff["cuda"] != "needs its library" {
		t.Errorf("providers off = %v", info.ProvidersOff)
	}
}

func TestARefusedSendLeavesTheOperatorsEmptyFolder(t *testing.T) {
	c, dir := installer(t, &fakeBackend{}, 1<<40)
	link := filepath.Join(dir, "fresh")
	if err := os.Symlink(t.TempDir(), link); err != nil {
		t.Skip(err)
	}
	if status, _ := statusOf(put(c, "fresh", "model.onnx", int64(len(newWeights)), "bad weights")); status != http.StatusUnprocessableEntity {
		t.Fatalf("status = %d", status)
	}
	if _, err := os.Lstat(link); err != nil {
		t.Error(err)
	}
}
