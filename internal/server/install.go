package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/monbooru/moncore/desktop"
	"github.com/monbooru/moncore/fsx"
	"github.com/monbooru/moncore/httpx"
	"github.com/monbooru/moncore/logx"
	wireregistry "github.com/monbooru/monwire/registry"
	"github.com/monbooru/monwire/worker"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/registry"
)

// modelUse keeps a model from being changed while a tag call holds it,
// and a tag call from a model being changed.
type modelUse struct {
	mu       sync.Mutex
	calls    map[string]int
	changing map[string]bool
}

func newModelUse() *modelUse {
	return &modelUse{calls: map[string]int{}, changing: map[string]bool{}}
}

// call returns the name of a model being changed, if names holds one.
func (u *modelUse) call(names []string) (string, bool) {
	u.mu.Lock()
	defer u.mu.Unlock()
	for _, n := range names {
		if u.changing[n] {
			return n, false
		}
	}
	for _, n := range names {
		u.calls[n]++
	}
	return "", true
}

func (u *modelUse) done(names []string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	for _, n := range names {
		if u.calls[n]--; u.calls[n] <= 0 {
			delete(u.calls, n)
		}
	}
}

func (u *modelUse) change(name string) bool {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.calls[name] > 0 || u.changing[name] {
		return false
	}
	u.changing[name] = true
	return true
}

func (u *modelUse) changed(name string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	delete(u.changing, name)
}

var errBadHash = errors.New("the sha256 of what was sent is not the catalog's")

// cutReader keeps the error of a body that ended before its length.
type cutReader struct {
	r   io.Reader
	err error
}

func (c *cutReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	if err != nil && err != io.EOF {
		c.err = err
	}
	return n, err
}

func (s *Server) putFile(w http.ResponseWriter, r *http.Request) {
	name, file := r.PathValue("name"), r.PathValue("file")
	entry, ok := s.catalog(name)
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, "no model "+name+" in the catalog")
		return
	}
	i := slices.IndexFunc(entry.Files, func(f worker.CatalogFile) bool { return f.Filename == file })
	if i < 0 || !registry.PlainName(file) {
		httpx.WriteError(w, http.StatusNotFound, worker.CodeUnknownFile, "no file "+file+" in the catalog's "+name)
		return
	}
	want := entry.Files[i]
	if want.Size <= 0 || want.SHA256 == "" {
		httpx.WriteError(w, http.StatusNotFound, worker.CodeUnknownFile, "the catalog has no size and sha256 for "+name+"/"+file+": install it with its command")
		return
	}
	if r.ContentLength != want.Size {
		httpx.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, fmt.Sprintf("%s/%s is %d bytes, not %d", name, file, want.Size, r.ContentLength))
		return
	}
	if free, err := s.free(s.cfg.Models); err == nil && free < want.Size+worker.FreeMargin {
		httpx.WriteError(w, http.StatusInsufficientStorage, worker.CodeNoSpace, fmt.Sprintf("%s/%s needs %d bytes free and %d MiB more, the models folder has %d", name, file, want.Size, worker.FreeMargin>>20, free))
		return
	}
	if !s.use.change(name) {
		httpx.WriteError(w, http.StatusConflict, worker.CodeInUse, name+" is in use")
		return
	}
	defer s.use.changed(name)
	if err := s.backend.Unload(r.Context(), name); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "", "unload "+name+": "+err.Error())
		return
	}
	dir := filepath.Join(s.cfg.Models, name)
	_, missing := os.Lstat(dir)
	models.SweepFolder(dir)
	path := filepath.Join(dir, file)
	body := &cutReader{r: r.Body}
	var sum string
	err := fsx.WriteDurable(path, func(f *os.File) error {
		// The temporary file is the owner's alone; a model file is not.
		_ = f.Chmod(0o644)
		h := sha256.New()
		if _, err := io.Copy(io.MultiWriter(f, h), body); err != nil {
			return err
		}
		if sum = hex.EncodeToString(h.Sum(nil)); sum != want.SHA256 {
			return errBadHash
		}
		return nil
	})
	if err != nil {
		if missing != nil {
			_ = os.Remove(dir)
		}
		switch {
		case errors.Is(err, errBadHash):
			httpx.WriteError(w, http.StatusUnprocessableEntity, worker.CodeBadHash, name+"/"+file+": "+err.Error())
		case body.err != nil:
			logx.Infof("models: %s/%s cut short: %v", name, file, body.err)
			httpx.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, name+"/"+file+" cut short: "+body.err.Error())
		default:
			logx.Warnf("models: write %s: %v", path, err)
			httpx.WriteError(w, http.StatusInternalServerError, "", err.Error())
		}
		return
	}
	s.digests.Note(path, sum)
	logx.Infof("models: received %s/%s", name, file)
	s.dropReplaced(name)
	w.WriteHeader(http.StatusNoContent)
}

// dropReplaced removes from the folder of name, unloaded and held by the
// caller, the files its entry listed before and no longer does.
func (s *Server) dropReplaced(name string) {
	for _, path := range s.digests.Replaced(s.cfg.Models, name) {
		if err := os.Remove(path); err != nil {
			logx.Warnf("models: %v", err)
			continue
		}
		logx.Infof("models: removed %s, which the registry no longer lists", path)
	}
}

// A model a call holds is skipped.
func (s *Server) dropAllReplaced(ctx context.Context) {
	for name := range registry.Kept.Past() {
		if len(s.digests.Replaced(s.cfg.Models, name)) == 0 || !s.use.change(name) {
			continue
		}
		if err := s.backend.Unload(ctx, name); err != nil {
			logx.Warnf("models: unload %s: %v", name, err)
		} else {
			s.dropReplaced(name)
		}
		s.use.changed(name)
	}
}

const maxBundle = 4 << 20

func (s *Server) putRegistry(w http.ResponseWriter, r *http.Request) {
	var b wireregistry.Bundle
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBundle)).Decode(&b); err != nil {
		httpx.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, "not the registry's bundle: "+err.Error())
		return
	}
	for _, name := range registry.UpscalersIn(b.Files) {
		if models.OwnTagger(s.cfg.Models, name) {
			httpx.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, "a tagger's folder is named "+name+" here")
			return
		}
	}
	switch err := registry.Kept.Accept(b); {
	case errors.Is(err, wireregistry.ErrOlder):
		httpx.WriteError(w, http.StatusConflict, worker.CodeOlderManifest, err.Error())
	case errors.Is(err, wireregistry.ErrStale):
		httpx.WriteError(w, http.StatusConflict, worker.CodeStaleManifest, "the registry's signed list is more than 7 days old")
	case errors.Is(err, wireregistry.ErrWithdrawn):
		httpx.WriteError(w, http.StatusUnprocessableEntity, worker.CodeWithdrawn, err.Error())
	case errors.Is(err, registry.ErrNotModel):
		httpx.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, err.Error())
	case errors.Is(err, wireregistry.ErrSignature), errors.Is(err, wireregistry.ErrFormat), errors.Is(err, wireregistry.ErrNotListed):
		httpx.WriteError(w, http.StatusUnprocessableEntity, worker.CodeBadManifest, err.Error())
	case err != nil:
		logx.Warnf("registry: %v", err)
		httpx.WriteError(w, http.StatusInternalServerError, "", err.Error())
	default:
		if len(b.Files) == 0 {
			logx.Infof("registry: took the signed manifest")
		} else {
			logx.Infof("registry: took the signed manifest with %s", strings.Join(slices.Sorted(maps.Keys(b.Files)), ", "))
		}
		s.dropAllReplaced(r.Context())
		w.WriteHeader(http.StatusNoContent)
	}
}

func (s *Server) deleteModel(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	dir := filepath.Join(s.cfg.Models, name)
	if fi, err := os.Stat(dir); models.ValidateName(name) != nil || err != nil || !fi.IsDir() {
		httpx.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, "no model "+name)
		return
	}
	if !s.use.change(name) {
		httpx.WriteError(w, http.StatusConflict, worker.CodeInUse, name+" is in use")
		return
	}
	defer s.use.changed(name)
	if err := s.backend.Unload(r.Context(), name); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "", "unload "+name+": "+err.Error())
		return
	}
	if err := os.RemoveAll(dir); err != nil {
		logx.Warnf("models: remove %s: %v", dir, err)
		httpx.WriteError(w, http.StatusInternalServerError, "", err.Error())
		return
	}
	logx.Infof("models: removed %s", name)
	w.WriteHeader(http.StatusNoContent)
}

func freeSpace(dir string) (int64, error) {
	_, free, err := desktop.DiskUsage(dir)
	return int64(free), err
}
