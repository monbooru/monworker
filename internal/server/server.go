// Package server is the worker's front: it serves monbooru's calls over
// HTTP, lists the model folders, queues the tag calls and hands them to
// the inference child. It never loads ONNX Runtime.
package server

import (
	"context"
	"crypto/subtle"
	"errors"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"slices"
	"time"

	"github.com/monbooru/monworker/internal/config"
	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/shared/contract"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/worker"
)

// APIVersion moves on any change to /v1 a paired monbooru would trip
// over; MinPeerAPI is the oldest monbooru API it still answers.
const (
	APIVersion = 1
	MinPeerAPI = 1
)

type Backend interface {
	Run(ctx context.Context, req ipc.RunRequest) (ipc.RunResponse, error)
	Upscale(ctx context.Context, req ipc.UpscaleRequest) (ipc.UpscaleResponse, error)
	Status() ipc.Status
	ReleaseIdle(after time.Duration) bool
	Unload(ctx context.Context, model string) error
}

type Server struct {
	cfg      config.Config
	version  string
	backend  Backend
	store    *config.Store
	digests  *models.Digests
	queue    *queue
	use      *modelUse
	upscales *upscales
	ctx      context.Context
	stop     context.CancelFunc
	catalog  func(name string) (worker.CatalogEntry, bool)
	free     func(dir string) (int64, error)
	mux      *http.ServeMux
	// ProvidersOff reads which providers cannot load here.
	ProvidersOff func() map[string]string
}

func New(cfg config.Config, version string, backend Backend, store *config.Store, digests *models.Digests) *Server {
	s := &Server{cfg: cfg, version: version, backend: backend, store: store, digests: digests, queue: newQueue(cfg.Parallel, cfg.Parallel),
		use: newModelUse(), upscales: newUpscales(filepath.Join(cfg.Cache, ".upscale-cache")), catalog: func(name string) (worker.CatalogEntry, bool) { return models.Listed(cfg.Models, name) }, free: freeSpace, mux: http.NewServeMux()}
	s.ctx, s.stop = context.WithCancel(context.Background())
	s.mux.HandleFunc("GET /health", s.health)
	s.mux.HandleFunc("GET "+worker.PathInfo, s.auth(s.info))
	s.mux.HandleFunc("GET "+worker.PathModels, s.auth(s.models))
	s.mux.HandleFunc("GET "+worker.PathModels+"/{name}/labels", s.auth(s.labels))
	s.mux.HandleFunc("PUT "+worker.PathModelFile("{name}", "{file}"), s.auth(s.putFile))
	s.mux.HandleFunc("DELETE "+worker.PathModel("{name}"), s.auth(s.deleteModel))
	s.mux.HandleFunc("GET "+worker.PathCatalog, s.auth(s.listCatalog))
	s.mux.HandleFunc("PUT "+worker.PathRegistry, s.auth(s.putRegistry))
	s.mux.HandleFunc("POST "+worker.PathTag, s.auth(s.tag))
	s.mux.HandleFunc("POST "+worker.PathUpscale, s.auth(s.postUpscale))
	s.mux.HandleFunc("GET "+worker.PathUpscaleJob("{id}"), s.auth(s.getUpscale))
	s.mux.HandleFunc("GET "+worker.PathUpscaleResult("{id}"), s.auth(s.getUpscaleResult))
	s.mux.HandleFunc("DELETE "+worker.PathUpscaleJob("{id}"), s.auth(s.deleteUpscale))
	s.mux.HandleFunc("POST /api/v1/pair/remove", s.auth(s.pairRemove))
	return s
}

// StopUpscales cancels the upscales, those still to come too.
func (s *Server) StopUpscales() { s.stop() }

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	s.mux.ServeHTTP(w, r)
	logx.Debugf("%s %s %s", r.Method, r.URL.Path, time.Since(start).Round(time.Millisecond))
}

func bearer(r *http.Request) string { return worker.BearerToken(r) }

// allowed is the run's secret or a token a paired monbooru calls with.
func (s *Server) allowed(tok string) bool {
	if tok == "" {
		return false
	}
	if s.cfg.Token != "" && subtle.ConstantTimeCompare([]byte(tok), []byte(s.cfg.Token)) == 1 {
		return true
	}
	return slices.ContainsFunc(s.store.Pairings(), func(p config.Pairing) bool {
		return p.PeerToken != "" && subtle.ConstantTimeCompare([]byte(tok), []byte(p.PeerToken)) == 1
	})
}

func (s *Server) auth(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.allowed(bearer(r)) {
			contract.WriteError(w, http.StatusUnauthorized, worker.CodeUnauthorized, "a token from a pairing is required")
			return
		}
		h(w, r)
	}
}

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	contract.WriteJSON(w, http.StatusOK, contract.Health{App: contract.AppMonworker, Status: "ok", Version: s.version, API: APIVersion, MinPeerAPI: MinPeerAPI})
}

func (s *Server) info(w http.ResponseWriter, r *http.Request) {
	st := s.backend.Status()
	asked := worker.AskedKinds(r)
	info := worker.Info{
		Name:           s.cfg.Name,
		Version:        s.version,
		Provider:       s.cfg.Provider,
		Providers:      []string{s.cfg.Provider},
		Threads:        s.cfg.Threads,
		Slots:          s.cfg.Parallel,
		ModelsDir:      absDir(s.cfg.Models),
		ModelsWritable: writable(s.cfg.Models),
		Tasks:          []string{worker.TaskTag},
		Formats:        []string{worker.FormatRGB8, worker.FormatPNG},
		Loaded:         []string{},
		Busy:           st.InUse || s.queue.busy(),
	}
	if s.ProvidersOff != nil {
		info.ProvidersOff = s.ProvidersOff()
	}
	if asked(worker.KindUpscaler) {
		info.Tasks = append(info.Tasks, worker.TaskUpscale)
	}
	for _, name := range st.Loaded {
		if asked(models.KindOf(s.cfg.Models, name)) {
			info.Loaded = append(info.Loaded, name)
		}
	}
	if free, err := s.free(s.cfg.Models); err == nil {
		info.FreeBytes = &free
	}
	contract.WriteJSON(w, http.StatusOK, info)
}

func (s *Server) models(w http.ResponseWriter, r *http.Request) {
	out := []worker.Model{}
	asked := worker.AskedKinds(r)
	for _, f := range models.Scan(s.cfg.Models) {
		if !asked(f.Kind) {
			continue
		}
		digest, err := s.digests.Of(f)
		out = append(out, f.Describe(s.cfg.Models, digest, err))
	}
	contract.WriteJSON(w, http.StatusOK, out)
}

func (s *Server) labels(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	if models.ValidateName(name) != nil {
		contract.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, "no model "+name)
		return
	}
	f := models.Open(s.cfg.Models, name)
	l, err := f.Labels(s.cfg.Models)
	if err != nil {
		contract.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, err.Error())
		return
	}
	w.Header().Set("ETag", l.ETag)
	if r.Header.Get("If-None-Match") == l.ETag {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	contract.WriteJSON(w, http.StatusOK, l)
}

func (s *Server) listCatalog(w http.ResponseWriter, r *http.Request) {
	out := []worker.CatalogEntry{}
	asked := worker.AskedKinds(r)
	for _, e := range models.Catalog(s.cfg.Models) {
		if asked(e.Kind) {
			e.Differs = s.digests.Differs(s.cfg.Models, e)
			out = append(out, e)
		}
	}
	contract.WriteJSON(w, http.StatusOK, out)
}

func (s *Server) tag(w http.ResponseWriter, r *http.Request) {
	req, frames, err := worker.ReadTag(r)
	if err != nil {
		contract.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, err.Error())
		return
	}
	// A client that leaves is noticed only once the body is read to its end,
	// past the last boundary.
	_, _ = io.Copy(io.Discard, io.LimitReader(r.Body, 4096))
	if name, ok := s.use.call(req.Models); !ok {
		contract.WriteError(w, http.StatusConflict, worker.CodeNotReady, name+" is being installed or removed")
		return
	}
	defer s.use.done(req.Models)
	for _, name := range req.Models {
		if models.ValidateName(name) != nil {
			contract.WriteError(w, http.StatusNotFound, worker.CodeUnknownModel, "no model "+name)
			return
		}
		f := models.Open(s.cfg.Models, name)
		if f.Kind != worker.KindTagger {
			contract.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, name+" is no tagger: its kind is "+f.Kind)
			return
		}
		if f.Err != nil {
			contract.WriteError(w, http.StatusConflict, worker.CodeNotReady, name+": "+f.Err.Error())
			return
		}
		size, err := f.InputSide()
		if err != nil {
			contract.WriteError(w, http.StatusConflict, worker.CodeNotReady, name+": "+err.Error())
			return
		}
		if size != req.Frames.Size {
			contract.WriteError(w, http.StatusBadRequest, worker.CodeBadRequest, fmt.Sprintf("model %s takes frames of %d px", name, size))
			return
		}
	}
	ctx := r.Context()
	if err := s.queue.admit(ctx, req.Priority == worker.PriorityInteractive); err != nil {
		return
	}
	resp, err := s.backend.Run(ctx, ipc.RunRequest{Models: req.Models, Size: req.Frames.Size, Frames: frames, Interactive: req.Priority == worker.PriorityInteractive})
	s.queue.done()
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return
		}
		logx.Warnf("tag: %v", err)
		contract.WriteError(w, http.StatusInternalServerError, "", err.Error())
		return
	}
	out := worker.TagResponse{Results: make([]worker.ModelScores, len(req.Models))}
	for m, name := range req.Models {
		out.Results[m].Model = name
		out.Results[m].Frames = make([]worker.FrameScores, len(resp.Results[m]))
		for f, fr := range resp.Results[m] {
			out.Results[m].Frames[f] = worker.FrameScores{I: nonNilI(fr.I), S: nonNilS(fr.S), Err: fr.Err}
		}
	}
	contract.WriteJSON(w, http.StatusOK, out)
}

func nonNilI(v []int32) []int32 {
	if v == nil {
		return []int32{}
	}
	return v
}

func nonNilS(v []float32) []float32 {
	if v == nil {
		return []float32{}
	}
	return v
}

func (s *Server) pairRemove(w http.ResponseWriter, r *http.Request) {
	found, err := s.store.RemoveByPeerToken(bearer(r))
	if err != nil {
		contract.WriteError(w, http.StatusInternalServerError, "", err.Error())
		return
	}
	if found {
		logx.Infof("pair: monbooru removed this worker")
	}
	w.WriteHeader(http.StatusNoContent)
}

// Idle runs the idle release until ctx ends: the child is stopped once
// its models have gone unused for idle, 0 meaning half a minute.
func (s *Server) Idle(ctx context.Context, idle time.Duration) {
	every := time.Minute
	if idle <= 0 {
		idle, every = 30*time.Second, 10*time.Second
	}
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			s.releaseIdle(idle)
		}
	}
}

func (s *Server) releaseIdle(idle time.Duration) {
	loaded := len(s.backend.Status().Loaded) > 0
	if s.backend.ReleaseIdle(idle) && loaded {
		logx.Infof("infer: models unloaded after %s idle", idle)
	}
}

func absDir(dir string) string {
	if abs, err := filepath.Abs(dir); err == nil {
		return abs
	}
	return dir
}
