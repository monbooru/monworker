package infer

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/worker"
	ort "github.com/yalue/onnxruntime_go"
)

type Config struct {
	ModelsDir string
	CacheDir  string
	Provider  string
	Threads   int
	Slots     int
}

type Engine struct {
	cfg    Config
	budget *budget

	mu          sync.Mutex
	idle        *sync.Cond
	inUse       int
	initialized bool
	sessions    map[string]*session
	loading     map[string]bool
	loads       sync.Mutex
	lastUsed    time.Time
	sinceTrim   int
	trimTimer   *time.Timer
	// lost is the first lost-device error: the device then answers runs
	// with no error and no output.
	lost atomic.Pointer[error]
}

func New(cfg Config) *Engine {
	cfg.Provider = cmp.Or(cfg.Provider, "cpu")
	cfg.Threads, cfg.Slots = max(1, cfg.Threads), max(1, cfg.Slots)
	e := &Engine{cfg: cfg, budget: newBudget(cfg.Threads), sessions: map[string]*session{}, loading: map[string]bool{}}
	e.idle = sync.NewCond(&e.mu)
	return e
}

type session struct {
	kind    string
	scale   int
	stamps  []fileStamp
	s       *ort.DynamicAdvancedSession
	opts    *ort.SessionOptions
	cleanup func()
	profile models.Profile
	size    int
	labels  int
	threads int
	calls   int
	// limit is the longest run the GPU driver lets finish, 0 for any.
	limit time.Duration
}

type fileStamp struct {
	size    int64
	modTime time.Time
}

// stampsOf is nil when one of f's files cannot be read.
func stampsOf(f models.Folder) []fileStamp {
	var out []fileStamp
	for _, path := range f.Files() {
		fi, err := os.Stat(path)
		if err != nil {
			return nil
		}
		out = append(out, fileStamp{fi.Size(), fi.ModTime()})
	}
	return out
}

func (s *session) fresh(f models.Folder) bool {
	if f.Kind != s.kind || f.Scale != s.scale {
		return false
	}
	stamps := stampsOf(f)
	return f.Err == nil && stamps != nil && slices.Equal(stamps, s.stamps) && reflect.DeepEqual(f.Profile, s.profile)
}

func (s *session) destroy() {
	_ = s.s.Destroy()
	if s.cleanup != nil {
		s.cleanup()
	}
	_ = s.opts.Destroy()
}

func (e *Engine) Run(ctx context.Context, req ipc.RunRequest) (ipc.RunResponse, error) {
	if len(req.Models) == 0 {
		return ipc.RunResponse{}, fmt.Errorf("no model named")
	}
	if err := e.lostDevice(nil); err != nil {
		return ipc.RunResponse{}, err
	}
	run, done, err := e.hold(ctx, req.Models, worker.KindTagger, req.Size, req.Interactive)
	if err != nil {
		return ipc.RunResponse{}, err
	}
	defer done()

	resp := ipc.RunResponse{Results: make([][]ipc.FrameScores, len(run))}
	for m, s := range run {
		resp.Results[m] = make([]ipc.FrameScores, len(req.Frames))
		for f, frame := range req.Frames {
			if err := ctx.Err(); err != nil {
				return ipc.RunResponse{}, err
			}
			scores, err := infer(s, frame)
			if lost := e.lostDevice(err); lost != nil {
				return ipc.RunResponse{}, lost
			}
			if err != nil {
				resp.Results[m][f].Err = err.Error()
				continue
			}
			sparse := worker.Sparse(scores)
			resp.Results[m][f].I, resp.Results[m][f].S = sparse.I, sparse.S
		}
	}
	return resp, nil
}

var lostPhrases = []string{"device] is lost", "device is lost", "device was lost", "device lost"}

// lostDevice records err when it says the device is lost, and returns the
// first such error once one was seen.
func (e *Engine) lostDevice(err error) error {
	if err != nil {
		msg := strings.ToLower(err.Error())
		if !errors.Is(err, ipc.ErrDeviceLost) && slices.ContainsFunc(lostPhrases, func(p string) bool { return strings.Contains(msg, p) }) {
			err = fmt.Errorf("%w: %v", ipc.ErrDeviceLost, err)
		}
		if errors.Is(err, ipc.ErrDeviceLost) {
			e.lost.CompareAndSwap(nil, &err)
		}
	}
	if p := e.lost.Load(); p != nil {
		return *p
	}
	return nil
}

// hold readies the sessions of names, all of one kind, for a call of size px
// frames and waits for its threads; done gives them back.
func (e *Engine) hold(ctx context.Context, names []string, kind string, size int, interactive bool) (run []*session, done func(), err error) {
	e.mu.Lock()
	run, err = e.prepare(names, kind)
	if err != nil {
		e.mu.Unlock()
		return nil, nil, err
	}
	weight := 1
	for _, s := range run {
		if s.size != size {
			e.mu.Unlock()
			return nil, nil, fmt.Errorf("model takes %d px frames, not %d", s.size, size)
		}
		weight = max(weight, s.threads)
	}
	for _, s := range run {
		s.calls++
	}
	e.inUse++
	if e.trimTimer != nil {
		e.trimTimer.Stop()
	}
	e.mu.Unlock()

	if err := e.budget.acquire(ctx, weight, interactive); err != nil {
		e.release(run)
		return nil, nil, err
	}
	return run, func() {
		e.budget.release(weight)
		e.release(run)
	}, nil
}

// prepare returns the sessions of names, loading what is missing and
// reloading what changed on disk once no call runs it. Caller holds e.mu,
// which a load lets go of: one model loads at a time, beside the calls.
func (e *Engine) prepare(names []string, kind string) ([]*session, error) {
	out := make([]*session, len(names))
	for i, name := range names {
		if err := models.ValidateName(name); err != nil {
			return nil, err
		}
		f := models.Open(e.cfg.ModelsDir, name)
		if f.Kind != kind {
			return nil, fmt.Errorf("model %q: its kind is %s, not %s", name, f.Kind, kind)
		}
		if e.loading[name] {
			for e.loading[name] {
				e.idle.Wait()
			}
			return e.prepare(names, kind)
		}
		if s := e.sessions[name]; s != nil {
			if s.fresh(f) {
				out[i] = s
				continue
			}
			if s.calls > 0 {
				for s.calls > 0 {
					e.idle.Wait()
				}
				// The wait let an unload or another call change the sessions.
				return e.prepare(names, kind)
			}
			s.destroy()
			delete(e.sessions, name)
			logx.Infof("infer: %s changed on disk, loading it again", name)
		}
		if f.Err != nil {
			return nil, fmt.Errorf("model %q: %w", name, f.Err)
		}
		if err := e.init(); err != nil {
			return nil, fmt.Errorf("model %q: %w", name, err)
		}
		e.loading[name] = true
		e.mu.Unlock()
		e.loads.Lock()
		s, err := e.load(f)
		e.loads.Unlock()
		e.mu.Lock()
		delete(e.loading, name)
		e.idle.Broadcast()
		if err != nil {
			return nil, fmt.Errorf("model %q: %w", name, cmp.Or(e.lostDevice(err), err))
		}
		e.sessions[name] = s
		// The load let an unload or another call change the sessions.
		return e.prepare(names, kind)
	}
	return out, nil
}

const minRuntime = "1.31"

// Caller holds e.mu.
func (e *Engine) init() error {
	if e.initialized {
		return nil
	}
	if why := ProvidersOff()[e.cfg.Provider]; why != "" {
		return fmt.Errorf("%s cannot run here: %s", e.cfg.Provider, why)
	}
	// CUDA caches JIT-compiled kernels under $HOME/.nv, which a container
	// loses on restart; keep them in the cache folder unless
	// CUDA_CACHE_PATH is already set.
	if e.cfg.Provider == "cuda" && os.Getenv("CUDA_CACHE_PATH") == "" && e.cfg.CacheDir != "" {
		dir := filepath.Join(e.cfg.CacheDir, ".nv-cache")
		if err := os.MkdirAll(dir, 0o755); err == nil {
			_ = os.Setenv("CUDA_CACHE_PATH", dir)
		}
	}
	_ = os.Setenv("ORT_DISABLE_TELEMETRY", "1")
	lib := sharedLibPath()
	ort.SetSharedLibraryPath(lib)
	if err := ort.InitializeEnvironment(); err != nil {
		return initError(lib, err, runtime.GOOS == "windows")
	}
	// Microsoft's Windows builds report to Microsoft unless told not to.
	if err := ort.DisableTelemetry(); err != nil {
		_ = ort.DestroyEnvironment()
		return fmt.Errorf("ort telemetry: %w", err)
	}
	if e.cfg.Provider == "webgpu" {
		if err := registerWebGPU(); err != nil {
			_ = ort.DestroyEnvironment()
			return err
		}
	}
	e.initialized = true
	return nil
}

func noAdapter(goos string, loads func(string) bool) error {
	if goos == "linux" && !loads("libvulkan.so.1") {
		return errors.New("webgpu needs the Vulkan loader, libvulkan.so.1, which does not load here (package libvulkan1 on Debian and Ubuntu)")
	}
	return errors.New("webgpu found no GPU to run on; on Linux it needs a Vulkan driver, and /dev/dri in a container")
}

// Caller holds e.loads, not e.mu.
func (e *Engine) load(f models.Folder) (_ *session, err error) {
	start := time.Now()
	s := &session{kind: f.Kind, scale: f.Scale, profile: f.Profile}
	if e.cfg.Provider == "webgpu" {
		s.limit = i915Limit("/")
	}
	// Before the reads: a write landing during the load then reloads.
	s.stamps = stampsOf(f)
	var labels []worker.Label
	if f.Kind == worker.KindTagger {
		if labels, err = models.ReadLabels(f.LabelPath(), f.Profile); err != nil {
			return nil, fmt.Errorf("read %s: %w", f.LabelFile, err)
		}
	}
	s.labels = len(labels)
	// Not ONNX Runtime's own reading, which builds a whole session for it.
	input, outputs, err := models.Ports(f.ModelPath())
	if err != nil {
		return nil, fmt.Errorf("inspect the onnx model: %w", err)
	}
	outIdx := f.Profile.OutputIndex
	if outIdx < 0 || outIdx >= len(outputs) {
		return nil, fmt.Errorf("profile output_index %d out of range (have %d)", outIdx, len(outputs))
	}
	if f.Kind == worker.KindTagger {
		if err := checkLabelWidth(outputs[outIdx].Dims, len(labels)); err != nil {
			return nil, err
		}
	}
	if s.size, err = f.InputSide(); err != nil {
		return nil, err
	}
	workers := sessionWorkers(e.cfg.Slots, s.size)
	s.threads = max(1, e.cfg.Threads/workers)

	if s.opts, err = ort.NewSessionOptions(); err != nil {
		return nil, fmt.Errorf("ort session options: %w", err)
	}
	defer func() {
		if err != nil {
			if s.cleanup != nil {
				s.cleanup()
			}
			_ = s.opts.Destroy()
		}
	}()
	if err := s.opts.SetIntraOpNumThreads(s.threads); err != nil {
		return nil, fmt.Errorf("set intra-op threads: %w", err)
	}
	if err := s.opts.SetInterOpNumThreads(1); err != nil {
		return nil, fmt.Errorf("set inter-op threads: %w", err)
	}
	// The arena keeps every concurrent Run's peak working set until the
	// session is destroyed; plain malloc lets mallocTrim hand it back.
	if err := s.opts.SetCpuMemArena(false); err != nil {
		return nil, fmt.Errorf("disable cpu mem arena: %w", err)
	}
	if s.cleanup, err = appendExecutionProvider(s.opts, e.cfg.Provider); err != nil {
		return nil, fmt.Errorf("append execution provider %q: %w", e.cfg.Provider, err)
	}
	if s.s, err = ort.NewDynamicAdvancedSession(f.ModelPath(), []string{input.Name}, []string{outputs[outIdx].Name}, s.opts); err != nil {
		if strings.Contains(err.Error(), "Failed to get a WebGPU adapter") {
			return nil, noAdapter(runtime.GOOS, loads)
		}
		return nil, fmt.Errorf("create the ort session: %w", err)
	}
	logx.Infof("infer: %s loaded on %s in %s (%d px, %d %s at once, %d %s each)", f.Name, strings.ToUpper(e.cfg.Provider),
		time.Since(start).Round(10*time.Millisecond), s.size, workers, plural(workers, "call", "calls"), s.threads, plural(s.threads, "thread", "threads"))
	return s, nil
}

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}

// Without a periodic trim a long run grows glibc's arena until the next
// idle release; trimIdle gives a burst's heap back once it ends.
const (
	trimInterval = 256
	trimIdle     = 2 * time.Second
)

func (e *Engine) release(run []*session) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, s := range run {
		s.calls--
	}
	e.idle.Broadcast()
	e.inUse--
	e.lastUsed = time.Now()
	if e.sinceTrim++; e.sinceTrim >= trimInterval {
		e.sinceTrim = 0
		mallocTrim()
	}
	if e.inUse > 0 {
		return
	}
	e.trimTimer = time.AfterFunc(trimIdle, func() {
		e.mu.Lock()
		defer e.mu.Unlock()
		if e.inUse == 0 {
			mallocTrim()
		}
	})
}

// ReleaseIdle waits for no lock: an engine someone holds is not idle.
func (e *Engine) ReleaseIdle(after time.Duration) bool {
	if !e.mu.TryLock() {
		return false
	}
	defer e.mu.Unlock()
	if e.busy() || time.Since(e.lastUsed) < after {
		return false
	}
	e.teardownLocked()
	return true
}

// Unload destroys name's session once no call runs it.
func (e *Engine) Unload(name string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for {
		if e.loading[name] {
			e.idle.Wait()
			continue
		}
		s := e.sessions[name]
		if s == nil {
			return
		}
		if s.calls == 0 {
			s.destroy()
			delete(e.sessions, name)
			logx.Infof("infer: %s unloaded", name)
			return
		}
		e.idle.Wait()
	}
}

// Caller holds e.mu.
func (e *Engine) teardownLocked() {
	for name, s := range e.sessions {
		s.destroy()
		delete(e.sessions, name)
	}
	if e.initialized {
		_ = ort.DestroyEnvironment()
		e.initialized = false
	}
	mallocTrim()
}

func (e *Engine) Status() ipc.Status {
	e.mu.Lock()
	defer e.mu.Unlock()
	return ipc.Status{
		Loaded: slices.Sorted(maps.Keys(e.sessions)),
		InUse:  e.busy(),
	}
}

// Caller holds e.mu.
func (e *Engine) busy() bool { return e.inUse > 0 || len(e.loading) > 0 }

// The -parallel setting is for 448 px inputs. A call's memory grows with its
// pixels, so a larger input runs fewer at once.
func sessionWorkers(parallel, inputSize int) int {
	const refSize = 448
	if inputSize <= refSize {
		return parallel
	}
	return max(1, parallel*refSize*refSize/(inputSize*inputSize))
}

func checkLabelWidth(dims []int64, n int) error {
	if len(dims) == 0 {
		return nil
	}
	if w := dims[len(dims)-1]; w > 0 && w != int64(n) {
		return fmt.Errorf("%d labels for %d outputs", n, w)
	}
	return nil
}

// run passes one frame through s and its output to read, which must not keep
// it: ORT frees it on return.
func (s *session) run(frame []byte, read func(shape ort.Shape, data []float32) error) error {
	tensor := acquireTensor(s.size)
	inputShape, err := buildTensor(frame, tensor, s.size, s.profile)
	if err != nil {
		releaseTensor(s.size, tensor)
		return err
	}
	inputTensor, err := ort.NewTensor(inputShape, tensor)
	if err != nil {
		releaseTensor(s.size, tensor)
		return err
	}
	// The pool gets the buffer back only after Destroy: the tensor aliases it.
	outputs := []ort.Value{nil}
	start := time.Now()
	runErr := s.s.Run([]ort.Value{inputTensor}, outputs)
	took := time.Since(start)
	_ = inputTensor.Destroy()
	releaseTensor(s.size, tensor)
	if runErr != nil {
		return runErr
	}
	defer func() { _ = outputs[0].Destroy() }()
	if s.limit > 0 && took >= s.limit {
		return fmt.Errorf("%w: the run took %s, and Intel's Linux driver drops GPU work after %s; use a lighter model or cpu, or raise i915.request_timeout_ms",
			ipc.ErrDeviceLost, took.Round(time.Second), s.limit)
	}
	outTensor, ok := outputs[0].(*ort.Tensor[float32])
	if !ok {
		return fmt.Errorf("unexpected output type: %T", outputs[0])
	}
	return read(outTensor.GetShape(), outTensor.GetData())
}

func infer(s *session, frame []byte) ([]float32, error) {
	var out []float32
	err := s.run(frame, func(_ ort.Shape, data []float32) error {
		// An output that declares no width was not checked at the load.
		if len(data) != s.labels {
			return fmt.Errorf("%d labels for %d outputs", s.labels, len(data))
		}
		out = s.scores(data)
		return nil
	})
	return out, err
}

func (s *session) scores(data []float32) []float32 {
	out := make([]float32, len(data))
	if s.profile.Activation == "logits" {
		for i, v := range data {
			out[i] = float32(1 / (1 + math.Exp(-float64(v))))
		}
		return out
	}
	copy(out, data)
	return out
}
