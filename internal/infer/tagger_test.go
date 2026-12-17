package infer

import (
	"context"
	"math"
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

const threeLabels = "id,name,category\n0,red,0\n1,green,0\n2,blue,0\n"

func writeFile(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func sidecar(more string) string {
	return `{"version":1,"profile":{"layout":"nchw","channels":"rgb","normalize":"div255"` + more + `}}`
}

func installTagger(t *testing.T, dir, name, labels string) {
	t.Helper()
	writeFile(t, filepath.Join(dir, name, "model.onnx"), string(onnxtest.Tagger(8, 3)))
	writeFile(t, filepath.Join(dir, name, "tags.csv"), labels)
	writeFile(t, filepath.Join(dir, name, "tagger.json"), sidecar(""))
}

func orange(side int) []byte {
	f := make([]byte, 3*side*side)
	for i := 0; i < len(f); i += 3 {
		f[i], f[i+1] = 255, 51
	}
	return f
}

func scoresOf(t *testing.T, e *Engine, name string) ipc.FrameScores {
	t.Helper()
	resp, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{name}, Size: 8, Frames: [][]byte{orange(8)}})
	if err != nil {
		t.Fatal(err)
	}
	return resp.Results[0][0]
}

func wantScores(t *testing.T, got ipc.FrameScores, labels []int32, scores ...float64) {
	t.Helper()
	ok := got.Err == "" && slices.Equal(got.I, labels) && len(got.S) == len(scores)
	for i := 0; ok && i < len(scores); i++ {
		ok = math.Abs(float64(got.S[i])-scores[i]) < 1e-4
	}
	if !ok {
		t.Errorf("scores = %+v, want %v %v", got, labels, scores)
	}
}

func TestATaggerScoresAndFollowsItsProfileOnDisk(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "m", threeLabels)
	e := New(Config{ModelsDir: dir, Slots: 2, Threads: 2})
	defer e.ReleaseIdle(0)
	wantScores(t, scoresOf(t, e, "m"), []int32{0, 1}, 1, 0.2)
	writeFile(t, filepath.Join(dir, "m", "tagger.json"), sidecar(`,"activation":"logits"`))
	wantScores(t, scoresOf(t, e, "m"), []int32{0, 1, 2}, 0.731059, 0.549834, 0.5)
	writeFile(t, filepath.Join(dir, "m", "tagger.json"), sidecar(`,"output_index":1`))
	wantScores(t, scoresOf(t, e, "m"), []int32{0, 1}, 2, 0.4)
	if e.budget.free != e.budget.total {
		t.Errorf("%d of %d threads are free after the calls", e.budget.free, e.budget.total)
	}
}

func TestNewExternalWeightsReloadTheModel(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "m", threeLabels)
	data := filepath.Join(dir, "m", "model.onnx.data")
	writeFile(t, data, "old")
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
	defer e.ReleaseIdle(0)
	_ = scoresOf(t, e, "m")
	first := e.sessions["m"]
	_ = scoresOf(t, e, "m")
	if e.sessions["m"] != first {
		t.Error("loaded again with nothing changed")
	}
	writeFile(t, data, "newer")
	_ = scoresOf(t, e, "m")
	if e.sessions["m"] == first {
		t.Error("the session of the old weights runs on")
	}
}

func TestAModelReplacedOnDiskIsLoadedAgain(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
	defer e.ReleaseIdle(0)
	for _, side := range []int{96, 160} {
		installUpscaler(t, dir, "up", 2, onnxtest.Upscaler(2, int64(side)))
		if _, err := e.Upscale(context.Background(), ipc.UpscaleRequest{Model: "up", Size: side, Tile: make([]byte, 3*side*side)}); err != nil {
			t.Errorf("%d px: %v", side, err)
		}
	}
}

func TestAReleaseWaitsForTheIdleTimeAndTheCalls(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "m", threeLabels)
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
	defer e.ReleaseIdle(0)
	_ = scoresOf(t, e, "m")
	e.mu.Lock()
	if e.ReleaseIdle(0) {
		t.Error("released while the engine is held")
	}
	e.mu.Unlock()
	if e.ReleaseIdle(time.Hour) {
		t.Error("released before the idle time")
	}
	_, done, err := e.hold(context.Background(), []string{"m"}, worker.KindTagger, 8, false)
	if err != nil {
		t.Fatal(err)
	}
	if e.ReleaseIdle(0) {
		t.Error("released under a call")
	}
	done()
	if !e.ReleaseIdle(0) || len(e.Status().Loaded) != 0 {
		t.Errorf("not released once idle: %v", e.Status().Loaded)
	}
	wantScores(t, scoresOf(t, e, "m"), []int32{0, 1}, 1, 0.2)
}

func TestLabelsThatDoNotFitTheOutputAreRefused(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "m", threeLabels+"3,extra,0\n")
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
	defer e.ReleaseIdle(0)
	if _, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{"m"}, Size: 8, Frames: [][]byte{orange(8)}}); err == nil || !strings.Contains(err.Error(), "4 labels for 3 outputs") {
		t.Errorf("4 labels over 3 outputs: %v", err)
	}
	if !e.ReleaseIdle(0) {
		t.Error("the runtime is kept after the only load failed")
	}
	writeFile(t, filepath.Join(dir, "m", "model.onnx"), string(onnxtest.Tagger(8, 0)))
	resp, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{"m"}, Size: 8, Frames: [][]byte{orange(8)}})
	if err == nil && resp.Results[0][0].Err == "" {
		t.Errorf("4 labels over 3 outputs of no declared width: %+v", resp)
	}
}

func TestAReleaseGivesTheRuntimeBackOnceItsLastModelIsUnloaded(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "m", threeLabels)
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
	_ = scoresOf(t, e, "m")
	e.Unload("m")
	if !e.ReleaseIdle(0) || e.initialized {
		t.Error("the runtime is kept with no model loaded")
	}
}

func TestAChangedModelDoesNotWaitForTheCallsOfAnother(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "busy", threeLabels)
	installTagger(t, dir, "moved", threeLabels)
	e := New(Config{ModelsDir: dir, Slots: 2, Threads: 2})
	defer e.ReleaseIdle(0)
	_ = scoresOf(t, e, "moved")
	_, done, err := e.hold(context.Background(), []string{"busy"}, worker.KindTagger, 8, false)
	if err != nil {
		t.Fatal(err)
	}
	defer done()
	writeFile(t, filepath.Join(dir, "moved", "tagger.json"), sidecar(`,"output_index":1`))
	got := make(chan ipc.FrameScores, 1)
	go func() { got <- scoresOf(t, e, "moved") }()
	select {
	case s := <-got:
		wantScores(t, s, []int32{0, 1}, 2, 0.4)
	case <-time.After(5 * time.Second):
		t.Fatal("still waiting for the other model's call")
	}
}

func TestALoadHoldsUpNoCallOnALoadedModel(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "ready", threeLabels)
	installTagger(t, dir, "slow", threeLabels)
	e := New(Config{ModelsDir: dir, Threads: 2, Slots: 2})
	defer e.ReleaseIdle(0)
	scoresOf(t, e, "ready")
	run := func(name string) chan error {
		out := make(chan error, 1)
		go func() {
			_, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{name}, Size: 8, Frames: [][]byte{orange(8)}})
			out <- err
		}()
		return out
	}
	e.loads.Lock()
	slow := run("slow")
	for deadline := time.Now().Add(2 * time.Second); ; time.Sleep(time.Millisecond) {
		e.mu.Lock()
		loading := e.loading["slow"]
		e.mu.Unlock()
		if loading {
			break
		}
		if time.Now().After(deadline) {
			e.loads.Unlock()
			t.Fatal("the load did not start")
		}
	}
	select {
	case err := <-run("ready"):
		if err != nil {
			t.Error(err)
		}
	case <-time.After(2 * time.Second):
		t.Error("a call on a loaded model waited for another's load")
	}
	if !e.Status().InUse {
		t.Error("a load is not reported busy")
	}
	if e.ReleaseIdle(0) {
		t.Error("the idle release went ahead during a load")
	}
	unloaded := make(chan struct{})
	go func() {
		e.Unload("slow")
		close(unloaded)
	}()
	select {
	case <-unloaded:
		t.Error("the unload did not wait for the load")
	case <-time.After(50 * time.Millisecond):
	}
	e.loads.Unlock()
	if err := <-slow; err != nil {
		t.Fatal(err)
	}
	<-unloaded
}
