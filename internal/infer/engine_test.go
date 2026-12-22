package infer

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

func TestBudgetServesInTurnAndGivesBackACancelledShare(t *testing.T) {
	b := newBudget(4)
	ctx := context.Background()
	if err := b.acquire(ctx, 3, false); err != nil {
		t.Fatal(err)
	}
	big := make(chan error, 1)
	go func() { big <- b.acquire(ctx, 4, false) }()
	time.Sleep(20 * time.Millisecond)

	small, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	defer cancel()
	if err := b.acquire(small, 1, false); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("a later small call went ahead: %v", err)
	}
	b.release(3)
	if err := <-big; err != nil {
		t.Fatal(err)
	}
	if b.free != 0 || len(b.batch) != 0 {
		t.Errorf("free %d, waiters %d", b.free, len(b.batch))
	}
}

func TestBudgetServesAnInteractiveCallBeforeTheBatch(t *testing.T) {
	b := newBudget(4)
	ctx := context.Background()
	if err := b.acquire(ctx, 3, false); err != nil {
		t.Fatal(err)
	}
	batch := make(chan error, 1)
	go func() { batch <- b.acquire(ctx, 4, false) }()
	time.Sleep(20 * time.Millisecond)
	fits, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	if err := b.acquire(fits, 1, true); err != nil {
		t.Fatalf("an interactive call that fits waited for the batch: %v", err)
	}
	interactive := make(chan error, 1)
	go func() { interactive <- b.acquire(ctx, 4, true) }()
	time.Sleep(20 * time.Millisecond)
	b.release(3)
	b.release(1)
	if err := <-interactive; err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-batch:
		t.Errorf("the batch call went before the interactive one: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	b.release(4)
	if err := <-batch; err != nil {
		t.Fatal(err)
	}
	if b.free != 0 || len(b.interactive)+len(b.batch) != 0 {
		t.Errorf("free %d, waiters %d", b.free, len(b.interactive)+len(b.batch))
	}
}

func TestACancelledCallLetsTheNextThatFitsGo(t *testing.T) {
	b := newBudget(4)
	if err := b.acquire(context.Background(), 3, false); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	go func() { _ = b.acquire(ctx, 4, false) }()
	time.Sleep(20 * time.Millisecond)
	small := make(chan error, 1)
	go func() { small <- b.acquire(context.Background(), 1, false) }()
	time.Sleep(20 * time.Millisecond)
	cancel()
	select {
	case err := <-small:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(2 * time.Second):
		t.Error("a call whose thread is free still waits")
	}
}

func TestSessionWorkersShrinkWithTheInputArea(t *testing.T) {
	for _, tc := range []struct {
		parallel, input int
		want            int
	}{
		{4, 448, 4},
		{4, 512, 3},
		{4, 1008, 1},
		{8, 1008, 1},
	} {
		if got := sessionWorkers(tc.parallel, tc.input); got != tc.want {
			t.Errorf("sessionWorkers(%d, %d) = %d, want %d", tc.parallel, tc.input, got, tc.want)
		}
	}
}

func TestWebGPUOptionsTakeACardNumberOnly(t *testing.T) {
	for in, want := range map[string]string{"": "", "0": "0", "2": "2", "-1": "", "gpu": ""} {
		got := webgpuOptions(in)
		if got["adapterIndex"] != want || got["storageBufferCacheMode"] != "simple" {
			t.Errorf("webgpuOptions(%q) = %v, want card %q", in, got, want)
		}
	}
}

func TestARunNamingAModelThatIsNotThereIsRefused(t *testing.T) {
	e := New(Config{ModelsDir: t.TempDir(), Slots: 1, Threads: 1})
	for _, name := range []string{"missing", "../escape"} {
		if _, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{name}, Size: 2, Frames: [][]byte{make([]byte, 12)}}); err == nil {
			t.Errorf("%s: ran", name)
		}
	}
}

func TestALostDeviceFailsEveryCallAfterIt(t *testing.T) {
	e := New(Config{ModelsDir: t.TempDir(), Slots: 1, Threads: 1})
	if err := e.lostDevice(errors.New("Error running network: model.onnx: invalid input")); err != nil {
		t.Fatalf("another run error was taken for a lost device: %v", err)
	}
	measured := errors.New("Error running network: buffer_manager.cc:737 Failed to download data from buffer. wgpu::MapAsyncStatus value: 4, message: [Device] is lost.")
	if err := e.lostDevice(measured); !errors.Is(err, ipc.ErrDeviceLost) {
		t.Fatalf("the measured loss: %v", err)
	}
	_, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{"wd"}, Size: 2, Frames: [][]byte{make([]byte, 12)}})
	if !errors.Is(err, ipc.ErrDeviceLost) {
		t.Errorf("a tag call after the loss: %v", err)
	}
	if _, err := e.Upscale(context.Background(), ipc.UpscaleRequest{Model: "x4", Size: 2, Tile: make([]byte, 12)}); !errors.Is(err, ipc.ErrDeviceLost) {
		t.Errorf("an upscale after the loss: %v", err)
	}
}

func TestALostDeviceAtTheLoadFailsEveryCallAfterIt(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	lost := bytes.Replace(onnxtest.Tagger(4, 3), []byte("GlobalAveragePool"), []byte("[Device] is lost."), 1)
	writeFile(t, filepath.Join(dir, "t", "model.onnx"), string(lost))
	writeFile(t, filepath.Join(dir, "t", "tags.csv"), threeLabels)
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
	defer e.ReleaseIdle(0)
	for _, call := range []string{"the load", "the next call"} {
		_, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{"t"}, Size: 4, Frames: [][]byte{make([]byte, 48)}})
		if !errors.Is(err, ipc.ErrDeviceLost) {
			t.Errorf("%s: %v", call, err)
		}
	}
}

func requireORT(t *testing.T) {
	t.Helper()
	if _, err := os.Stat(sharedLibPath()); err != nil {
		if os.Getenv("ORT_LIB_PATH") != "" || os.Getenv("MONWORKER_TEST_MODELS") != "" {
			t.Fatalf("onnxruntime shared library: %v", err)
		}
		t.Skipf("onnxruntime shared library not available: %v", err)
	}
}

func modelsDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("MONWORKER_TEST_MODELS")
	if dir == "" {
		t.Skip("MONWORKER_TEST_MODELS is not set")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		t.Fatal(err)
	}
	return abs
}

func frameOf(t *testing.T, path string, f models.Folder) ([]byte, int) {
	t.Helper()
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = file.Close() }()
	img, _, err := image.Decode(file)
	if err != nil {
		t.Fatal(err)
	}
	size, err := f.InputSide()
	if err != nil {
		t.Fatal(err)
	}
	return rgb8(padAndResize(img, size, models.Fill(f.Profile))), size
}

func TestUnloadDropsTheModelAndTheNextCallLoadsItAgain(t *testing.T) {
	requireORT(t)
	dir := modelsDir(t)
	var f models.Folder
	for _, c := range models.Scan(dir) {
		if c.Err == nil && c.Kind == worker.KindTagger {
			f = c
			break
		}
	}
	if f.Name == "" {
		t.Fatalf("no model in %s", dir)
	}
	size, err := f.InputSide()
	if err != nil {
		t.Fatal(err)
	}
	e := New(Config{ModelsDir: dir, Slots: 1, Threads: 4, Provider: os.Getenv("MONWORKER_TEST_PROVIDER")})
	defer e.ReleaseIdle(0)
	run := func() {
		t.Helper()
		resp, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{f.Name}, Size: size, Frames: [][]byte{make([]byte, size*size*3)}})
		if err != nil || resp.Results[0][0].Err != "" {
			t.Fatalf("run: %v %+v", err, resp)
		}
	}
	run()
	if got := e.Status().Loaded; len(got) != 1 || got[0] != f.Name {
		t.Fatalf("loaded after a call: %v", got)
	}
	e.Unload(f.Name)
	if got := e.Status().Loaded; len(got) != 0 {
		t.Fatalf("loaded after the unload: %v", got)
	}
	run()
}

func TestConformance_MatchesTheReferenceScores(t *testing.T) {
	requireORT(t)
	evalDir := os.Getenv("MONWORKER_TEST_EVAL")
	if evalDir == "" {
		t.Skip("MONWORKER_TEST_EVAL is not set")
	}
	dir := modelsDir(t)
	expected, _ := filepath.Glob(filepath.Join(evalDir, "*", "expected.json"))
	ran := 0
	for _, path := range expected {
		name := filepath.Base(filepath.Dir(path))
		f := models.Open(dir, name)
		if f.Err != nil {
			t.Logf("%s: %v, skipped", name, f.Err)
			continue
		}
		var doc struct {
			Images map[string]map[string]float64 `json:"images"`
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(data, &doc); err != nil {
			t.Fatal(err)
		}
		labels, err := models.ReadLabels(f.LabelPath(), f.Profile)
		if err != nil {
			t.Fatal(err)
		}
		t.Run(name, func(t *testing.T) {
			e := New(Config{ModelsDir: dir, Slots: 1, Threads: 4, Provider: os.Getenv("MONWORKER_TEST_PROVIDER")})
			defer e.ReleaseIdle(0)
			for image, ref := range doc.Images {
				frame, size := frameOf(t, filepath.Join(evalDir, "images", image), f)
				resp, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{name}, Size: size, Frames: [][]byte{frame}})
				if err != nil || resp.Results[0][0].Err != "" {
					t.Fatalf("%s: %v %+v", image, err, resp)
				}
				got := map[string]float32{}
				fr := resp.Results[0][0]
				for j, idx := range fr.I {
					got[labels[idx].Name] = fr.S[j]
				}
				for label, want := range ref {
					if want < 0.35 {
						continue
					}
					if g := got[label]; math.Abs(float64(g)-want) > 0.05 {
						t.Errorf("%s: %s scored %.3f, reference %.3f", image, label, g, want)
					}
				}
				for label, g := range got {
					if g >= 0.5 && ref[label] < 0.4 {
						t.Errorf("%s: %s scored %.3f, reference %.3f", image, label, g, ref[label])
					}
				}
			}
		})
		ran++
	}
	if ran == 0 {
		t.Fatalf("no model of %s is installed in %s", evalDir, dir)
	}
}

func TestAProviderRuledOutHereIsRefusedWithItsReason(t *testing.T) {
	dir := t.TempDir()
	lib := filepath.Join(dir, "libonnxruntime.so")
	writeFile(t, lib, "")
	t.Setenv("ORT_LIB_PATH", lib)
	folders := t.TempDir()
	writeFile(t, filepath.Join(folders, "t", "model.onnx"), string(onnxtest.Tagger(4, 3)))
	writeFile(t, filepath.Join(folders, "t", "tags.csv"), threeLabels)
	e := New(Config{ModelsDir: folders, Provider: "tensorrt", Slots: 1, Threads: 1})
	_, err := e.Run(context.Background(), ipc.RunRequest{Models: []string{"t"}, Size: 4, Frames: [][]byte{make([]byte, 48)}})
	want := `model "t": tensorrt cannot run here: ` + ProvidersOff()["tensorrt"]
	if err == nil || err.Error() != want {
		t.Errorf("err = %v, want %s", err, want)
	}
}

func TestNoWebGPUAdapterNamesAVulkanLoaderThatDoesNotLoad(t *testing.T) {
	none := func(string) bool { return false }
	if err := noAdapter("linux", none); !strings.Contains(err.Error(), "libvulkan.so.1") {
		t.Errorf("no loader: %v", err)
	}
	for name, err := range map[string]error{
		"a loader":   noAdapter("linux", func(string) bool { return true }),
		"on Windows": noAdapter("windows", none),
	} {
		if strings.Contains(err.Error(), "libvulkan") || !strings.HasPrefix(err.Error(), "webgpu found no GPU") {
			t.Errorf("%s: %v", name, err)
		}
	}
	if loads("libvulkan-nowhere.so.1") {
		t.Error("a library that is nowhere loads")
	}
}
