package infer

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/onnxtest"
)

func TestTheI915LimitFollowsTheKernelSetting(t *testing.T) {
	for _, tc := range []struct {
		name, live, boot string
		drivers          []string
		want             time.Duration
	}{
		{"no card", "", "", nil, 0},
		{"another driver", "", "i915.request_timeout_ms=5000", []string{"amdgpu", "xe"}, 0},
		{"the default", "", "quiet splash", []string{"i915"}, 20 * time.Second},
		{"beside another card", "", "", []string{"amdgpu", "i915"}, 20 * time.Second},
		{"set at boot", "", "quiet i915.request_timeout_ms=120000 splash", []string{"i915"}, 2 * time.Minute},
		{"set twice at boot", "", "i915.request_timeout_ms=1000 i915.request_timeout_ms=60000", []string{"i915"}, time.Minute},
		{"off at boot", "", "i915.request_timeout_ms=0", []string{"i915"}, 0},
		{"not a number at boot", "", "i915.request_timeout_ms=long", []string{"i915"}, 20 * time.Second},
		{"the live value first", "90000\n", "i915.request_timeout_ms=60000", []string{"i915"}, 90 * time.Second},
		{"off live", "0\n", "", []string{"i915"}, 0},
	} {
		root := t.TempDir()
		for i, driver := range tc.drivers {
			dir := filepath.Join(root, "sys/class/drm", "renderD"+string(rune('1'+i)), "device")
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink("../../../bus/pci/drivers/"+driver, filepath.Join(dir, "driver")); err != nil {
				t.Fatal(err)
			}
		}
		writeFile(t, filepath.Join(root, "proc/cmdline"), tc.boot+"\n")
		if tc.live != "" {
			writeFile(t, filepath.Join(root, "sys/module/i915/parameters/request_timeout_ms"), tc.live)
		}
		if got := i915Limit(root); got != tc.want {
			t.Errorf("%s: %s, want %s", tc.name, got, tc.want)
		}
	}
}

func TestARunPastTheI915LimitIsALostDevice(t *testing.T) {
	requireORT(t)
	dir := t.TempDir()
	installTagger(t, dir, "t", threeLabels)
	installUpscaler(t, dir, "x2", 2, onnxtest.Upscaler(2, 96))
	ctx := context.Background()
	for model, call := range map[string]func(*Engine) error{
		"t": func(e *Engine) error {
			_, err := e.Run(ctx, ipc.RunRequest{Models: []string{"t"}, Size: 8, Frames: [][]byte{orange(8)}})
			return err
		},
		"x2": func(e *Engine) error {
			_, err := e.Upscale(ctx, ipc.UpscaleRequest{Model: "x2", Size: 96, Tile: make([]byte, 3*96*96)})
			return err
		},
	} {
		t.Run(model, func(t *testing.T) {
			e := New(Config{ModelsDir: dir, Slots: 1, Threads: 1})
			defer e.ReleaseIdle(0)
			if err := call(e); err != nil {
				t.Fatalf("with no limit: %v", err)
			}
			e.sessions[model].limit = time.Hour
			if err := call(e); err != nil {
				t.Errorf("within the limit: %v", err)
			}
			e.sessions[model].limit = time.Nanosecond
			if err := call(e); !errors.Is(err, ipc.ErrDeviceLost) {
				t.Errorf("past the limit: %v", err)
			}
			e.sessions[model].limit = 0
			if err := call(e); !errors.Is(err, ipc.ErrDeviceLost) {
				t.Errorf("after the loss: %v", err)
			}
		})
	}
}
