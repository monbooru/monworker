package infer

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
)

func TestOnlyAMissingORTLibPathMeansNoModelWillRun(t *testing.T) {
	lib := filepath.Join(t.TempDir(), "libonnxruntime.so")
	t.Setenv("ORT_LIB_PATH", lib)
	if got := MissingRuntimeLibrary(); !strings.HasSuffix(got, "; no model will run") {
		t.Errorf("a missing ORT_LIB_PATH: %q", got)
	}
	if err := os.WriteFile(lib, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := MissingRuntimeLibrary(); got != "" {
		t.Errorf("a present ORT_LIB_PATH: %q", got)
	}
	t.Setenv("ORT_LIB_PATH", "libonnxruntime-nowhere.so")
	if got := MissingRuntimeLibrary(); !strings.HasSuffix(got, "is tried at the first call") {
		t.Errorf("a bare name: %q", got)
	}
}

func TestAWindowsRuntimeOnDiskThatDoesNotLoadNamesTheVisualCPackage(t *testing.T) {
	lib := filepath.Join(t.TempDir(), "onnxruntime.dll")
	if err := os.WriteFile(lib, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	loadErr := func(path string, code syscall.Errno) error {
		return fmt.Errorf("Error loading ONNX shared library \"%s\": %w", path, code)
	}
	for _, code := range []syscall.Errno{126, 127} {
		err := initError(lib, loadErr(lib, code), true)
		if !strings.HasPrefix(err.Error(), "install the latest Microsoft Visual C++ Redistributable (x64), ") || !errors.Is(err, code) {
			t.Errorf("code %d: %v", code, err)
		}
	}
	missing := filepath.Join(t.TempDir(), "onnxruntime.dll")
	for name, err := range map[string]error{
		"not on Windows":  initError(lib, loadErr(lib, 126), false),
		"not on disk":     initError(missing, loadErr(missing, 126), true),
		"another code":    initError(lib, loadErr(lib, 193), true),
		"not a load code": initError(lib, errors.New("Error setting ORT API base: 3"), true),
	} {
		if strings.Contains(err.Error(), "Visual C++") || !strings.HasPrefix(err.Error(), "ort init: ") {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := initError(lib, errors.New("Error setting ORT API base: 2"), true); !strings.HasPrefix(err.Error(), "ONNX Runtime is too old (needs 1.31): ") {
		t.Errorf("an old runtime: %v", err)
	}
}

func TestOnlyAMissingDLLOrFunctionBlamesVisualCForTheWebGPUPlugin(t *testing.T) {
	ortErr := func(code int, msg string) error {
		return fmt.Errorf("Error loading \"C:\\mw\\onnxruntime_providers_webgpu.dll\" which is missing. (Error %d: \"%s\")", code, msg)
	}
	for _, err := range []error{ortErr(126, "The specified module could not be found."), ortErr(127, "The specified procedure could not be found.")} {
		if got := registerError("plugin.dll", err, true); !strings.HasPrefix(got.Error(), "install the latest Microsoft Visual C++ Redistributable (x64), ") || !errors.Is(got, err) {
			t.Errorf("%v: %v", err, got)
		}
	}
	for name, got := range map[string]error{
		"not a DLL":      registerError("plugin.dll", ortErr(193, "%1 is not a valid Win32 application."), true),
		"not on Windows": registerError("plugin.so", ortErr(126, "The specified module could not be found."), false),
		"no load code":   registerError("plugin.dll", errors.New("ORT runtime version \"1.20.0\" is below the minimum required version \"1.24.4\""), true),
	} {
		if strings.Contains(got.Error(), "Visual C++") || !strings.HasPrefix(got.Error(), "load plugin.") {
			t.Errorf("%s: %v", name, got)
		}
	}
}

func TestAProviderIsOffWhenItsLibraryIsNotBesideTheRuntime(t *testing.T) {
	dir := t.TempDir()
	lib := filepath.Join(dir, "libonnxruntime.so")
	t.Setenv("ORT_LIB_PATH", lib)
	if off := ProvidersOff(); off != nil {
		t.Fatalf("no runtime found, yet %v", off)
	}
	for _, f := range []string{lib, filepath.Join(dir, "libonnxruntime_providers_cuda.so")} {
		if err := os.WriteFile(f, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	off := ProvidersOff()
	if _, ok := off["cpu"]; ok {
		t.Error("cpu is off")
	}
	if runtime.GOOS == "linux" {
		if _, ok := off["cuda"]; ok {
			t.Errorf("cuda is off with its library there: %q", off["cuda"])
		}
		if !strings.Contains(off["tensorrt"], "libonnxruntime_providers_tensorrt.so") || !strings.Contains(off["webgpu"], "libonnxruntime_providers_webgpu.so") {
			t.Errorf("off = %v", off)
		}
		if off["coreml"] == "" || off["coremlv2"] == "" {
			t.Errorf("coreml on linux: %v", off)
		}
	}
}
