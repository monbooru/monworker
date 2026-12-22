package infer

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"

	"github.com/monbooru/monworker/internal/shared/desktop"
)

// sharedLibPath tries the executable's directory first so a bundled
// library wins over the system one.
func sharedLibPath() string {
	if p := os.Getenv("ORT_LIB_PATH"); p != "" {
		return p
	}
	name := "libonnxruntime.so"
	var candidates []string
	if runtime.GOOS == "windows" {
		name = "onnxruntime.dll"
	}
	if dir := desktop.ExeDir(); dir != "" {
		candidates = append(candidates, filepath.Join(dir, name))
	}
	if runtime.GOOS == "windows" {
		// The working directory is a Windows loader convention.
		if wd, err := os.Getwd(); err == nil {
			candidates = append(candidates, filepath.Join(wd, name))
		}
	} else {
		candidates = append(candidates, "/usr/lib/"+name, "/usr/local/lib/"+name)
	}
	candidates = append(candidates, name)
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	return name
}

func webgpuLibPath() string {
	name := "libonnxruntime_providers_webgpu.so"
	if runtime.GOOS == "windows" {
		name = "onnxruntime_providers_webgpu.dll"
	}
	if dir := desktop.ExeDir(); dir != "" {
		path := filepath.Join(dir, name)
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}
	return filepath.Join(filepath.Dir(sharedLibPath()), name)
}

// ProvidersOff are the providers that cannot load here and why, read from
// the files on disk without loading anything. It names none when the runtime
// is not found, since the system's loader may still have it.
func ProvidersOff() map[string]string {
	lib := sharedLibPath()
	if _, err := os.Stat(lib); err != nil {
		return nil
	}
	off := map[string]string{}
	if runtime.GOOS != "darwin" {
		off["coreml"] = "CoreML runs on macOS only"
		off["coremlv2"] = off["coreml"]
	}
	if path := webgpuLibPath(); !exists(path) {
		off["webgpu"] = "needs " + filepath.Base(path) + " beside " + filepath.Base(lib)
	}
	for _, p := range []string{"cuda", "tensorrt"} {
		if runtime.GOOS == "darwin" {
			off[p] = map[string]string{"cuda": "CUDA", "tensorrt": "TensorRT"}[p] + " runs on Linux and Windows only"
			continue
		}
		name := "libonnxruntime_providers_" + p + ".so"
		if runtime.GOOS == "windows" {
			name = "onnxruntime_providers_" + p + ".dll"
		}
		if !exists(filepath.Join(filepath.Dir(lib), name)) {
			off[p] = "needs " + name + " beside " + filepath.Base(lib)
		}
	}
	return off
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// MissingRuntimeLibrary says what is wrong with the library sharedLibPath
// found, "" when it is there. Only an ORT_LIB_PATH that is not there is
// sure to fail: a bare name still goes to the system's loader.
func MissingRuntimeLibrary() string {
	path := sharedLibPath()
	if _, err := os.Stat(path); err == nil {
		return ""
	}
	name := filepath.Base(path)
	if path != name {
		return "missing " + name + " at " + path + "; no model will run"
	}
	beside := "beside the executable"
	if dir := desktop.ExeDir(); dir != "" {
		beside += " (" + dir + ")"
	}
	if runtime.GOOS == "windows" {
		return name + " is neither " + beside + " nor in the working directory; the DLL search order is tried at the first call"
	}
	return name + " is neither " + beside + " nor in /usr/lib or /usr/local/lib; the system's library path is tried at the first call"
}

const (
	errModNotFound  syscall.Errno = 126
	errProcNotFound syscall.Errno = 127
)

// initError names the Visual C++ package when Windows finds the runtime on
// disk but not a DLL, or a function, it imports.
func initError(lib string, err error, windows bool) error {
	if strings.HasSuffix(err.Error(), "ORT API base: 2") {
		return fmt.Errorf("ONNX Runtime is too old (needs %s): %s", minRuntime, lib)
	}
	var code syscall.Errno
	if windows && errors.As(err, &code) && (code == errModNotFound || code == errProcNotFound) {
		if _, statErr := os.Stat(lib); statErr == nil {
			return visualC(lib, err)
		}
	}
	return fmt.Errorf("ort init: %w", err)
}

func registerError(lib string, err error, windows bool) error {
	if windows && slices.ContainsFunc([]syscall.Errno{errModNotFound, errProcNotFound}, func(code syscall.Errno) bool {
		return strings.Contains(err.Error(), fmt.Sprintf("(Error %d:", code))
	}) {
		return visualC(lib, err)
	}
	return fmt.Errorf("load %s: %w", lib, err)
}

// The package comes first: monbooru's status bar cuts a long path.
func visualC(lib string, err error) error {
	return fmt.Errorf("install the latest Microsoft Visual C++ Redistributable (x64), which %s needs: %w", lib, err)
}
