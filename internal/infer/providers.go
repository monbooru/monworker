package infer

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strconv"

	"github.com/monbooru/monworker/internal/shared/logx"
	ort "github.com/yalue/onnxruntime_go"
)

// The caller must run a non-nil cleanup to free the provider options.
func appendExecutionProvider(opts *ort.SessionOptions, provider string) (cleanup func(), err error) {
	switch provider {
	case "cpu", "":
		return nil, nil
	case "cuda":
		// Without this ORT keeps a host copy of the weights for the
		// session's lifetime.
		if err := opts.AddSessionConfigEntry("session.use_device_allocator_for_initializers", "1"); err != nil {
			return nil, fmt.Errorf("ort session config: %w", err)
		}
		// The device arena never shrinks, and the pattern's block would sit
		// in it beside the first run's chunks, doubling the VRAM held.
		if err := opts.SetMemPattern(false); err != nil {
			return nil, fmt.Errorf("set cuda mem pattern: %w", err)
		}
		cudaOpts, err := ort.NewCUDAProviderOptions()
		if err != nil {
			return nil, fmt.Errorf("ort cuda options (ensure libonnxruntime was built with CUDA): %w", err)
		}
		// HEURISTIC skips cuDNN's multi-second exhaustive search,
		// kSameAsRequested grows the arena by the request instead of
		// doubling, and default-stream copies avoid a cross-stream sync.
		if err := cudaOpts.Update(map[string]string{
			"cudnn_conv_algo_search":    "HEURISTIC",
			"arena_extend_strategy":     "kSameAsRequested",
			"do_copy_in_default_stream": "1",
		}); err != nil {
			_ = cudaOpts.Destroy()
			return nil, fmt.Errorf("update cuda options: %w", err)
		}
		if err := opts.AppendExecutionProviderCUDA(cudaOpts); err != nil {
			_ = cudaOpts.Destroy()
			return nil, fmt.Errorf("append cuda provider: %w", err)
		}
		return func() { _ = cudaOpts.Destroy() }, nil
	case "tensorrt":
		trtOpts, err := ort.NewTensorRTProviderOptions()
		if err != nil {
			return nil, fmt.Errorf("ort tensorrt options (ensure libonnxruntime was built with TensorRT): %w", err)
		}
		if err := trtOpts.Update(map[string]string{}); err != nil {
			_ = trtOpts.Destroy()
			return nil, fmt.Errorf("update tensorrt options: %w", err)
		}
		if err := opts.AppendExecutionProviderTensorRT(trtOpts); err != nil {
			_ = trtOpts.Destroy()
			return nil, fmt.Errorf("append tensorrt provider: %w", err)
		}
		return func() { _ = trtOpts.Destroy() }, nil
	case "webgpu":
		return nil, appendWebGPU(opts)
	case "coreml":
		if err := opts.AppendExecutionProviderCoreML(0); err != nil {
			return nil, fmt.Errorf("append coreml provider: %w", err)
		}
		return nil, nil
	case "coremlv2":
		if err := opts.AppendExecutionProviderCoreMLV2(map[string]string{}); err != nil {
			return nil, fmt.Errorf("append coremlv2 provider: %w", err)
		}
		return nil, nil
	default:
		return nil, fmt.Errorf("unsupported execution provider %q", provider)
	}
}

func registerWebGPU() error {
	path := webgpuLibPath()
	if _, err := os.Stat(path); err != nil {
		return fmt.Errorf("webgpu needs %s, which is not there", path)
	}
	if _, set := os.LookupEnv("VK_LOADER_DRIVERS_DISABLE"); !set {
		_ = os.Setenv("VK_LOADER_DRIVERS_DISABLE", "*lvp*")
	}
	err := ort.RegisterExecutionProviderLibrary("webgpu", path)
	if err != nil && runtime.GOOS == "windows" {
		return fmt.Errorf("load %s, which needs the latest Microsoft Visual C++ Redistributable (x64): %w", path, err)
	}
	if err != nil {
		return fmt.Errorf("load %s: %w", path, err)
	}
	return nil
}

func appendWebGPU(opts *ort.SessionOptions) error {
	devices, err := ort.GetEpDevices()
	if err != nil {
		return fmt.Errorf("list the webgpu devices: %w", err)
	}
	i := slices.IndexFunc(devices, func(d ort.EpDevice) bool { return d.EpName() == "WebGpuExecutionProvider" })
	if i < 0 {
		return errors.New("webgpu lists no device")
	}
	return opts.AppendExecutionProviderV2(devices[i:i+1], webgpuOptions(os.Getenv("MONWORKER_WEBGPU_DEVICE_ID")))
}

func webgpuOptions(device string) map[string]string {
	o := map[string]string{"storageBufferCacheMode": "simple"}
	if device == "" {
		return o
	}
	if id, err := strconv.Atoi(device); err != nil || id < 0 {
		logx.Warnf("infer: invalid MONWORKER_WEBGPU_DEVICE_ID %q, letting webgpu pick the card", device)
		return o
	}
	o["adapterIndex"] = device
	return o
}
