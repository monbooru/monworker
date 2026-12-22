package infer

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// i915Limit is how long work may wait on an Intel card of the i915 driver, 0
// for no limit or no such card. Past it the driver drops the work and reports
// nothing: https://github.com/ggml-org/llama.cpp/issues/27634
func i915Limit(root string) time.Duration {
	links, _ := filepath.Glob(filepath.Join(root, "sys/class/drm/renderD*/device/driver"))
	for _, link := range links {
		if driver, err := os.Readlink(link); err == nil && filepath.Base(driver) == "i915" {
			return i915Timeout(root)
		}
	}
	return 0
}

func i915Timeout(root string) time.Duration {
	ms := uint64(20000)
	// Only root can read the live value.
	live, err := os.ReadFile(filepath.Join(root, "sys/module/i915/parameters/request_timeout_ms"))
	if err == nil {
		if v, err := strconv.ParseUint(strings.TrimSpace(string(live)), 10, 32); err == nil {
			return time.Duration(v) * time.Millisecond
		}
	}
	boot, _ := os.ReadFile(filepath.Join(root, "proc/cmdline"))
	for _, arg := range strings.Fields(string(boot)) {
		if value, ok := strings.CutPrefix(arg, "i915.request_timeout_ms="); ok {
			if v, err := strconv.ParseUint(value, 0, 32); err == nil {
				ms = v
			}
		}
	}
	return time.Duration(ms) * time.Millisecond
}
