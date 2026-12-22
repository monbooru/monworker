package registry

import (
	"crypto/sha256"
	"encoding/hex"
	"path"

	"github.com/monbooru/monworker/internal/registry/legacy"
)

// Sums is the sha256 of each registry file name runs with, by file name:
// the received ones when the worker took a bundle for it, else the legacy
// ones; nil for neither.
func Sums(name string) map[string]string {
	if s := Kept.Sums(name); s != nil {
		return s
	}
	return legacy.Sums(name)
}

func sums(files map[string][]byte) map[string]string {
	out := map[string]string{}
	for p, data := range files {
		sum := sha256.Sum256(data)
		out[path.Base(p)] = hex.EncodeToString(sum[:])
	}
	return out
}
