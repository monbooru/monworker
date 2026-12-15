package registry

import (
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"io/fs"
	"path"
	"slices"

	"github.com/monbooru/monworker/internal/shared/worker"
)

//go:embed plugins/taggers plugins/upscalers
var FS embed.FS

const (
	root       = "plugins"
	TaggersDir = root + "/taggers"
)

// The registry's folders of models, which share the worker's models folder
// and so their names.
var (
	taggerDir   = worker.RegistryDir(worker.KindTagger)
	upscalerDir = worker.RegistryDir(worker.KindUpscaler)
	modelDirs   = []string{taggerDir, upscalerDir}
)

var order = []string{"wd-swinv2", "animetimm-eva02", "joytag", "pixai-v1", "wd-eva02-large-v3", "camie-v2"}

// Taggers are the embedded taggers: those of order first, the others by name.
var Taggers = taggers()

// Upscalers are the embedded upscalers, by name.
var Upscalers = folders(upscalerDir)

// embedded is the registry folder that holds the embedded model name.
func embedded(name string) (dir string, ok bool) {
	switch {
	case slices.Contains(Taggers, name):
		return taggerDir, true
	case slices.Contains(Upscalers, name):
		return upscalerDir, true
	}
	return "", false
}

// Embeds reports whether the release ships name's registry files.
func Embeds(name string) bool {
	_, ok := embedded(name)
	return ok
}

// File is one of an embedded model's registry files.
func File(name, file string) ([]byte, error) {
	dir, ok := embedded(name)
	if !ok {
		return nil, fs.ErrNotExist
	}
	return FS.ReadFile(path.Join(root, dir, name, file))
}

func folders(dir string) []string {
	var out []string
	entries, _ := fs.ReadDir(FS, path.Join(root, dir))
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, e.Name())
		}
	}
	return out
}

func taggers() []string {
	var out, rest []string
	for _, name := range order {
		if _, err := fs.Stat(FS, path.Join(TaggersDir, name)); err == nil {
			out = append(out, name)
		}
	}
	for _, name := range folders(taggerDir) {
		if !slices.Contains(order, name) {
			rest = append(rest, name)
		}
	}
	return append(out, rest...)
}

// Sums is the sha256 of each registry file name runs with, by file name:
// the received ones when the worker took a bundle for it, else the
// embedded ones; nil for neither.
func Sums(name string) map[string]string {
	if s := Kept.Sums(name); s != nil {
		return s
	}
	dir, ok := embedded(name)
	if !ok {
		return nil
	}
	entries, err := fs.ReadDir(FS, path.Join(root, dir, name))
	if err != nil {
		return nil
	}
	files := map[string][]byte{}
	for _, e := range entries {
		p := path.Join(root, dir, name, e.Name())
		if data, err := FS.ReadFile(p); err == nil && !e.IsDir() {
			files[p] = data
		}
	}
	return sums(files)
}

func sums(files map[string][]byte) map[string]string {
	out := map[string]string{}
	for p, data := range files {
		sum := sha256.Sum256(data)
		out[path.Base(p)] = hex.EncodeToString(sum[:])
	}
	return out
}
