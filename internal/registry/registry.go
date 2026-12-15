package registry

import (
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"io/fs"
	"path"
	"slices"
)

//go:embed plugins/taggers
var FS embed.FS

const TaggersDir = "plugins/taggers"

var order = []string{"wd-swinv2", "animetimm-eva02", "joytag", "pixai-v1", "wd-eva02-large-v3", "camie-v2"}

// Taggers are the embedded taggers: those of order first, the others by name.
var Taggers = taggers()

// Embeds reports whether the release ships the tagger name.
func Embeds(name string) bool { return slices.Contains(Taggers, name) }

func taggers() []string {
	var out, rest []string
	for _, name := range order {
		if _, err := fs.Stat(FS, path.Join(TaggersDir, name)); err == nil {
			out = append(out, name)
		}
	}
	entries, _ := fs.ReadDir(FS, TaggersDir)
	for _, e := range entries {
		if e.IsDir() && !slices.Contains(order, e.Name()) {
			rest = append(rest, e.Name())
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
	if !Embeds(name) {
		return nil
	}
	entries, err := fs.ReadDir(FS, path.Join(TaggersDir, name))
	if err != nil {
		return nil
	}
	files := map[string][]byte{}
	for _, e := range entries {
		p := path.Join(TaggersDir, name, e.Name())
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
