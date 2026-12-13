package registry

import (
	"embed"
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
