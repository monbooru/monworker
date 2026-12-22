// Package legacy holds the registry files of six taggers whose folders were
// installed by a command, with no bundle received, so they still run.
package legacy

import (
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"io/fs"
	"path"
	"slices"
)

//go:embed taggers
var files embed.FS

const dir = "taggers"

// Taggers are the legacy taggers, in the order the catalog lists them.
var Taggers = []string{"wd-swinv2", "animetimm-eva02", "joytag", "pixai-v1", "wd-eva02-large-v3", "camie-v2"}

func Has(name string) bool { return slices.Contains(Taggers, name) }

// File is one of name's legacy files; fs.ErrNotExist for a name it does
// not hold or a file the tagger has none of.
func File(name, file string) ([]byte, error) {
	if !Has(name) {
		return nil, fs.ErrNotExist
	}
	return files.ReadFile(path.Join(dir, name, file))
}

// Sums is the sha256 of each of name's legacy files, by file name; nil for
// a name it does not hold.
func Sums(name string) map[string]string {
	if !Has(name) {
		return nil
	}
	entries, _ := files.ReadDir(path.Join(dir, name))
	out := map[string]string{}
	for _, e := range entries {
		data, _ := files.ReadFile(path.Join(dir, name, e.Name()))
		sum := sha256.Sum256(data)
		out[e.Name()] = hex.EncodeToString(sum[:])
	}
	return out
}
