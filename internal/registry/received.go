package registry

import (
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/monbooru/monworker/internal/shared/fsx"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/manifest"
)

// ErrNotTagger is a bundle carrying a file outside taggers/NAME/, or a
// tagger without its model.json.
var ErrNotTagger = errors.New("not a tagger's registry files")

var nameRe = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

// Received holds the taggers monbooru sent with the registry's signed
// manifest and the newest manifest taken, in one file read again when its
// size or modification time moves, so the inference child sees them too.
type Received struct {
	file string
	key  ed25519.PublicKey
	mu   sync.RWMutex
	kept keptFile
	m    manifest.Manifest
	size int64
	mod  time.Time
}

// keptFile keeps each tagger's files with the manifest they came with,
// which a newer one need not list.
type keptFile struct {
	manifest.Signed
	Taggers map[string]manifest.Bundle `json:"taggers"`
}

// Kept is what the worker received; empty, and taking nothing, until the
// worker opens its file.
var Kept = NewReceived("", nil)

// NewReceived reads what file keeps, checked with key; nothing is kept
// when it is missing or does not check.
func NewReceived(file string, key ed25519.PublicKey) *Received {
	r := &Received{file: file, key: key}
	r.mu.Lock()
	r.load()
	r.mu.Unlock()
	return r
}

// Caller holds r.mu for writing.
func (r *Received) load() {
	if r.file == "" {
		return
	}
	fi, err := os.Stat(r.file)
	if err != nil || fi.Size() == r.size && fi.ModTime().Equal(r.mod) {
		return
	}
	r.size, r.mod = fi.Size(), fi.ModTime()
	data, err := os.ReadFile(r.file)
	if err != nil {
		logx.Warnf("registry: %v", err)
		return
	}
	var k keptFile
	if err := json.Unmarshal(data, &k); err != nil {
		logx.Warnf("registry: %s: %v", r.file, err)
		return
	}
	m, err := manifest.Verify(r.key, k.Signed)
	if err != nil {
		logx.Warnf("registry: %s: %v", r.file, err)
		return
	}
	taggers := map[string]manifest.Bundle{}
	for name, b := range k.Taggers {
		if err := r.check(name, b); err != nil {
			logx.Warnf("registry: %s: %s: %v", r.file, name, err)
			continue
		}
		taggers[name] = b
	}
	r.kept, r.m = keptFile{Signed: k.Signed, Taggers: taggers}, m
}

// check is nil when b holds name's files alone, as its manifest lists them.
func (r *Received) check(name string, b manifest.Bundle) error {
	if _, err := b.Verify(r.key); err != nil {
		return err
	}
	byName, err := taggerFiles(b.Files)
	if err != nil {
		return err
	}
	if _, ok := byName[name]; !ok || len(byName) != 1 {
		return ErrNotTagger
	}
	return nil
}

// read takes r.mu for reading once the file is read again if it moved.
func (r *Received) read() func() {
	r.mu.Lock()
	r.load()
	r.mu.Unlock()
	r.mu.RLock()
	return r.mu.RUnlock
}

// taggerFiles groups a bundle's files by tagger, each one a model.json.
func taggerFiles(files map[string][]byte) (map[string][]string, error) {
	out := map[string][]string{}
	for p := range files {
		rest, ok := strings.CutPrefix(p, "taggers/")
		name, file, _ := strings.Cut(rest, "/")
		if !ok || !nameRe.MatchString(name) || file == "" || path.Base(file) != file || file == "." || file == ".." {
			return nil, fmt.Errorf("%s: %w", p, ErrNotTagger)
		}
		out[name] = append(out[name], p)
	}
	for name := range out {
		if _, ok := files[path.Join("taggers", name, "model.json")]; !ok {
			return nil, fmt.Errorf("%s has no model.json: %w", name, ErrNotTagger)
		}
	}
	return out, nil
}

// Accept takes a bundle once its signature and files check, it is at most
// manifest.MaxAge old and not older than the newest manifest taken, and it
// withdraws none of its taggers. Each tagger it carries, an embedded one
// included, runs with its files from then on, in place of those it ran
// with; the others keep theirs, whatever the manifest lists.
func (r *Received) Accept(b manifest.Bundle) error {
	m, err := b.Verify(r.key)
	if err != nil {
		return err
	}
	if err := m.Fresh(time.Now()); err != nil {
		return err
	}
	byName, err := taggerFiles(b.Files)
	if err != nil {
		return err
	}
	for name := range byName {
		if m.IsWithdrawn("taggers", name) {
			return fmt.Errorf("%s: %w", name, manifest.ErrWithdrawn)
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.load()
	if err := m.NotOlder(r.m.At); err != nil {
		return err
	}
	taggers := maps.Clone(r.kept.Taggers)
	if taggers == nil {
		taggers = map[string]manifest.Bundle{}
	}
	for name, paths := range byName {
		files := map[string][]byte{}
		for _, p := range paths {
			files[p] = b.Files[p]
		}
		taggers[name] = manifest.Bundle{Signed: b.Signed, Files: files}
	}
	kept := keptFile{Signed: b.Signed, Taggers: taggers}
	if r.file != "" {
		data, err := json.Marshal(kept)
		if err == nil {
			err = fsx.WriteFile(r.file, data)
		}
		if err != nil {
			return fmt.Errorf("keep the registry's files: %w", err)
		}
		if fi, err := os.Stat(r.file); err == nil {
			r.size, r.mod = fi.Size(), fi.ModTime()
		}
	}
	r.kept, r.m = kept, m
	return nil
}

// File is one of a received tagger's registry files.
func (r *Received) File(name, file string) ([]byte, bool) {
	defer r.read()()
	data, ok := r.kept.Taggers[name].Files[path.Join("taggers", name, file)]
	return data, ok
}

// Has reports whether name's received files are kept, withdrawn or not: a
// folder installed from it keeps its stock files.
func (r *Received) Has(name string) bool {
	defer r.read()()
	_, ok := r.kept.Taggers[name]
	return ok
}

// Sums is the sha256 of each of name's received files, by file name; nil
// when none is kept.
func (r *Received) Sums(name string) map[string]string {
	defer r.read()()
	b, ok := r.kept.Taggers[name]
	if !ok {
		return nil
	}
	return sums(b.Files)
}

// Taggers are the received taggers the release does not list and the
// newest manifest does not withdraw, by name.
func (r *Received) Taggers() []string {
	defer r.read()()
	var out []string
	for name := range r.kept.Taggers {
		if !slices.Contains(Taggers, name) && !r.m.IsWithdrawn("taggers", name) {
			out = append(out, name)
		}
	}
	slices.Sort(out)
	return out
}
