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

// ErrNotModel is a bundle carrying a file outside taggers/NAME/ and
// upscalers/NAME/, a model without its model.json, or one whose name a
// model of the other kind has.
var ErrNotModel = errors.New("not a tagger's or an upscaler's registry files")

var nameRe = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

// Received holds the models monbooru sent with the registry's signed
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

// keptFile keeps each model's files with the manifest they came with,
// which a newer one need not list.
type keptFile struct {
	manifest.Signed
	Taggers   map[string]manifest.Bundle `json:"taggers"`
	Upscalers map[string]manifest.Bundle `json:"upscalers,omitempty"`
}

func (k *keptFile) of(dir string) *map[string]manifest.Bundle {
	if dir == upscalerDir {
		return &k.Upscalers
	}
	return &k.Taggers
}

// find returns the registry folder of the received model name and its files.
func (k *keptFile) find(name string) (string, manifest.Bundle, bool) {
	for _, dir := range modelDirs {
		if b, ok := (*k.of(dir))[name]; ok {
			return dir, b, true
		}
	}
	return "", manifest.Bundle{}, false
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
	for _, dir := range modelDirs {
		held := *k.of(dir)
		for name, b := range held {
			if err := r.check(path.Join(dir, name), b); err != nil {
				logx.Warnf("registry: %s: %s: %v", r.file, name, err)
				delete(held, name)
			}
		}
	}
	r.kept, r.m = k, m
}

// check is nil when b holds the files of the folder model alone, as its
// manifest lists them.
func (r *Received) check(model string, b manifest.Bundle) error {
	if _, err := b.Verify(r.key); err != nil {
		return err
	}
	byModel, err := modelFiles(b.Files)
	if err != nil {
		return err
	}
	if _, ok := byModel[model]; !ok || len(byModel) != 1 {
		return ErrNotModel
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

// modelFiles groups a bundle's files by model folder, each with a model.json.
func modelFiles(files map[string][]byte) (map[string][]string, error) {
	out := map[string][]string{}
	for p := range files {
		dir, rest, _ := strings.Cut(p, "/")
		name, file, _ := strings.Cut(rest, "/")
		if !slices.Contains(modelDirs, dir) || !nameRe.MatchString(name) || file == "" || path.Base(file) != file || file == "." || file == ".." {
			return nil, fmt.Errorf("%s: %w", p, ErrNotModel)
		}
		model := path.Join(dir, name)
		out[model] = append(out[model], p)
	}
	for model := range out {
		if _, ok := files[path.Join(model, "model.json")]; !ok {
			return nil, fmt.Errorf("%s has no model.json: %w", model, ErrNotModel)
		}
	}
	return out, nil
}

// Accept takes a bundle once its signature and files check, it is at most
// manifest.MaxAge old and not older than the newest manifest taken, and it
// withdraws none of its models. Each model it carries, an embedded one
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
	byModel, err := modelFiles(b.Files)
	if err != nil {
		return err
	}
	for model := range byModel {
		if dir, name := path.Split(model); m.IsWithdrawn(path.Clean(dir), name) {
			return fmt.Errorf("%s: %w", name, manifest.ErrWithdrawn)
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.load()
	if err := m.NotOlder(r.m.At); err != nil {
		return err
	}
	kept := keptFile{Signed: b.Signed, Taggers: map[string]manifest.Bundle{}, Upscalers: map[string]manifest.Bundle{}}
	maps.Copy(kept.Taggers, r.kept.Taggers)
	maps.Copy(kept.Upscalers, r.kept.Upscalers)
	for model, paths := range byModel {
		dir, name := path.Split(model)
		dir = path.Clean(dir)
		held, has := embedded(name)
		if !has {
			held, _, has = kept.find(name)
		}
		if has && held != dir {
			return fmt.Errorf("%s: %s/%s has this name: %w", model, held, name, ErrNotModel)
		}
		files := map[string][]byte{}
		for _, p := range paths {
			files[p] = b.Files[p]
		}
		(*kept.of(dir))[name] = manifest.Bundle{Signed: b.Signed, Files: files}
	}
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

// File is one of a received model's registry files.
func (r *Received) File(name, file string) ([]byte, bool) {
	defer r.read()()
	dir, b, _ := r.kept.find(name)
	data, ok := b.Files[path.Join(dir, name, file)]
	return data, ok
}

// Has reports whether name's received files are kept, withdrawn or not: a
// folder installed from it keeps its stock files.
func (r *Received) Has(name string) bool {
	defer r.read()()
	_, _, ok := r.kept.find(name)
	return ok
}

// Sums is the sha256 of each of name's received files, by file name; nil
// when none is kept.
func (r *Received) Sums(name string) map[string]string {
	defer r.read()()
	_, b, ok := r.kept.find(name)
	if !ok {
		return nil
	}
	return sums(b.Files)
}

// Taggers are the received taggers the release does not list and the
// newest manifest does not withdraw, by name.
func (r *Received) Taggers() []string { return r.listed(taggerDir) }

// Upscalers are the received upscalers, as Taggers are.
func (r *Received) Upscalers() []string { return r.listed(upscalerDir) }

func (r *Received) listed(dir string) []string {
	defer r.read()()
	var out []string
	for name := range *r.kept.of(dir) {
		if !Embeds(name) && !r.m.IsWithdrawn(dir, name) {
			out = append(out, name)
		}
	}
	slices.Sort(out)
	return out
}
