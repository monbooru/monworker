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
	"github.com/monbooru/monworker/internal/shared/worker"
)

// ErrNotModel is a bundle carrying a file that is neither under
// taggers/NAME/ nor a plugins/NAME.json declaring an upscaler, a tagger
// without its model.json, or a model whose name one of the other kind has.
var ErrNotModel = errors.New("not a tagger's registry files, nor a plugin's that declares an upscaler")

const (
	taggersDir = "taggers"
	pluginsDir = "plugins"
	modelFile  = "model.json"
)

var nameRe = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

// Received holds the models monbooru sent with the registry's signed
// manifest and the newest manifest taken, in one file read again when its
// size or modification time moves, so the inference child sees them too.
type Received struct {
	file      string
	key       ed25519.PublicKey
	mu        sync.RWMutex
	kept      keptFile
	upscalers map[string]upscaler
	m         manifest.Manifest
	size      int64
	mod       time.Time
}

// keptFile keeps each model's files with the manifest they came with,
// which a newer one need not list: a tagger's by its name, an upscaler's
// by its name, then by plugin.
type keptFile struct {
	manifest.Signed
	Taggers   map[string]manifest.Bundle            `json:"taggers"`
	Upscalers map[string]map[string]manifest.Bundle `json:"plugin_models,omitempty"`
}

// upscaler is a received one as the plugin file that came last declares it,
// one the registry did not withdraw first.
type upscaler struct {
	doc    []byte
	sums   map[string]string
	plugin string
	at     time.Time
	listed bool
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
	maps.DeleteFunc(k.Taggers, func(name string, b manifest.Bundle) bool {
		_, err := b.Verify(r.key)
		if err == nil {
			err = checkTagger(name, b.Files)
		}
		if err != nil {
			logx.Warnf("registry: %s: %s: %v", r.file, name, err)
		}
		return err != nil
	})
	for name, byPlugin := range k.Upscalers {
		maps.DeleteFunc(byPlugin, func(plugin string, b manifest.Bundle) bool {
			_, err := b.Verify(r.key)
			if _, ok := declared(plugin, b.Files)[name]; err == nil && !ok {
				err = ErrNotModel
			}
			if err != nil {
				logx.Warnf("registry: %s: %s of plugin %s: %v", r.file, name, plugin, err)
			}
			return err != nil
		})
	}
	r.take(k, m)
}

// checkTagger is nil when files are the tagger name's alone.
func checkTagger(name string, files map[string][]byte) error {
	g, err := group(files)
	if err == nil && (len(g.taggers) != 1 || g.taggers[name] == nil || len(g.plugins) > 0) {
		err = ErrNotModel
	}
	return err
}

// declared are the upscalers the plugin's file declares, by name.
func declared(plugin string, files map[string][]byte) map[string]worker.ModelFile {
	models, err := worker.PluginModels(files[pluginPath(plugin)])
	if err != nil {
		return nil
	}
	out := map[string]worker.ModelFile{}
	for _, m := range models {
		if m.Kind == worker.KindUpscaler && nameRe.MatchString(m.Name) {
			out[m.Name] = m.ModelFile()
		}
	}
	return out
}

func pluginPath(name string) string { return pluginsDir + "/" + name + ".json" }

// take makes k what is kept, m its manifest. Caller holds r.mu for writing.
func (r *Received) take(k keptFile, m manifest.Manifest) {
	r.kept, r.m = k, m
	r.upscalers = map[string]upscaler{}
	for name, byPlugin := range k.Upscalers {
		for _, plugin := range slices.Sorted(maps.Keys(byPlugin)) {
			b := byPlugin[plugin]
			its, err := manifest.Verify(r.key, b.Signed)
			if err != nil {
				continue
			}
			u := upscaler{sums: sums(b.Files), plugin: plugin, at: its.At, listed: !m.IsWithdrawn(pluginsDir, plugin)}
			best, ok := r.upscalers[name]
			if ok && (best.listed && !u.listed || best.listed == u.listed && !u.at.After(best.at)) {
				continue
			}
			u.doc, _ = json.Marshal(declared(plugin, b.Files)[name])
			r.upscalers[name] = u
		}
	}
}

// read takes r.mu for reading once the file is read again if it moved.
func (r *Received) read() func() {
	r.mu.Lock()
	r.load()
	r.mu.Unlock()
	r.mu.RLock()
	return r.mu.RUnlock
}

// grouped is a bundle's files, by tagger then path, and the upscalers of
// each plugin it carries.
type grouped struct {
	taggers map[string]map[string][]byte
	plugins map[string]map[string]worker.ModelFile
}

func group(files map[string][]byte) (grouped, error) {
	g := grouped{taggers: map[string]map[string][]byte{}, plugins: map[string]map[string]worker.ModelFile{}}
	for p, data := range files {
		dir, rest, _ := strings.Cut(p, "/")
		if plugin, ok := strings.CutSuffix(rest, ".json"); ok && dir == pluginsDir && nameRe.MatchString(plugin) {
			if g.plugins[plugin] = declared(plugin, files); len(g.plugins[plugin]) == 0 {
				return g, fmt.Errorf("%s declares no upscaler: %w", p, ErrNotModel)
			}
			continue
		}
		name, file, _ := strings.Cut(rest, "/")
		if dir != taggersDir || !nameRe.MatchString(name) || file == "" || path.Base(file) != file || file == "." || file == ".." {
			return g, fmt.Errorf("%s: %w", p, ErrNotModel)
		}
		if g.taggers[name] == nil {
			g.taggers[name] = map[string][]byte{}
		}
		g.taggers[name][p] = data
	}
	for name, its := range g.taggers {
		if _, ok := its[path.Join(taggersDir, name, modelFile)]; !ok {
			return g, fmt.Errorf("%s has no %s: %w", name, modelFile, ErrNotModel)
		}
	}
	return g, nil
}

// Accept takes a bundle once its signature and files check, it is at most
// manifest.MaxAge old and not older than the newest manifest taken, and it
// withdraws none of its taggers or plugins. Each model it carries, an
// embedded tagger included, runs with its files from then on, in place of
// those it ran with; the others keep theirs, whatever the manifest lists.
func (r *Received) Accept(b manifest.Bundle) error {
	m, err := b.Verify(r.key)
	if err != nil {
		return err
	}
	if err := m.Fresh(time.Now()); err != nil {
		return err
	}
	g, err := group(b.Files)
	if err != nil {
		return err
	}
	for name := range g.taggers {
		if m.IsWithdrawn(taggersDir, name) {
			return fmt.Errorf("%s: %w", name, manifest.ErrWithdrawn)
		}
	}
	for plugin := range g.plugins {
		if m.IsWithdrawn(pluginsDir, plugin) {
			return fmt.Errorf("%s: %w", plugin, manifest.ErrWithdrawn)
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.load()
	if err := m.NotOlder(r.m.At); err != nil {
		return err
	}
	kept := keptFile{Signed: b.Signed, Taggers: map[string]manifest.Bundle{}, Upscalers: map[string]map[string]manifest.Bundle{}}
	maps.Copy(kept.Taggers, r.kept.Taggers)
	for name, byPlugin := range r.kept.Upscalers {
		kept.Upscalers[name] = maps.Clone(byPlugin)
	}
	for name, files := range g.taggers {
		kept.Taggers[name] = manifest.Bundle{Signed: b.Signed, Files: files}
		if len(kept.Upscalers[name]) > 0 {
			return fmt.Errorf("an upscaler is named %s: %w", name, ErrNotModel)
		}
	}
	for plugin, models := range g.plugins {
		for name := range models {
			if _, ok := kept.Taggers[name]; ok || Embeds(name) {
				return fmt.Errorf("a tagger is named %s: %w", name, ErrNotModel)
			}
			if kept.Upscalers[name] == nil {
				kept.Upscalers[name] = map[string]manifest.Bundle{}
			}
			p := pluginPath(plugin)
			kept.Upscalers[name][plugin] = manifest.Bundle{Signed: b.Signed, Files: map[string][]byte{p: b.Files[p]}}
		}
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
	r.take(kept, m)
	return nil
}

// File is one of a received model's registry files: an upscaler has a
// model.json alone, which says what its plugin's file declares.
func (r *Received) File(name, file string) ([]byte, bool) {
	defer r.read()()
	if u, ok := r.upscalers[name]; ok {
		return u.doc, file == modelFile
	}
	data, ok := r.kept.Taggers[name].Files[path.Join(taggersDir, name, file)]
	return data, ok
}

// Has reports whether name's received files are kept, withdrawn or not: a
// folder installed from it keeps its stock files.
func (r *Received) Has(name string) bool {
	defer r.read()()
	_, tagger := r.kept.Taggers[name]
	_, up := r.upscalers[name]
	return tagger || up
}

// Sums is the sha256 of each of name's received files, by file name; nil
// when none is kept.
func (r *Received) Sums(name string) map[string]string {
	defer r.read()()
	if u, ok := r.upscalers[name]; ok {
		return u.sums
	}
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
		if !Embeds(name) && !r.m.IsWithdrawn(taggersDir, name) {
			out = append(out, name)
		}
	}
	slices.Sort(out)
	return out
}

// Upscalers are the received upscalers a plugin the newest manifest does
// not withdraw declares, by name.
func (r *Received) Upscalers() []string {
	defer r.read()()
	var out []string
	for name, u := range r.upscalers {
		if u.listed {
			out = append(out, name)
		}
	}
	slices.Sort(out)
	return out
}
