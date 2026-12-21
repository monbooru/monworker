package models

import (
	"cmp"
	"encoding/json"
	"io/fs"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/registry/legacy"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/worker"
)

const (
	dispatchSchemaVersion = 1

	modelManifest = "model.json"
	stockProfile  = "profile_default.json"
	stockDispatch = "dispatch_default.json"
)

// stockFile reads one of a model's stock files, whatever its folder
// holds: the copy received with the registry's manifest, then the legacy
// copy, else the folder's.
func stockFile(modelsDir, name, file string) ([]byte, string, error) {
	if registry.Kept.Has(name) {
		data, ok := registry.Kept.File(name, file)
		if !ok {
			return nil, "received " + name, fs.ErrNotExist
		}
		return data, "received " + name, nil
	}
	if fromLegacy(name) {
		data, err := legacy.File(name, file)
		return data, "legacy " + name, err
	}
	p := filepath.Join(modelsDir, name, file)
	data, err := os.ReadFile(p)
	return data, p, err
}

// fromLegacy reports whether name runs with the legacy files: a tagger
// installed before monbooru v2.0, for which no bundle was received.
func fromLegacy(name string) bool { return !registry.Kept.Has(name) && legacy.Has(name) }

// installedLegacy reports whether name is a legacy tagger with a folder in
// modelsDir, however few of its files it holds.
func installedLegacy(modelsDir, name string) bool {
	if !legacy.Has(name) {
		return false
	}
	info, err := os.Stat(filepath.Join(modelsDir, name))
	return err == nil && info.IsDir()
}

func loadModelDoc(modelsDir, name string) (worker.CatalogEntry, bool) {
	data, source, err := stockFile(modelsDir, name, modelManifest)
	if err != nil {
		return worker.CatalogEntry{}, false
	}
	var doc worker.ModelFile
	if err := json.Unmarshal(data, &doc); err != nil {
		logx.Warnf("models: %s: parse failed: %v", source, err)
		return worker.CatalogEntry{}, false
	}
	if doc.Version != registry.ModelVersion {
		logx.Warnf("models: %s: schema version %d unsupported (want %d)", source, doc.Version, registry.ModelVersion)
		return worker.CatalogEntry{}, false
	}
	e := doc.Entry(name)
	e.Registry = registry.Sums(name)
	e.Legacy = fromLegacy(name)
	return e, true
}

// KindOf is the kind name's model.json gives; a folder without one is a
// tagger.
func KindOf(modelsDir, name string) string { return modelDoc(modelsDir, name).Kind }

func modelDoc(modelsDir, name string) worker.ModelFile {
	var doc worker.ModelFile
	if data, _, err := stockFile(modelsDir, name, modelManifest); err == nil {
		_ = json.Unmarshal(data, &doc)
	}
	doc.Kind = cmp.Or(doc.Kind, worker.KindTagger)
	return doc
}

// Listed returns name's entry of the catalog: a legacy tagger with a
// folder, or a model received with the registry's manifest and not
// withdrawn since.
func Listed(modelsDir, name string) (worker.CatalogEntry, bool) {
	if !installedLegacy(modelsDir, name) && !slices.Contains(registry.Kept.Taggers(), name) && !slices.Contains(registry.Kept.Upscalers(), name) {
		return worker.CatalogEntry{}, false
	}
	return loadModelDoc(modelsDir, name)
}

// Catalog lists the models the worker can fetch: the legacy taggers with a
// folder, those received with the registry's manifest, then any other folder
// with a model.json. Each entry's Command fetches what its folder still
// misses.
func Catalog(modelsDir string) []worker.CatalogEntry {
	var out []worker.CatalogEntry
	listed := map[string]bool{}
	add := func(name string) {
		if listed[name] {
			return
		}
		listed[name] = true
		if e, ok := loadModelDoc(modelsDir, name); ok {
			e.Command = missing(e, filepath.Join(modelsDir, e.Name)).hostCommand()
			out = append(out, e)
		}
	}
	for _, name := range legacy.Taggers {
		if installedLegacy(modelsDir, name) {
			add(name)
		}
	}
	for _, name := range slices.Concat(registry.Kept.Taggers(), registry.Kept.Upscalers()) {
		add(name)
	}
	if dirs, err := os.ReadDir(modelsDir); err == nil {
		for _, d := range dirs {
			name := d.Name()
			if legacy.Has(name) || registry.Kept.Has(name) || ValidateName(name) != nil {
				continue
			}
			add(name)
		}
	}
	return out
}

type catalogEntry worker.CatalogEntry

func missing(c worker.CatalogEntry, dir string) catalogEntry {
	out := catalogEntry(c)
	out.Files = nil
	for _, f := range c.Files {
		if heldAs(dir, f) == "" {
			out.Files = append(out.Files, f)
		}
	}
	return out
}

// heldAs is the name dir holds f under, its own or that of its address; empty
// when dir has neither.
func heldAs(dir string, f worker.CatalogFile) string {
	for _, name := range []string{f.Filename, downloadName(f.URL)} {
		if regularFile(filepath.Join(dir, name)) {
			return name
		}
	}
	return ""
}

func downloadName(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	return path.Base(u.Path)
}

func regularFile(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.Mode().IsRegular()
}

// hostCommand's paths are relative to the models directory. $HF_TOKEN sits
// in double quotes so the shell running the snippet expands it.
func (c catalogEntry) hostCommand() string {
	if len(c.Files) == 0 {
		return ""
	}
	auth := ""
	if c.Gated {
		auth = `-H "Authorization: Bearer $HF_TOKEN" `
	}
	steps := []string{"mkdir -p " + shellSingleQuote(c.Name)}
	for _, f := range c.Files {
		steps = append(steps, "curl -fL "+auth+"-o "+shellSingleQuote(c.Name+"/"+f.Filename)+" "+shellSingleQuote(f.URL))
	}
	return strings.Join(steps, " && \\\n")
}

func shellSingleQuote(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }

type dispatchDoc struct {
	Version int              `json:"version"`
	Rules   []worker.Mapping `json:"rules"`
}

func StockMappings(modelsDir, name string) []worker.Mapping {
	data, source, err := stockFile(modelsDir, name, stockDispatch)
	if err != nil {
		return nil
	}
	var doc dispatchDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		logx.Warnf("models: %s dispatch: parse failed: %v", source, err)
		return nil
	}
	if doc.Version != dispatchSchemaVersion {
		logx.Warnf("models: %s dispatch: schema version %d unsupported (want %d)", source, doc.Version, dispatchSchemaVersion)
		return nil
	}
	return doc.Rules
}
