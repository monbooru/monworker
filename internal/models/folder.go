package models

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/worker"
)

const (
	DefaultModelFile    = "model.onnx"
	DefaultTagsFile     = "tags.csv"
	DefaultTextTagsFile = "tags.txt"
)

// LabelFile is empty for an upscaler, Scale 0 for a tagger.
type Folder struct {
	Name      string
	Dir       string
	Kind      string
	Scale     int
	ModelFile string
	LabelFile string
	Profile   Profile
	Err       error
}

func (f Folder) ModelPath() string { return filepath.Join(f.Dir, f.ModelFile) }
func (f Folder) LabelPath() string { return filepath.Join(f.Dir, f.LabelFile) }

func Scan(dir string) []Folder {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []Folder
	for _, e := range entries {
		name := e.Name()
		// Stat, not the entry's type: a symlinked folder reports as a link.
		if fi, err := os.Stat(filepath.Join(dir, name)); err != nil || !fi.IsDir() {
			continue
		}
		if onnx, labels := listFiles(filepath.Join(dir, name)); len(onnx)+len(labels) == 0 {
			continue
		}
		out = append(out, Open(dir, name))
	}
	return out
}

// receiveTempRe is the name fsx.WriteDurable gives a file while it is
// written: a dot, the file's name, a dot and os.CreateTemp's digits.
var receiveTempRe = regexp.MustCompile(`^\.[^.].*\.[0-9]{1,10}$`)

// Sweep runs SweepFolder in every model folder of modelsDir.
func Sweep(modelsDir string) {
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return
	}
	for _, e := range entries {
		if e.IsDir() && ValidateName(e.Name()) == nil {
			SweepFolder(filepath.Join(modelsDir, e.Name()))
		}
	}
}

// SweepFolder removes the temporary files of the receives a stopped
// worker left in dir.
func SweepFolder(dir string) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, e := range entries {
		if !e.Type().IsRegular() || !receiveTempRe.MatchString(e.Name()) {
			continue
		}
		p := filepath.Join(dir, e.Name())
		if err := os.Remove(p); err != nil {
			logx.Warnf("models: %v", err)
			continue
		}
		logx.Infof("models: removed %s, left by a cut receive", p)
	}
}

// OwnTagger reports whether the folder name of dir is a tagger of the
// operator's: one with a label file that came with no registry file.
func OwnTagger(dir, name string) bool {
	if kind, _ := KindOf(dir, name); registry.Kept.Has(name) || kind != worker.KindTagger {
		return false
	}
	_, labels := listFiles(filepath.Join(dir, name))
	return len(labels) > 0
}

func Open(dir, name string) Folder {
	f := Folder{Name: name, Dir: filepath.Join(dir, name)}
	if err := ValidateName(name); err != nil {
		f.Err = err
		return f
	}
	doc := modelDoc(dir, name)
	f.Kind, f.Scale = doc.Kind, doc.Scale
	f.ModelFile, f.LabelFile = resolveFiles(f.Dir)
	if registry.Kept.Has(name) {
		f.ModelFile = cmp.Or(listedFile(f.Dir, doc.Files, isWeights), f.ModelFile)
		f.LabelFile = cmp.Or(listedFile(f.Dir, doc.Files, isLabels), f.LabelFile)
	}
	if f.Kind != worker.KindTagger {
		f.LabelFile = ""
		f.Profile, f.Err = f.openUpscaler(dir)
		return f
	}
	switch {
	case !regularFile(f.ModelPath()):
		f.Err = fmt.Errorf("missing %s", f.ModelFile)
	case !regularFile(f.LabelPath()):
		f.Err = fmt.Errorf("missing %s", f.LabelFile)
	default:
		p, err := ResolveProfile(dir, name, f.LabelFile)
		if err != nil {
			f.Err = fmt.Errorf("no inference profile: %w; fix or add a tagger.json", err)
		}
		f.Profile = p
	}
	return f
}

func (f Folder) openUpscaler(modelsDir string) (Profile, error) {
	switch {
	case f.Kind != worker.KindUpscaler:
		return Profile{}, fmt.Errorf("a model of kind %q, which this worker does not run", f.Kind)
	case f.Scale != 2 && f.Scale != 4:
		return Profile{}, fmt.Errorf("scale %d in %s: an upscaler's is 2 or 4", f.Scale, modelManifest)
	case !regularFile(f.ModelPath()):
		return Profile{}, fmt.Errorf("missing %s", f.ModelFile)
	}
	return resolveUpscaler(modelsDir, f.Name)
}

// resolveFiles takes the default names, else a lone file of each kind,
// and falls back to the defaults so a missing file is named.
func resolveFiles(dir string) (string, string) {
	onnx, labels := listFiles(dir)
	modelFile := DefaultModelFile
	if !slices.Contains(onnx, DefaultModelFile) && len(onnx) == 1 {
		modelFile = onnx[0]
	}
	tagsFile := DefaultTagsFile
	switch {
	case slices.Contains(labels, DefaultTagsFile):
	case slices.Contains(labels, DefaultTextTagsFile):
		tagsFile = DefaultTextTagsFile
	case len(labels) == 1:
		tagsFile = labels[0]
	}
	return modelFile, tagsFile
}

// listedFile is the first of files that is of the kind is tells and in dir.
func listedFile(dir string, files []worker.CatalogFile, is func(name string) bool) string {
	for _, f := range files {
		if held := heldAs(dir, f); held != "" && is(held) {
			return held
		}
	}
	return ""
}

func isWeights(name string) bool { return strings.EqualFold(filepath.Ext(name), ".onnx") }

func isLabels(name string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".csv", ".txt":
		return true
	case ".json":
		return !isSidecar(name)
	}
	return false
}

func isSidecar(name string) bool {
	switch name {
	case "tagger.json", "dispatch.json", modelManifest, stockProfile, stockDispatch:
		return true
	}
	return false
}

func listFiles(dir string) (onnx, labels []string) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		switch n := e.Name(); {
		case isWeights(n):
			onnx = append(onnx, n)
		case isLabels(n):
			labels = append(labels, n)
		}
	}
	return onnx, labels
}

// InputSide is the frame side the folder's model takes: for a tagger the
// profile's, or the ONNX file's when the profile leaves it at 0; for an
// upscaler the ONNX file's, or the profile's when any side fits.
func (f Folder) InputSide() (int, error) {
	if f.Kind != worker.KindUpscaler {
		if f.Profile.InputSize > 0 {
			return f.Profile.InputSize, nil
		}
		return f.modelSide()
	}
	dims, err := InputDims(f.ModelPath())
	if err != nil {
		return 0, fmt.Errorf("inspect %s: %w", f.ModelFile, err)
	}
	return UpscaleSide(dims, f.Profile)
}

// UpscaleSide is the side of an upscaler's tiles, TilePad included.
func UpscaleSide(dims []int64, p Profile) (int, error) {
	side := cmp.Or(InputSize(dims, p.Layout), p.InputSize)
	if side <= 2*TilePad {
		return 0, fmt.Errorf("an input of %d px: an upscaler's tile is more than %d", side, 2*TilePad)
	}
	return side, nil
}

func (f Folder) modelSide() (int, error) {
	fi, err := os.Stat(f.ModelPath())
	if err != nil {
		return 0, err
	}
	key := sideKey{f.ModelPath(), fi.Size(), fi.ModTime(), f.Profile.Layout}
	if size, ok := sides.Load(key); ok {
		return size.(int), nil
	}
	dims, err := InputDims(f.ModelPath())
	if err != nil {
		return 0, fmt.Errorf("inspect %s: %w", f.ModelFile, err)
	}
	size := InputSize(dims, f.Profile.Layout)
	if size <= 0 {
		return 0, fmt.Errorf("cannot infer the input size from dimensions %v", dims)
	}
	sides.Store(key, size)
	return size, nil
}

var sides sync.Map

type sideKey struct {
	path    string
	size    int64
	modTime time.Time
	layout  string
}

func (f Folder) Labels(modelsDir string) (worker.Labels, error) {
	if f.Err != nil {
		return worker.Labels{}, f.Err
	}
	if f.Kind != worker.KindTagger {
		return worker.Labels{}, fmt.Errorf("%s has no labels: its kind is %s", f.Name, f.Kind)
	}
	fi, err := os.Stat(f.LabelPath())
	if err != nil {
		return worker.Labels{}, fmt.Errorf("read %s: %w", f.LabelFile, err)
	}
	profile, _ := json.Marshal(f.Profile)
	key := labelsKey{fi.Size(), fi.ModTime(), string(profile), stockStamp(modelsDir, f.Name, stockDispatch)}
	if held, ok := labelsByPath.Load(f.LabelPath()); ok && held.(heldLabels).key == key {
		return held.(heldLabels).labels, nil
	}
	labels, err := ReadLabels(f.LabelPath(), f.Profile)
	if err != nil {
		return worker.Labels{}, fmt.Errorf("read %s: %w", f.LabelFile, err)
	}
	out := worker.Labels{
		Model:          f.Name,
		CategoryScheme: f.Profile.CategoryScheme,
		CategoryMap:    f.Profile.CategoryMap,
		Labels:         labels,
		Mappings:       StockMappings(modelsDir, f.Name),
	}
	out.ETag = etagOf(out)
	labelsByPath.Store(f.LabelPath(), heldLabels{key, out})
	return out, nil
}

func stockStamp(modelsDir, name, file string) string {
	if registry.Kept.Has(name) {
		data, _ := registry.Kept.File(name, file)
		sum := sha256.Sum256(data)
		return "received " + hex.EncodeToString(sum[:])
	}
	if registry.Embeds(name) {
		return "embedded"
	}
	fi, err := os.Stat(filepath.Join(modelsDir, name, file))
	if err != nil {
		return ""
	}
	return fmt.Sprint(fi.Size(), fi.ModTime().UnixNano())
}

var labelsByPath sync.Map

type labelsKey struct {
	size     int64
	modTime  time.Time
	profile  string
	mappings string
}

type heldLabels struct {
	key    labelsKey
	labels worker.Labels
}

func etagOf(l worker.Labels) string {
	h := sha256.New()
	_ = json.NewEncoder(h).Encode(l)
	return `"` + hex.EncodeToString(h.Sum(nil)[:12]) + `"`
}

// Describe takes what Digests.Of gives for f.
func (f Folder) Describe(modelsDir, digest string, unread error) worker.Model {
	m := worker.Model{Name: f.Name, Kind: cmp.Or(f.Kind, worker.KindTagger), Scale: f.Scale, ModelFile: f.ModelFile, LabelFile: f.LabelFile}
	if f.Err != nil {
		m.Reason = f.Err.Error()
		return m
	}
	size, err := f.InputSide()
	if err != nil {
		m.Reason = err.Error()
		return m
	}
	if f.Kind == worker.KindTagger {
		labels, err := f.Labels(modelsDir)
		if err != nil {
			m.Reason = err.Error()
			return m
		}
		m.Labels = len(labels.Labels)
		m.LabelsETag = labels.ETag
	}
	m.Input = worker.Input{Size: size, Fill: Fill(f.Profile)}
	m.Profile, _ = json.Marshal(f.Profile)
	m.Sidecar = SidecarProfileFields(modelsDir, f.Name)
	m.Digest = digest
	if unread != nil {
		m.Reason = unread.Error()
		return m
	}
	if digest == "" {
		m.Reason = "reading the weights"
		return m
	}
	m.Ready = true
	return m
}

// Files are the files whose bytes the digest names: the weights, then the
// label file.
func (f Folder) Files() []string {
	if f.LabelFile == "" {
		return f.Weights()
	}
	return append(f.Weights(), f.LabelPath())
}

// Weights are the files whose bytes make the model: the ONNX file and the
// external data files beside it, named after it.
func (f Folder) Weights() []string {
	out := []string{f.ModelPath()}
	entries, _ := os.ReadDir(f.Dir)
	for _, e := range entries {
		if n := e.Name(); !e.IsDir() && n != f.ModelFile && strings.HasPrefix(n, f.ModelFile) {
			out = append(out, filepath.Join(f.Dir, n))
		}
	}
	return out
}

func hashFile(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = file.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
