package models

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/shared/fsx"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/worker"
)

// Digests names a model by its bytes: the weights, the label file if it has
// one and the resolved profile. A file is hashed again only when its size or
// modification time moves, and the sums are kept in a file, so a
// multi-GB model is read once.
type Digests struct {
	mu   sync.Mutex
	path string
	sums map[string]fileSum
	busy map[string]bool
	// failed is why the last read of a folder's files ended, by folder.
	failed map[string]error
}

type fileSum struct {
	Size    int64     `json:"size"`
	ModTime time.Time `json:"mtime"`
	Sum     string    `json:"sha256"`
}

// NewDigests keeps its sums in path; an empty path keeps them in memory.
func NewDigests(path string) *Digests {
	d := &Digests{path: path, sums: map[string]fileSum{}, busy: map[string]bool{}, failed: map[string]error{}}
	if path != "" {
		if data, err := os.ReadFile(path); err == nil {
			if err := json.Unmarshal(data, &d.sums); err != nil {
				logx.Warnf("models: %s: %v; the weights are read again", path, err)
				d.sums = map[string]fileSum{}
			}
		}
	}
	return d
}

// Of returns f's digest, or "" while its files are hashed in the
// background; call it again to read the result. The error is of a file that
// cannot be read.
func (d *Digests) Of(f Folder) (string, error) {
	if f.Err != nil {
		return "", nil
	}
	files := f.Files()
	d.mu.Lock()
	defer d.mu.Unlock()
	var stale []string
	sums := make([]string, 0, len(files))
	for _, p := range files {
		fi, err := os.Stat(p)
		if err != nil {
			return "", err
		}
		sum := d.known(p, fi)
		if sum == "" {
			stale = append(stale, p)
			continue
		}
		sums = append(sums, sum)
	}
	if len(stale) > 0 {
		if !d.busy[f.Dir] {
			d.busy[f.Dir] = true
			go d.hash(f.Dir, stale)
		}
		return "", d.failed[f.Dir]
	}
	h := sha256.New()
	for _, s := range sums {
		h.Write([]byte(s))
	}
	profile, _ := json.Marshal(f.Profile)
	h.Write(profile)
	return hex.EncodeToString(h.Sum(nil)), nil
}

// known is the sum kept of the file fi describes at path, empty when it was
// not read as it is now. Caller holds d.mu.
func (d *Digests) known(path string, fi os.FileInfo) string {
	if s, ok := d.sums[path]; ok && s.Size == fi.Size() && s.ModTime.Equal(fi.ModTime()) {
		return s.Sum
	}
	return ""
}

// Replaced are the files in name's folder that only earlier entries of the
// model list; none until every file of its entry is there with its sha256.
func (d *Digests) Replaced(modelsDir, name string) []string {
	past := registry.Kept.Past()[name]
	if len(past) == 0 {
		return nil
	}
	dir := filepath.Join(modelsDir, name)
	// In lower case: a file renamed by its case alone may be the same one.
	used := map[string]bool{}
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, f := range modelDoc(modelsDir, name).Files {
		held := heldAs(dir, f)
		fi, err := os.Stat(filepath.Join(dir, held))
		if held == "" || err != nil || f.SHA256 == "" || d.known(filepath.Join(dir, held), fi) != f.SHA256 {
			return nil
		}
		used[strings.ToLower(held)] = true
	}
	var out []string
	for _, file := range past {
		if !used[strings.ToLower(file)] && regularFile(filepath.Join(dir, file)) {
			out = append(out, filepath.Join(dir, file))
		}
	}
	return out
}

// Differs are the files of a received model's entry that its folder holds
// with another sha256 or lacks; none while it holds none of them, and none
// of those still to be read.
func (d *Digests) Differs(modelsDir string, e worker.CatalogEntry) []string {
	dir := filepath.Join(modelsDir, e.Name)
	if onnx, labels := listFiles(dir); !registry.Kept.Has(e.Name) || len(onnx)+len(labels) == 0 {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	var out []string
	for _, f := range e.Files {
		held := filepath.Join(dir, heldAs(dir, f))
		fi, err := os.Stat(held)
		if f.SHA256 == "" || f.Size <= 0 || err != nil {
			continue
		}
		if sum := d.known(held, fi); fi.IsDir() || fi.Size() != f.Size || sum != "" && sum != f.SHA256 {
			out = append(out, f.Filename)
		}
	}
	return out
}

// Note keeps the sum of a file just written, so it is not read again.
func (d *Digests) Note(path, sum string) {
	fi, err := os.Stat(path)
	if err != nil {
		return
	}
	d.mu.Lock()
	d.sums[path] = fileSum{Size: fi.Size(), ModTime: fi.ModTime(), Sum: sum}
	d.mu.Unlock()
	d.save()
}

func (d *Digests) hash(dir string, files []string) {
	err := d.hashAll(files)
	d.mu.Lock()
	defer d.mu.Unlock()
	if err != nil && d.failed[dir] == nil {
		logx.Warnf("models: %v", err)
	}
	d.failed[dir] = err
	delete(d.busy, dir)
}

func (d *Digests) hashAll(files []string) error {
	for _, p := range files {
		fi, err := os.Stat(p)
		if err != nil {
			return err
		}
		start := time.Now()
		sum, err := hashFile(p)
		if err != nil {
			return err
		}
		if fi.Size() > 64<<20 {
			logx.Infof("models: read %s in %s", p, time.Since(start).Round(time.Millisecond))
		}
		d.mu.Lock()
		d.sums[p] = fileSum{Size: fi.Size(), ModTime: fi.ModTime(), Sum: sum}
		d.mu.Unlock()
	}
	d.save()
	return nil
}

func (d *Digests) save() {
	if d.path == "" {
		return
	}
	d.mu.Lock()
	data, err := json.MarshalIndent(d.sums, "", "  ")
	d.mu.Unlock()
	if err == nil {
		err = fsx.WriteFile(d.path, data)
	}
	if err != nil {
		logx.Warnf("models: %s: %v", d.path, err)
	}
}
