package models

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/shared/worker"
)

func writeLabelFile(t *testing.T, name, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	mustWriteFile(t, p, []byte(body), 0o644)
	return p
}

func TestReadLabelsKeepsTheNamesAsTheFileHasThem(t *testing.T) {
	csv := writeLabelFile(t, "tags.csv", "tag_id,name,category\n1,1girl,0\n2,hatsune miku,4\n3,bkub,style\n4,solo\n")
	got, err := ReadLabels(csv, Profile{LabelFormat: "csv"})
	if err != nil {
		t.Fatal(err)
	}
	want := []worker.Label{{Name: "1girl"}, {Name: "hatsune miku", CategoryID: 4}, {Name: "bkub", Category: "style"}, {Name: "solo"}}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("csv = %+v, want %+v", got, want)
	}
	txt := writeLabelFile(t, "tags.txt", "solo\n\nblue sky\n")
	if got, err := ReadLabels(txt, Profile{LabelFormat: "txt"}); err != nil || fmt.Sprint(got) != fmt.Sprint([]worker.Label{{Name: "solo"}, {Name: "blue sky"}}) {
		t.Errorf("txt = %+v, %v", got, err)
	}
}

func TestReadLabelsLeavesAHoleNamelessAndCountsIt(t *testing.T) {
	p := writeLabelFile(t, "tags.json", `{"m": {"0": "a", "1": "b", "3": "d"}, "c": {"a": "general", "d": "character"}}`)
	got, err := ReadLabels(p, Profile{LabelFormat: "json", LabelJSON: &LabelJSON{Shape: "index_map", Path: "m", CategoryPath: "c"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 4 || got[2].Name != "" || got[3].Category != "character" {
		t.Errorf("labels = %+v", got)
	}
}

func TestCatalogListsALegacyTaggerWithItsFolderAndWhatItMisses(t *testing.T) {
	dir := t.TempDir()
	if entries := Catalog(dir); len(entries) != 0 {
		t.Fatalf("a catalog with no folder = %v", entries)
	}
	mustMkdirAll(t, filepath.Join(dir, "wd-swinv2"), 0o755)
	mustWriteFile(t, filepath.Join(dir, "wd-swinv2", "model.onnx"), []byte("x"), 0o644)
	mustMkdirAll(t, filepath.Join(dir, "joytag"), 0o755)
	entries := Catalog(dir)
	byName := map[string]worker.CatalogEntry{}
	for _, e := range entries {
		byName[e.Name] = e
	}
	wd, ok := byName["wd-swinv2"]
	if !ok || len(byName) != 2 {
		t.Fatalf("catalog = %v", entries)
	}
	if strings.Contains(wd.Command, "model.onnx'") || !strings.Contains(wd.Command, "'wd-swinv2/tags.csv'") {
		t.Errorf("command fetches what is there or misses what is not:\n%s", wd.Command)
	}
	if !strings.HasPrefix(byName["joytag"].Command, "mkdir -p 'joytag' && ") {
		t.Errorf("joytag command = %q", byName["joytag"].Command)
	}
	for _, name := range []string{"animetimm-eva02", "camie-v2"} {
		if _, ok := Listed(dir, name); ok {
			t.Errorf("%s is listed without its folder", name)
		}
	}
}

func TestALegacyFolderOfTheOlderCommandRunsWithItsStockFiles(t *testing.T) {
	dir := t.TempDir()
	f := installModel(t, dir, "wd-swinv2", "tag_id,name,category\n1,1girl,0\n2,hatsune_miku,4\n", "")
	e, ok := Listed(dir, "wd-swinv2")
	if !ok || e.DefaultThreshold != 0.35 || e.Registry["model.json"] == "" || !e.Legacy {
		t.Fatalf("listed = %+v, %v", e, ok)
	}
	if f.Err != nil || f.ModelFile != "model.onnx" || f.LabelFile != "tags.csv" {
		t.Fatalf("folder = %+v", f)
	}
	stock, _ := parseStockProfile("", "wd-swinv2")
	stock.Name = "wd-swinv2"
	if !reflect.DeepEqual(f.Profile, stock) {
		t.Errorf("profile = %+v, want the stock %+v", f.Profile, stock)
	}
	if len(StockMappings(dir, "wd-swinv2")) == 0 {
		t.Error("no stock mappings")
	}
}

func TestTheCatalogGivesEachFileItsSizeAndHash(t *testing.T) {
	dir := t.TempDir()
	makeFolders(t, dir)
	for _, e := range Catalog(dir) {
		for _, f := range e.Files {
			if !e.Gated && (f.Size <= 0 || len(f.SHA256) != 64) {
				t.Errorf("%s/%s: size %d, sha256 %q", e.Name, f.Filename, f.Size, f.SHA256)
			}
		}
	}
}

func installModel(t *testing.T, dir, name, labels, sidecar string) Folder {
	t.Helper()
	d := filepath.Join(dir, name)
	mustMkdirAll(t, d, 0o755)
	mustWriteFile(t, filepath.Join(d, "model.onnx"), []byte("weights"), 0o644)
	mustWriteFile(t, filepath.Join(d, "tags.csv"), []byte(labels), 0o644)
	if sidecar != "" {
		mustWriteFile(t, filepath.Join(d, "tagger.json"), []byte(sidecar), 0o644)
	}
	return Open(dir, name)
}

func TestDescribeReadsTheSizeTheProfileGives(t *testing.T) {
	dir := t.TempDir()
	f := installModel(t, dir, "small", "id,name,category\n0,a,0\n1,b,4\n", `{"version": 1, "profile": {"input_size": 64}}`)
	m := f.Describe(dir, "d1", nil)
	if !m.Ready || m.Input.Size != 64 || m.Input.Fill != [3]uint8{255, 255, 255} || m.Labels != 2 || m.Digest != "d1" || m.LabelsETag == "" {
		t.Errorf("model = %+v", m)
	}
	if m := f.Describe(dir, "", nil); m.Ready || m.Reason == "" {
		t.Errorf("without a digest yet: %+v", m)
	}
	broken := installModel(t, dir, "broken", "id,name,category\n0,a,0\n", "")
	if m := broken.Describe(dir, "d2", nil); m.Ready || !strings.Contains(m.Reason, "model.onnx") {
		t.Errorf("an unreadable model: %+v", m)
	}
}

func TestLabelsAreKeptUntilAFileOfTheirsChanges(t *testing.T) {
	dir := t.TempDir()
	f := installModel(t, dir, "kept", "id,name,category\n0,a,0\n1,b,4\n", "")
	first, err := f.Labels(dir)
	if err != nil || len(first.Labels) != 2 {
		t.Fatalf("labels = %+v, %v", first, err)
	}
	fi, err := os.Stat(f.LabelPath())
	if err != nil {
		t.Fatal(err)
	}
	mustWriteFile(t, f.LabelPath(), []byte("id,name,category\n0,c,0\n1,d,4\n"), 0o644)
	if err := os.Chtimes(f.LabelPath(), fi.ModTime(), fi.ModTime()); err != nil {
		t.Fatal(err)
	}
	if again, err := f.Labels(dir); err != nil || again.ETag != first.ETag {
		t.Errorf("a file of the same size and date was read again: %+v, %v", again, err)
	}

	later := fi.ModTime().Add(time.Second)
	if err := os.Chtimes(f.LabelPath(), later, later); err != nil {
		t.Fatal(err)
	}
	if edited, err := f.Labels(dir); err != nil || edited.ETag == first.ETag || edited.Labels[0].Name != "c" {
		t.Errorf("an edited label file: %+v, %v", edited, err)
	}

	mustWriteFile(t, filepath.Join(f.Dir, stockDispatch), []byte(`{"version":1,"rules":[{"source":"c","category":""}]}`), 0o644)
	mapped, err := f.Labels(dir)
	if err != nil || len(mapped.Mappings) != 1 {
		t.Errorf("after a mapping file appeared: %+v, %v", mapped, err)
	}
	mustWriteFile(t, filepath.Join(f.Dir, "tagger.json"), []byte(`{"version": 1, "profile": {"category_scheme": "single_general"}}`), 0o644)
	if l, err := Open(dir, "kept").Labels(dir); err != nil || l.CategoryScheme != "single_general" {
		t.Errorf("after the profile changed: %+v, %v", l, err)
	}
}

func TestScanSkipsFoldersWithoutModelFilesAndFlagsBadNames(t *testing.T) {
	dir := t.TempDir()
	installModel(t, dir, "good", "id,name,category\n0,a,0\n", "")
	mustMkdirAll(t, filepath.Join(dir, "empty"), 0o755)
	mustMkdirAll(t, filepath.Join(dir, "bad name"), 0o755)
	mustWriteFile(t, filepath.Join(dir, "bad name", "model.onnx"), nil, 0o644)
	folders := Scan(dir)
	if len(folders) != 2 || folders[0].Name != "bad name" || folders[0].Err == nil || folders[1].Name != "good" || folders[1].Err != nil {
		t.Errorf("scan = %+v", folders)
	}
}

func TestWeightsTakeTheExternalDataBesideTheModel(t *testing.T) {
	dir := t.TempDir()
	f := installModel(t, dir, "big", "id,name,category\n0,a,0\n", "")
	mustWriteFile(t, filepath.Join(f.Dir, "model.onnx.data"), []byte("more"), 0o644)
	if w := f.Weights(); len(w) != 2 || filepath.Base(w[1]) != "model.onnx.data" {
		t.Errorf("weights = %v", w)
	}
}

func digestOf(t *testing.T, d *Digests, f Folder) string {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if s, _ := d.Of(f); s != "" {
			return s
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("the digest never came")
	return ""
}

func TestDigestFollowsTheBytesAndSurvivesARestart(t *testing.T) {
	dir := t.TempDir()
	f := installModel(t, dir, "m", "id,name,category\n0,a,0\n", "")
	cache := filepath.Join(t.TempDir(), "digests.json")
	first := digestOf(t, NewDigests(cache), f)
	if _, err := os.Stat(cache); err != nil {
		t.Fatalf("the sums were not kept: %v", err)
	}
	again := NewDigests(cache)
	if got, _ := again.Of(f); got != first {
		t.Errorf("after a restart the digest is %q, want %q at once", got, first)
	}
	later := time.Now().Add(time.Minute)
	mustWriteFile(t, f.ModelPath(), []byte("other weights"), 0o644)
	if err := os.Chtimes(f.ModelPath(), later, later); err != nil {
		t.Fatal(err)
	}
	if got := digestOf(t, again, f); got == first {
		t.Error("new weights kept the old digest")
	}
}

func TestSweepRemovesOnlyTheTemporaryFilesOfAReceive(t *testing.T) {
	dir := t.TempDir()
	for _, p := range []string{"a/.model.onnx.2141747267", "a/.model.onnx.bak", "a/.hidden", "a/model.onnx", "b/.tags.csv.12", "not-a-model!/.model.onnx.3", ".model.onnx.4"} {
		mustMkdirAll(t, filepath.Dir(filepath.Join(dir, p)), 0o755)
		mustWriteFile(t, filepath.Join(dir, p), []byte("x"), 0o644)
	}
	mustMkdirAll(t, filepath.Join(dir, "b", ".cache.5"), 0o755)
	Sweep(dir)
	var left []string
	_ = filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err == nil && p != dir {
			rel, _ := filepath.Rel(dir, p)
			left = append(left, filepath.ToSlash(rel))
		}
		return err
	})
	want := []string{".model.onnx.4", "a", "a/.hidden", "a/.model.onnx.bak", "a/model.onnx", "b", "b/.cache.5", "not-a-model!", "not-a-model!/.model.onnx.3"}
	if strings.Join(left, " ") != strings.Join(want, " ") {
		t.Errorf("left %v, want %v", left, want)
	}
}
