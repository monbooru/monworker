package models

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

func TestAnEmbeddedTaggersFolderDoesNotReplaceItsStockFiles(t *testing.T) {
	dir := t.TempDir()
	d := filepath.Join(dir, "wd-swinv2")
	mustMkdirAll(t, d, 0o755)
	mustWriteFile(t, filepath.Join(d, stockProfile), []byte(`{"version": 1, "profile": {"layout": "nchw"}}`), 0o644)
	mustWriteFile(t, filepath.Join(d, stockDispatch), []byte(`{"version": 1, "rules": []}`), 0o644)
	mustWriteFile(t, filepath.Join(d, modelManifest), []byte(`{"version": 1, "description": "stale"}`), 0o644)
	mustMkdirAll(t, filepath.Join(dir, "later"), 0o755)
	mustWriteFile(t, filepath.Join(dir, "later", modelManifest), []byte(`{"version": 2}`), 0o644)
	if p := mustResolveProfile(t, dir, "wd-swinv2", "tags.csv"); p.Layout != "nhwc" {
		t.Errorf("layout = %q", p.Layout)
	}
	if len(StockMappings(dir, "wd-swinv2")) == 0 {
		t.Error("the folder hid the shipped mappings")
	}
	for _, e := range Catalog(dir) {
		if e.Name == "later" || e.Description == "stale" {
			t.Errorf("listed %+v", e)
		}
	}
}

func TestTheCatalogsCommandQuotesAndAuthenticates(t *testing.T) {
	cmd := catalogEntry(worker.CatalogEntry{Name: "g", Gated: true, Files: []worker.CatalogFile{{URL: "https://h/m.onnx?a='b'", Filename: "m.onnx"}}}).hostCommand()
	for _, want := range []string{"curl -fL ", `-H "Authorization: Bearer $HF_TOKEN" `, `-o 'g/m.onnx' `, `'https://h/m.onnx?a='\''b'\'''`} {
		if !strings.Contains(cmd, want) {
			t.Errorf("%s\nlacks %s", cmd, want)
		}
	}
}

func TestALoneModelAndLabelFileAreTakenUnderAnyName(t *testing.T) {
	dir := t.TempDir()
	installRegistryTagger(t, dir, "camie-v2")
	d := filepath.Join(dir, "camie-v2")
	for _, f := range []string{"camie.onnx", "camie-metadata.json", "dispatch.json"} {
		mustWriteFile(t, filepath.Join(d, f), []byte("{}"), 0o644)
	}
	if model, labels := resolveFiles(d); model != "camie.onnx" || labels != "camie-metadata.json" {
		t.Errorf("resolved %q, %q", model, labels)
	}
}

func TestDigestNamesTheLabelsAndTheProfile(t *testing.T) {
	dir := t.TempDir()
	d := NewDigests("")
	seen := map[string]string{}
	for what, f := range map[string]Folder{
		"base":    installModel(t, dir, "a", "id,name,category\n0,a,0\n", ""),
		"labels":  installModel(t, dir, "b", "id,name,category\n0,b,0\n", ""),
		"profile": installModel(t, dir, "c", "id,name,category\n0,a,0\n", `{"version": 1, "profile": {"activation": "logits"}}`),
	} {
		sum := digestOf(t, d, f)
		if other, ok := seen[sum]; ok {
			t.Errorf("%s and %s have one digest", what, other)
		}
		seen[sum] = what
	}
}

func TestTheInputSizeFollowsTheModelFile(t *testing.T) {
	f := installModel(t, t.TempDir(), "m", "id,name,category\n0,a,0\n", "")
	for i, side := range []int{448, 512} {
		graph := pb{}.bytes(11, valueInfo("x", 1, int64(side), int64(side), 3)).bytes(12, valueInfo("y", 1, 1))
		mustWriteFile(t, f.ModelPath(), pb{}.bytes(7, graph), 0o644)
		at := time.Now().Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(f.ModelPath(), at, at); err != nil {
			t.Fatal(err)
		}
		if got, err := f.InputSide(); err != nil || got != side {
			t.Errorf("side = %d, %v, want %d", got, err, side)
		}
	}
}

func TestWeightsThatCannotBeReadSayWhy(t *testing.T) {
	if os.Geteuid() == 0 || runtime.GOOS == "windows" {
		t.Skip("every file can be read")
	}
	dir := t.TempDir()
	f := installModel(t, dir, "m", "id,name,category\n0,a,0\n", `{"version": 1, "profile": {"input_size": 8}}`)
	if err := os.Chmod(f.ModelPath(), 0); err != nil {
		t.Fatal(err)
	}
	d := NewDigests("")
	reason := func(want string) {
		t.Helper()
		var got string
		for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
			digest, err := d.Of(f)
			if got = f.Describe(dir, digest, err).Reason; strings.Contains(got, want) {
				return
			}
		}
		t.Errorf("reason = %q, want %q", got, want)
	}
	reason("permission denied")
	if err := os.Chmod(f.ModelPath(), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = digestOf(t, d, f)
	if err := os.Symlink("gone", f.ModelPath()+".data"); err != nil {
		t.Fatal(err)
	}
	reason("no such file")
}

func TestATaggerJSONThatDoesNotParseIsTheFoldersReason(t *testing.T) {
	dir := t.TempDir()
	broken := `{"version": 1, "profile": {"input_size": 8,}}`
	f := installModel(t, dir, "m", "id,name,category\n0,a,0\n", broken)
	up := installUpscaler(t, dir, "up", x4, onnxtest.Upscaler(4, 0), map[string]string{"tagger.json": broken})
	for _, f := range []Folder{f, up} {
		if m := f.Describe(dir, "d", nil); m.Ready || !strings.Contains(m.Reason, "tagger.json: invalid character") {
			t.Errorf("%s: ready %v, reason %q", f.Name, m.Ready, m.Reason)
		}
	}
}
