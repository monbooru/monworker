package models

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/shared/manifest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

func installUpscaler(t *testing.T, dir, name, doc string, model []byte, others map[string]string) Folder {
	t.Helper()
	d := filepath.Join(dir, name)
	mustMkdirAll(t, d, 0o755)
	mustWriteFile(t, filepath.Join(d, "model.onnx"), model, 0o644)
	mustWriteFile(t, filepath.Join(d, "model.json"), []byte(doc), 0o644)
	for file, data := range others {
		mustWriteFile(t, filepath.Join(d, file), []byte(data), 0o644)
	}
	return Open(dir, name)
}

const x4 = `{"version": 1, "kind": "upscaler", "scale": 4}`

func TestAnUpscalerNeedsNoLabelFile(t *testing.T) {
	dir := t.TempDir()
	f := installUpscaler(t, dir, "up", x4, onnxtest.Upscaler(4, 0), nil)
	m := f.Describe(dir, "d1")
	want := `{"name":"up","kind":"upscaler","scale":4,"digest":"d1","model_file":"model.onnx","input":{"size":576,"fill":[255,255,255]},"labels":0,` +
		`"profile":{"input_size":576,"layout":"nchw","channels":"rgb","normalize":"div255","fill_color":[255,255,255]},"ready":true}`
	if got, _ := json.Marshal(m); string(got) != want {
		t.Errorf("model:\n got %s\nwant %s", got, want)
	}
	if _, err := f.Labels(dir); err == nil {
		t.Error("an upscaler gave labels")
	}
	if !slices.Equal(f.Files(), []string{f.ModelPath()}) {
		t.Errorf("files = %v", f.Files())
	}
	d := NewDigests("")
	digest := ""
	for deadline := time.Now().Add(5 * time.Second); digest == "" && time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		digest = d.Of(f)
	}
	if digest == "" {
		t.Error("the upscaler got no digest")
	}
	if got := Scan(dir); len(got) != 1 || got[0].Kind != worker.KindUpscaler {
		t.Errorf("scan = %+v", got)
	}
}

func TestAnUpscalersTileIsTheModelsElseTheProfiles(t *testing.T) {
	dir := t.TempDir()
	smaller := map[string]string{"tagger.json": `{"version": 1, "profile": {"input_size": 320}}`}
	for _, tc := range []struct {
		name   string
		side   int64
		others map[string]string
		want   int
	}{
		{"any", 0, nil, 576},
		{"any-smaller", 0, smaller, 320},
		{"any-stock", 0, map[string]string{"profile_default.json": `{"version": 1, "profile": {"input_size": 448}}`}, 448},
		{"fixed", 256, nil, 256},
		{"fixed-smaller", 256, smaller, 256},
		{"tiny", 64, nil, 0},
	} {
		f := installUpscaler(t, dir, tc.name, x4, onnxtest.Upscaler(4, tc.side), tc.others)
		side, err := f.InputSide()
		if side != tc.want || (err != nil) != (tc.want == 0) {
			t.Errorf("%s: %d, %v, want %d", tc.name, side, err, tc.want)
		}
	}
}

func TestAnUpscalersFillIsWhiteUnlessItsProfileSaysOtherwise(t *testing.T) {
	dir := t.TempDir()
	black := `{"version": 1, "profile": {"fill_color": [0, 0, 0]}}`
	for _, tc := range []struct {
		name   string
		others map[string]string
		want   [3]uint8
	}{
		{"bare", nil, [3]uint8{255, 255, 255}},
		{"stock", map[string]string{"profile_default.json": black}, [3]uint8{}},
		{"own", map[string]string{"tagger.json": black}, [3]uint8{}},
	} {
		if m := installUpscaler(t, dir, tc.name, x4, onnxtest.Upscaler(4, 0), tc.others).Describe(dir, "d"); m.Input.Fill != tc.want || !m.Ready {
			t.Errorf("%s: fill %v, ready %v, want %v", tc.name, m.Input.Fill, m.Ready, tc.want)
		}
	}
}

func TestAnUpscalerItCannotRunIsListedWithTheReason(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct{ name, doc, why string }{
		{"scale", `{"version": 1, "kind": "upscaler", "scale": 3}`, "scale 3"},
		{"none", `{"version": 1, "kind": "upscaler"}`, "scale 0"},
		{"kind", `{"version": 1, "kind": "embedder"}`, `kind "embedder"`},
	} {
		m := installUpscaler(t, dir, tc.name, tc.doc, onnxtest.Upscaler(4, 0), nil).Describe(dir, "")
		if m.Ready || m.Kind == worker.KindTagger || !strings.Contains(m.Reason, tc.why) {
			t.Errorf("%s: %+v", tc.name, m)
		}
	}
	bad := installUpscaler(t, dir, "axis", x4, onnxtest.Upscaler(4, 0), map[string]string{"tagger.json": `{"version": 1, "profile": {"normalize": "clip"}}`})
	if bad.Err == nil || !strings.Contains(bad.Err.Error(), "normalize") {
		t.Errorf("a profile an upscaler cannot use: %v", bad.Err)
	}
}

func TestEveryRegistryUpscalerIsOneTheWorkerRuns(t *testing.T) {
	if !slices.Contains(registry.Upscalers, "realesrgan-x4") {
		t.Fatalf("embedded upscalers = %v", registry.Upscalers)
	}
	dir := t.TempDir()
	for _, name := range registry.Upscalers {
		e, ok := Listed(name)
		if !ok || e.Kind != worker.KindUpscaler || e.Description == "" || len(e.Registry) == 0 {
			t.Errorf("%s: entry = %+v, %v", name, e, ok)
		}
		data, err := registry.File(name, "model.json")
		if err != nil {
			t.Fatal(err)
		}
		var m worker.ModelFile
		if err := json.Unmarshal(data, &m); err != nil {
			t.Fatal(err)
		}
		if written, _ := json.MarshalIndent(m, "", "  "); string(written)+"\n" != string(data) {
			t.Errorf("%s's model.json is not in the written form:\n%s", name, written)
		}
		mustMkdirAll(t, filepath.Join(dir, name), 0o755)
		mustWriteFile(t, filepath.Join(dir, name, "model.onnx"), onnxtest.Upscaler(e.Scale, 0), 0o644)
		if f := Open(dir, name); f.Err != nil || f.Scale != e.Scale {
			t.Errorf("%s with its model: scale %d, %v", name, f.Scale, f.Err)
		}
	}
}

func TestAReceivedUpscalerIsInTheCatalogUntilItIsWithdrawn(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	at := time.Now().UTC().Truncate(time.Second)
	model := `{"version": 1, "kind": "upscaler", "scale": 2, "description": "sent", "files": [{"url": "https://example.org/m.onnx", "filename": "model.onnx", "size": 5, "sha256": "ab"}]}`
	receivePaths(t, priv, at, map[string][]byte{"upscalers/sent-x2/model.json": []byte(model)})
	e, ok := Listed("sent-x2")
	if !ok || e.Kind != worker.KindUpscaler || e.Scale != 2 || len(e.Registry) != 1 {
		t.Fatalf("listed = %+v, %v", e, ok)
	}
	mustMkdirAll(t, filepath.Join(dir, "sent-x2"), 0o755)
	mustWriteFile(t, filepath.Join(dir, "sent-x2", "model.onnx"), onnxtest.Upscaler(2, 0), 0o644)
	runs := func() {
		t.Helper()
		if f := Open(dir, "sent-x2"); f.Err != nil || f.Kind != worker.KindUpscaler || f.Scale != 2 {
			t.Errorf("the received upscaler's folder = %+v", f)
		}
	}
	runs()
	receivePaths(t, priv, at.Add(time.Minute), nil, manifest.Withdrawn{Kind: "upscalers", Name: "sent-x2"})
	if _, ok := Listed("sent-x2"); ok {
		t.Error("a withdrawn upscaler is still listed")
	}
	if slices.ContainsFunc(Catalog(dir), func(e worker.CatalogEntry) bool { return e.Name == "sent-x2" }) {
		t.Error("a withdrawn upscaler is still in the catalog")
	}
	runs()
}

func TestTheCatalogsOrderIsTheTaggersThenTheUpscalers(t *testing.T) {
	dir := t.TempDir()
	installUpscaler(t, dir, "a-folder", x4, onnxtest.Upscaler(4, 0), nil)
	var names []string
	for _, e := range Catalog(dir) {
		names = append(names, e.Name)
	}
	if want := slices.Concat(registry.Taggers, registry.Upscalers, []string{"a-folder"}); fmt.Sprint(names) != fmt.Sprint(want) {
		t.Errorf("catalog = %v, want %v", names, want)
	}
}
