package models

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/registry/legacy"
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
	m := f.Describe(dir, "d1", nil)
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
		digest, _ = d.Of(f)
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
		if m := installUpscaler(t, dir, tc.name, x4, onnxtest.Upscaler(4, 0), tc.others).Describe(dir, "d", nil); m.Input.Fill != tc.want || !m.Ready {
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
		m := installUpscaler(t, dir, tc.name, tc.doc, onnxtest.Upscaler(4, 0), nil).Describe(dir, "", nil)
		if m.Ready || m.Kind == worker.KindTagger || !strings.Contains(m.Reason, tc.why) {
			t.Errorf("%s: %+v", tc.name, m)
		}
	}
	bad := installUpscaler(t, dir, "axis", x4, onnxtest.Upscaler(4, 0), map[string]string{"tagger.json": `{"version": 1, "profile": {"normalize": "clip"}}`})
	if bad.Err == nil || !strings.Contains(bad.Err.Error(), "normalize") {
		t.Errorf("a profile an upscaler cannot use: %v", bad.Err)
	}
}

func TestAReceivedUpscalerIsInTheCatalogUntilItIsWithdrawn(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	at := time.Now().UTC().Truncate(time.Second)
	plugin := `{"models": [{"name": "sent-x2", "kind": "upscaler", "scale": 2, "description": "sent", "files": [{"url": "https://example.org/m.onnx", "filename": "model.onnx", "size": 5, "sha256": "ab"}]}]}`
	receivePaths(t, priv, at, map[string][]byte{"plugins/viewer.json": []byte(plugin)})
	e, ok := Listed(dir, "sent-x2")
	if !ok || e.Kind != worker.KindUpscaler || e.Scale != 2 || e.Description != "sent" || len(e.Files) != 1 || e.Registry["viewer.json"] == "" {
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
	receivePaths(t, priv, at.Add(time.Minute), nil, manifest.Withdrawn{Kind: "plugins", Name: "viewer"})
	if _, ok := Listed(dir, "sent-x2"); ok {
		t.Error("a withdrawn upscaler is still listed")
	}
	if slices.ContainsFunc(Catalog(dir), func(e worker.CatalogEntry) bool { return e.Name == "sent-x2" }) {
		t.Error("a withdrawn upscaler is still in the catalog")
	}
	runs()
}

func TestTheCatalogsOrderIsTheTaggersTheReceivedThenTheFolders(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	installUpscaler(t, dir, "a-folder", x4, onnxtest.Upscaler(4, 0), nil)
	makeFolders(t, dir)
	receivePaths(t, priv, time.Now().UTC().Truncate(time.Second), map[string][]byte{"plugins/viewer.json": []byte(`{"models": [{"name": "sent-x4", "kind": "upscaler", "scale": 4}]}`)})
	var names []string
	for _, e := range Catalog(dir) {
		names = append(names, e.Name)
	}
	if want := slices.Concat(legacy.Taggers, []string{"sent-x4", "a-folder"}); !slices.Equal(names, want) {
		t.Errorf("catalog = %v, want %v", names, want)
	}
}
