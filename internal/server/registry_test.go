package server

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/onnxtest"
	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/shared/manifest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

const sentLabels = "id,name,category\n0,1girl,0\n1,hatsune miku,4\n"

func signBundle(t *testing.T, priv ed25519.PrivateKey, at time.Time, files map[string]string, withdrawn ...string) []byte {
	t.Helper()
	return signListing(t, priv, at, files, nil, withdrawn...)
}

func signListing(t *testing.T, priv ed25519.PrivateKey, at time.Time, files, listed map[string]string, withdrawn ...string) []byte {
	t.Helper()
	m := manifest.Manifest{Format: 1, At: at, Files: map[string]string{}}
	b := manifest.Bundle{Files: map[string][]byte{}}
	for p, data := range listed {
		m.Files[p] = sha(data)
	}
	for p, data := range files {
		m.Files[p], b.Files[p] = sha(data), []byte(data)
	}
	for _, w := range withdrawn {
		m.Withdrawn = append(m.Withdrawn, manifest.Withdrawn{Kind: "taggers", Name: w})
	}
	body, _ := json.Marshal(m)
	b.Signed = manifest.Signed{Manifest: body, Signature: base64.StdEncoding.EncodeToString(ed25519.Sign(priv, body))}
	out, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func sentTagger() map[string]string {
	model := fmt.Sprintf(`{"version":1,"description":"sent","files":[`+
		`{"url":"https://example.org/model.onnx","filename":"model.onnx","size":%d,"sha256":%q},`+
		`{"url":"https://example.org/tags.csv","filename":"tags.csv","size":%d,"sha256":%q}]}`,
		len(newWeights), sha(newWeights), len(sentLabels), sha(sentLabels))
	return map[string]string{
		"taggers/sent/model.json":           model,
		"taggers/sent/profile_default.json": `{"version": 1, "profile": {"input_size": 8}}`,
	}
}

func TestATaggerSentWithTheManifestInstallsAsABuiltinDoes(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	c, _, _ := newWorkerWith(t, &fakeBackend{}, func(s *Server) {
		s.free = func(string) (int64, error) { return 1 << 40, nil }
	})
	ctx := context.Background()
	at := time.Now().UTC().Truncate(time.Second)

	if status, code := statusOf(put(c, "sent", "model.onnx", int64(len(newWeights)), newWeights)); status != http.StatusNotFound || code != worker.CodeUnknownModel {
		t.Fatalf("before the manifest: %d %s", status, code)
	}
	if err := c.PutRegistry(ctx, signBundle(t, priv, at, sentTagger())); err != nil {
		t.Fatal(err)
	}
	cat, err := c.Catalog(ctx)
	if err != nil || !slices.ContainsFunc(cat, func(e worker.CatalogEntry) bool { return e.Name == "sent" && len(e.Files) == 2 }) {
		t.Fatalf("catalog = %+v, %v", cat, err)
	}
	if err := put(c, "sent", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Fatal(err)
	}
	if err := put(c, "sent", "tags.csv", int64(len(sentLabels)), sentLabels); err != nil {
		t.Fatal(err)
	}
	var ms []worker.Model
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		if ms, err = c.Models(ctx); err != nil {
			t.Fatal(err)
		}
		if i := slices.IndexFunc(ms, func(m worker.Model) bool { return m.Name == "sent" }); i >= 0 && ms[i].Ready {
			break
		}
	}
	i := slices.IndexFunc(ms, func(m worker.Model) bool { return m.Name == "sent" })
	if i < 0 || !ms[i].Ready || ms[i].Input.Size != 8 || ms[i].Labels != 2 {
		t.Fatalf("models = %+v: want sent ready at the size its received profile gives", ms)
	}
	if _, err := c.Tag(ctx, worker.TagRequest{Models: []string{"sent"}, Priority: worker.PriorityInteractive, Frames: worker.FrameSpec{Size: 8}}, frames(1)); err != nil {
		t.Errorf("tag with the sent tagger: %v", err)
	}
}

func TestTheRegistryRouteRefusesWhatDoesNotCheck(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	_, other, _ := ed25519.GenerateKey(rand.Reader)
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	c, _ := newWorker(t, &fakeBackend{})
	ctx := context.Background()
	at := time.Now().UTC().Truncate(time.Second)
	if err := c.PutRegistry(ctx, signBundle(t, priv, at, sentTagger())); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		body   []byte
		status int
		code   string
	}{
		{"not a bundle", []byte("{"), http.StatusBadRequest, worker.CodeBadRequest},
		{"another key", signBundle(t, other, at, sentTagger()), http.StatusUnprocessableEntity, worker.CodeBadManifest},
		{"an older manifest", signBundle(t, priv, at.Add(-time.Hour), sentTagger()), http.StatusConflict, worker.CodeOlderManifest},
		{"a withdrawn tagger", signBundle(t, priv, at, sentTagger(), "sent"), http.StatusUnprocessableEntity, worker.CodeWithdrawn},
		{"a plugin", signBundle(t, priv, at, map[string]string{"plugins/x.json": "{}"}), http.StatusBadRequest, worker.CodeBadRequest},
		{"a stale manifest", signBundle(t, priv, at.Add(-manifest.MaxAge-time.Hour), sentTagger()), http.StatusConflict, "stale_manifest"},
	} {
		if status, code := statusOf(c.PutRegistry(ctx, tc.body)); status != tc.status || code != tc.code {
			t.Errorf("%s: %d %s, want %d %s", tc.name, status, code, tc.status, tc.code)
		}
	}
	tampered := manifest.Bundle{}
	_ = json.Unmarshal(signBundle(t, priv, at, sentTagger()), &tampered)
	tampered.Files["taggers/sent/profile_default.json"] = []byte(`{"version": 1, "profile": {"input_size": 9}}`)
	body, _ := json.Marshal(tampered)
	if status, code := statusOf(c.PutRegistry(ctx, body)); status != http.StatusUnprocessableEntity || code != worker.CodeBadManifest {
		t.Errorf("a tampered file: %d %s", status, code)
	}
}

func TestAManifestWithoutFilesTakesAWithdrawnTaggerOutOfTheCatalog(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	c, _ := newWorker(t, &fakeBackend{})
	ctx := context.Background()
	at := time.Now().UTC().Truncate(time.Second)
	if err := c.PutRegistry(ctx, signBundle(t, priv, at, sentTagger())); err != nil {
		t.Fatal(err)
	}
	listed := func() bool {
		cat, err := c.Catalog(ctx)
		if err != nil {
			t.Fatal(err)
		}
		return slices.ContainsFunc(cat, func(e worker.CatalogEntry) bool { return e.Name == "sent" })
	}
	if !listed() {
		t.Fatal("the sent tagger is not in the catalog")
	}
	if err := c.PutRegistry(ctx, signBundle(t, priv, at.Add(time.Minute), nil, "sent")); err != nil {
		t.Fatalf("a manifest without files: %v", err)
	}
	if listed() {
		t.Error("a withdrawn tagger stays in the catalog")
	}
}

func installSent(t *testing.T, at time.Time) (*worker.Client, ed25519.PrivateKey) {
	t.Helper()
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	c, _, _ := newWorkerWith(t, &fakeBackend{}, func(s *Server) {
		s.free = func(string) (int64, error) { return 1 << 40, nil }
	})
	if err := c.PutRegistry(context.Background(), signBundle(t, priv, at, sentTagger())); err != nil {
		t.Fatal(err)
	}
	if err := put(c, "sent", "model.onnx", int64(len(newWeights)), newWeights); err != nil {
		t.Fatal(err)
	}
	if err := put(c, "sent", "tags.csv", int64(len(sentLabels)), sentLabels); err != nil {
		t.Fatal(err)
	}
	readyModel(t, c, "sent")
	return c, priv
}

func readyModel(t *testing.T, c *worker.Client, name string) worker.Model {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		ms, err := c.Models(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		if i := slices.IndexFunc(ms, func(m worker.Model) bool { return m.Name == name }); i >= 0 && ms[i].Ready {
			return ms[i]
		}
	}
	t.Fatalf("%s is not ready", name)
	return worker.Model{}
}

func registryOf(t *testing.T, c *worker.Client, name string) map[string]string {
	t.Helper()
	cat, err := c.Catalog(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	i := slices.IndexFunc(cat, func(e worker.CatalogEntry) bool { return e.Name == name })
	if i < 0 {
		t.Fatalf("%s is not in the catalog", name)
	}
	return cat[i].Registry
}

func sums(files map[string]string) map[string]string {
	out := map[string]string{}
	for p, data := range files {
		out[path.Base(p)] = sha(data)
	}
	return out
}

func TestANewerManifestKeepsAReceivedTaggerRunning(t *testing.T) {
	at := time.Now().UTC().Truncate(time.Second).Add(-time.Hour)
	c, priv := installSent(t, at)
	ctx := context.Background()
	edited := sentTagger()
	edited["taggers/sent/profile_default.json"] = `{"version": 1, "profile": {"input_size": 16}}`
	edited["taggers/sent/dispatch_default.json"] = `{"version": 1, "rules": []}`
	if err := c.PutRegistry(ctx, signListing(t, priv, at.Add(time.Minute), nil, edited)); err != nil {
		t.Fatal(err)
	}
	if got := readyModel(t, c, "sent"); got.Input.Size != 8 {
		t.Errorf("sent's input = %d, want the 8 of the files it was installed with", got.Input.Size)
	}
	if got, want := registryOf(t, c, "sent"), sums(sentTagger()); !reflect.DeepEqual(got, want) {
		t.Errorf("sent's registry = %v, want the files it runs with %v", got, want)
	}
	if _, err := c.Tag(ctx, worker.TagRequest{Models: []string{"sent"}, Priority: worker.PriorityInteractive, Frames: worker.FrameSpec{Size: 8}}, frames(1)); err != nil {
		t.Errorf("tag once the registry changed: %v", err)
	}
}

func TestANewerBundleUpdatesAnInstalledTagger(t *testing.T) {
	at := time.Now().UTC().Truncate(time.Second).Add(-time.Hour)
	c, priv := installSent(t, at)
	ctx := context.Background()
	before, _, err := c.Labels(ctx, "sent", "")
	if err != nil {
		t.Fatal(err)
	}
	edited := sentTagger()
	edited["taggers/sent/profile_default.json"] = `{"version": 1, "profile": {"input_size": 8, "category_map": {"4": "character"}}}`
	edited["taggers/sent/dispatch_default.json"] = `{"version": 1, "rules": [{"source": "1girl", "category": "general", "name": "girl"}]}`
	if err := c.PutRegistry(ctx, signBundle(t, priv, at.Add(time.Minute), edited)); err != nil {
		t.Fatal(err)
	}
	if got, want := registryOf(t, c, "sent"), sums(edited); !reflect.DeepEqual(got, want) {
		t.Errorf("sent's registry = %v, want the new files' %v", got, want)
	}
	readyModel(t, c, "sent")
	after, _, err := c.Labels(ctx, "sent", "")
	if err != nil {
		t.Fatal(err)
	}
	if after.ETag == before.ETag || len(after.Mappings) != 1 || after.CategoryMap["4"] != "character" {
		t.Errorf("labels after the update = %+v, before %+v", after, before)
	}
	if _, err := c.Tag(ctx, worker.TagRequest{Models: []string{"sent"}, Priority: worker.PriorityInteractive, Frames: worker.FrameSpec{Size: 8}}, frames(1)); err != nil {
		t.Errorf("tag after the update: %v", err)
	}
}

func TestABundleUpdatesAnEmbeddedTagger(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	c, _ := newWorker(t, &fakeBackend{})
	embedded := registryOf(t, c, "wd-swinv2")
	if len(embedded) == 0 {
		t.Fatal("wd-swinv2 reports no registry files")
	}
	data, err := registry.FS.ReadFile(path.Join(registry.TaggersDir, "wd-swinv2", "model.json"))
	if err != nil {
		t.Fatal(err)
	}
	files := map[string]string{"taggers/wd-swinv2/model.json": string(data), "taggers/wd-swinv2/dispatch_default.json": `{"version": 1, "rules": []}`}
	if err := c.PutRegistry(context.Background(), signBundle(t, priv, time.Now().UTC().Truncate(time.Second), files)); err != nil {
		t.Fatal(err)
	}
	if got := registryOf(t, c, "wd-swinv2"); !reflect.DeepEqual(got, sums(files)) {
		t.Errorf("wd-swinv2's registry = %v, want the bundle's %v", got, sums(files))
	}
}

func serveReceived(t *testing.T) (*worker.Client, ed25519.PrivateKey, string) {
	t.Helper()
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	c, _, dir := newWorkerWith(t, &fakeBackend{}, func(s *Server) {
		s.free = func(string) (int64, error) { return 1 << 40, nil }
	})
	return c, priv, dir
}

func declared(files ...string) string {
	var list []string
	for i := 0; i < len(files); i += 2 {
		list = append(list, fmt.Sprintf(`{"url":"https://example.org/resolve/%s","filename":%q,"size":%d,"sha256":%q}`, files[i], files[i], len(files[i+1]), sha(files[i+1])))
	}
	return `{"format":2,"models":[{"name":"sent-x4","kind":"upscaler","scale":4,"description":"sent","files":[` + strings.Join(list, ",") + `]}]}`
}

func TestAModelWhoseFileIsRenamedRunsTheNewOneAndLosesTheOld(t *testing.T) {
	c, priv, dir := serveReceived(t)
	at := time.Now().UTC().Truncate(time.Second).Add(-time.Hour)
	v := func(n int) string { return string(onnxtest.Upscaler(4, int64(80+8*n))) }
	pass := func(files ...string) {
		t.Helper()
		at = at.Add(time.Minute)
		if err := c.PutRegistry(context.Background(), signBundle(t, priv, at, map[string]string{"plugins/viewer.json": declared(files...)})); err != nil {
			t.Fatal(err)
		}
	}
	sendFile := func(name, body string) {
		t.Helper()
		if err := put(c, "sent-x4", name, int64(len(body)), body); err != nil {
			t.Fatal(err)
		}
	}
	runs := func(when, file string, side int, folder ...string) {
		t.Helper()
		if m := readyModel(t, c, "sent-x4"); m.ModelFile != file || m.Input.Size != side {
			t.Errorf("%s: runs %s at %d px, want %s at %d", when, m.ModelFile, m.Input.Size, file, side)
		}
		if got := filesIn(t, filepath.Join(dir, "sent-x4")); !slices.Equal(got, folder) {
			t.Errorf("%s: the folder holds %v, want %v", when, got, folder)
		}
	}
	pass("model.onnx", v(1))
	sendFile("model.onnx", v(1))
	mustWrite(t, filepath.Join(dir, "sent-x4", "tagger.json"), `{"version": 1, "profile": {}}`)
	mustWrite(t, filepath.Join(dir, "sent-x4", "mine.onnx"), "kept by the operator")
	pass("v2.onnx", v(2), "v2.onnx.data", "weights")
	runs("before the new files", "model.onnx", 88, "mine.onnx", "model.onnx", "tagger.json")
	sendFile("v2.onnx", v(2))
	runs("with one of the two", "v2.onnx", 96, "mine.onnx", "model.onnx", "tagger.json", "v2.onnx")
	sendFile("v2.onnx.data", "weights")
	runs("with both", "v2.onnx", 96, "mine.onnx", "tagger.json", "v2.onnx", "v2.onnx.data")
	pass("v3.onnx", v(3))
	pass("v4.onnx", v(4))
	sendFile("v4.onnx", v(4))
	runs("a version never sent between", "v4.onnx", 112, "mine.onnx", "tagger.json", "v4.onnx")
}

func TestAnOlderFileGoesOnceItsEntryNeedsNoOther(t *testing.T) {
	c, priv, dir := serveReceived(t)
	at := time.Now().UTC().Truncate(time.Second).Add(-time.Hour)
	model := string(onnxtest.Upscaler(4, 88))
	pass := func(files ...string) {
		t.Helper()
		at = at.Add(time.Minute)
		if err := c.PutRegistry(context.Background(), signBundle(t, priv, at, map[string]string{"plugins/viewer.json": declared(files...)})); err != nil {
			t.Fatal(err)
		}
	}
	pass("model.onnx", model, "model.onnx.data", "weights")
	for name, body := range map[string]string{"model.onnx": model, "model.onnx.data": "weights"} {
		if err := put(c, "sent-x4", name, int64(len(body)), body); err != nil {
			t.Fatal(err)
		}
	}
	pass("model.onnx", model)
	if got := filesIn(t, filepath.Join(dir, "sent-x4")); !slices.Equal(got, []string{"model.onnx"}) {
		t.Errorf("the folder holds %v", got)
	}
}

func TestTheCatalogSaysWhichFilesOfAReceivedModelDiffer(t *testing.T) {
	c, priv, dir := serveReceived(t)
	at := time.Now().UTC().Truncate(time.Second).Add(-time.Hour)
	v1, v2 := string(onnxtest.Upscaler(4, 88)), string(onnxtest.Upscaler(4, 96))
	pass := func(files ...string) {
		t.Helper()
		at = at.Add(time.Minute)
		if err := c.PutRegistry(context.Background(), signBundle(t, priv, at, map[string]string{"plugins/viewer.json": declared(files...)})); err != nil {
			t.Fatal(err)
		}
	}
	differs := func(when string, want ...string) {
		t.Helper()
		cat, err := c.Catalog(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(cat, func(e worker.CatalogEntry) bool { return e.Name == "sent-x4" })
		if i < 0 {
			t.Fatalf("%s: sent-x4 is not in the catalog", when)
		}
		if !slices.Equal(cat[i].Differs, want) {
			t.Errorf("%s: %v differ, want %v", when, cat[i].Differs, want)
		}
	}
	sendFile := func(name, body string) {
		t.Helper()
		if err := put(c, "sent-x4", name, int64(len(body)), body); err != nil {
			t.Fatal(err)
		}
	}
	pass("model.onnx", v1)
	differs("before it is sent")
	sendFile("model.onnx", v1)
	differs("once sent")
	pass("model.onnx", v2, "model.onnx.data", "weights")
	differs("the new entry over the old file", "model.onnx", "model.onnx.data")
	sendFile("model.onnx", v2)
	differs("one of the two sent", "model.onnx.data")
	sendFile("model.onnx.data", "weights")
	differs("both sent")
	pass("renamed.onnx", v2)
	differs("another name", "renamed.onnx")

	mustWrite(t, filepath.Join(dir, "own", "model.onnx"), "x")
	mustWrite(t, filepath.Join(dir, "own", "model.json"), fmt.Sprintf(`{"version":1,"kind":"upscaler","scale":4,"files":[{"filename":"model.onnx","size":3,"sha256":%q}]}`, sha("abc")))
	mustWrite(t, filepath.Join(dir, "joytag", "model.onnx"), "x")
	cat, err := c.Catalog(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range cat {
		if e.Name != "sent-x4" && e.Differs != nil {
			t.Errorf("%s, which was not received, differs by %v", e.Name, e.Differs)
		}
	}
}

func TestAPluginsFileLeavesATaggerOfTheOperatorsAlone(t *testing.T) {
	c, priv, dir := serveReceived(t)
	ctx := context.Background()
	at := time.Now().UTC().Truncate(time.Second)
	bundle := signBundle(t, priv, at, map[string]string{"plugins/viewer.json": declared("model.onnx", "weights")})
	mustWrite(t, filepath.Join(dir, "sent-x4", "model.onnx"), string(onnxtest.Upscaler(4, 88)))
	mustWrite(t, filepath.Join(dir, "sent-x4", "tags.csv"), sentLabels)
	if status, code := statusOf(c.PutRegistry(ctx, bundle)); status != http.StatusBadRequest || code != worker.CodeBadRequest {
		t.Errorf("a plugin's file over a tagger: %d %s", status, code)
	}
	if m := readyModel(t, c, "sent-x4"); m.Kind != worker.KindTagger || m.Labels != 2 {
		t.Errorf("the tagger = %+v", m)
	}
	if err := os.Remove(filepath.Join(dir, "sent-x4", "tags.csv")); err != nil {
		t.Fatal(err)
	}
	if err := c.PutRegistry(ctx, bundle); err != nil {
		t.Errorf("over a folder with no labels, no tagger: %v", err)
	}
	mustWrite(t, filepath.Join(dir, "sent-x4", "tags.csv"), sentLabels)
	if err := c.PutRegistry(ctx, bundle); err != nil {
		t.Errorf("over the upscaler it became: %v", err)
	}
}
