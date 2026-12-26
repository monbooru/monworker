package registry_test

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	wireregistry "github.com/monbooru/monwire/registry"
	"github.com/monbooru/monworker/internal/registry"
)

type signer struct {
	pub  ed25519.PublicKey
	priv ed25519.PrivateKey
}

func newSigner(t *testing.T) signer {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return signer{pub, priv}
}

func (s signer) bundle(t *testing.T, at time.Time, files map[string]string, withdrawn ...string) wireregistry.Bundle {
	t.Helper()
	return s.bundleListing(t, at, files, nil, withdrawn...)
}

func (s signer) bundleListing(t *testing.T, at time.Time, files, others map[string]string, withdrawn ...string) wireregistry.Bundle {
	t.Helper()
	var gone []wireregistry.Withdrawn
	for _, name := range withdrawn {
		gone = append(gone, wireregistry.Withdrawn{Kind: "taggers", Name: name})
	}
	return s.sign(t, at, files, others, gone...)
}

func (s signer) sign(t *testing.T, at time.Time, files, others map[string]string, withdrawn ...wireregistry.Withdrawn) wireregistry.Bundle {
	t.Helper()
	m := wireregistry.Manifest{Format: 1, At: at, Files: map[string]string{}, Withdrawn: withdrawn}
	b := wireregistry.Bundle{Files: map[string][]byte{}}
	for p, data := range others {
		sum := sha256.Sum256([]byte(data))
		m.Files[p] = hex.EncodeToString(sum[:])
	}
	for p, data := range files {
		sum := sha256.Sum256([]byte(data))
		m.Files[p] = hex.EncodeToString(sum[:])
		b.Files[p] = []byte(data)
	}
	body, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	b.Signed = wireregistry.Signed{Manifest: body, Signature: base64.StdEncoding.EncodeToString(ed25519.Sign(s.priv, body))}
	return b
}

var day = time.Now().UTC().Truncate(time.Second)

func TestAReceivedTaggerIsKeptAcrossARestart(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "monworker-registry.json")
	r := registry.NewReceived(file, s.pub)
	files := map[string]string{"taggers/new/model.json": `{"version":1}`, "taggers/new/profile_default.json": `{}`, "taggers/wd-swinv2/model.json": `{"version":1,"description":"other"}`}
	if err := r.Accept(s.bundle(t, day, files)); err != nil {
		t.Fatal(err)
	}
	again := registry.NewReceived(file, s.pub)
	for _, got := range []*registry.Received{r, again} {
		if data, ok := got.File("new", "profile_default.json"); !ok || string(data) != `{}` {
			t.Errorf("profile_default.json = %q, %v", data, ok)
		}
		if !slices.Equal(got.Taggers(), []string{"new", "wd-swinv2"}) {
			t.Errorf("taggers = %v, want new and wd-swinv2", got.Taggers())
		}
	}
	if err := again.Accept(s.bundle(t, day.Add(-time.Hour), files)); !errors.Is(err, wireregistry.ErrOlder) {
		t.Errorf("an older manifest after a restart: %v", err)
	}
}

func TestABundleThatDoesNotCheckIsRefused(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	tampered := s.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1}`})
	tampered.Files["taggers/new/model.json"] = []byte(`{"version":2}`)
	other := newSigner(t)
	for _, tc := range []struct {
		name string
		b    wireregistry.Bundle
		want error
	}{
		{"a file changed", tampered, wireregistry.ErrNotListed},
		{"another key", other.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1}`}), wireregistry.ErrSignature},
		{"a withdrawn tagger", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1}`}, "new"), wireregistry.ErrWithdrawn},
		{"a model.json of a later version", s.bundle(t, day, map[string]string{"taggers/wd-swinv2/model.json": `{"version":2}`}), registry.ErrNotModel},
		{"a model.json that does not parse", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1`}), registry.ErrNotModel},
		{"a plugin", s.bundle(t, day, map[string]string{"plugins/x.json": `{}`}), registry.ErrNotModel},
		{"a tagger without model.json", s.bundle(t, day, map[string]string{"taggers/new/dispatch_default.json": `{}`}), registry.ErrNotModel},
		{"a rule set", s.bundle(t, day, map[string]string{"rules/x.json": `{}`}), registry.ErrNotModel},
		{"a path out of the folders", s.bundle(t, day, map[string]string{"plugins/../taggers/model.json": `{"version":1}`}), registry.ErrNotModel},
		{"a plugin out of its folder", s.bundle(t, day, map[string]string{"plugins/a/up.json": declares(4, "up")}), registry.ErrNotModel},
		{"a plugin's model named as a path", s.bundle(t, day, map[string]string{"plugins/up.json": declares(4, "../up")}), registry.ErrNotModel},
		{"a plugin's model of another kind", s.bundle(t, day, map[string]string{"plugins/up.json": strings.Replace(declares(4, "up"), "upscaler", "tagger", 1)}), registry.ErrNotModel},
		{"an upscaler named as a legacy tagger", s.bundle(t, day, map[string]string{"plugins/up.json": declares(4, "joytag")}), registry.ErrNotModel},
		{"a tagger and an upscaler of one name", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1}`, "plugins/up.json": declares(4, "new")}), registry.ErrNotModel},
		{"a withdrawn plugin", s.sign(t, day, map[string]string{"plugins/up.json": declares(4, "up")}, nil, wireregistry.Withdrawn{Kind: "plugins", Name: "up"}), wireregistry.ErrWithdrawn},
		{"a file in a folder", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1}`, "taggers/new/a/b.json": `{}`}), registry.ErrNotModel},
	} {
		if err := r.Accept(tc.b); !errors.Is(err, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, err, tc.want)
		}
	}
	if len(r.Taggers())+len(r.Upscalers()) != 0 {
		t.Errorf("a refused bundle left %v and %v", r.Taggers(), r.Upscalers())
	}
}

func TestANewerManifestKeepsTheOtherTaggers(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	a := map[string]string{"taggers/a/model.json": `{"version":1}`, "taggers/a/profile_default.json": `{}`}
	b := map[string]string{"taggers/b/model.json": `{"version":1}`}
	if err := r.Accept(s.bundle(t, day, a)); err != nil {
		t.Fatal(err)
	}
	if err := r.Accept(s.bundleListing(t, day.Add(time.Hour), b, a)); err != nil {
		t.Fatal(err)
	}
	if err := r.Accept(s.bundleListing(t, day.Add(2*time.Hour), map[string]string{"taggers/a/model.json": `{"version":1,"v":2}`}, b)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Taggers(), []string{"a", "b"}) {
		t.Errorf("taggers = %v", r.Taggers())
	}
	if data, _ := r.File("a", "model.json"); string(data) != `{"version":1,"v":2}` {
		t.Errorf("a's model.json = %q", data)
	}
	if _, ok := r.File("a", "profile_default.json"); ok {
		t.Error("a's profile_default.json outlived the bundle that no longer carries it")
	}
	if err := r.Accept(s.bundleListing(t, day.Add(3*time.Hour), nil, map[string]string{"taggers/a/model.json": `{"version":1,"v":2}`}, "b")); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Taggers(), []string{"a"}) || !r.Has("b") {
		t.Errorf("after b is withdrawn: taggers %v, b's files kept %v", r.Taggers(), r.Has("b"))
	}
}

func TestANewerManifestKeepsAReceivedTaggersFilesUntilANewerBundle(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	a := map[string]string{"taggers/a/model.json": `{"version":1}`, "taggers/a/profile_default.json": `{}`}
	b := map[string]string{"taggers/b/model.json": `{"version":1}`, "taggers/b/profile_default.json": `{}`}
	gone := map[string]string{"taggers/gone/model.json": `{"version":1}`}
	pulled := map[string]string{"taggers/pulled/model.json": `{"version":1}`}
	all := map[string]string{}
	for _, files := range []map[string]string{a, b, gone, pulled} {
		maps.Copy(all, files)
	}
	if err := r.Accept(s.bundle(t, day, all)); err != nil {
		t.Fatal(err)
	}
	listed := map[string]string{"taggers/b/model.json": `{"version":1,"v":2}`, "taggers/b/profile_default.json": `{"v":2}`}
	maps.Copy(listed, a)
	if err := r.Accept(s.bundleListing(t, day.Add(time.Hour), map[string]string{"taggers/c/model.json": `{"version":1}`}, listed, "pulled")); err != nil {
		t.Fatal(err)
	}
	for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
		if !slices.Equal(got.Taggers(), []string{"a", "b", "c", "gone"}) {
			t.Errorf("taggers = %v, want a, b, c and gone", got.Taggers())
		}
		if data, ok := got.File("b", "profile_default.json"); !ok || string(data) != `{}` {
			t.Errorf("b's profile_default.json, other bytes in the registry now: %q, %v", data, ok)
		}
		if !got.Has("gone") || !got.Has("pulled") {
			t.Errorf("kept gone %v, pulled %v: a tagger's files stay until a newer bundle or a withdrawal", got.Has("gone"), got.Has("pulled"))
		}
	}
	if err := r.Accept(s.bundleListing(t, day.Add(2*time.Hour), map[string]string{"taggers/b/model.json": `{"version":1,"v":2}`}, listed)); err != nil {
		t.Fatal(err)
	}
	if data, _ := r.File("b", "model.json"); string(data) != `{"version":1,"v":2}` {
		t.Errorf("b's model.json after its newer bundle = %q", data)
	}
	if _, ok := r.File("b", "profile_default.json"); ok {
		t.Error("b's newer bundle left its older profile_default.json")
	}
}

func TestABundleUpdatesALegacyTagger(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	if err := r.Accept(s.bundle(t, day, map[string]string{"taggers/wd-swinv2/model.json": `{"version":1,"v":2}`, "taggers/wd-swinv2/dispatch_default.json": `{"v":2}`})); err != nil {
		t.Fatal(err)
	}
	for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
		if data, ok := got.File("wd-swinv2", "dispatch_default.json"); !ok || string(data) != `{"v":2}` {
			t.Errorf("wd-swinv2's dispatch_default.json = %q, %v", data, ok)
		}
		if !slices.Equal(got.Taggers(), []string{"wd-swinv2"}) {
			t.Errorf("taggers = %v: a received legacy tagger is not listed", got.Taggers())
		}
	}
}

func TestAKeptFileItsManifestDoesNotListIsNotRead(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	if err := r.Accept(s.bundle(t, day, map[string]string{"taggers/a/model.json": `{"version":1}`, "taggers/b/model.json": `{"version":1}`})); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	var kept map[string]json.RawMessage
	if err := json.Unmarshal(data, &kept); err != nil {
		t.Fatal(err)
	}
	var taggers map[string]wireregistry.Bundle
	if err := json.Unmarshal(kept["taggers"], &taggers); err != nil {
		t.Fatal(err)
	}
	b := taggers["b"]
	b.Files["taggers/b/model.json"] = []byte(`{"v":2}`)
	taggers["b"] = b
	kept["taggers"], _ = json.Marshal(taggers)
	data, _ = json.Marshal(kept)
	if err := os.WriteFile(file, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := registry.NewReceived(file, s.pub).Taggers(); !slices.Equal(got, []string{"a"}) {
		t.Errorf("taggers = %v, want a alone", got)
	}
}

func TestAReaderSeesWhatAnotherProcessTook(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	child := registry.NewReceived(file, s.pub)
	front := registry.NewReceived(file, s.pub)
	if err := front.Accept(s.bundle(t, day, map[string]string{"taggers/new/model.json": `{"version":1}`})); err != nil {
		t.Fatal(err)
	}
	if !child.Has("new") {
		t.Error("the child does not see the tagger the front took")
	}
	if err := os.WriteFile(file, []byte("not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !child.Has("new") {
		t.Error("a file that does not read dropped what was kept")
	}
}

func TestAManifestMoreThanAWeekOldIsRefused(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	old := time.Now().Add(-wireregistry.MaxAge - time.Hour)
	if err := r.Accept(s.bundle(t, old, map[string]string{"taggers/new/model.json": `{"version":1}`})); !errors.Is(err, wireregistry.ErrStale) {
		t.Errorf("a manifest past a week: %v", err)
	}
	if len(r.Taggers()) != 0 {
		t.Errorf("a stale bundle left %v", r.Taggers())
	}
}

func TestAReceivedTaggerStaysOnceItsManifestIsAWeekOld(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	b := s.bundle(t, time.Now().Add(-wireregistry.MaxAge-time.Hour), map[string]string{"taggers/new/model.json": `{"version":1}`})
	data, err := json.Marshal(map[string]any{"manifest": b.Manifest, "signature": b.Signature, "taggers": map[string]wireregistry.Bundle{"new": b}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := registry.NewReceived(file, s.pub).Taggers(); !slices.Equal(got, []string{"new"}) {
		t.Errorf("taggers = %v, want new kept: it was checked when it came", got)
	}
}

func declares(scale int, names ...string) string {
	var models []string
	for _, name := range names {
		models = append(models, fmt.Sprintf(`{"name":%q,"kind":"upscaler","scale":%d}`, name, scale))
	}
	return `{"format":2,"models":[` + strings.Join(models, ",") + `]}`
}

func scaleOf(t *testing.T, r *registry.Received, name string) int {
	t.Helper()
	var m struct {
		Version, Scale int
		Kind           string
	}
	data, ok := r.File(name, "model.json")
	if !ok {
		return 0
	}
	if err := json.Unmarshal(data, &m); err != nil || m.Version != 1 || m.Kind != "upscaler" {
		t.Fatalf("%s's model.json = %s, %v", name, data, err)
	}
	return m.Scale
}

func withdrawn(plugins ...string) []wireregistry.Withdrawn {
	var out []wireregistry.Withdrawn
	for _, name := range plugins {
		out = append(out, wireregistry.Withdrawn{Kind: "plugins", Name: name})
	}
	return out
}

func TestTheUpscalersAPluginDeclaresAreKeptBesideTheTaggers(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	plugin := declares(4, "up", "up-too")
	if err := r.Accept(s.bundle(t, day, map[string]string{"plugins/viewer.json": plugin, "taggers/a/model.json": `{"version":1}`})); err != nil {
		t.Fatal(err)
	}
	for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
		if !slices.Equal(got.Upscalers(), []string{"up", "up-too"}) || !slices.Equal(got.Taggers(), []string{"a"}) {
			t.Errorf("upscalers %v, taggers %v", got.Upscalers(), got.Taggers())
		}
		sum := sha256.Sum256([]byte(plugin))
		if scaleOf(t, got, "up") != 4 || !maps.Equal(got.Sums("up"), map[string]string{"viewer.json": hex.EncodeToString(sum[:])}) {
			t.Errorf("up: scale %d, sums %v", scaleOf(t, got, "up"), got.Sums("up"))
		}
		if _, ok := got.File("up", "profile_default.json"); ok {
			t.Error("an upscaler has a file its plugin does not declare")
		}
	}
	if err := r.Accept(s.bundle(t, day, map[string]string{"taggers/up/model.json": `{"version":1}`})); !errors.Is(err, registry.ErrNotModel) {
		t.Errorf("a tagger named as a kept upscaler: %v", err)
	}
	if err := r.Accept(s.bundle(t, day, map[string]string{"plugins/other.json": declares(4, "a")})); !errors.Is(err, registry.ErrNotModel) {
		t.Errorf("an upscaler named as a kept tagger: %v", err)
	}
	if err := r.Accept(s.sign(t, day, nil, nil, wireregistry.Withdrawn{Kind: "taggers", Name: "viewer"}, wireregistry.Withdrawn{Kind: "plugins", Name: "a"})); err != nil || len(r.Upscalers()) != 2 || len(r.Taggers()) != 1 {
		t.Errorf("a withdrawal of the other kind's name: %v, upscalers %v, taggers %v", err, r.Upscalers(), r.Taggers())
	}
	if err := r.Accept(s.sign(t, day, nil, nil, withdrawn("viewer")...)); err != nil || len(r.Upscalers()) != 0 || !r.Has("up") || scaleOf(t, r, "up") != 4 {
		t.Errorf("once withdrawn: %v, upscalers %v, its file kept %v", err, r.Upscalers(), r.Has("up"))
	}
}

func TestAModelTwoPluginsDeclareGoesWithTheLastOfThem(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	accept := func(hour int, files map[string]string, gone ...string) {
		t.Helper()
		if err := r.Accept(s.sign(t, day.Add(time.Duration(hour)*time.Hour), files, nil, withdrawn(gone...)...)); err != nil {
			t.Fatal(err)
		}
	}
	check := func(when string, scale int, listed bool) {
		t.Helper()
		for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
			if scaleOf(t, got, "up") != scale || slices.Contains(got.Upscalers(), "up") != listed {
				t.Errorf("%s: scale %d, listed %v, want %d, %v", when, scaleOf(t, got, "up"), got.Upscalers(), scale, listed)
			}
		}
	}
	accept(0, map[string]string{"plugins/z.json": declares(2, "up")})
	accept(1, map[string]string{"plugins/a.json": declares(4, "up")})
	check("the newer declaration", 4, true)
	accept(2, map[string]string{"plugins/z.json": declares(2, "up")})
	check("the older plugin's newer file", 2, true)
	accept(3, nil, "z")
	check("one of the two withdrawn", 2, true)
	accept(4, nil, "z", "a")
	check("both withdrawn", 2, false)
}

func TestAModelItsPluginNoLongerDeclaresKeepsItsFile(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	for hour, name := range []string{"old-x4", "new-x4"} {
		if err := r.Accept(s.bundle(t, day.Add(time.Duration(hour)*time.Hour), map[string]string{"plugins/viewer.json": declares(4, name)})); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(r.Upscalers(), []string{"new-x4", "old-x4"}) || scaleOf(t, r, "old-x4") != 4 {
		t.Errorf("upscalers = %v", r.Upscalers())
	}
}

func TestAFileOutsideItsFolderIsRefused(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	for _, name := range []string{"../evil.onnx", "/evil.onnx", "a/b.onnx", `..\\evil.onnx`, `C:evil.onnx`, "..", ".", ""} {
		list := fmt.Sprintf(`"files":[{"filename":"model.onnx"},{"filename":%q}]`, name)
		for p, file := range map[string]string{
			"plugins/viewer.json":    `{"models":[{"name":"up","kind":"upscaler","scale":4,` + list + `}]}`,
			"taggers/new/model.json": `{"version":1,` + list + `}`,
		} {
			if err := r.Accept(s.bundle(t, day, map[string]string{p: file})); !errors.Is(err, registry.ErrNotModel) {
				t.Errorf("%s with the file %q: %v", p, name, err)
			}
		}
	}
	if r.Has("up") || r.Has("new") {
		t.Error("a model of a refused bundle is kept")
	}
}

func TestATaggerTakesTheNameOfAWithdrawnUpscaler(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	accept := func(hour int, files map[string]string, gone ...string) error {
		return r.Accept(s.sign(t, day.Add(time.Duration(hour)*time.Hour), files, nil, withdrawn(gone...)...))
	}
	for _, plugin := range []string{"a", "b"} {
		if err := accept(0, map[string]string{"plugins/" + plugin + ".json": declares(4, "up")}); err != nil {
			t.Fatal(err)
		}
	}
	tagger := map[string]string{"taggers/up/model.json": `{"version":1}`}
	if err := accept(1, tagger, "a"); !errors.Is(err, registry.ErrNotModel) {
		t.Errorf("while a plugin that declares it stands: %v", err)
	}
	if err := accept(2, tagger, "a", "b"); err != nil {
		t.Errorf("once both are withdrawn: %v", err)
	}
	for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
		if data, _ := got.File("up", "model.json"); !slices.Equal(got.Taggers(), []string{"up"}) || len(got.Upscalers()) != 0 || string(data) != `{"version":1}` {
			t.Errorf("taggers %v, upscalers %v, model.json %s", got.Taggers(), got.Upscalers(), data)
		}
	}
}

func TestAnUpscalersSumsNameEveryPluginItCameWith(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	want := map[string]string{}
	for hour, plugin := range []string{"z", "a"} {
		file := declares(2+2*hour, "up")
		if err := r.Accept(s.bundle(t, day.Add(time.Duration(hour)*time.Hour), map[string]string{"plugins/" + plugin + ".json": file})); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256([]byte(file))
		want[plugin+".json"] = hex.EncodeToString(sum[:])
	}
	if got := r.Sums("up"); !maps.Equal(got, want) {
		t.Errorf("sums = %v, want %v", got, want)
	}
}
