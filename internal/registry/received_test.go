package registry_test

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/shared/manifest"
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

func (s signer) bundle(t *testing.T, at time.Time, files map[string]string, withdrawn ...string) manifest.Bundle {
	t.Helper()
	return s.bundleListing(t, at, files, nil, withdrawn...)
}

func (s signer) bundleListing(t *testing.T, at time.Time, files, others map[string]string, withdrawn ...string) manifest.Bundle {
	t.Helper()
	var gone []manifest.Withdrawn
	for _, name := range withdrawn {
		gone = append(gone, manifest.Withdrawn{Kind: "taggers", Name: name})
	}
	return s.sign(t, at, files, others, gone...)
}

func (s signer) sign(t *testing.T, at time.Time, files, others map[string]string, withdrawn ...manifest.Withdrawn) manifest.Bundle {
	t.Helper()
	m := manifest.Manifest{Format: 1, At: at, Files: map[string]string{}, Withdrawn: withdrawn}
	b := manifest.Bundle{Files: map[string][]byte{}}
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
	b.Signed = manifest.Signed{Manifest: body, Signature: base64.StdEncoding.EncodeToString(ed25519.Sign(s.priv, body))}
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
		if !slices.Equal(got.Taggers(), []string{"new"}) {
			t.Errorf("taggers = %v, want new alone: the release lists a built-in", got.Taggers())
		}
	}
	if err := again.Accept(s.bundle(t, day.Add(-time.Hour), files)); !errors.Is(err, manifest.ErrOlder) {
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
		b    manifest.Bundle
		want error
	}{
		{"a file changed", tampered, manifest.ErrNotListed},
		{"another key", other.bundle(t, day, map[string]string{"taggers/new/model.json": `{}`}), manifest.ErrSignature},
		{"a withdrawn tagger", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{}`}, "new"), manifest.ErrWithdrawn},
		{"a plugin", s.bundle(t, day, map[string]string{"plugins/x.json": `{}`}), registry.ErrNotModel},
		{"a tagger without model.json", s.bundle(t, day, map[string]string{"taggers/new/dispatch_default.json": `{}`}), registry.ErrNotModel},
		{"a rule set", s.bundle(t, day, map[string]string{"rules/x.json": `{}`}), registry.ErrNotModel},
		{"a path out of the folders", s.bundle(t, day, map[string]string{"upscalers/../taggers/model.json": `{}`}), registry.ErrNotModel},
		{"an upscaler without model.json", s.bundle(t, day, map[string]string{"upscalers/new/profile_default.json": `{}`}), registry.ErrNotModel},
		{"an upscaler named as a tagger", s.bundle(t, day, map[string]string{"upscalers/joytag/model.json": `{}`}), registry.ErrNotModel},
		{"a tagger and an upscaler of one name", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{}`, "upscalers/new/model.json": `{}`}), registry.ErrNotModel},
		{"a file in a folder", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{}`, "taggers/new/a/b.json": `{}`}), registry.ErrNotModel},
	} {
		if err := r.Accept(tc.b); !errors.Is(err, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, err, tc.want)
		}
	}
	if len(r.Taggers()) != 0 {
		t.Errorf("a refused bundle left %v", r.Taggers())
	}
}

func TestANewerManifestKeepsTheOtherTaggers(t *testing.T) {
	s := newSigner(t)
	r := registry.NewReceived(filepath.Join(t.TempDir(), "r.json"), s.pub)
	a := map[string]string{"taggers/a/model.json": `{}`, "taggers/a/profile_default.json": `{}`}
	b := map[string]string{"taggers/b/model.json": `{}`}
	if err := r.Accept(s.bundle(t, day, a)); err != nil {
		t.Fatal(err)
	}
	if err := r.Accept(s.bundleListing(t, day.Add(time.Hour), b, a)); err != nil {
		t.Fatal(err)
	}
	if err := r.Accept(s.bundleListing(t, day.Add(2*time.Hour), map[string]string{"taggers/a/model.json": `{"v":2}`}, b)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Taggers(), []string{"a", "b"}) {
		t.Errorf("taggers = %v", r.Taggers())
	}
	if data, _ := r.File("a", "model.json"); string(data) != `{"v":2}` {
		t.Errorf("a's model.json = %q", data)
	}
	if _, ok := r.File("a", "profile_default.json"); ok {
		t.Error("a's profile_default.json outlived the bundle that no longer carries it")
	}
	if err := r.Accept(s.bundleListing(t, day.Add(3*time.Hour), nil, map[string]string{"taggers/a/model.json": `{"v":2}`}, "b")); err != nil {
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
	a := map[string]string{"taggers/a/model.json": `{}`, "taggers/a/profile_default.json": `{}`}
	b := map[string]string{"taggers/b/model.json": `{}`, "taggers/b/profile_default.json": `{}`}
	gone := map[string]string{"taggers/gone/model.json": `{}`}
	pulled := map[string]string{"taggers/pulled/model.json": `{}`}
	all := map[string]string{}
	for _, files := range []map[string]string{a, b, gone, pulled} {
		maps.Copy(all, files)
	}
	if err := r.Accept(s.bundle(t, day, all)); err != nil {
		t.Fatal(err)
	}
	listed := map[string]string{"taggers/b/model.json": `{"v":2}`, "taggers/b/profile_default.json": `{"v":2}`}
	maps.Copy(listed, a)
	if err := r.Accept(s.bundleListing(t, day.Add(time.Hour), map[string]string{"taggers/c/model.json": `{}`}, listed, "pulled")); err != nil {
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
	if err := r.Accept(s.bundleListing(t, day.Add(2*time.Hour), map[string]string{"taggers/b/model.json": `{"v":2}`}, listed)); err != nil {
		t.Fatal(err)
	}
	if data, _ := r.File("b", "model.json"); string(data) != `{"v":2}` {
		t.Errorf("b's model.json after its newer bundle = %q", data)
	}
	if _, ok := r.File("b", "profile_default.json"); ok {
		t.Error("b's newer bundle left its older profile_default.json")
	}
}

func TestABundleUpdatesAnEmbeddedTagger(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	if err := r.Accept(s.bundle(t, day, map[string]string{"taggers/wd-swinv2/model.json": `{"v":2}`, "taggers/wd-swinv2/dispatch_default.json": `{"v":2}`})); err != nil {
		t.Fatal(err)
	}
	for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
		if data, ok := got.File("wd-swinv2", "dispatch_default.json"); !ok || string(data) != `{"v":2}` {
			t.Errorf("wd-swinv2's dispatch_default.json = %q, %v", data, ok)
		}
		if len(got.Taggers()) != 0 {
			t.Errorf("taggers = %v: an embedded one is listed by the release", got.Taggers())
		}
	}
}

func TestAKeptFileItsManifestDoesNotListIsNotRead(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	if err := r.Accept(s.bundle(t, day, map[string]string{"taggers/a/model.json": `{}`, "taggers/b/model.json": `{}`})); err != nil {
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
	var taggers map[string]manifest.Bundle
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
	if err := front.Accept(s.bundle(t, day, map[string]string{"taggers/new/model.json": `{}`})); err != nil {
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
	old := time.Now().Add(-manifest.MaxAge - time.Hour)
	if err := r.Accept(s.bundle(t, old, map[string]string{"taggers/new/model.json": `{}`})); !errors.Is(err, manifest.ErrStale) {
		t.Errorf("a manifest past a week: %v", err)
	}
	if len(r.Taggers()) != 0 {
		t.Errorf("a stale bundle left %v", r.Taggers())
	}
}

func TestAReceivedTaggerStaysOnceItsManifestIsAWeekOld(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	b := s.bundle(t, time.Now().Add(-manifest.MaxAge-time.Hour), map[string]string{"taggers/new/model.json": `{}`})
	data, err := json.Marshal(map[string]any{"manifest": b.Manifest, "signature": b.Signature, "taggers": map[string]manifest.Bundle{"new": b}})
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

func TestAReceivedUpscalerIsKeptBesideTheTaggers(t *testing.T) {
	s := newSigner(t)
	file := filepath.Join(t.TempDir(), "r.json")
	r := registry.NewReceived(file, s.pub)
	files := map[string]string{"upscalers/up/model.json": `{"kind":"upscaler"}`, "taggers/a/model.json": `{}`}
	if err := r.Accept(s.bundle(t, day, files)); err != nil {
		t.Fatal(err)
	}
	for _, got := range []*registry.Received{r, registry.NewReceived(file, s.pub)} {
		if !slices.Equal(got.Upscalers(), []string{"up"}) || !slices.Equal(got.Taggers(), []string{"a"}) {
			t.Errorf("upscalers %v, taggers %v", got.Upscalers(), got.Taggers())
		}
		if data, ok := got.File("up", "model.json"); !ok || string(data) != `{"kind":"upscaler"}` || len(got.Sums("up")) != 1 {
			t.Errorf("up's model.json = %q, %v", data, ok)
		}
	}
	gone := func(kind, name string) manifest.Withdrawn { return manifest.Withdrawn{Kind: kind, Name: name} }
	if err := r.Accept(s.sign(t, day, nil, nil, gone("taggers", "up"), gone("upscalers", "a"))); err != nil || len(r.Upscalers()) != 1 || len(r.Taggers()) != 1 {
		t.Errorf("a withdrawal of the other kind's name: %v, upscalers %v, taggers %v", err, r.Upscalers(), r.Taggers())
	}
	if err := r.Accept(s.sign(t, day, map[string]string{"upscalers/up/model.json": `{}`}, nil, gone("upscalers", "up"))); !errors.Is(err, manifest.ErrWithdrawn) {
		t.Errorf("the bundle of a withdrawn upscaler: %v", err)
	}
	if err := r.Accept(s.sign(t, day, nil, nil, gone("upscalers", "up"))); err != nil || len(r.Upscalers()) != 0 || !r.Has("up") {
		t.Errorf("once withdrawn: %v, upscalers %v, its files kept %v", err, r.Upscalers(), r.Has("up"))
	}
}
