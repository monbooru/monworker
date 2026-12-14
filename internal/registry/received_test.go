package registry_test

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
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
	m := manifest.Manifest{Format: 1, At: at, Files: map[string]string{}}
	b := manifest.Bundle{Files: map[string][]byte{}}
	for p, data := range files {
		sum := sha256.Sum256([]byte(data))
		m.Files[p] = hex.EncodeToString(sum[:])
		b.Files[p] = []byte(data)
	}
	for _, name := range withdrawn {
		m.Withdrawn = append(m.Withdrawn, manifest.Withdrawn{Kind: "taggers", Name: name})
	}
	body, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	b.Signed = manifest.Signed{Manifest: body, Signature: base64.StdEncoding.EncodeToString(ed25519.Sign(s.priv, body))}
	return b
}

var day = time.Date(2026, 12, 11, 0, 0, 0, 0, time.UTC)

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
			t.Errorf("taggers = %v, want new alone: a built-in keeps its embedded files", got.Taggers())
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
		{"a plugin", s.bundle(t, day, map[string]string{"plugins/x.json": `{}`}), registry.ErrNotTagger},
		{"a tagger without model.json", s.bundle(t, day, map[string]string{"taggers/new/dispatch_default.json": `{}`}), registry.ErrNotTagger},
		{"a file in a folder", s.bundle(t, day, map[string]string{"taggers/new/model.json": `{}`, "taggers/new/a/b.json": `{}`}), registry.ErrNotTagger},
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
	if err := r.Accept(s.bundle(t, day, map[string]string{"taggers/a/model.json": `{}`, "taggers/a/profile_default.json": `{}`})); err != nil {
		t.Fatal(err)
	}
	if err := r.Accept(s.bundle(t, day.Add(time.Hour), map[string]string{"taggers/b/model.json": `{}`})); err != nil {
		t.Fatal(err)
	}
	if err := r.Accept(s.bundle(t, day.Add(2*time.Hour), map[string]string{"taggers/a/model.json": `{"v":2}`})); err != nil {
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
	if err := r.Accept(s.bundle(t, day.Add(3*time.Hour), nil, "b")); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Taggers(), []string{"a"}) || !r.Has("b") {
		t.Errorf("after b is withdrawn: taggers %v, b's files kept %v", r.Taggers(), r.Has("b"))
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
