package models

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/shared/manifest"
	"github.com/monbooru/monworker/internal/shared/worker"
)

func receive(t *testing.T, priv ed25519.PrivateKey, at time.Time, name, from string, withdrawn ...string) {
	t.Helper()
	m := manifest.Manifest{Format: 1, At: at, Files: map[string]string{}}
	b := manifest.Bundle{Files: map[string][]byte{}}
	src := filepath.Join("..", "registry", registry.TaggersDir, from)
	entries, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		data, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		p := "taggers/" + name + "/" + e.Name()
		sum := sha256.Sum256(data)
		m.Files[p], b.Files[p] = hex.EncodeToString(sum[:]), data
	}
	for _, w := range withdrawn {
		m.Withdrawn = append(m.Withdrawn, manifest.Withdrawn{Kind: "taggers", Name: w})
	}
	body, _ := json.Marshal(m)
	b.Signed = manifest.Signed{Manifest: body, Signature: base64.StdEncoding.EncodeToString(ed25519.Sign(priv, body))}
	if err := registry.Kept.Accept(b); err != nil {
		t.Fatal(err)
	}
}

func useReceived(t *testing.T) ed25519.PrivateKey {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	was := registry.Kept
	registry.Kept = registry.NewReceived(filepath.Join(t.TempDir(), "monworker-registry.json"), pub)
	t.Cleanup(func() { registry.Kept = was })
	return priv
}

func TestAReceivedTaggerIsInTheCatalogAsABuiltinIs(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	if _, ok := Listed("eva-copy"); ok {
		t.Fatal("a tagger not received is listed")
	}
	at := time.Date(2026, 12, 11, 0, 0, 0, 0, time.UTC)
	receive(t, priv, at, "eva-copy", "animetimm-eva02")

	builtin, _ := Listed("animetimm-eva02")
	got, ok := Listed("eva-copy")
	if !ok || !reflect.DeepEqual(got.Files, builtin.Files) || got.Description != builtin.Description {
		t.Fatalf("listed = %+v, %v", got, ok)
	}
	i := slices.IndexFunc(Catalog(dir), func(e worker.CatalogEntry) bool { return e.Name == "eva-copy" })
	if i < 0 || Catalog(dir)[i].Command == "" {
		t.Errorf("the catalog does not offer eva-copy with the command for what it misses: %v", Catalog(dir))
	}
	want := mustResolveProfile(t, dir, "animetimm-eva02", "tags.csv")
	p := mustResolveProfile(t, dir, "eva-copy", "tags.csv")
	p.Name = want.Name
	if !reflect.DeepEqual(p, want) {
		t.Errorf("profile from the received files:\n got %+v\nwant %+v", p, want)
	}
	if !reflect.DeepEqual(StockMappings(dir, "eva-copy"), StockMappings(dir, "animetimm-eva02")) {
		t.Error("the received stock mappings differ from the embedded ones")
	}

	receive(t, priv, at.Add(time.Hour), "other", "joytag", "eva-copy")
	if _, ok := Listed("eva-copy"); ok {
		t.Error("a withdrawn tagger is still listed")
	}
	if p := mustResolveProfile(t, dir, "eva-copy", "tags.csv"); p.InputSize != want.InputSize || p.OutputIndex != want.OutputIndex {
		t.Errorf("a withdrawn tagger's folder lost its stock profile: %+v", p)
	}
}
