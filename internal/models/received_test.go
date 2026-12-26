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

	wireregistry "github.com/monbooru/monwire/registry"
	"github.com/monbooru/monwire/worker"
	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/registry/legacy"
)

func receive(t *testing.T, priv ed25519.PrivateKey, at time.Time, name, from string, withdrawn ...string) {
	t.Helper()
	files := map[string][]byte{}
	src := filepath.Join(legacyDir, from)
	entries, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		data, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		files[e.Name()] = data
	}
	receiveFiles(t, priv, at, name, files, withdrawn...)
}

func receiveFiles(t *testing.T, priv ed25519.PrivateKey, at time.Time, name string, files map[string][]byte, withdrawn ...string) {
	t.Helper()
	byPath := map[string][]byte{}
	for file, data := range files {
		byPath["taggers/"+name+"/"+file] = data
	}
	var gone []wireregistry.Withdrawn
	for _, w := range withdrawn {
		gone = append(gone, wireregistry.Withdrawn{Kind: "taggers", Name: w})
	}
	receivePaths(t, priv, at, byPath, gone...)
}

func receivePaths(t *testing.T, priv ed25519.PrivateKey, at time.Time, files map[string][]byte, withdrawn ...wireregistry.Withdrawn) {
	t.Helper()
	m := wireregistry.Manifest{Format: 1, At: at, Files: map[string]string{}, Withdrawn: withdrawn}
	b := wireregistry.Bundle{Files: map[string][]byte{}}
	for p, data := range files {
		sum := sha256.Sum256(data)
		m.Files[p], b.Files[p] = hex.EncodeToString(sum[:]), data
	}
	body, _ := json.Marshal(m)
	b.Signed = wireregistry.Signed{Manifest: body, Signature: base64.StdEncoding.EncodeToString(ed25519.Sign(priv, body))}
	if err := registry.Kept.Accept(b); err != nil {
		t.Fatal(err)
	}
}

func legacySums(t *testing.T, name string) map[string]string {
	t.Helper()
	src := filepath.Join(legacyDir, name)
	entries, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]string{}
	for _, e := range entries {
		data, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		out[e.Name()] = hex.EncodeToString(sum[:])
	}
	return out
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
	if _, ok := Listed(dir, "eva-copy"); ok {
		t.Fatal("a tagger not received is listed")
	}
	at := time.Now().UTC().Truncate(time.Second)
	receive(t, priv, at, "eva-copy", "animetimm-eva02")

	mustMkdirAll(t, filepath.Join(dir, "animetimm-eva02"), 0o755)
	builtin, _ := Listed(dir, "animetimm-eva02")
	got, ok := Listed(dir, "eva-copy")
	if !ok || !reflect.DeepEqual(got.Files, builtin.Files) || got.Description != builtin.Description {
		t.Fatalf("listed = %+v, %v", got, ok)
	}
	if !builtin.Legacy || got.Legacy {
		t.Errorf("legacy: %s %v, %s %v", builtin.Name, builtin.Legacy, got.Name, got.Legacy)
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
		t.Error("the received stock mappings differ from the legacy ones")
	}

	receive(t, priv, at.Add(time.Hour), "other", "joytag", "eva-copy")
	if _, ok := Listed(dir, "eva-copy"); ok {
		t.Error("a withdrawn tagger is still listed")
	}
	if p := mustResolveProfile(t, dir, "eva-copy", "tags.csv"); p.InputSize != want.InputSize || p.OutputIndex != want.OutputIndex {
		t.Errorf("a withdrawn tagger's folder lost its stock profile: %+v", p)
	}
}

func listedIn(t *testing.T, dir, name string) worker.CatalogEntry {
	t.Helper()
	cat := Catalog(dir)
	i := slices.IndexFunc(cat, func(e worker.CatalogEntry) bool { return e.Name == name })
	if i < 0 {
		t.Fatalf("%s is not in the catalog %+v", name, cat)
	}
	return cat[i]
}

func TestTheCatalogReportsTheRegistryFilesEachTaggerRunsWith(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	receive(t, priv, time.Now().UTC().Truncate(time.Second), "eva-copy", "animetimm-eva02")
	makeFolders(t, dir)
	mustMkdirAll(t, filepath.Join(dir, "own"), 0o755)
	mustWriteFile(t, filepath.Join(dir, "own", "model.json"), []byte(`{"version":1,"description":"own","files":[]}`), 0o644)
	for name, from := range map[string]string{"wd-swinv2": "wd-swinv2", "wd-eva02-large-v3": "wd-eva02-large-v3", "eva-copy": "animetimm-eva02"} {
		if got, want := listedIn(t, dir, name).Registry, legacySums(t, from); !reflect.DeepEqual(got, want) {
			t.Errorf("%s's registry = %v, want %v", name, got, want)
		}
	}
	if got := listedIn(t, dir, "own").Registry; got != nil {
		t.Errorf("a folder of the operator's reports registry files %v", got)
	}
}

func TestALegacyTaggerRunsWithTheFilesABundleBrings(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	makeFolders(t, dir)
	before := mustResolveProfile(t, dir, "joytag", "tags.csv")
	receive(t, priv, time.Now().UTC().Truncate(time.Second), "joytag", "wd-swinv2")
	want := mustResolveProfile(t, dir, "wd-swinv2", "tags.csv")
	got := mustResolveProfile(t, dir, "joytag", "tags.csv")
	got.Name = want.Name
	if reflect.DeepEqual(before, got) || !reflect.DeepEqual(got, want) {
		t.Errorf("joytag's profile after the bundle:\n got %+v\nwant %+v", got, want)
	}
	if !reflect.DeepEqual(StockMappings(dir, "joytag"), StockMappings(dir, "wd-swinv2")) {
		t.Error("joytag's stock mappings are not the bundle's")
	}
	joytag, wd := listedIn(t, dir, "joytag"), listedIn(t, dir, "wd-swinv2")
	if !reflect.DeepEqual(joytag.Files, wd.Files) || !reflect.DeepEqual(joytag.Registry, legacySums(t, "wd-swinv2")) {
		t.Errorf("joytag's entry = %+v, want the bundle's files and hashes", joytag)
	}
	if n := slices.IndexFunc(Catalog(dir), func(e worker.CatalogEntry) bool { return e.Name == "joytag" }); n != slices.Index(legacy.Taggers, "joytag") {
		t.Errorf("joytag moved in the catalog, at %d", n)
	}
}

func TestAnInstalledFolderReadsTheMappingsOfItsNewerBundle(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	d := filepath.Join(dir, "wd-swinv2")
	mustMkdirAll(t, d, 0o755)
	mustWriteFile(t, filepath.Join(d, "model.onnx"), []byte("weights"), 0o644)
	mustWriteFile(t, filepath.Join(d, "tags.csv"), []byte("tag_id,name,category\n1,1girl,0\n2,bkub,4\n"), 0o644)
	before, err := Open(dir, "wd-swinv2").Labels(dir)
	if err != nil {
		t.Fatal(err)
	}
	files := map[string][]byte{}
	for file := range legacySums(t, "wd-swinv2") {
		data, err := os.ReadFile(filepath.Join(legacyDir, "wd-swinv2", file))
		if err != nil {
			t.Fatal(err)
		}
		files[file] = data
	}
	files["dispatch_default.json"] = []byte(`{"version":1,"rules":[{"source":"bkub","category":"artist"}]}`)
	receiveFiles(t, priv, time.Now().UTC().Truncate(time.Second), "wd-swinv2", files)
	after, err := Open(dir, "wd-swinv2").Labels(dir)
	if err != nil {
		t.Fatal(err)
	}
	if after.ETag == before.ETag || !reflect.DeepEqual(after.Mappings, []worker.Mapping{{Source: "bkub", Category: "artist"}}) {
		t.Errorf("labels after the bundle: etag %s (was %s), mappings %+v", after.ETag, before.ETag, after.Mappings)
	}
}

func TestOnlyAReceivedModelRunsTheFileItsEntryLists(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	doc := []byte(`{"version":1,"files":[{"filename":"new.onnx"},{"filename":"new.csv"}]}`)
	for _, name := range []string{"sent", "own"} {
		d := filepath.Join(dir, name)
		mustMkdirAll(t, d, 0o755)
		for _, file := range []string{"model.onnx", "new.onnx", "tags.csv", "new.csv"} {
			mustWriteFile(t, filepath.Join(d, file), []byte("id,name,category\n"), 0o644)
		}
		mustWriteFile(t, filepath.Join(d, "model.json"), doc, 0o644)
	}
	receiveFiles(t, priv, time.Now().UTC().Truncate(time.Second), "sent", map[string][]byte{"model.json": doc})
	if f := Open(dir, "sent"); f.ModelFile != "new.onnx" || f.LabelFile != "new.csv" {
		t.Errorf("the received one runs %s with %s", f.ModelFile, f.LabelFile)
	}
	if f := Open(dir, "own"); f.ModelFile != "model.onnx" || f.LabelFile != "tags.csv" {
		t.Errorf("the operator's own runs %s with %s", f.ModelFile, f.LabelFile)
	}
}

func TestABareFolderKeepsTheShippedProfileOfItsLabelFile(t *testing.T) {
	priv := useReceived(t)
	dir := t.TempDir()
	installModel(t, dir, "mine", "id,name,category\n0,a,0\n", "")
	before := mustResolveProfile(t, dir, "mine", "tags.csv")
	at := time.Now().UTC().Truncate(time.Second)
	receiveFiles(t, priv, at, "wd-swinv2", map[string][]byte{"model.json": []byte(`{"version": 1}`), stockProfile: []byte(`{"version": 1, "profile": {"layout": "nchw"}}`)})
	if p := mustResolveProfile(t, dir, "wd-swinv2", "tags.csv"); p.Layout != "nchw" {
		t.Fatalf("wd-swinv2's received profile is not read: %+v", p)
	}
	for _, name := range []string{"mine", "wd-eva02-large-v3"} {
		p := mustResolveProfile(t, dir, name, "tags.csv")
		p.Name = before.Name
		if !reflect.DeepEqual(p, before) {
			t.Errorf("%s follows wd-swinv2's update: %+v, want %+v", name, p, before)
		}
	}
}
