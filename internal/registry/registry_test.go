package registry_test

import (
	"io/fs"
	"os"
	"path"
	"slices"
	"testing"

	"github.com/monbooru/monworker/internal/registry"
)

func TestBuiltinsAreEmbedded(t *testing.T) {
	for _, name := range registry.Taggers {
		for _, file := range []string{"model.json", "dispatch_default.json"} {
			if _, err := fs.ReadFile(registry.FS, path.Join(registry.TaggersDir, name, file)); err != nil {
				t.Errorf("%s/%s: %v", name, file, err)
			}
		}
	}
	entries, err := os.ReadDir(registry.TaggersDir)
	if err != nil {
		t.Fatal(err)
	}
	var pulled []string
	for _, e := range entries {
		pulled = append(pulled, e.Name())
	}
	if want := slices.Sorted(slices.Values(registry.Taggers)); !slices.Equal(pulled, want) {
		t.Errorf("pulled taggers %v, embedded %v", pulled, want)
	}
	for _, name := range registry.Upscalers {
		if _, err := registry.File(name, "model.json"); err != nil || slices.Contains(registry.Taggers, name) {
			t.Errorf("upscaler %s: %v, or a tagger has its name", name, err)
		}
	}
	if registry.Taggers[0] != "wd-swinv2" {
		t.Errorf("Taggers = %v, want the recommended one first", registry.Taggers)
	}
}
