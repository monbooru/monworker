package legacy_test

import (
	"os"
	"slices"
	"testing"

	"github.com/monbooru/monworker/internal/registry/legacy"
)

func TestEachLegacyTaggerHasItsFiles(t *testing.T) {
	for _, name := range legacy.Taggers {
		for _, file := range []string{"model.json", "dispatch_default.json"} {
			if _, err := legacy.File(name, file); err != nil {
				t.Errorf("%s/%s: %v", name, file, err)
			}
		}
		if s := legacy.Sums(name); s["model.json"] == "" {
			t.Errorf("%s: sums %v", name, s)
		}
	}
	entries, err := os.ReadDir("taggers")
	if err != nil {
		t.Fatal(err)
	}
	var held []string
	for _, e := range entries {
		held = append(held, e.Name())
	}
	if want := slices.Sorted(slices.Values(legacy.Taggers)); !slices.Equal(held, want) {
		t.Errorf("folders %v, taggers %v", held, want)
	}
	if legacy.Taggers[0] != "wd-swinv2" {
		t.Errorf("Taggers = %v, want the recommended one first", legacy.Taggers)
	}
	if _, err := legacy.File("mine", "model.json"); err == nil || legacy.Sums("mine") != nil {
		t.Error("a tagger that is not legacy has files")
	}
}
