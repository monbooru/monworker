package models

import (
	"slices"
	"strings"
	"testing"

	"github.com/monbooru/monworker/internal/shared/worker"
)

func TestReadLabelsReadsEveryJSONShape(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		spec       LabelJSON
		want       []worker.Label
	}{
		{"list", `{"labels": ["a", "b"]}`, LabelJSON{Shape: "list", Path: "labels"}, []worker.Label{{Name: "a"}, {Name: "b"}}},
		{"blocks with offsets", `{"c": [{"name": "general", "offset": 0, "tags": ["1girl", "solo"]}, {"name": "style", "offset": 3, "tags": ["bkub"]}]}`,
			LabelJSON{Shape: "blocks", Path: "c"}, []worker.Label{{Name: "1girl", Category: "general"}, {Name: "solo", Category: "general"}, {}, {Name: "bkub", Category: "style"}}},
		{"blocks in sequence", `[{"name": "general", "tags": ["a"]}, {"name": "meta", "tags": ["b"]}]`,
			LabelJSON{Shape: "blocks"}, []worker.Label{{Name: "a", Category: "general"}, {Name: "b", Category: "meta"}}},
	} {
		got, err := ReadLabels(writeLabelFile(t, "tags.json", tc.body), Profile{LabelFormat: "json", LabelJSON: &tc.spec})
		if err != nil || !slices.Equal(got, tc.want) {
			t.Errorf("%s: %+v, %v, want %+v", tc.name, got, err, tc.want)
		}
	}
}

func TestReadLabelsRefusesAJSONFileItCannotPlace(t *testing.T) {
	for _, tc := range []struct {
		body string
		spec LabelJSON
		want string
	}{
		{`{"a": {}}`, LabelJSON{Shape: "list", Path: "a.b"}, `no "b" in "a.b"`},
		{`{"a": {}}`, LabelJSON{Shape: "list", Path: "a"}, `list at "a" is not an array`},
		{`[]`, LabelJSON{Shape: "list"}, "no labels"},
		{`{"9999999": "x"}`, LabelJSON{Shape: "index_map"}, "past"},
		{`[{"offset": -1, "tags": ["a", "b"]}]`, LabelJSON{Shape: "blocks"}, "bad offset"},
		{`[{"offset": 1e30, "tags": ["a"]}]`, LabelJSON{Shape: "blocks"}, "bad offset"},
	} {
		if _, err := ReadLabels(writeLabelFile(t, "tags.json", tc.body), Profile{LabelFormat: "json", LabelJSON: &tc.spec}); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", tc.body, err, tc.want)
		}
	}
}

func TestALabelFileWithoutALabelIsAnError(t *testing.T) {
	for _, body := range []string{"Access to model g is restricted.", "id,name,category\n"} {
		if got, err := ReadLabels(writeLabelFile(t, "tags.csv", body), Profile{LabelFormat: "csv"}); err == nil {
			t.Errorf("%q: %v", body, got)
		}
	}
}
