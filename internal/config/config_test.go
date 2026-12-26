package config

import (
	"path/filepath"
	"testing"
)

func env(m map[string]string) func(string) string { return func(k string) string { return m[k] } }

func TestTheEnvironmentOverridesTheFlags(t *testing.T) {
	c, err := Parse([]string{"-provider", "cpu", "-parallel", "2"}, env(map[string]string{
		"MONWORKER_PROVIDER": "CUDA", "MONWORKER_PARALLEL": "6", "MONWORKER_THREADS": "3",
		"MONWORKER_NAME": "gpu-box", "MONWORKER_EXIT_ON_STDIN_EOF": "1", "MONWORKER_CONFIG": "/config/monworker.toml",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if c.Provider != "cuda" || c.Parallel != 6 || c.Threads != 3 || c.Name != "gpu-box" || !c.ExitOnStdinEOF || c.Cache != "/config" {
		t.Errorf("config = %+v", c)
	}
	if c.Listen != "0.0.0.0:8457" {
		t.Errorf("listen = %s, want port 8457", c.Listen)
	}
}

func TestParseRefusesWhatCannotRun(t *testing.T) {
	for _, e := range []map[string]string{
		{"MONWORKER_PROVIDER": "vulkan"},
		{"MONWORKER_THREADS": "-1"},
		{"MONWORKER_LISTEN": "nowhere"},
		{"MONWORKER_NAME": "gam ma"},
		{"MONWORKER_NAME": "gpu.box"},
		{"MONWORKER_NAME": "a-name-of-thirty-three-characters"},
	} {
		if _, err := Parse(nil, env(e)); err == nil {
			t.Errorf("%v: parsed", e)
		}
	}
	for _, argv := range [][]string{{"-threads", "-1"}, {"-parallel", "-2"}, {"-idle", "-3"}, {"serve", "-provider", "cuda"}} {
		if _, err := Parse(argv, env(nil)); err == nil {
			t.Errorf("%v: parsed", argv)
		}
	}
}

func TestAProviderWebGPUReplacesStillParses(t *testing.T) {
	for in, old := range map[string]string{"DirectML": "directml", "openvino": "openvino", "webgpu": "", "cuda": ""} {
		c, err := Parse(nil, env(map[string]string{"MONWORKER_PROVIDER": in}))
		want := "webgpu"
		if in == "cuda" {
			want = "cuda"
		}
		if err != nil || c.Provider != want || c.OldProvider != old {
			t.Errorf("%s: provider %q in place of %q, %v", in, c.Provider, c.OldProvider, err)
		}
	}
}

func TestAMonbooruAddressWithoutASchemeIsHTTP(t *testing.T) {
	for in, want := range map[string]string{
		"127.0.0.1:8455":   "http://127.0.0.1:8455",
		"nas:8455":         "http://nas:8455",
		"nas":              "http://nas",
		"[::1]:8455":       "http://[::1]:8455",
		"http://nas:8455":  "http://nas:8455",
		"https://booru.me": "https://booru.me",
		"":                 "",
	} {
		c, err := Parse(nil, env(map[string]string{"MONWORKER_MONBOORU_URL": in}))
		if err != nil || c.MonbooruURL != want {
			t.Errorf("%q: %q, %v, want %q", in, c.MonbooruURL, err, want)
		}
	}
	for _, in := range []string{"ftp://nas:8455", "http://", "//nas:8455", "nas 8455"} {
		if _, err := Parse(nil, env(map[string]string{"MONWORKER_MONBOORU_URL": in})); err == nil {
			t.Errorf("%q: parsed", in)
		}
	}
}

func TestAnAdvertisedAddressWithoutASchemeIsHTTP(t *testing.T) {
	c, err := Parse(nil, env(map[string]string{"MONWORKER_ADVERTISE": "gpu-box:8457"}))
	if err != nil || c.Advertise != "http://gpu-box:8457" {
		t.Errorf("advertise = %q, %v", c.Advertise, err)
	}
	if _, err := Parse(nil, env(map[string]string{"MONWORKER_ADVERTISE": "ftp://gpu-box"})); err == nil {
		t.Error("ftp://gpu-box: parsed")
	}
}

func TestANameIsWhatAPairingLabelTakes(t *testing.T) {
	for in, want := range map[string]string{"gpu-box": "gpu-box", "gpu.lan": "gpu", "my box": "my-box", "": ""} {
		if got := sanitizeName(in); got != want {
			t.Errorf("sanitizeName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestPairingsSurviveAReload(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "monworker.toml")
	s, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []Pairing{{URL: "http://a", PeerToken: "1"}, {URL: "http://b", PeerToken: "2"}, {URL: "http://a", PeerToken: "3"}} {
		if err := s.Put(p); err != nil {
			t.Fatal(err)
		}
	}
	again, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := again.Pairings(); len(got) != 2 || got[1].PeerToken != "3" {
		t.Errorf("pairings = %+v", got)
	}
	if peer, err := again.RemoveByPeerToken("2"); err != nil || peer != "http://b" || len(again.Pairings()) != 1 {
		t.Errorf("remove: %q %v %+v", peer, err, again.Pairings())
	}
	if peer, err := again.RemoveByPeerToken("2"); err != nil || peer != "" {
		t.Errorf("remove again: %q %v", peer, err)
	}
	if err := again.Remove("http://a"); err != nil || len(again.Pairings()) != 0 {
		t.Errorf("remove by url: %v %+v", err, again.Pairings())
	}
}
