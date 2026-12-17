package infer

import (
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

var quietInCI = []string{
	"CI", "TF_BUILD", "GITHUB_ACTIONS", "GITLAB_CI", "CIRCLECI", "TRAVIS", "JENKINS_URL", "CODEBUILD_BUILD_ID",
	"BUILDKITE", "TEAMCITY_VERSION", "APPVEYOR", "BITBUCKET_BUILD_NUMBER", "SYSTEM_TEAMFOUNDATIONCOLLECTIONURI",
	"ORT_RUNNING_UNIT_TESTS", "ORT_DISABLE_TELEMETRY",
}

func TestTheRuntimeKeepsNoTelemetry(t *testing.T) {
	requireORT(t)
	if os.Getenv("MONWORKER_TEST_TELEMETRY") == "1" {
		e := New(Config{Slots: 1, Threads: 1})
		if err := e.init(); err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Second)
		e.ReleaseIdle(0)
		return
	}
	home := t.TempDir()
	cmd := exec.Command(os.Args[0], "-test.run=^TestTheRuntimeKeepsNoTelemetry$")
	cmd.Env = slices.DeleteFunc(os.Environ(), func(kv string) bool {
		name, _, _ := strings.Cut(kv, "=")
		return slices.Contains(quietInCI, name)
	})
	cmd.Env = append(cmd.Env, "MONWORKER_TEST_TELEMETRY=1", "HOME="+home, "XDG_CACHE_HOME="+filepath.Join(home, "cache"))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	_ = filepath.WalkDir(home, func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			t.Errorf("the runtime wrote %s", strings.TrimPrefix(path, home))
		}
		return nil
	})
}
