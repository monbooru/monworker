package ipc

import (
	"context"
	"fmt"
	"net"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	crashChildEnv = "MONWORKER_IPC_TEST_CRASH"
	serveChildEnv = "MONWORKER_IPC_TEST_SERVE"
)

func TestMain(m *testing.M) {
	if os.Getenv(crashChildEnv) != "" {
		crashOnTheFirstCall()
	}
	if os.Getenv(serveChildEnv) != "" {
		var h Handler = stuckHandler{}
		if os.Getenv(serveChildEnv) == "lost" {
			h = lostHandler{}
		}
		if err := Serve(context.Background(), frontAddr(), os.Getenv(TokenEnv), h); err != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func frontAddr() string {
	for _, a := range os.Args[1:] {
		if v, ok := strings.CutPrefix(a, "--addr="); ok {
			return v
		}
	}
	return ""
}

func crashOnTheFirstCall() {
	conn, err := net.Dial("tcp", frontAddr())
	if err != nil {
		os.Exit(1)
	}
	if err := Greet(conn, os.Getenv(TokenEnv)); err != nil {
		os.Exit(1)
	}
	calls, _ := strconv.Atoi(os.Getenv(crashChildEnv))
	for range calls {
		var req Request
		if err := readFrame(conn, &req); err != nil {
			os.Exit(1)
		}
	}
	fmt.Fprintln(os.Stderr, "Invalid handle. Cannot load symbol cudnnCreate")
	os.Exit(3)
}

func wantCrashNamed(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("want an error once the child has exited")
	}
	exit := "exit status 3"
	if runtime.GOOS == "windows" {
		exit = "exit code 0x00000003"
	}
	for _, want := range []string{"the inference child stopped during the call", exit, "last line: Invalid handle. Cannot load symbol cudnnCreate"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q lacks %q", err, want)
		}
	}
}

func TestAChildThatExitsDuringARunIsNamedWithItsExitAndLastLine(t *testing.T) {
	t.Setenv(crashChildEnv, "1")
	c := &Child{}
	_, err := c.Run(context.Background(), RunRequest{})
	wantCrashNamed(t, err)
	if c.conn != nil || c.cmd != nil {
		t.Error("the dead child was kept")
	}
}

func TestEveryCallInFlightIsToldOfTheExit(t *testing.T) {
	t.Setenv(crashChildEnv, "2")
	c := &Child{}
	errs := make([]error, 2)
	var wg sync.WaitGroup
	for i := range errs {
		wg.Go(func() { _, errs[i] = c.Run(context.Background(), RunRequest{}) })
	}
	wg.Wait()
	for _, err := range errs {
		wantCrashNamed(t, err)
	}
}

func TestAReleaseAndACloseStopTheChildAndACallStartsAnother(t *testing.T) {
	t.Setenv(serveChildEnv, "1")
	c := &Child{}
	for _, stop := range []struct {
		name string
		do   func()
	}{
		{"release", func() { c.ReleaseIdle(0) }},
		{"close", c.Close},
	} {
		if _, err := c.Run(context.Background(), RunRequest{Size: 1}); err != nil {
			t.Fatalf("%s: %v", stop.name, err)
		}
		cmd := c.cmd
		stop.do()
		if c.cmd != nil || cmd.ProcessState == nil || !cmd.ProcessState.Success() {
			t.Errorf("after a %s the child is %v", stop.name, cmd.ProcessState)
		}
	}
}

func TestACallAfterAnIdleChildDiedStartsAnother(t *testing.T) {
	t.Setenv(serveChildEnv, "1")
	c := &Child{}
	defer c.Close()
	run := func() error {
		_, err := c.Run(context.Background(), RunRequest{Size: 1})
		return err
	}
	if err := run(); err != nil {
		t.Fatal(err)
	}
	dead := c.conn
	if err := c.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	<-dead.done
	if err := run(); err != nil {
		t.Errorf("the next call: %v", err)
	}
}

type stuckHandler struct{ fakeHandler }

func (stuckHandler) Upscale(context.Context, UpscaleRequest) (UpscaleResponse, error) { select {} }

func TestACloseEndsACallThatDoesNotStop(t *testing.T) {
	t.Setenv(serveChildEnv, "1")
	c := &Child{}
	if _, err := c.Run(context.Background(), RunRequest{Size: 1}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	tile := make(chan error, 1)
	go func() {
		_, err := c.Upscale(ctx, UpscaleRequest{})
		tile <- err
	}()
	for c.inFlight.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	time.Sleep(50 * time.Millisecond)
	cancel()
	start := time.Now()
	c.Close()
	if d := time.Since(start); d > 2*closeGrace {
		t.Errorf("the close took %s", d)
	}
	if err := <-tile; err == nil {
		t.Error("the tile ended without an error")
	}
	if _, err := c.Run(context.Background(), RunRequest{Size: 1}); err == nil || c.cmd != nil {
		t.Errorf("a call after the close: %v", err)
	}
}

type lostHandler struct{ fakeHandler }

func (h lostHandler) Run(ctx context.Context, req RunRequest) (RunResponse, error) {
	if req.Size == 2 {
		return RunResponse{}, fmt.Errorf("%w: [Device] is lost.", ErrDeviceLost)
	}
	return h.fakeHandler.Run(ctx, req)
}

func TestALostDeviceFailsItsCallAndTheNextCallGetsANewChild(t *testing.T) {
	t.Setenv(serveChildEnv, "lost")
	c := &Child{}
	defer c.Close()
	if _, err := c.Run(context.Background(), RunRequest{Size: 1}); err != nil {
		t.Fatal(err)
	}
	pid := c.cmd.Process.Pid
	_, err := c.Run(context.Background(), RunRequest{Size: 2})
	if err == nil || err.Error() != "the GPU device is lost: [Device] is lost." {
		t.Fatalf("the call that lost the device: %v", err)
	}
	if c.cmd != nil {
		t.Fatal("the child kept running on a lost device")
	}
	if _, err := c.Run(context.Background(), RunRequest{Size: 1}); err != nil {
		t.Fatalf("the next call: %v", err)
	}
	if c.cmd.Process.Pid == pid {
		t.Error("the next call ran in the child that lost the device")
	}
}

func TestAnUnloadAfterAnIdleChildDiedHasNothingToDo(t *testing.T) {
	t.Setenv(serveChildEnv, "1")
	c := &Child{}
	defer c.Close()
	if _, err := c.Run(context.Background(), RunRequest{Size: 1}); err != nil {
		t.Fatal(err)
	}
	dead := c.conn
	if err := c.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	<-dead.done
	if err := c.Unload(context.Background(), "m"); err != nil {
		t.Errorf("the unload: %v", err)
	}
	if c.conn != nil || c.cmd != nil {
		t.Error("the dead child was kept")
	}
}

func TestAChildThatExitsDuringAnUnloadIsNamedAndDropped(t *testing.T) {
	t.Setenv(crashChildEnv, "1")
	c := &Child{}
	if _, err := c.acquire(); err != nil {
		t.Fatal(err)
	}
	c.mu.RUnlock()
	wantCrashNamed(t, c.Unload(context.Background(), "wd"))
	if c.conn != nil || c.cmd != nil {
		t.Error("the dead child was kept")
	}
}
func TestLastLineStopsAtTheGoCrashReport(t *testing.T) {
	for _, tc := range []struct{ name, out, want string }{
		{"a native line then a traceback", "loading\nInvalid handle\nSIGABRT: abort\nPC=0x1\ngs 0x0\n", "Invalid handle"},
		{"a panic alone", "panic: boom\n\ngoroutine 1 [running]:\n", "panic: boom"},
		{"split writes", "first\nsec|ond\n", "second"},
		{"nothing", "", ""},
	} {
		var l lastLine
		for _, chunk := range strings.Split(tc.out, "|") {
			_, _ = l.Write([]byte(chunk))
		}
		if got := l.take(); got != tc.want {
			t.Errorf("%s: last line %q, want %q", tc.name, got, tc.want)
		}
		if got := l.take(); got != "" {
			t.Errorf("%s: a taken line came back: %q", tc.name, got)
		}
	}
}

func TestWindowsExitIsTheStatusInHex(t *testing.T) {
	if got := windowsExit(3221226505); got != "exit code 0xC0000409" {
		t.Errorf("windowsExit: %q", got)
	}
}
