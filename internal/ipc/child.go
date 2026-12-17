package ipc

import (
	"cmp"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/monbooru/monworker/internal/shared/logx"
)

// Child runs inference in a child process of the worker: only its exit
// gives back the GPU libraries and the context ONNX Runtime loaded. It is
// started on the first call.
type Child struct {
	Args []string
	// A call holds mu for reading; starting and stopping the child hold
	// it for writing.
	mu sync.RWMutex
	// The first calls start the child one at a time under starting: one
	// waiting for mu instead would wait for another's whole call.
	starting   sync.Mutex
	cmd        *exec.Cmd
	conn       *Conn
	inFlight   atomic.Int32
	process    atomic.Pointer[os.Process]
	closed     bool
	lastStatus atomic.Pointer[Status]
	said       lastLine
}

type lastLine struct {
	mu      sync.Mutex
	partial string
	line    string
	frozen  bool
}

const lastLineMax = 300

var crashHeads = []string{"SIG", "fatal error: ", "panic: ", "Exception 0x"}

func (l *lastLine) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	lines := strings.Split(l.partial+string(p), "\n")
	l.partial = lines[len(lines)-1]
	if len(l.partial) > lastLineMax {
		l.partial = l.partial[:lastLineMax]
	}
	for _, line := range lines[:len(lines)-1] {
		l.keep(line)
	}
	return len(p), nil
}

func (l *lastLine) keep(line string) {
	if line = strings.TrimSpace(line); line == "" || l.frozen {
		return
	}
	head := slices.ContainsFunc(crashHeads, func(h string) bool { return strings.HasPrefix(line, h) })
	if !head || l.line == "" {
		l.line = line
	}
	l.frozen = head
}

func (l *lastLine) take() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.keep(l.partial)
	line := l.line
	l.partial, l.line, l.frozen = "", "", false
	if len(line) > lastLineMax {
		line = line[:lastLineMax]
	}
	return line
}

// Caller must hold c.mu.
func (c *Child) ensureRunning() error {
	if c.closed {
		return errors.New("the worker is stopping")
	}
	if c.cmd != nil && c.conn != nil {
		return nil
	}
	token := rand.Text()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return fmt.Errorf("listen tcp: %w", err)
	}
	defer func() { _ = listener.Close() }()
	addr := listener.Addr().String()

	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("resolve own executable: %w", err)
	}
	cmd := exec.Command(exe, append(c.Args, "--addr="+addr)...)
	cmd.Env = append(os.Environ(), TokenEnv+"="+token)
	cmd.Stdout = os.Stdout
	cmd.Stderr = io.MultiWriter(log.Writer(), &c.said)
	c.said.take()
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start the inference child: %w", err)
	}
	logx.Infof("infer: child started pid=%d", cmd.Process.Pid)

	type accepted struct {
		conn net.Conn
		err  error
	}
	got := make(chan accepted, 1)
	go func() {
		conn, err := Accept(listener, token)
		got <- accepted{conn, err}
	}()
	select {
	case a := <-got:
		if a.err != nil {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
			return fmt.Errorf("accept the inference child: %w", a.err)
		}
		c.cmd, c.conn = cmd, NewConn(a.conn)
		c.process.Store(cmd.Process)
		return nil
	case <-time.After(15 * time.Second):
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return errors.New("the inference child did not connect within 15s")
	}
}

// Caller must hold c.mu for writing.
func (c *Child) terminate() *os.ProcessState {
	if c.cmd == nil {
		return nil
	}
	if c.cmd.Process != nil {
		_ = c.cmd.Process.Signal(syscall.SIGTERM)
	}
	return c.reap(true, "terminated")
}

// dropConnFirst is for an unresponsive child; a graceful shutdown keeps
// the socket open until the child has exited.
func (c *Child) reap(dropConnFirst bool, verb string) *os.ProcessState {
	if dropConnFirst && c.conn != nil {
		_ = c.conn.Close()
		c.conn = nil
	}
	done := make(chan struct{})
	go func() {
		if c.cmd != nil {
			_ = c.cmd.Wait()
		}
		close(done)
	}()
	killed := false
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		if c.cmd != nil && c.cmd.Process != nil {
			_ = c.cmd.Process.Kill()
			killed = true
		}
		<-done
	}
	if c.conn != nil {
		_ = c.conn.Close()
		c.conn = nil
	}
	pid := 0
	var ps *os.ProcessState
	if c.cmd != nil && c.cmd.ProcessState != nil {
		ps = c.cmd.ProcessState
		pid = ps.Pid()
	}
	c.cmd = nil
	c.process.Store(nil)
	c.lastStatus.Store(nil)
	if crashed(ps) {
		logx.Warnf("infer: child %s pid=%d: %s", verb, pid, exitText(ps))
		if killed {
			return nil
		}
		return ps
	}
	logx.Infof("infer: child %s pid=%d", verb, pid)
	return ps
}

func crashed(ps *os.ProcessState) bool {
	if ps == nil || ps.Success() {
		return false
	}
	ws, ok := ps.Sys().(syscall.WaitStatus)
	return !ok || !ws.Signaled() || ws.Signal() != syscall.SIGTERM
}

func exitText(ps *os.ProcessState) string {
	if runtime.GOOS == "windows" {
		return windowsExit(ps.ExitCode())
	}
	return ps.String()
}

func windowsExit(code int) string {
	return fmt.Sprintf("exit code 0x%08X", uint32(code))
}

// Well above a teardown, short enough that a wedged child can't stall
// the idle release or a shutdown.
const shortCallTimeout = 30 * time.Second

// Caller must hold c.mu for writing. A failed short call takes the child
// down.
func (c *Child) shortCall(req Request) (Response, error) {
	ctx, cancel := context.WithTimeout(context.Background(), shortCallTimeout)
	defer cancel()
	resp, err := c.conn.Call(ctx, req)
	if err != nil {
		c.terminate()
	}
	return resp, err
}

var errEmptyResponse = errors.New("the inference child returned an empty response")

func (c *Child) Run(ctx context.Context, req RunRequest) (RunResponse, error) {
	resp, err := c.infer(ctx, Request{Method: MethodRun, Run: &req})
	if err != nil {
		return RunResponse{}, err
	}
	if resp.Run == nil {
		return RunResponse{}, errEmptyResponse
	}
	return *resp.Run, nil
}

func (c *Child) Upscale(ctx context.Context, req UpscaleRequest) (UpscaleResponse, error) {
	resp, err := c.infer(ctx, Request{Method: MethodUpscale, Upscale: &req})
	if err != nil {
		return UpscaleResponse{}, err
	}
	if resp.Upscale == nil {
		return UpscaleResponse{}, errEmptyResponse
	}
	return *resp.Upscale, nil
}

func (c *Child) infer(ctx context.Context, req Request) (Response, error) {
	c.inFlight.Add(1)
	defer c.inFlight.Add(-1)
	conn, err := c.acquire()
	if err != nil {
		return Response{}, err
	}
	resp, err := conn.Call(ctx, req)
	c.mu.RUnlock()
	if err != nil {
		if errors.Is(err, ctx.Err()) {
			return Response{}, err
		}
		return Response{}, c.drop(conn, err)
	}
	if resp.Err != "" {
		if resp.Lost {
			c.retire(conn)
		}
		return Response{}, errors.New(resp.Err)
	}
	return resp, nil
}

// retire stops the child of conn once its calls in flight are answered,
// unless another call already did.
func (c *Child) retire(conn *Conn) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.conn == conn {
		c.terminate()
	}
}

// acquire returns the live connection with c.mu held for reading,
// starting the child first when there is none.
func (c *Child) acquire() (*Conn, error) {
	for {
		c.mu.RLock()
		conn := c.conn
		if conn != nil && !conn.gone() {
			return conn, nil
		}
		c.mu.RUnlock()
		if conn != nil {
			_ = c.drop(conn, nil)
		}
		if err := c.start(); err != nil {
			return nil, err
		}
	}
}

func (c *Child) start() error {
	c.starting.Lock()
	defer c.starting.Unlock()
	c.mu.RLock()
	running := c.conn != nil
	c.mu.RUnlock()
	if running {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.ensureRunning()
}

// drop takes down a child whose connection failed, unless another call
// already replaced it, and names the exit of one that stopped by itself.
func (c *Child) drop(conn *Conn, err error) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.conn != conn {
		return cmp.Or(conn.exit, err)
	}
	ps := c.terminate()
	if !crashed(ps) {
		return err
	}
	conn.exit = fmt.Errorf("the inference child stopped during the call (%s)", exitText(ps))
	if said := c.said.take(); said != "" {
		conn.exit = fmt.Errorf("%w, last line: %s", conn.exit, said)
	}
	return conn.exit
}

// A child answers at once, loading a model or not; one that does not is
// wedged.
const statusTimeout = time.Second

// Status asks the child; one that does not answer in time is given its last
// snapshot, one not running reports nothing loaded. It waits for no lock: a
// start or a stop holds c.mu as long as the calls in flight run.
func (c *Child) Status() Status {
	var snap Status
	if last := c.lastStatus.Load(); last != nil {
		snap = *last
	}
	if c.mu.TryRLock() {
		if c.conn != nil {
			ctx, cancel := context.WithTimeout(context.Background(), statusTimeout)
			resp, err := c.conn.Call(ctx, Request{Method: MethodStatus})
			cancel()
			if err == nil && resp.Status != nil {
				snap = *resp.Status
				c.lastStatus.Store(resp.Status)
			}
		}
		if c.conn == nil || c.conn.gone() {
			snap = Status{}
		}
		c.mu.RUnlock()
	}
	snap.InUse = snap.InUse || c.inFlight.Load() > 0
	return snap
}

func (c *Child) ReleaseIdle(after time.Duration) bool {
	if c.inFlight.Load() > 0 || !c.mu.TryLock() {
		return false
	}
	defer c.mu.Unlock()
	if c.conn == nil {
		return false
	}
	resp, err := c.shortCall(Request{Method: MethodReleaseIdle, IdleAfter: after})
	if err != nil || !resp.Released {
		return false
	}
	c.shutdownLocked()
	return true
}

// Unload drops model's session once no call runs it; a child not running
// holds none.
func (c *Child) Unload(ctx context.Context, model string) error {
	c.mu.RLock()
	conn := c.conn
	if conn == nil || conn.gone() {
		c.mu.RUnlock()
		if conn != nil {
			_ = c.drop(conn, nil)
		}
		return nil
	}
	resp, err := conn.Call(ctx, Request{Method: MethodUnload, Model: model})
	c.mu.RUnlock()
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return c.drop(conn, err)
	}
	if resp.Err != "" {
		return errors.New(resp.Err)
	}
	return nil
}

// A call still running past closeGrace ends with its child killed.
const closeGrace = 2 * time.Second

func (c *Child) Close() {
	kill := time.AfterFunc(closeGrace, func() {
		if p := c.process.Load(); p != nil {
			_ = p.Kill()
		}
	})
	defer kill.Stop()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	c.shutdownLocked()
}

// Caller must hold c.mu for writing.
func (c *Child) shutdownLocked() {
	if c.conn == nil {
		return
	}
	resp, err := c.shortCall(Request{Method: MethodShutdown})
	if err != nil {
		return
	}
	if resp.Err != "" {
		c.terminate()
		return
	}
	c.reap(false, "stopped")
}
