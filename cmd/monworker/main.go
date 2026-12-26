package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"syscall"
	"time"

	"github.com/monbooru/moncore/fsx"
	"github.com/monbooru/moncore/logx"
	"github.com/monbooru/monwire"
	wireregistry "github.com/monbooru/monwire/registry"
	"github.com/monbooru/monworker/internal/config"
	"github.com/monbooru/monworker/internal/infer"
	"github.com/monbooru/monworker/internal/ipc"
	"github.com/monbooru/monworker/internal/models"
	"github.com/monbooru/monworker/internal/pair"
	"github.com/monbooru/monworker/internal/registry"
	"github.com/monbooru/monworker/internal/server"
)

var version = "dev"

// stopGrace is what the calls in flight have to end; the child has as long
// again, and monbooru kills a worker it runs after 5 s.
const stopGrace = 2 * time.Second

func main() {
	if len(os.Args) >= 2 && os.Args[1] == "child" {
		runChild(os.Args[2:])
		return
	}
	if len(os.Args) >= 2 && os.Args[1] == "healthcheck" {
		os.Exit(healthcheck(os.Getenv))
	}
	if len(os.Args) == 2 && (os.Args[1] == "-version" || os.Args[1] == "--version") {
		fmt.Println(version)
		return
	}
	cfg, err := config.Parse(os.Args[1:], os.Getenv)
	if err != nil {
		fmt.Fprintf(os.Stderr, "monworker: %v\n", err)
		os.Exit(2)
	}
	logx.Set(cfg.LogLevel)
	if err := run(cfg); err != nil {
		logx.Errorf("monworker: %v", err)
		os.Exit(1)
	}
}

func run(cfg config.Config) error {
	store, err := config.Load(cfg.File)
	if err != nil {
		return err
	}
	if cfg.OldProvider != "" {
		logx.Infof("config: %s is now %s", cfg.OldProvider, cfg.Provider)
	}
	if os.Getenv("MONWORKER_DIRECTML_DEVICE_ID") != "" {
		logx.Warnf("config: MONWORKER_DIRECTML_DEVICE_ID is no longer read; MONWORKER_WEBGPU_DEVICE_ID picks the card, numbered its own way")
	}
	if missing := infer.MissingRuntimeLibrary(); missing != "" {
		logx.Warnf("infer: %s", missing)
	}
	if why := infer.ProvidersOff()[cfg.Provider]; why != "" {
		logx.Warnf("infer: %s cannot run here: %s; no model will run", cfg.Provider, why)
	}
	if err := os.MkdirAll(cfg.Models, 0o755); err != nil {
		logx.Warnf("models: %v", err)
	}
	// Before anything is swept: a worker started twice leaves the first alone.
	ln, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		return err
	}
	defer func() { _ = ln.Close() }()
	addr := ln.Addr().String()
	models.Sweep(cfg.Models)
	_ = os.RemoveAll(filepath.Join(cfg.Cache, ".openvino-cache"))
	registryFile := filepath.Join(filepath.Dir(cfg.File), "monworker-registry.json")
	registry.Kept = registry.NewReceived(registryFile, wireregistry.Key())
	child := &ipc.Child{Args: []string{"child",
		"--models", cfg.Models, "--cache", cfg.Cache, "--registry", registryFile, "--provider", cfg.Provider,
		"--threads", strconv.Itoa(cfg.Threads), "--slots", strconv.Itoa(cfg.Parallel)}}
	defer child.Close()
	digests := models.NewDigests(filepath.Join(cfg.Cache, "digests.json"))
	srv := server.New(cfg, version, child, store, digests)
	srv.ProvidersOff = infer.ProvidersOff
	// The weights are read now rather than on monbooru's first listing,
	// which would find every model not ready yet.
	for _, f := range models.Scan(cfg.Models) {
		_, _ = digests.Of(f)
	}

	if cfg.AddrFile != "" {
		if err := fsx.WriteFile(cfg.AddrFile, []byte(addr)); err != nil {
			return err
		}
	}
	logx.Infof("monworker %s listening on %s: models %s, %s, %d threads, %d images at once", version, addr, cfg.Models, cfg.Provider, cfg.Threads, cfg.Parallel)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if cfg.ExitOnStdinEOF {
		go func() {
			_, _ = io.Copy(io.Discard, os.Stdin)
			logx.Infof("monworker: stdin closed, stopping")
			stop()
		}()
	}
	go srv.Idle(ctx, time.Duration(cfg.IdleMinutes)*time.Minute)
	if cfg.MonbooruURL != "" {
		self := cfg.Advertise
		if self == "" {
			_, port, _ := net.SplitHostPort(addr)
			self = "http://localhost:" + port
		}
		go pair.Offer{Monbooru: cfg.MonbooruURL, Name: cfg.Name, Version: version, Self: self, Store: store}.Run(ctx)
	}

	hs := &http.Server{Handler: srv, ReadHeaderTimeout: 10 * time.Second}
	served := make(chan error, 1)
	go func() { served <- hs.Serve(ln) }()
	select {
	case err := <-served:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case <-ctx.Done():
	}
	// A second signal ends the process at once.
	stop()
	srv.StopUpscales()
	shutdown, cancel := context.WithTimeout(context.Background(), stopGrace)
	defer cancel()
	if hs.Shutdown(shutdown) != nil {
		_ = hs.Close()
	}
	return nil
}

// healthcheck is the container's: 0 when the worker answers /health on
// the address it listens on.
func healthcheck(getenv func(string) string) int {
	cfg, err := config.Parse(nil, getenv)
	if err != nil {
		return 1
	}
	host, port, _ := net.SplitHostPort(cfg.Listen)
	if ip := net.ParseIP(host); host == "" || ip != nil && ip.IsUnspecified() {
		host = "127.0.0.1"
	}
	c := &http.Client{Timeout: 3 * time.Second, Transport: &http.Transport{}}
	resp, err := c.Get("http://" + net.JoinHostPort(host, port) + monwire.PathHealth)
	if err != nil {
		return 1
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 1
	}
	return 0
}
