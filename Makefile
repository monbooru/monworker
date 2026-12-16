.PHONY: build lint test test-race test-models plugins-check

LDFLAGS := -ldflags="-X main.version=$(shell cat VERSION.md)"

build:
	CGO_ENABLED=1 go build $(LDFLAGS) ./cmd/monworker

lint:
	golangci-lint run

test:
	go test -timeout 30m ./...

test-race:
	go test -race -timeout 30m ./...

MODELS_ENV = $(if $(MODELS),MONWORKER_TEST_MODELS=$(abspath $(MODELS))) $(if $(MODELS_EVAL),MONWORKER_TEST_EVAL=$(abspath $(MODELS_EVAL)))

test-models:
	$(MODELS_ENV) go test -timeout 30m ./...

REGISTRY_REPO ?= ../registry
REGISTRY_REF ?= refs/heads/main
REGISTRY := internal/registry/plugins
REGISTRY_PATHS := taggers

plugins-check:
	@tmp=$$(mktemp -d); git -C $(REGISTRY_REPO) archive -o $$tmp/r.tar $(REGISTRY_REF) $(REGISTRY_PATHS) && mkdir $$tmp/r && tar -x -C $$tmp/r -f $$tmp/r.tar && diff -r $$tmp/r $(REGISTRY); s=$$?; rm -rf $$tmp; exit $$s
