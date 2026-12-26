package pair

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/monbooru/monwire/pair"
	"github.com/monbooru/monworker/internal/config"
)

type fakeMonbooru struct {
	mu     sync.Mutex
	offers []pair.Request
}

func (f *fakeMonbooru) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	switch r.URL.Path {
	case pair.PathRequest:
		var body pair.Request
		_ = json.NewDecoder(r.Body).Decode(&body)
		f.offers = append(f.offers, body)
		_ = json.NewEncoder(w).Encode(pair.Accepted{RequestID: "r1", Status: pair.Pending})
	case pair.PathStatus:
		_ = json.NewEncoder(w).Encode(pair.Status{Status: pair.Approved, Token: "mb-token"})
	}
}

func TestAnApprovalKeepsBothTokens(t *testing.T) {
	f := &fakeMonbooru{}
	srv := httptest.NewServer(f)
	defer srv.Close()
	store, err := config.Load(filepath.Join(t.TempDir(), "monworker.toml"))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	Offer{Monbooru: srv.URL, Name: "gpu-box", Version: "v1.0.0", Self: "http://localhost:8457", Store: store, Poll: time.Millisecond, Retry: time.Millisecond}.Run(ctx)
	p := store.Pairings()
	if len(p) != 1 || p[0].URL != srv.URL || p[0].Token != "mb-token" || len(f.offers) != 1 || p[0].PeerToken != f.offers[0].PeerToken {
		t.Fatalf("pairings = %+v, offers = %+v", p, f.offers)
	}
	o := f.offers[0]
	if o.App != "monworker" || o.Label != "gpu-box" || len(o.RequestedScopes) != 0 || o.RequestedScopes == nil || o.URL != "http://localhost:8457" || o.Version != "v1.0.0" {
		t.Errorf("offer = %+v", o)
	}
}
