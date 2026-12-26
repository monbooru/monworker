package pair

import (
	"context"
	"time"

	"github.com/monbooru/moncore/logx"
	"github.com/monbooru/moncore/pairing"
	"github.com/monbooru/monwire"
	"github.com/monbooru/monwire/pair"
	"github.com/monbooru/monworker/internal/config"
)

type Offer struct {
	Monbooru string
	Name     string
	Version  string
	// Self is the address monbooru calls the worker at; its host is
	// replaced by the source monbooru sees, its port kept.
	Self  string
	Store *config.Store
	// Poll and Retry pace the loop; zero takes the defaults.
	Poll, Retry time.Duration
}

// Run offers once per start until the operator answers; a worker already
// paired with that monbooru offers again only once monbooru says it no
// longer knows it.
func (o Offer) Run(ctx context.Context) {
	k := keeper{o.Store}
	(&pairing.Ask{
		Base:    func() string { return o.Monbooru },
		Peer:    monwire.AppMonbooru,
		Noun:    "the worker",
		NotKept: "give the worker's user the folder and restart it",
		Request: pair.Request{
			App: monwire.AppMonworker, Label: o.Name, URL: o.Self,
			RequestedScopes: []string{}, Version: o.Version,
		},
		Keep:   k.Put,
		Keeper: k,
		Infof:  logx.Infof,
		Warnf:  logx.Warnf,
		Poll:   o.Poll,
		Retry:  o.Retry,
	}).Run(ctx)
}

type keeper struct{ s *config.Store }

func (k keeper) Pairings() []pairing.Peer {
	var out []pairing.Peer
	for _, p := range k.s.Pairings() {
		out = append(out, pairing.Peer{URL: p.URL, Token: p.Token, PeerToken: p.PeerToken})
	}
	return out
}

func (k keeper) Check() error { return k.s.Check() }

func (k keeper) Put(p pairing.Peer) error {
	return k.s.Put(config.Pairing{URL: p.URL, Token: p.Token, PeerToken: p.PeerToken})
}

func (k keeper) Remove(url string) error { return k.s.Remove(url) }
