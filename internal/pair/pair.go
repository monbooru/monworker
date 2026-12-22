package pair

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/monbooru/monworker/internal/config"
	"github.com/monbooru/monworker/internal/shared/contract"
	"github.com/monbooru/monworker/internal/shared/logx"
	"github.com/monbooru/monworker/internal/shared/pairing"
)

var client = &http.Client{
	Transport:     direct(),
	Timeout:       15 * time.Second,
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

// direct takes no proxy from the environment, which would be handed the tokens.
func direct() *http.Transport {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.Proxy = nil
	return t
}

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

var (
	errDenied  = errors.New("monbooru denied the pairing")
	errNotKept = errors.New("the approved pairing could not be kept")
)

// refusedError is monbooru's reason for a 4xx to the offer, which offering
// again would only repeat.
type refusedError string

func (e refusedError) Error() string { return string(e) }

// Run offers once per start until the operator answers, renewing an offer
// monbooru dropped and retrying while monbooru is down; it returns when
// the worker is paired, denied, refused, or ctx ends. A worker already
// paired with that monbooru offers again only once monbooru says it no
// longer knows it.
func (o Offer) Run(ctx context.Context) {
	base := strings.TrimRight(o.Monbooru, "/")
	poll, retry := o.Poll, o.Retry
	if poll == 0 {
		poll = 2 * time.Second
	}
	if retry == 0 {
		retry = 5 * time.Second
	}
	for _, p := range o.Store.Pairings() {
		if strings.TrimRight(p.URL, "/") != base {
			continue
		}
		if o.known(ctx, base, p.Token, retry) {
			return
		}
		logx.Infof("pair: %s no longer knows this worker; offering again", base)
		if err := o.Store.Remove(p.URL); err != nil {
			logx.Warnf("pair: forgetting %s: %v", base, err)
			return
		}
	}
	if err := o.Store.Check(); err != nil {
		logx.Warnf("pair: not offering this worker to %s, a pairing could not be kept: %v; give the worker's user the folder and restart it", base, err)
		return
	}
	logx.Infof("pair: offering this worker to %s as %s", base, o.Name)
	wait := retry
	for {
		err := o.offer(ctx, base, poll)
		var refused refusedError
		switch {
		case err == nil:
			logx.Infof("pair: paired with %s", base)
			return
		case errors.Is(err, errDenied):
			logx.Warnf("pair: %s denied the pairing; restart the worker to offer again", base)
			return
		case errors.Is(err, errNotKept):
			logx.Warnf("pair: %v; remove the worker in monbooru, then restart it", err)
			return
		case errors.As(err, &refused):
			logx.Warnf("pair: %s refused the offer: %s; restart the worker to offer again", base, refused)
			return
		case ctx.Err() != nil:
			return
		}
		logx.Infof("pair: %v; trying again in %s", err, wait)
		if !pause(ctx, wait) {
			return
		}
		wait = min(2*wait, time.Minute)
	}
}

// known asks monbooru whether it still knows the worker by its token,
// retrying while monbooru is down. Only a 401 is a no: a monbooru older
// than the route answers 403, and the pairing stays.
func (o Offer) known(ctx context.Context, base, token string, retry time.Duration) bool {
	body, _ := json.Marshal(pairing.RequestBody{
		App: contract.AppMonworker, Label: o.Name, URL: o.Self,
		RequestedScopes: []string{}, Version: o.Version,
	})
	for wait := retry; ; wait = min(2*wait, time.Minute) {
		status, _, err := call(ctx, http.MethodPost, base+"/api/v1/pair/check", token, body, nil)
		switch {
		case err == nil && status == http.StatusUnauthorized:
			return false
		case err == nil && status < 500:
			logx.Infof("pair: paired with %s", base)
			return true
		case err == nil:
			err = fmt.Errorf("monbooru answered the check with %d", status)
		}
		if ctx.Err() != nil {
			return true
		}
		logx.Infof("pair: %v; trying again in %s", err, wait)
		if !pause(ctx, wait) {
			return true
		}
	}
}

func pause(ctx context.Context, d time.Duration) bool {
	select {
	case <-ctx.Done():
		return false
	case <-time.After(d):
		return true
	}
}

// offer makes one request and polls it to an answer; a request monbooru
// dropped (its five minutes, a restart) is an error the loop renews.
func (o Offer) offer(ctx context.Context, base string, poll time.Duration) error {
	peerToken := rand.Text()
	body, _ := json.Marshal(pairing.RequestBody{
		App: contract.AppMonworker, Label: o.Name, URL: o.Self,
		RequestedScopes: []string{}, PeerToken: peerToken, Version: o.Version,
	})
	var accepted pairing.Accepted
	if status, reason, err := call(ctx, http.MethodPost, base+"/api/v1/pair/request", "", body, &accepted); err != nil {
		return err
	} else if status >= 400 && status < 500 && status != http.StatusNotFound && status != http.StatusTooManyRequests {
		return refusedError(reason)
	} else if status != http.StatusOK || accepted.RequestID == "" {
		return fmt.Errorf("monbooru answered the offer with %d", status)
	}
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(poll):
		}
		var st pairing.StatusBody
		status, _, err := call(ctx, http.MethodGet, base+"/api/v1/pair/status?id="+url.QueryEscape(accepted.RequestID), "", nil, &st)
		if err != nil {
			return err
		}
		switch {
		case status == http.StatusNotFound:
			return errors.New("monbooru dropped the request")
		case status != http.StatusOK:
			return fmt.Errorf("monbooru answered the poll with %d", status)
		case st.Status == pairing.Denied || st.Status == pairing.Removed:
			return errDenied
		case st.Status == pairing.Approved && st.Token != "":
			if err := o.Store.Put(config.Pairing{URL: base, Token: st.Token, PeerToken: peerToken}); err != nil {
				return fmt.Errorf("%w: %w", errNotKept, err)
			}
			return nil
		}
	}
}

// call decodes a 200's body into out; any other status comes with
// monbooru's error text, else the status line.
func call(ctx context.Context, method, u, token string, body []byte, out any) (int, string, error) {
	req, err := http.NewRequestWithContext(ctx, method, u, bytes.NewReader(body))
	if err != nil {
		return 0, "", err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode == http.StatusOK {
		_ = json.NewDecoder(resp.Body).Decode(out)
		return resp.StatusCode, "", nil
	}
	var e contract.Error
	_ = json.NewDecoder(resp.Body).Decode(&e)
	return resp.StatusCode, cmp.Or(e.Error, resp.Status), nil
}
