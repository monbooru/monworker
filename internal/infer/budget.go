package infer

import (
	"context"
	"sync"
)

// budget hands out the worker's threads in turn: a call waits until its
// share is free and every call before it has been served, an interactive
// call going before every batch one.
type budget struct {
	mu          sync.Mutex
	total       int
	free        int
	interactive []*waiter
	batch       []*waiter
}

type waiter struct {
	n     int
	ready chan struct{}
}

func newBudget(total int) *budget { return &budget{total: total, free: total} }

func (b *budget) acquire(ctx context.Context, n int, interactive bool) error {
	n = min(n, b.total)
	b.mu.Lock()
	if len(b.interactive) == 0 && (interactive || len(b.batch) == 0) && b.free >= n {
		b.free -= n
		b.mu.Unlock()
		return nil
	}
	w := &waiter{n: n, ready: make(chan struct{})}
	if interactive {
		b.interactive = append(b.interactive, w)
	} else {
		b.batch = append(b.batch, w)
	}
	b.mu.Unlock()
	select {
	case <-w.ready:
		return nil
	case <-ctx.Done():
		b.mu.Lock()
		if b.drop(w) {
			b.mu.Unlock()
			// It may have held back calls that fit.
			b.release(0)
			return ctx.Err()
		}
		b.mu.Unlock()
		// Granted meanwhile: give it back.
		b.release(n)
		return ctx.Err()
	}
}

// Caller holds b.mu.
func (b *budget) drop(w *waiter) bool {
	for _, list := range []*[]*waiter{&b.interactive, &b.batch} {
		for i, q := range *list {
			if q == w {
				*list = append((*list)[:i], (*list)[i+1:]...)
				return true
			}
		}
	}
	return false
}

func (b *budget) release(n int) {
	n = min(n, b.total)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.free += n
	for {
		list := &b.interactive
		if len(*list) == 0 {
			list = &b.batch
		}
		if len(*list) == 0 || b.free < (*list)[0].n {
			return
		}
		w := (*list)[0]
		*list = (*list)[1:]
		b.free -= w.n
		close(w.ready)
	}
}
