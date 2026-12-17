package server

import (
	"context"
	"sync"
)

// queue admits a batch call while fewer than slots calls are in, and an
// interactive one while fewer than slots plus extra are, so a batch that
// fills the slots does not hold it back; a call waiting is let in by the
// first that ends, an interactive one before every batch one.
type queue struct {
	mu          sync.Mutex
	slots       int
	extra       int
	in          int
	interactive []chan struct{}
	batch       []chan struct{}
}

func newQueue(slots, extra int) *queue { return &queue{slots: slots, extra: extra} }

func (q *queue) admit(ctx context.Context, interactive bool) error {
	q.mu.Lock()
	if interactive && len(q.interactive) == 0 && q.in < q.slots+q.extra ||
		!interactive && len(q.interactive)+len(q.batch) == 0 && q.in < q.slots {
		q.in++
		q.mu.Unlock()
		return nil
	}
	ch := make(chan struct{})
	if interactive {
		q.interactive = append(q.interactive, ch)
	} else {
		q.batch = append(q.batch, ch)
	}
	q.mu.Unlock()
	select {
	case <-ch:
		return nil
	case <-ctx.Done():
		q.mu.Lock()
		if q.drop(ch) {
			q.mu.Unlock()
			return ctx.Err()
		}
		q.mu.Unlock()
		// Admitted meanwhile: hand the slot on.
		q.done()
		return ctx.Err()
	}
}

// Caller holds q.mu.
func (q *queue) drop(ch chan struct{}) bool {
	for _, list := range []*[]chan struct{}{&q.interactive, &q.batch} {
		for i, c := range *list {
			if c == ch {
				*list = append((*list)[:i], (*list)[i+1:]...)
				return true
			}
		}
	}
	return false
}

func (q *queue) done() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.in--
	switch {
	case len(q.interactive) > 0 && q.in < q.slots+q.extra:
		q.in++
		close(q.interactive[0])
		q.interactive = q.interactive[1:]
	case len(q.interactive) == 0 && len(q.batch) > 0 && q.in < q.slots:
		q.in++
		close(q.batch[0])
		q.batch = q.batch[1:]
	}
}

func (q *queue) busy() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.interactive)+len(q.batch) > 0
}
