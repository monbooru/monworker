//go:build !windows

package server

import "syscall"

// writable asks rather than writes: /v1/info calls it for ever, and a write
// keeps a disk awake.
func writable(dir string) bool {
	const write, search = 2, 1
	return syscall.Access(dir, write|search) == nil
}
