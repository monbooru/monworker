package server

import "os"

// writable tries a file in dir, as a received one is written.
func writable(dir string) bool {
	f, err := os.CreateTemp(dir, ".monworker-*")
	if err != nil {
		return false
	}
	_ = f.Close()
	return os.Remove(f.Name()) == nil
}
