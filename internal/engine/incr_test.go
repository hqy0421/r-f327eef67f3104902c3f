package engine

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
)

// TestIncrBasic covers the happy path: a fresh key starts at zero, deltas
// accumulate, and the returned value is the total after that call. The stored
// value must read back as ordinary decimal text.
func TestIncrBasic(t *testing.T) {
	db := openTestDB(t, false)
	key := []byte("counter")

	v, err := db.Incr(key, 1)
	if err != nil {
		t.Fatalf("Incr 1: %v", err)
	}
	if v != 1 {
		t.Fatalf("first Incr = %d, want 1", v)
	}
	v, err = db.Incr(key, 10)
	if err != nil {
		t.Fatalf("Incr 10: %v", err)
	}
	if v != 11 {
		t.Fatalf("second Incr = %d, want 11", v)
	}
	v, err = db.Incr(key, -5)
	if err != nil {
		t.Fatalf("Incr -5: %v", err)
	}
	if v != 6 {
		t.Fatalf("third Incr = %d, want 6", v)
	}

	got, err := db.Get(key)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if string(got) != "6" {
		t.Fatalf("Get = %q, want %q", got, "6")
	}
}

// TestIncrNewKeyStartsAtZero pins that an absent key is treated as zero, and
// the returned value equals the delta.
func TestIncrNewKeyStartsAtZero(t *testing.T) {
	db := openTestDB(t, false)
	v, err := db.Incr([]byte("fresh"), 42)
	if err != nil {
		t.Fatalf("Incr: %v", err)
	}
	if v != 42 {
		t.Fatalf("Incr fresh = %d, want 42", v)
	}
	// A zero delta on a missing key creates the key at 0.
	v, err = db.Incr([]byte("zero"), 0)
	if err != nil {
		t.Fatalf("Incr 0: %v", err)
	}
	if v != 0 {
		t.Fatalf("Incr 0 = %d, want 0", v)
	}
	if got, err := db.Get([]byte("zero")); err != nil || string(got) != "0" {
		t.Fatalf("Get zero = %q, %v; want %q", got, err, "0")
	}
}

// TestIncrRejectsNonInteger pins that an existing non-integer value is
// rejected and left untouched.
func TestIncrRejectsNonInteger(t *testing.T) {
	cases := []string{
		"not a number",
		"",
		"1.5",
		"0x10",
		" 5",
		"5 ",
		"1_000",
		"9223372036854775808", // one past int64 max
	}
	for _, raw := range cases {
		t.Run(fmt.Sprintf("%q", raw), func(t *testing.T) {
			db := openTestDB(t, false)
			key := []byte("k")
			if err := db.Put(key, []byte(raw)); err != nil {
				t.Fatalf("Put: %v", err)
			}
			_, err := db.Incr(key, 1)
			if !errors.Is(err, ErrCounterNotInteger) {
				t.Fatalf("Incr on %q: err = %v, want ErrCounterNotInteger", raw, err)
			}
			// Original value must be preserved.
			got, gerr := db.Get(key)
			if gerr != nil {
				t.Fatalf("Get: %v", gerr)
			}
			if string(got) != raw {
				t.Fatalf("value changed after rejected Incr: got %q want %q", got, raw)
			}
		})
	}
}

// TestIncrAcceptsSeededInteger confirms a counter can be seeded with plain
// decimal text via Put and then incremented, including a leading '+' which
// strconv.ParseInt accepts as a signed integer.
func TestIncrAcceptsSeededInteger(t *testing.T) {
	db := openTestDB(t, false)
	key := []byte("seed")
	if err := db.Put(key, []byte("-100")); err != nil {
		t.Fatalf("Put: %v", err)
	}
	v, err := db.Incr(key, 30)
	if err != nil {
		t.Fatalf("Incr: %v", err)
	}
	if v != -70 {
		t.Fatalf("Incr = %d, want -70", v)
	}

	plus := []byte("plus")
	if err := db.Put(plus, []byte("+5")); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if v, err := db.Incr(plus, 1); err != nil || v != 6 {
		t.Fatalf("Incr on +5 = %d, %v; want 6, nil", v, err)
	}
}

// TestIncrOverflow pins that overflow/underflow are rejected without writing.
func TestIncrOverflow(t *testing.T) {
	db := openTestDB(t, false)
	key := []byte("big")

	if err := db.Put(key, []byte(fmt.Sprintf("%d", math.MaxInt64))); err != nil {
		t.Fatalf("Put max: %v", err)
	}
	if _, err := db.Incr(key, 1); !errors.Is(err, ErrCounterOverflow) {
		t.Fatalf("overflow: err = %v, want ErrCounterOverflow", err)
	}
	if got, _ := db.Get(key); string(got) != fmt.Sprintf("%d", int64(math.MaxInt64)) {
		t.Fatalf("value changed after overflow: %q", got)
	}

	if err := db.Put(key, []byte(fmt.Sprintf("%d", math.MinInt64))); err != nil {
		t.Fatalf("Put min: %v", err)
	}
	if _, err := db.Incr(key, -1); !errors.Is(err, ErrCounterOverflow) {
		t.Fatalf("underflow: err = %v, want ErrCounterOverflow", err)
	}
	if got, _ := db.Get(key); string(got) != fmt.Sprintf("%d", int64(math.MinInt64)) {
		t.Fatalf("value changed after underflow: %q", got)
	}

	// Exactly-to-the-boundary is allowed.
	if err := db.Put(key, []byte(fmt.Sprintf("%d", math.MaxInt64-1))); err != nil {
		t.Fatalf("Put max-1: %v", err)
	}
	if v, err := db.Incr(key, 1); err != nil || v != math.MaxInt64 {
		t.Fatalf("boundary Incr = %d, %v; want %d, nil", v, err, int64(math.MaxInt64))
	}
}

// TestIncrDeleteResetsToZero pins that a delete forgets the accumulated total.
func TestIncrDeleteResetsToZero(t *testing.T) {
	db := openTestDB(t, false)
	key := []byte("c")
	for i := 0; i < 5; i++ {
		if _, err := db.Incr(key, 1); err != nil {
			t.Fatalf("Incr: %v", err)
		}
	}
	if err := db.Delete(key); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	v, err := db.Incr(key, 3)
	if err != nil {
		t.Fatalf("Incr after delete: %v", err)
	}
	if v != 3 {
		t.Fatalf("Incr after delete = %d, want 3", v)
	}
}

// TestIncrEmptyKey rejects an empty key like every other mutating call.
func TestIncrEmptyKey(t *testing.T) {
	db := openTestDB(t, false)
	if _, err := db.Incr(nil, 1); !errors.Is(err, ErrEmptyKey) {
		t.Fatalf("Incr(nil): err = %v, want ErrEmptyKey", err)
	}
}

// TestIncrConcurrentNoLostUpdates is the crux of the feature: many concurrent
// incrementers, each contributing the same total, must end at exactly that
// sum with no lost updates. Each returned value must be unique and within
// [1, total] (each response reflects its own delta applied to the running
// total).
func TestIncrConcurrentNoLostUpdates(t *testing.T) {
	db := openTestDB(t, false)
	key := []byte("shared")

	const goroutines = 32
	const perG = 200
	const delta = 1

	var wg sync.WaitGroup
	seen := make([]int64, goroutines*perG)
	var idx int64
	var mu sync.Mutex

	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < perG; i++ {
				v, err := db.Incr(key, delta)
				if err != nil {
					t.Errorf("Incr: %v", err)
					return
				}
				mu.Lock()
				seen[idx] = v
				idx++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()

	want := int64(goroutines * perG * delta)
	got, err := db.Get(key)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if string(got) != fmt.Sprintf("%d", want) {
		t.Fatalf("final counter = %q, want %d (lost updates)", got, want)
	}

	// Every response value must be distinct and collectively cover 1..want:
	// the serialised writer hands out a unique post-value to each call.
	gotSeen := make(map[int64]bool, len(seen))
	for _, v := range seen {
		if v < 1 || v > want {
			t.Fatalf("post-incr value %d out of range [1, %d]", v, want)
		}
		if gotSeen[v] {
			t.Fatalf("duplicate post-incr value %d (two callers saw the same total)", v)
		}
		gotSeen[v] = true
	}
	if len(gotSeen) != int(want) {
		t.Fatalf("saw %d distinct values, want %d", len(gotSeen), want)
	}
}

// TestIncrVisibleToRangeAndCompaction pins that a committed counter reads
// back as an ordinary value through a range scan and survives compaction.
func TestIncrVisibleToRangeAndCompaction(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, MaxSegmentSize: 256, SyncOnPut: true})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()

	key := []byte("cnt")
	for i := 0; i < 20; i++ {
		if _, err := db.Incr(key, 1); err != nil {
			t.Fatalf("Incr: %v", err)
		}
	}
	// Force enough rotations that compaction has work, then compact.
	if err := db.Compact(); err != nil {
		t.Fatalf("Compact: %v", err)
	}

	var sawVal []byte
	if err := db.ReadKeyRange([]byte("cnt"), []byte("cnu"), func(k, v []byte) bool {
		sawVal = append([]byte(nil), v...)
		return true
	}); err != nil {
		t.Fatalf("ReadKeyRange: %v", err)
	}
	if !bytes.Equal(sawVal, []byte("20")) {
		t.Fatalf("range saw %q, want %q", sawVal, "20")
	}

	// Post-compaction, the counter still increments from its persisted total.
	if v, err := db.Incr(key, 5); err != nil || v != 25 {
		t.Fatalf("Incr after compact = %d, %v; want 25, nil", v, err)
	}
}

// TestIncrSurvivesRestart pins that the counter's total is durable across a
// clean close and reopen, and that increments continue from there.
func TestIncrSurvivesRestart(t *testing.T) {
	dir := t.TempDir()
	key := []byte("durable")

	db, err := Open(Options{Dir: dir, SyncOnPut: true})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	for i := 0; i < 7; i++ {
		if _, err := db.Incr(key, 2); err != nil {
			t.Fatalf("Incr: %v", err)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	db2, err := Open(Options{Dir: dir, SyncOnPut: true})
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer db2.Close()

	got, err := db2.Get(key)
	if err != nil {
		t.Fatalf("Get after reopen: %v", err)
	}
	if string(got) != "14" {
		t.Fatalf("counter after reopen = %q, want %q", got, "14")
	}
	v, err := db2.Incr(key, 1)
	if err != nil || v != 15 {
		t.Fatalf("Incr after reopen = %d, %v; want 15, nil", v, err)
	}
}

// TestIncrDuringCloseReturnsClosedOrCompletes matches the engine's close
// contract: a call beginning after Close returns ErrDBClosed.
func TestIncrDuringCloseReturnsClosedOrCompletes(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := db.Incr([]byte("c"), 1); !errors.Is(err, ErrDBClosed) {
		t.Fatalf("Incr after Close: err = %v, want ErrDBClosed", err)
	}
}
