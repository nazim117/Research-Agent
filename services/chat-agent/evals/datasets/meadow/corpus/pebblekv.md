# PebbleKV — Design Notes

PebbleKV is a fictional key-value store maintained by the fictional Harbor Data
collective. It targets small servers rather than edge devices, and it is the
store most often benchmarked against Bluebell DB.

## Storage engine

PebbleKV keeps recent writes in an in-memory skip list called the memtable.
When the memtable reaches 32 MB it is frozen and flushed to disk as an
immutable sorted file. A background compactor merges sorted files in levels, so
reads touch at most one file per level.

Unlike Bluebell DB, PebbleKV has no write-ahead log by default. Durability
comes from fsyncing the memtable flush, which means up to 32 MB of recent
writes can be lost if the process crashes. Operators who need stronger
guarantees can enable the optional journal with `journal = true`, at a cost of
roughly 20% write throughput.

## Bloom filters

Each sorted file carries a fixed-size bloom filter of 10 bits per key. The
filter size never changes after the file is written, so the false-positive rate
drifts upward as keys are deleted and the file is not yet compacted.

## Transactions

PebbleKV supports multi-key transactions through optimistic concurrency
control. A transaction records the version of every key it reads; at commit
time, if any of those versions changed, the commit fails with `ErrConflict` and
the caller retries. Transactions are limited to 1,000 keys.

## Benchmark results

On a Raspberry Pi 4 with a USB SSD, PebbleKV measured:
- Sequential reads:  150,000 ops/sec
- Random reads:       31,000 ops/sec
- Sequential writes: 120,000 ops/sec

PebbleKV's sequential write throughput is higher than Bluebell DB's because
writes skip the log and land directly in the memtable.

## Licensing

PebbleKV is released under the Apache 2.0 license. Commercial support is
offered by Harbor Data for a flat fee of 4,000 euros per year.
