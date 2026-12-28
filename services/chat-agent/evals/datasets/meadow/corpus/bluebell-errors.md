# Bluebell DB — Error Code Reference

Codes starting with 1 come from the storage engine, 2 from the write-ahead log,
and 3 from the configuration file.

## Storage engine

**BB-1017 ValueTooLarge.** The value is longer than `max_value_bytes`. The write
is rejected and nothing is stored. Split the value across several keys.

**BB-1071 KeyTooLong.** The key is longer than 1,024 bytes. This limit is fixed
and cannot be changed in the configuration. Hash long keys before storing them.

**BB-1107 SegmentChecksumMismatch.** A data segment on disk does not match its
checksum. The database opens read-only so that nothing else is damaged. Run
`bluebell repair` to rebuild the segment from the log.

## Write-ahead log

**BB-2004 WalSegmentMissing.** There is a gap in the numbering of the log
segments. The database refuses to open. Restore from a backup, or open it with
`--force-open` and lose every write after the gap.

**BB-2040 WalDiskFull.** There is no space left for the log. Writes fail, but
reads keep working. The database retries every 5 seconds, and the error clears
itself once 64 MB is free. A restart is not needed.

**BB-2400 WalSyncDelayed.** A warning, not an error: flushing the log took more
than ten times `sync_interval_ms`. The usual cause is an SD card that is about
to fail.

## Configuration

**BB-3010 UnknownConfigKey.** The configuration file contains a key that this
version does not know. The database refuses to start and prints the key.

**BB-3100 InvalidBloomRate.** `target_false_positive_rate` must lie between
0.0001 and 0.5.
