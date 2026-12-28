# Bluebell DB — Changelog

## 1.3.2 (22 January 2026)

- Fixed BB-2400 being logged on every flush when the clock moved backwards.
- `bluebell inspect` now prints the size of each bloom filter.

## 1.3.1 (4 December 2025)

- Fixed a bug where `bluebell repair` could delete the last healthy segment.
  Anyone on 1.3.0 should upgrade before running a repair.

## 1.3.0 (6 November 2025)

- Adaptive bloom filters replace the fixed-size ones.
- The minimum supported Rust version is now 1.81.

## 1.2.0 (12 June 2025)

- Added zero-copy reads. This is a breaking change: `get` now returns a `Slice`
  instead of a `Vec<u8>`.
- Added the `bluebell export` command.

## 1.1.0 (13 February 2025)

- Dropped support for ARMv6 boards such as the first Raspberry Pi Zero.
- The log is now split into segments instead of one growing file.

## 1.0.0 (3 October 2024)

- First stable release. The on-disk format is frozen as version 2.
