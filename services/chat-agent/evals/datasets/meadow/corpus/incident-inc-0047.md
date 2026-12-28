# Incident report INC-0047 — scanners restarting in a loop

Date: 11 February 2026. Severity: high. Written by Tomasz.

## What happened

340 delivery scanners at a pilot customer restarted over and over for more than
three hours. While they were restarting, drivers could not look up parcels.

## Timeline (Lisbon time)

- 02:14 The first page goes out.
- 02:31 Tomasz acknowledges the page.
- 03:05 The scanners' disks are found to be full.
- 05:50 The last scanner is back to normal.

## Root cause

A debug log that the customer's own app never rotated had filled the disk, so
Bluebell raised BB-2040. That should have been harmless, because reads keep
working. But our health check treated every BB code as fatal and restarted the
process, and each restart hit the same full disk.

## Impact on data

No stored data was lost. Writes made while the disk was full were rejected, and
the app queued them and sent them again afterwards.

## Follow-up

- Tomasz: make the health check ignore codes that clear themselves.
- Aiko: add a `disk_free_bytes` metric with an alert at 200 MB.
