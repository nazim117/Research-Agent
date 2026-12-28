# Command-line cheat sheet: bluebell and pebblectl

## bluebell

- `bluebell inspect <path>` prints the segments and their sizes.
- `bluebell compact <path>` merges old segments. Safe while the database is open.
- `bluebell repair <path>` rebuilds damaged segments. Close the database first.
  Add `--dry-run` to list what would change without writing anything.
- `bluebell export <path>` writes every key and value to standard output. JSON
  Lines is the only format it supports.

Exit codes: 0 means success, 2 means the path is not a Bluebell database, and 5
means another process has the database open.

## pebblectl

- `pebblectl check <path>` verifies every sorted file.
- `pebblectl dump <path> --format csv` exports the store. The format can be
  `csv` or `json`.
- `pebblectl compact <path>` merges sorted files. Stop the server first.

Exit codes: 0 means success, 2 means a sorted file is damaged, and 5 means the
disk is full.
