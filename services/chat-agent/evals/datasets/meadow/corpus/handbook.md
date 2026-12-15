# Meadow Systems — Engineering Handbook (excerpt)

## On-call rotation

Every engineer on the storage team joins the on-call rotation after their
first three months. A rotation lasts one week, starting Monday at 09:00 Lisbon
time. The on-call engineer must acknowledge a page within 15 minutes during
working hours and within 30 minutes outside them. Each week on call earns one
extra day of leave, to be taken within the following two months.

## Code review

Every change needs one approving review before it merges. Changes that touch
the on-disk format, the WAL, or the public API need two approvals, and one of
them must come from Priya or Tomasz. Reviewers are expected to respond within
one working day; if they cannot, they should say so and suggest someone else.

## Releases

Releases are cut from the main branch on a Thursday, never on a Friday, so
that problems surface while the whole team is around. Each release gets a
changelog entry written by the engineer who led the largest change in it.
Patch releases for security issues may go out on any day.

## Benchmarks

Performance numbers quoted in public must come from the nightly benchmark job,
not from a laptop. The job runs on the lab's Raspberry Pi 4 rig and publishes
results to the internal dashboard at 06:00 every morning.

## Expenses

Engineers may spend up to 300 euros a year on books and courses without prior
approval. Conference travel needs approval from the team lead at least six
weeks in advance.
