# Incident report INC-0074 — wrong numbers on the benchmark dashboard

Date: 26 March 2026. Severity: low. Written by Aiko.

## What happened

For two nights the internal dashboard showed Bluebell's random reads at about a
quarter of their usual speed. Nobody outside the team saw the numbers.

## Root cause

A change to the build script made the nightly job compile Bluebell without
optimisations, so it measured a debug build. The database itself had not become
slower.

## How it was found

Aiko noticed that the drop began on the same night as the build script change
and ran the job again by hand with a release build.

## Follow-up

- Aiko: make the nightly job refuse to run on a debug build.
- Priya: delete the two wrong results from the dashboard.
