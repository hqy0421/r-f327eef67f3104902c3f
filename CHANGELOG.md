# Changelog

All notable changes to this project will be documented in this file.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Atomic counter increments: `DB.Incr(key, delta)` in the engine,
  `Client.Incr` in the Go client, a `little-db incr KEY DELTA`
  subcommand, and a new `INCR` wire opcode (`0x08`). A signed delta is
  applied and the post-submission total returned in one round trip;
  concurrent increments on the same key never lose updates. Counters are
  stored as ordinary decimal text, so they read back through `Get`,
  range scans, compaction, and restart like any other value. A missing
  key starts at zero; a non-integer existing value or an `int64`
  overflow is rejected (`BAD_REQUEST`, value preserved); deleting the
  key resets the counter.

## [0.1.0] - 2026-05-28

Initial public release.

### Added
- Bitcask-style storage engine: append-only segments, in-memory keydir,
  manifest + hint files, single-writer with group commit, background
  compaction.
- Length-prefixed binary wire protocol (see `docs/SPEC.md`). Supported
  ops: `PING`, `PUT`, `GET`, `DELETE`, `BATCH`, `READKEYRANGE`, `STATS`.
- TCP server (`little-db serve`) with bounded range-scan concurrency
  and structured `slog` logging (`--log-level`, `--log-format`).
- Pure-stdlib Go client library (`internal/client`).
- `little-db` CLI with subcommands: `serve`, `ping`, `put`, `get`,
  `delete`, `batch`, `range`, `stats`. See `docs/cli.md`.
- Test fixtures under `testdata/` and a generator script for bulk
  NDJSON inputs.

[Unreleased]: https://github.com/codeekage/little-db/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/codeekage/little-db/releases/tag/v0.1.0
