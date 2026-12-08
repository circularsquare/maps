# T-5781 / T-5780 plan

## Simplest model

One stored fact already exists for each: the `tw-sim-tested` stamp (the sim/ hash the full Rust suite last passed on) and
`app/src/wasm/.sim-tree` (the sim/ hash a tree's bindings were built from). Both stay the single source; nothing new is stored.

**T-5781 rule:** the full suite passes on the exact sim/ that reaches master, and it runs at the landing, after the rebase,
before the commit. A worker's `agent_cargo.py test` (no filter) runs only the tests of the modules its tree changed.

- Worker: `test` with no filter derives name filters from the changed sim/ files (vs the merge-base): a file's module path
  (`src/track/wasm/across.rs` -> `track::wasm::across`, `_tests` stripped, `mod.rs` -> its folder) and its `X_tests`
  module wherever it is declared (`::X_tests::`). A file that reaches every test (lib.rs, Cargo.toml, build.rs, any non-.rs
  file under sim/, a name that is no filter) makes it the full suite. src/bin/ has no lib tests (`check` compiles it).
- `test --full`: the full suite, stamping `tw-sim-tested`; it skips (exit 0) when the stamp already holds this sim/ (the
  stamp's pass ran `check` first, so the check is skipped too).
- Landing: the quick check for sim/ becomes `agent_cargo.py test --full --force` in the rebased tree (check, then both
  suites as the worker's full run did). The preflight's `tested` refusal goes: the landing's own run is stronger (it tests
  the rebased sim/, the old stamp tested the pre-rebase one). A master move retry re-runs it only if sim/ changed (stamp).
- Not "in the main tree": before the commit the main tree's working copy doesn't hold the change, and a target folder
  shared between trees takes one tree's sources as built by another (agent-tree.mjs T-4121/T-4189 note). The tree's own
  target folder is the warm one: its affected-test runs compiled the same test binary.

## Callers of `agent_cargo.py test` / `tested` (all found by git grep)
- agent_cargo.py main (test path), `tested()`, docstring, TESTED stamp -> changed as above; `tested` subcommand deleted.
- checks/agent-tree.mjs preflight (calls `tested`) -> deleted; quickChecks 'cargo' step -> `test --full --force`; header comment.
- tools/worker_allowlist.py prompt line (`| tested`), tools/test_worker_allowlist.py (`tested` lines) -> drop `tested`.
- tools/brief.py "Code written first" line -> wording for the changed-module run.
- tools/test_agent_cargo.py stamp tests -> follow; one test for the file -> filter rule.
- board/watch.py: reads run keys only; the auto run's key is "(changed)", no change needed.
- docs/code-map.md line 9, docs/orchestrator.md line 11 ("re-runs agent_cargo.py test before finish") -> updated.
- CLAUDE.md line 126 (main tree only): reported for the orchestrator.
- twpaths.py GIT_DIR_FILES keeps tw-sim-tested (still written).

## T-5780: WASM builds of a landing
Finding (finish-platform-app-20261208T035703.log): the two builds before the merge are the track and demand modules of ONE
`agent_cargo.py wasm` (1m49s + 2m12s, 422 s in all); there is no second build there. The duplicate is after the merge: the
main tree runs `npm run wasm:agent` on the same sim/ the tree just built (3.4 + 1.0 min).
**Rule:** each module is built once per sim/: after the merge, a module the landing built in its tree from the sim/ master
now has is copied into the main tree; only the others are built (and the corridor file remade when demand is copied, as
`wasm:agent:demand` does after its build). In-memory only: the build's start time per tree (a module file written since was
built by it) plus the existing `.sim-tree` stamp compared with master's sim/.
Callers of the main rebuild: payWasm (finishRound, `land`, `wasm` command), t5149-locks-settle.mjs (passes its own rebuildFn).
"One at a time, rebased first": already so: landing.lock is taken before the rebase and held to the commit; the 12-08
return-record retry was master moved by an orchestrator commit (e2716c82a), not an overlapping landing. No change.
