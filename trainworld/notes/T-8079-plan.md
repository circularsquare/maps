# T-8079 plan: status shows how long builds take and wait

Anita, 12-27: "after the fixes are in, lets keep measuring and if it's still longer than expected, keep investigating." Later builds took 8 minutes
instead of 3 for a day before anyone noticed (notes/T-7775-builds-2026-12-27.md). Small tooling; no second plan check.

**What is recorded today.** Every `agent_cargo.py test` run adds a line to its tree's `sim/target/agent-cargo-runs.jsonl` (`log_run`), such as:
`{"at": "2026-12-28T00:58:50Z", "t": 1798419530, "key": "t7883", "exit": 0, "duration_s": 584.0, "failed": [], "pid": 6192, "run": "t7883-20261227-170744", "covers": ["t7883"], "compile_s": 583.8, "run_s": 0.22}`
The wait for cores isn't in it, and neither is whether the tree was rebased since its last build.

## The change
1. `agent_cargo.py`: a test run's line also gets `wait_s` (from asking for cores until they were granted; 0 when it didn't ask) and `base` (the short commit
   where the tree left master, `git merge-base HEAD master`; left out when git can't say). No other command gets a line.
2. `handoff.py`: one section, "builds, last 6 hours", from the logs of the main tree and of every tree under `.tw-trees`. It leaves out runs with under 5 s of
   compiling (nothing was built). Three kinds: **first** (the log has no earlier build), **after a rebase** (`base` differs from the tree's build before it), **later** (the same `base`).
   One line: `builds, last 6 hours: first 7.8 min (4), after a rebase 6.1 min (5), later 2.9 min (21); wait for cores 6.4 min`. Each figure is a median with its count; a kind without
   builds is left out; no builds at all: `builds, last 6 hours: none`. Runs without `base` (older ones) count as "later" only if the log has no way to tell, and the line then ends "(n without a base)".
3. Later builds with a median over 4 minutes, from at least 5 of them: the line starts with `SLOW BUILDS: `. That goes into `--wake` too, which otherwise leaves the section out.

A log line that can't be read is skipped. Closed trees' logs are gone with them; that is fine.

## Production files
- `trainworld/tools/agent_cargo.py#log_run`
- `trainworld/tools/handoff.py#*`

## Tests
In `tools/test_agent_cargo.py`: the line has `wait_s` and `base`. A small new `tools/test_handoff_builds.py`: made-up logs in a temp folder give the three medians, the count without a base, the flag
at 4 minutes and 5 builds, nothing for a wake below it, and a broken line is skipped. Time is passed in, never read. The tests run in seconds.

One line in `docs/code-map.md` if it lists the sections of the status; otherwise none. No player text, no changelog.

VERDICT: simplest
