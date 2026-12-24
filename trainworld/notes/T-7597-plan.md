# T-7597 plan: delete the WASM prebuild, and a build ends with the process that started it

**From the check (passed with fixes, T-7597-check.md); these win over the text below:**
- `tools/agy_session.py` stays untouched, and `win_pin.py` keeps its own small job code: that file is stdlib only, and four worker tools load it.
- `tie()` after `untie()` ties again (or `untie()` drops the handle). The unit test gets a second case: after `tie()` and `untie()`, a child
  outlives its parent, since `snap8800.py` starts children after its release.

Read only, 2026-12-24. Cause: notes/T-7597.md. Tooling only: no game, app or sim code, no track rule, no edit path.
## Does anything need the prebuild? No.
The store of full builds has readers: the 8800 rebuild, `freeze.py build` (releases, riders check), `snaptrack.py`,
`edit_bench.mjs`. `perf_bench build` never reads it. Trees and landings use the light build, which is separate.
- **Logs of 8800 rebuilds, 12-19 to 12-23:** 20 are kept. 19 built the WASM themselves and one was stopped. A 21st, later log
  found its own last build still fitting. None says "from the store". Some logs were overwritten, so this is not every rebuild.
- **The store does help, filled by its users.** The only "from the store" line in the transcripts (12-21 02:04) came about 15
  minutes after another edit bench had built. 0.5.1's r2 and r3 match a build whose time fits the 8800 rebuild of 12:41.
- **Of the 8 stored builds kept now** (since 12-23 01:27), 7 fit a caller's own build by time. One (08:12) may be a prebuild.
- **Killed runs:** all 92 leftover locks match a sim commit. 91 fit the prebuild, 89 of them within 2 minutes of the commit.
- **A prebuild that survived would save little.** 8800 is usually asked for soon after a sim landing (median 6 minutes), and
  a build takes 8 to 11. At best it saves about 7 minutes per rebuild, 4 rebuilds a day, for about 20 compiles of 11 minutes.
- **Without it** each reader waits what it waits today: 8 to 11 minutes when nobody has built that sim/, seconds when someone has.
## Choice: (a), plus the tie
(b) keeps a runner, its lock, a spare-cores mode and a background start, and timings would queue behind it. (c) alone would kill
every prebuild at the landing's end, so it would never finish. (a) removes code and the only orphans seen.
**Invariant:** no build runs on after the process that started it. The tie lasts from claim to release.

## Changes
1. `tools/snap_wasm.py`: delete `prebuild()`, its branch in `main`, `spare` in `claim_cores` and `build`, `wait` in `build_lock`,
   the `zipfile` import, the "prebuild" name in `seed_target`'s ignore list, and the docstring lines. The store, its key and
   its lock stay. `build` calls `win_pin.tie()` first, also when a caller holds the claim (`TW_CORES`, as `perf_bench` sets).
2. `checks/agent-tree.mjs`: `endLanding` keeps its first two lines and loses the spawn.
3. `tools/win_pin.py`: `tie()` puts this process in a Windows job that ends all its processes when it dies (flags: kill on
   close, breakaway allowed; the handle is not inherited; a second call does nothing; if Windows refuses, print one line
   and go on). `untie()` clears the kill flag. `pin_claimed` calls `tie()` before its early returns, `release_claimed` calls
   `untie()`. That covers `agent_cargo.py`, `snap8800.py`, `snaptrack.py` and `riders_check.py` with no edit there. Untying
   matters: after its release `snap8800.py` starts the board rebuild and the camera walk, which must outlive it.
4. `tools/agy_session.py`: `_job_for` uses the same job code from `win_pin.py`, so there is one Python copy. Its flag stays as is.
5. Docs: the prebuild sentence in `docs/orchestrator/publish.md` line 7 and the words in `docs/code-map.md` line 552.
- No process is started in a new way, so nothing new can open a window.
## Production files
trainworld/tools/snap_wasm.py
trainworld/checks/agent-tree.mjs
trainworld/tools/win_pin.py

## Checks
- One new test in `tools/test_win_pin.py`: a hidden Python calls `tie()`, starts a sleeper and is killed; the sleeper is gone in 2 s.
- Existing: `test_win_pin.py`, `test_snap_wasm.py`, `test_gemini_agent.py`, `node --test trainworld/checks/landings.test.mjs`.
- After the next sim landing: no rustc without a living Python or npm above it, and no new lock in the store.

## Left out, and by hand
- **The light rebuild's claim** is not free here. It matters a little: 3 unlisted cores for a few minutes per sim landing, so the
  task's goal is not fully true yet. File it as its own small task; until then, hold sim landings during a timing.
- **The 92 locks need no clearing.** A dead owner is recognised, even if its pid is reused. Delete `.tw-snap-target/prebuild`
  (318 MB) by hand after the landing.
