# T-6179 plan: old passing stations laid in one edit, and a load that says what it is doing

**Live release: not affected.** The newest tag is v0.4.7.2 (1270443ae, 12-05; there is no v0.4.7.1 tag). It has no
`passing.rs` and no `lay_old_passing` (`git grep lay_old_passing v0.4.7.2` finds nothing; the commit that added it,
693aadca1 of 12-01, is not in the tag). In 0.4.7.2 passing tracks are still the station's `PASSING` upgrade bit, so live
players cannot hit this hang today. **The next release would bring it to them:** every 0.4.x save with passing tracks
is converted on its first load there, and a community save (opened by others, never saved again) on every view. So
this fix gates the next publish.

Written against master 9a48a2e65. Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `sim/`
or `docs/`. Stage 1 (notes/T-6179.md in tree t6179) found the cost; nothing here was run.

## Simplest model and invariant
- **Invariant: converting old passing stations costs one edit's follow-ups for the whole save, not one per station.**
  The bits are cleared in one edit; every station's track ops are gathered in id order, each reading the network the
  ones before it leave; the lot goes through `apply_rerouted` once; the "every line that ran still runs" check runs
  once before and once after. A station is laid on its own only when the one edit breaks a line that runs through it.
- **Why per station is slow** (stage 1: 0.2-2.2 s a station, 687 stations, about 4 min native). Each station pays
  whole-network work it doesn't need: a strict `check_line` of every line before and after (2 x lines x 687),
  `impact::Frozen::capture` of every line (impact.rs:38), and a reroute of every line through it, so a line through
  30 passing stations is rerouted 30 times. One edit pays each once.
- **Skip the work entirely?** Considered first. The conversion already stores its result once: after a load and a
  save the bit is gone and the tracks are real. What can't be skipped is the first load, and a community copy is
  never saved again. Clearing the bit and laying nothing would be one line, but it takes away passing tracks players
  paid for (overtakes and platform room in 0.4.7.2) on every old save. That changes a rule players reason about, so
  it is Anita's call. It is only worth asking about if the batch misses the goal (stop rule, step 1).
- **Something smaller than a batch?** Possibly: compute `ran` once and keep the per-station edits. That would be enough
  if `apply_rerouted` itself is cheap. Step 1 reads the split and picks between the two by her goal (see the stop rule).
- **Precedent for one edit with many stations:** Construct already sends many stations' passing tracks in one edit
  (`Op::Outer` with a list, wasm/links.rs:225), and `marked` merges many `Op::Laid` and `Op::Outer` (reroute.rs:630).
  The test helper `passing_on` (overtake/tests.rs:47) already gathers ops station by station this way; 43 test calls
  rely on it.
- **The trap: ids.** `passing_ops` makes its cuts with fresh ids, then undoes its trial. That undo puts the ids back on
  the free lists (net/edit.rs:160, :293). If ops are gathered without applying each station's, the next station's
  `alloc_node` hands out the same ids. Applying each station's ops before gathering the next, as `passing_on` does,
  avoids this. Undoing them all just before the one edit is safe: the edit claims its ids back by number
  (net/edit.rs:166, :251), and nothing allocates in between.
- **The hook:** the whole load is one synchronous WASM call, so a slow load and a stuck one look the same. Rust posts
  its inner steps through one imported function, at most once a second, and only while `TrackApi::load` runs. Each
  post is a `loadStep` message, which already counts as alive for the 3-minute watchdog (clockClient.ts:1054) and
  names the step in the failure text and the diagnostics. The watchdog itself is unchanged. Natively the same calls
  write (step, ms) into a log, so the done test times every part through the real code.

## Steps
1. **Measure first, on code as it is.** In tree t6179 (rebased on master), replace the stage-1 test's own copies of
   the load sequence (see Deletes) with one `#[ignore]` test, `t6179_day324_loads_in_time`. It loads day-324 through
   `load_real` (wasm/mend_tests.rs:369) on a thread it waits on for `T6179_SECS`, and prints the whole-load seconds,
   how many stations took passing tracks, and the broken rail lines. Run it once with `T6179_SECS=600` before any
   other edit: **this is master's figure.** Also read the per-station split (passing_ops, apply_rerouted, and the
   rest, which is the two all-line checks) from one stage-1 run kept to 120 s.
   - From that split, work out what the smaller fix would leave. Take master's whole load from this run, minus the
     all-line checks. If what remains is well under a minute (her goal for this task, TASKS.md T-6179: "loads in
     well under a minute"), do the smaller fix: `ran` computed once, and the check after each station only over the
     lines on that station's pieces. Skip step 2's batch.
   - Otherwise do step 2.
   - Write the projection and the choice in notes/T-6179.md.
2. **passing.rs `lay_old_passing`:**
   - Clear every station's bit in one `apply_and_derive` (one derive; today it is 687).
   - Compute `ran` once: every rail line that passes `check_line`.
   - Gather with the new `TrackWorld::passing_batch(stations)`. For each station in id order: `passing_ops(n, true)`.
     On Ok, apply its ops with `apply_and_derive` and keep the inverse, and note the lines on its pieces before the
     cut. On Err, skip it (only the bit goes, as today). At the end, undo every inverse in reverse. It returns the
     ops, the stations taken, and each station's lines.
   - Send all gathered ops through one `apply_rerouted(Op::Batch(..), true)`. Then check every `ran` line once.
   - **On a break:** undo the edit with `apply_rerouted(inv, false)`. The suspects are the stations whose lines include
     a broken one; if the edit itself was refused, or no station matches, every station is a suspect. The rest go
     through `passing_batch` and one edit again. If that also breaks a line, its stations join the suspects.
   - Each suspect then goes through today's per-station body, kept as a private `lay_one_passing(n, &ran)`. At most
     two batch edits.
   - Rates are put back as today.
3. **sim/src/progress.rs (new):**
   - `step(&str)`, plus `step_of(&str, k, n)` for counted loops.
   - The on/off flag is held by a guard that `TrackApi::load` makes, and it is dropped on every way out, panics
     included, so an edit's reload never posts.
   - Throttle: a new step name posts at once; the same name at most once a second (`crate::clock::now_ms`).
   - wasm32: one `#[wasm_bindgen(catch)]` import of a global function, so a page or Node check that has none is
     unaffected. Native: append (step, ms) to a thread-local log the test reads. Copy clock.rs's cfg split. Add no
     crate.
4. **Calls:**
   - `TrackApi::load` (wasm/saves.rs): the guard, and a step before each conversion it runs.
   - `TrackWorld::reload_with` (world/load.rs), only when `load`: derive, old stations, old loops, passing tracks,
     settle, service.
   - `lay_old_passing`: gathering k of n, one edit for n stations, each suspect k of m.
   - `mend_cycles` (wasm/mend.rs): mending old lines k of n.
   - `lay_old_loops` (loops.rs): old loops k of n.
5. **app/src/workers/clockGround.ts:** define the global once, beside `loadStep`, as `loadStep` itself.
6. **Test helper:** `passing_on` (overtake/tests.rs) calls `passing_batch` and asserts it refused none. Its 43
   callers then exercise the gather.
7. **Docs:**
   - docs/architecture.md, watchdog paragraph (about :604): the load posts its own steps (`progress`), which count as
     alive.
   - docs/code-map.md: one line for `progress.rs`.
   - notes/T-6179.md: the two timings, and the per-part log from the new run.

**Stop rule:**
- After step 2, compare the done test's whole-load time of day-324 with master's from step 1. Both runs are in the same
  session, under the same core claim. Report it as a share of master's wait ("about 90% off, 25 of 260 s").
- The bar is her goal for this task, "loads in well under a minute" (TASKS.md T-6179). The test asserts no time: its
  thread wait is only `T6179_SECS`, so a stuck load still ends.
- If the new time is not well under a minute, or not clearly below master's, report the per-part log and stop. Don't start on another conversion here: the slow part is filed as its
  own task. If passing tracks alone are still the slow part, that is where "Clearing the bit and laying nothing" goes
  to her as an `Ask Anita:`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `lay_old_passing` | world/load.rs:88; overtake/tests.rs:519 | passing.rs |
| `passing_ops` | passing.rs:443; overtake/tests.rs:50; wasm/offset_tests.rs:2263; wasm/upgrades.rs:272 (unchanged) | passing.rs |
| `passing_on` / `set_passing` | overtake/tests.rs (15), timing/tests.rs (18), world_tests.rs (8), move_train/tests.rs (1), nudge/tests.rs (1) | overtake/tests.rs, now via `passing_batch` |
| `Op::Outer`, `Op::Laid` in one edit | reroute.rs:168 (`outer_plat_ops`), reroute.rs:630-634 (`marked`); wasm/links.rs:225 | reroute.rs |
| ids freed and claimed | net/edit.rs:160, :166, :251, :293; net/store.rs:405 `alloc_node`, :437 `release_node` | net/store.rs |
| `loadStep` message | sent: clockGround.ts:642, clock.worker.ts:279 and :325, clockSaveOpen.ts:306 and :333; type: protocolState.ts:952; read: clockClient.ts:1052, :1054 (`markAlive`), :1071 to loading.ts:348 `noteClockStep`; LoadingScreen.tsx:188 (failure text); clockClient.ts:346 (diagnostics) | clockGround.ts `loadStep` (JS), sim/src/progress.rs (Rust) |
| watchdog | LoadingScreen.tsx:163 `QUIET_MS`, :182 `lastAlive` (unchanged) | ui/LoadingScreen.tsx |
| load conversions given steps | wasm/saves.rs:129 `load`; world/load.rs:27 `reload_with` (load from :18 and saves.rs:170); wasm/mend.rs:98 `mend_cycles`; loops.rs:462 `lay_old_loops` | each its own file |

## Deletes
- `lay_old_passing`'s per-station loop as the main path. Its body survives only as `lay_one_passing`, for suspects.
- Its 687 one-station bit-clearing edits, replaced by one edit.
- The `ran` list recomputed before every station.
- `passing_on`'s own gather loop (overtake/tests.rs:47-58), which now calls `passing_batch`.
- In the stage-1 file (wasm/load_timing_tests.rs): `old_passing_in_parts`, `world_in_parts` and `load_in_parts`.
  They are hand copies of `lay_old_passing`, `TrackWorld::loaded` and `TrackApi::load`, and would drift from them. The
  progress log now gives the same split through the real code.

## What the player will see
- An older game or community save with passing tracks loads in seconds instead of hanging at "network into the track
  model". Her Asahikawa save is one.
- The stations get the same passing tracks as before.
- A line's platform at a converted station is picked once, over the finished network, so on such a save a few lines may
  stop on the other platform than one-by-one laying gave.
- Any long load (mending old lines on a big save, say) keeps its loading card while it works, and if it does fail, the
  message names the inner step ("passing tracks 120 of 687").
- No new player text: the steps are diagnostics (`i18n-ignore`), shown only inside the failure message, as today's
  steps are.
- Changelog, two items:
  - the passing-track fix with `--note "fixes unreleased T-3972"`, so the batch pass folds it away;
  - one loading `--fix` item: "A big save that takes long to load no longer stops at 3 minutes while it is still
    loading."

## Edit time
- No change to edits or previews: everything here runs only inside `TrackApi::load`. The hook is off outside it.
- At load, whole-network work drops from per station to per edit (one or two edits):
  - `check_line` over every line;
  - `Frozen::capture`;
  - rerouting each line.
- The gather is per station, but local: `passing_ops`' own trial derives, plus one apply and one undo.
- Nothing adds a whole-world scan inside a loop over stops, pairs or lines.

## Derived state
- None stored. The progress flag lives only while `load` runs, and its guard clears it.

## Production files
- trainworld/sim/src/track/passing.rs#lay_old_passing#passing_batch#lay_one_passing
- trainworld/sim/src/progress.rs#*
- trainworld/sim/src/lib.rs#progress
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/world/load.rs#reload_with
- trainworld/sim/src/track/wasm/mend.rs#mend_cycles
- trainworld/sim/src/track/loops.rs#lay_old_loops
- trainworld/sim/src/track/overtake/tests.rs#passing_on
- trainworld/sim/src/track/wasm/load_timing_tests.rs#* (from tree t6179, trimmed)
- trainworld/sim/src/track/wasm.rs#load_timing_tests (the mod line already in tree t6179)
- trainworld/app/src/workers/clockGround.ts#loadStep
- trainworld/docs/architecture.md, trainworld/docs/code-map.md, trainworld/notes/T-6179.md
- Read only: reroute.rs, impact.rs, net/store.rs, net/edit.rs, clockClient.ts, LoadingScreen.tsx.
- Overlap: no open agent tree edits these files. t5900 (the 0.4.7.2 hotfix branch) differs in clockGround.ts and the two
  docs, and is not landing.

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. `passing_on`'s 43 callers and
  `joint_station_with_uneven_layouts_refused_passing_tracks` (overtake/tests.rs:502) must pass unchanged.
- `T6179_SECS=600 venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`,
  once before the edits (master) and once after, in the same session under the same core claim.
  - After: the whole load's seconds beside master's from the same session, as a share of master's, and the per-part log
    printed. The test asserts no time limit; the stop rule above judges the figure.
  - Stations taking passing tracks: the same as master's count, or every difference listed with why.
  - No rail line broken that master's run left running.
  - The native progress log shows passing-track steps.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  (NYC and Tallinn through the changed load): no new break.
- `npm run check --prefix trainworld/app`, then `agent_cargo.py wasm`, then one game run on its own Vite. Open day-324
  from the save file. It reaches the map; note the time from pick to map.
  - The loading card's own text does not show clock steps: it renders `loadProgress`'s step (LoadingScreen.tsx:111,
    :149). So check the steps where they land instead: `loadStep` messages arriving during `TrackApi::load`, read
    through `clockStepNow()` (loading.ts:352) or the load log in a diagnostics export. For example, "passing tracks"
    and "mending old lines" steps with times a second or more apart.
- `node trainworld/checks/gates.mjs --change fix`.
- Fixtures: her saves `artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-324.save` and `-day-212.save`
  (docs/test-scenes.md "Her saves"); `load_real` (wasm/mend_tests.rs:369); the T-6098 Bastioni test
  (mend_tests.rs:505) for the `#[ignore]` and env-path shape. No invented map.
- Budget: the "Loading, memory" row. The `perf_bench` NYC run is the orchestrator's call; expect no change unless NYC
  has passing bits.

## Estimate and builder
- Stage 1 took 34.8 min (Opus). Load-conversion fixes of similar size: T-6111 about 12 min over two builder runs;
  T-6146 about 33 min over two.
- This one has two timed runs of about 5 min (master) and 1 min, two cargo builds, a WASM build and one game run.
- **About 75 min.**
- **Builder: Claude Opus**, in tree t6179. That is the handoff's pick for stage 2. Better still, resume the stage-1
  builder `t6179`, which knows the saves and the test.
- Most of this is not track geometry: the batch rules are settled here, and the rest is a WASM import, a worker hook
  and timing. Gemini Neon could also build it.

VERDICT: simplest (step 1 may pick the even smaller fix, computing `ran` once, if the measured split allows it; skipping the conversion is simpler still, but it is Anita's call)
edit time ok
derived state: none
visible: old saves with passing tracks load in seconds; a long load keeps its card and names its step
gaps: `lay_old_loops` has the same per-piece shape. Day-324 has no old loops, so it gets only the hook here. Not filed:
no save has shown it slow; the hook will name it if one does.
