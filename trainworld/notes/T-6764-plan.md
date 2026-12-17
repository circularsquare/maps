# T-6764 plan: the station hover check reads each line's check once

**Call made mid-build, 12-17 01:10 (orchestrator, answering t6764's question 1):** Follow the approved plan: run agent_cargo.py test --full, and the one native hover probe rerun it describes (agent_cargo.py test t6764_hover_probe --save <args> --ignored --nocapture; it is a cargo test that counts check_line calls, 3 vs master's 12, not a benchmark; take the probe files out again before you report). Do not run edit_bench in your tree: benchmarks are the orchestrator's, run by a builder after your report. Ask for the one NYC edit_bench in your report and I'll start it. Question: "Brief limits measuring to one NYC edit_bench, CLAUDE assigns bench to builder, approved plan requires native Asia timing probe and test --full. I would run full Rust and one NYC bench here and omit extra Asia timing unless explicitly authorized. Which runs should I do?"

**Call made mid-build, 12-17 01:27 (orchestrator, to t6764):** Review: artifacts/trainworld/gemini/t6764-review.md, VERDICT PASS. On the failing test t5540_run1_only_piece_edit_rebuilds_line, the review agrees with you: the stale-flag assertion is right and the fixture builds a state no edit or load can produce. Fix the fixture's setup so it stays consistent the way the game does (set line_broken for the line when it clears line_back, invariants_tests.rs around line 548); keep the test's expected results as they are. Then rerun agent_cargo.py test --full, run the plan's one native Asia hover probe (3 check_line calls per hover on edge 1482, probe files taken out again), and report. General rule: fix your own code and carry on; ask before changing a test's expected result, loosening or skipping a check, or changing a rule. No edit_bench in your tree: ask for it in the report.

Read-only planner, 12-16, master a8f7ccc2f. Nothing built or run. Paths are under `trainworld/sim/src/track/` unless
they say otherwise. Profile: notes/T-6764.md, table `artifacts/trainworld/scratch/t6764/steps.md` (Asia edge 1482,
lines 33, 69, 112: `check_line` 12 times per hover, 29 of 37 ms natively).

Call from the plan check (orchestrator 19, 12-16, notes/T-6764-check.md item 5): in `wasm/edits.rs` `dry`, don't call
`roll_back` per inverse inside its loop. Unsketch every inverse with `derive_kept` (one `roll_back_many(invs, &saved_flags)`),
then write `saved_flags` back and run the test-build assert once after the loop, also when `dry.undo` is empty.

## Simplest model and invariant
- **Invariant: within one edit or trial, a line's check is worked out once, by the derive that writes
  `line_broken`; everything after it in the same pass reads that flag, and a rollback puts back the flags the state
  had before instead of checking again.**
- Two facts make this exact rather than a guess:
  - `derive_with` is the only writer of `line_broken` (net/derive.rs:347; the only other writes are the push for a new
    line, store.rs:517, and `dry`'s restore, wasm/edits.rs:1266). Which lines a derive checked is known there, so it
    returns them: new `Derived::checked` (sorted), merged by `merge_derived` like `der.edges`. A reader uses the flag
    only for lines in `checked`; any other line is checked as today. So no reader trusts a flag this edit didn't write.
  - A rollback (`trial_check`, `trial_light`, `dry`) puts back the exact state before the trial (T-1649), so the flags
    saved before the forward apply are that state's checks. `dry` already saves and restores them and throws away
    what its rollback derives worked out (edits.rs:1258, 1266): the same waste, already half fixed.
- **The issue kind needs no new store.** `check()` wants the issue only for a line that fails (TramTrack, T-3889, and
  the op's own lines). A line whose fresh flag says it runs has no issue, so it is skipped; a broken one is checked
  again for its issue, which is rare on a hover and is what happens today. Storing `Option<Issue>` per line instead
  would be a second per-line store beside `line_broken` (two values to keep in step) or a type change at 189 reads in
  62 files, for no hover it would speed up.
- **Why nothing simpler works:** skipping the checks in `affected_lines` or `check()` outright drops T-5417's mend and
  stale-route rows and T-3889's carried-line refusal. A "state stamp" per line (a generation counter) would go stale
  after every later sub-derive of the same pass, so the trunk lines would be checked again anyway.
- **I4 (a preview never says yes where the click refuses):** the forward pass is shared code (`apply_rerouted_inner`,
  `check`), and the hover and the click read the same flags written by the same derives, so they still agree by
  construction. The rollback change runs after the verdict. The I4 probe in `apply_checked_inner` is untouched.
- Track rules: enforces R33 (a touched line routed again or marked broken), no wording change. **Rows added 0,
  removed 0.**

## Changes
- **net.rs `Derived`:** new field `checked: Vec<u32>`, the lines whose `line_broken` that derive wrote, sorted.
- **net/derive.rs**
  - `derive_with`: its bool `check_back_watch` becomes a three-way mode: Watch (`derive`), Over (`derive_trial`), and
    Kept (new `derive_kept`, for a rollback whose caller puts the flags back: the whole broken-flags block, including
    `back_over`, is skipped). Watch and Over push each line they check into `d.checked`.
- **net/validate.rs**
  - New `Network::line_issue_in(l, fresh)`: where `fresh` holds `l` and `line_broken[l]` is false, None; else
    `check_line(l).err()`. In test builds, the first case asserts the line really checks clean (message: line id,
    "flag stale"), calling the check through an uncounted inner so the count below stays true.
  - `check_line`: in test builds, `scans::count("check_line", 1)` (the named-step counter `stubturn_tests` and
    `changed_tests` already use; not a `Scan` variant, so `scan_tests`' budgets over `ALL` are unchanged).
- **world/reroute.rs**
  - `check`: takes `fresh: &[u32]`; both line reads (the op's lines and the carried lines' TramTrack) go through
    `line_issue_in`.
  - `merge_derived`: merges `checked` beside `edges`.
  - `apply_rerouted_inner`: passes `&der.checked` to `affected_lines` (it has `der`) and to `rederive_ops`.
- **world/impact.rs**
  - `affected_lines`: its three `check_line(l).is_err()` reads (the edited lines, the untouched-route lines, the
    Bridged candidates) read `line_issue_in(l, &der.checked).is_some()`.
  - `rederive_ops`: takes `fresh`; its two reads (Edited lines, Kept lines still off their path) the same. Nothing
    applies between `affected_lines` and it, so the flags are still the state's.
- **world/history.rs**
  - New `TrackWorld::roll_back(inv, flags: &[bool])`: applies `inv` (`apply_host_edit`), takes the touch, derives it
    with `derive_kept`, then writes `flags` back over `line_broken` (zip, as `dry` does). In test builds, after
    writing, it asserts each live line on the rolled-back edges and each line the inverse set reads the same as a
    fresh, uncounted check.
  - `trial_check` and `trial_light`: save `line_broken` before `dry_apply` / `apply_checked_inner`, and roll back with
    `roll_back` instead of `unsketch` / `apply_and_derive_trial`.
  - `apply_checked_core`: passes `&der.checked` to the first `check` and `&der2.checked` to the `before` check after
    its own rollback (that rollback derives, so its flags are fresh for what it checked; anything else is checked).
  - `sketch`, `sketch_spread`: pass `&der.checked` to `check`.
  - `dry_apply`'s doc: the caller rolls back with `roll_back` and the flags it saved.
- **wasm/edits.rs `dry`:** the final loop calls `roll_back(inv, &saved_flags)`; its separate restore line goes.
  `step`'s take-back inside a dry run (edits.rs:1197) keeps `unsketch`: later dry commits read the flags.

## Readers, from a search (one owner each)
- **`line_broken`** (owner: `Network::derive_with`; `roll_back` writes back a saved copy). New readers: `line_issue_in`
  (validate.rs, new). Writers today: net/derive.rs:347, net/store.rs:517, wasm/edits.rs:1258/1266 (save/restore,
  folds into `roll_back`). Production readers left as they are: bin/lanes_parity.rs:208, invariants.rs:172,
  net/validate.rs:172, :201, service/build.rs:455, wasm/crossovers.rs:1588, :2144, wasm/lines.rs:907, wasm/links.rs:674,
  wasm/mend.rs:101, :165, :191, :286, :296, :338, wasm/onetrack.rs:176, wasm/order_table.rs:463, wasm/platforms.rs:1008,
  wasm/polylines.rs:280, :432, wasm/saves.rs:223, wasm/service.rs:911, wasm/snapshot.rs:290, :348, :859,
  wasm/turns.rs:196, world/impact.rs:41, :298, :400, world/load.rs:736, :782.
- **`Derived::checked`** (owner: `derive_with`; merged only in `merge_derived`, world/reroute.rs:739). Merge sites:
  world/history.rs:593, world/ops.rs:328, :391, world/reroute.rs:112, :123, :135, :153, :169, :182, :192, :202, :648,
  :690. Readers: `check` (reroute.rs:358), `affected_lines` (impact.rs:205), `rederive_ops` (impact.rs:305).
  Default-built `Derived` (empty `checked`) means "check everything", the safe side.
- **`check` callers** (owner of the line reads: `line_issue_in`): world/history.rs:449, :488, :1196, :1205.
- **`check_line` callers in the edit pass** moving to `line_issue_in`: world/reroute.rs:380, :389;
  world/impact.rs:246, :256, :286, :309, :349.
- **Rollbacks moving to `roll_back`:** world/history.rs:317 (`trial_light`; callers history.rs:288, wasm/draw.rs:542,
  wasm/rebuild.rs:1200, :1612, :1893, wasm/stations.rs:376), :363 (`trial_check`; callers wasm/crossovers.rs:1553,
  wasm/stations.rs:366), wasm/edits.rs:1263 (`dry`; callers wasm/lines.rs:380, wasm/links.rs:672, wasm/oneway.rs:80,
  :238, wasm/platforms.rs:1119).
- **`derive_with` callers:** net/derive.rs:67, :73 only.
- **Other `check_line` callers that repeat, left alone:** the load-time repairs (wasm/mend.rs:127, :191, :222-223,
  :271; wasm/saves.rs:122-128, :210; world/load.rs:320, :356; loops.rs:513, :530; passing.rs:259-333) run once per
  load, not per hover or click. net/validate.rs:172, :201 already read the flag first and are not on the hover path
  (`check` passes no lines to `validate`). wasm/snapshot.rs:355 is only asked for broken lines
  (app/src/workers/stateRowsParts.ts:285). wasm/turns.rs:196 is test-only.

## Deletes
- wasm/edits.rs `dry`: the separate `line_broken` restore after the unsketch loop (folded into `roll_back`).
- `derive_with`'s bool parameter (replaced by the mode).
- `trial_check`'s `unsketch` and `trial_light`'s `apply_and_derive_trial` rollback calls.

## What the player will see
The station tool's hover answers faster over busy track: on her Asia save about 60% off the hover check (about 22 of
37 ms natively; the page's WASM figure is larger). Placing a station there also does 6 of its 9 line checks fewer
(about 14 ms natively). Nothing else changes: the same answers, refusals and reasons. One changelog item, area edit
speed (the closest area), draft: "The station preview over busy track shows up faster on big saves." No new player
text.

## Not asked for
Nothing.

## Edit time
- No new whole-world scan. Per hover it removes 9 of 12 `check_line` calls on the Asia trunk and the rollback's
  `back_over` scan. `roll_back` clones `line_broken` (one byte per line) per trial, as `dry` already does.
- The test-only asserts redo exactly the checks the change removes, so the Rust suite runs about as long as before.

## Derived state
`line_broken` stays the one derived store, owner `derive_with`. New: `roll_back` writes a copy saved before the trial
(as `dry` does now), proven equal to fresh checks by its test-build assert. `Derived::checked` lives for one edit only.

## Production files
- trainworld/sim/src/track/net.rs#Derived
- trainworld/sim/src/track/net/derive.rs#derive#derive_trial#derive_kept#derive_with
- trainworld/sim/src/track/net/validate.rs#check_line#line_issue_in
- trainworld/sim/src/track/world/reroute.rs#check#merge_derived#apply_rerouted_inner
- trainworld/sim/src/track/world/impact.rs#affected_lines#rederive_ops
- trainworld/sim/src/track/world/history.rs#trial_light#dry_apply#trial_check#roll_back#apply_checked_core#sketch#sketch_spread
- trainworld/sim/src/track/wasm/edits.rs#dry
- trainworld/sim/src/track/wasm/tests/station_tests.rs#a_station_hover_checks_each_line_once
- trainworld/notes/T-6764.md (the result, under "Result")

## Done command, tests, stop rule
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (budget row "Trip figures, sim").
- **New test** `a_station_hover_checks_each_line_once` (wasm/tests/station_tests.rs; fixture `scenes::double_line()`,
  reached as `crate::track::wasm::test_util::scenes`, as polylines_tests.rs does): hover `preview_station_pick` on a
  piece line L runs over, between West and Mid. It must show: the `check_line` count for the hover (`take_steps`) is
  the number of rail lines on that piece (1); every line's `line_broken` after the hover equals before; the click
  (`add_station_as`, same arguments) gives the same verdict and issue kinds. This is the profile's own claim (once per
  line per hover), so a higher count is an extra caller to name in the report, not a number to raise.
- **Stop rules:**
  - A test-build assert in `line_issue_in` or `roll_back` firing means a derive left a flag stale. Stop and report
    the test, the line, the flag and the fresh check; don't loosen or skip it (the fault is the derive's line set).
  - Any I4 break the suite reports: stop and report.
- **One native rerun of the probe** (in the worker's tree, all of it taken out again before the report):
  - Copy `artifacts/trainworld/scratch/t6764/ph.rs` to `trainworld/sim/src/track/ph.rs` with `pub mod ph;` in
    track/mod.rs, and `hoverprobe_tests.rs` to `trainworld/sim/src/track/wasm/hoverprobe_tests.rs` with
    `#[cfg(test)] mod hoverprobe_tests;` in wasm.rs.
  - In the probe's `hover`, print the `check_line` count per hover from `crate::track::scans::take_steps()`.
  - For the timing, skip the test-build checks while `ph::quiet()` is on, as the profiler did: derive's
    `#[cfg(test)]` block and the two new asserts.
  - `--save` must be in the tree or its scratch folder: if the tree is not `t6764`, copy `asia.args` to the tree's
    scratch folder and point its last field (the tsv) there; the `.net` path may stay.
  - Run: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6764_hover_probe --save <args> --ignored --nocapture`.
  - It must show 3 `check_line` calls per hover on Asia edge 1482 (master 12, from the profile; the count is
    exact, unlike the time). Report the median ms beside the profile's 37.24 (a different run on a busy machine, so a
    sanity check only).
- `node trainworld/checks/gates.mjs --change refactor`.

## Estimate and builder
- About 90 lines over 7 files plus one test and one probe run. Similar edit-speed sim landings by Astra: T-6702
  22.5 min, T-6760 26.2 min, T-6703 28.9 min (notes/agent-tokens.jsonl). With the full suite and the probe's native
  build: **35-45 min**, one landing.
- **Builder: Astra.** All files are under sim/src/track, which docs/orchestrator.md (line 30) gives to Astra; Neon if
  Astra is out. (The brief said Neon for sim/; that rule covers the rest of sim/.)
- Overlap: T-6763 (b6763) is app-only. Check open trees for history.rs, reroute.rs, impact.rs, derive.rs at launch.

VERDICT: simplest
edit time ok
derived state: line_broken as now, plus a saved copy written back on rollback (as dry does)
visible: the station hover and click answer faster over busy track; one changelog item
