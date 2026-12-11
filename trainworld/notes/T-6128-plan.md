# T-6128 plan: a line whose route misses one of its set stops is broken, never running past it

Written 12-11 against master 72b715211 (T-6111 309587ced, T-6122 3cc2ec69f landed). Paths are under
`trainworld/sim/src/track/`. Read-only planning: nothing was run. Starts from notes/T-6128.md "Diagnosis", checked
against the code below; two of its proposals don't hold (see "The diagnosis, checked").

## Simplest model and invariant
- **Invariant (R18/R24 with the "What the player set stays" paragraph of docs/track-rules.md):** a line counts as
  running only while every set stop stands where its route stands. `line_broken` has one writer,
  `derive.rs` (`line_broken = check_line(l).is_err()`), so the rule goes there, in `check_line`, and nowhere else.
- Today `check_line` checks a set stop's platform still exists (`pinned_open`) but not that the path arrives at it;
  only the dev check `line_breaks` (I2) does. So any writer that lays a path past a set stop leaves the line
  "running" off its own stop, and the test-only `Drop for TrackWorld` panics. Today's case is line 7 ("Line 4") of
  tallinn-repro.save after T-6111's load-time link drop; the next writer would do the same.
- **Set stops only.** Auto stops are rewritten by `settle_auto` after routing and can be stale between a derive and
  the settle (the first derive of a load runs before `settle_lines`); gating on them would break lines that settle
  fine. Set stops are never rewritten (blank fields fill once and pass the check while blank), so the gate can't flicker.
  "Set" is `runs::end_pin(runs, r, k) == Pinned` (a shared end's departing copy reads its arriving copy's pin).
- **Why nothing simpler works.** Gating the writers one by one (the diagnosis's step 2: mend's keep test and
  `settle_lines`' fallback) leaves every other writer (`reroute_against_ways`, `write_cycle_runs` after it, the load
  fill loop, `keep_backs`, edits) able to do it again. Re-deriving sides from the final path (step 1) needs a second
  load pass and goes against R48.

## The diagnosis, checked
- [V] The panic is very likely the Drop check: `invariants_tests.rs` `Drop for TrackWorld` asserts `line_breaks` empty.
  The log has no panic text because the tree was removed (bl6122/run.sh). Step 1 confirms it.
- [V] **Step (1) doesn't work as written.** `TrackApi::load` (wasm/saves.rs) builds `TrackWorld::loaded` first. Its
  `reload_with` runs `migrate_runs` and then `settle_lines`, and `settle_auto` (exact lines) fills blank set fields
  from the path of that moment. That is the pre-drop path: `drop_cross_pairs` runs after `TrackWorld::loaded`. The blanks
  come back as side 0 before the drop. R48 also counts where an exact line first ran as set, and T-5533 already
  re-derives old exact lines only inside the lenient window.
- [V] **Step (2) alone doesn't stop the line.** `line_broken` is only `check_line`, and `check_line` doesn't check
  sides. So a refused writer helps only if the old path is dead, and the next writer can still lay one past the stop.
- [I] Which writer lays line 7's side-1 path is unknown (the router honours pins through `Pass::stops`). A second
  reading fits too: node 306 had the opposite break on the day-77 save (T-5531). T-6111's `auto_rank` re-ranks ports
  at unconverted 3+-port nodes, so the same path entry may now read side 1 there (`arrive_side`) without any writer.
  The gate would wrongly break the line in that case, so step 1 tells the two apart.

## Step 1: confirm (stop rules)
Temporary `eprintln!` in wasm/saves.rs `load` (removed before step 2, not landed), for line 7 when
`T6128_DUMP` is set. Print each stop's node, side, place and pin, `line_exact`, the first and last entries
(piece, key, dir) of path and back, `arrive_side` of the back's last entry, `check_line` and `line_broken`. Print
at four points: after `TrackWorld::loaded`, after `drop_cross_pairs` and its derive, after `mend_old_cycles`, and at
the end of `load`. Also print whether 7 is in `link_broken`, `mend.mended` and `mend.stopped_links`.
1. On the worker's tree (master): `agent_cargo.py test t5414_option_a_real_saves -- --ignored --nocapture`, then read
   `sim/target/agent-test.log`. **If the panic is not "invariant break on drop" naming I2 on Tallinn line 7 at node
   306, stop and report the panic text.**
2. Two trees: `agent-tree.mjs new t6128-pre 0ee54403e` (the parent of 309587ced; 6dd4e9468 also lacks T-6110) and
   `agent-tree.mjs new t6128-at 309587ced`. Run the same test in each (`agent_cargo.py --tree <name>`), then
   `agent-tree.mjs remove` both. **If it doesn't pass at 0ee54403e and fail the same way at 309587ced, stop and
   report both results.**
3. Read the dump. **Stop and report the dump if the back's last entry (piece, key, dir) is the same at all four
   points and only `arrive_side` changed after the drop.** That is a relabelling (stored sides need remapping when ports
   re-rank, as `TrackRemap::stop_place` does), not this plan. Otherwise it shows a writer laying a new path while
   the stop stays Pinned side 0. Name the point where the path changed in the report.
4. Baseline on the worker's tree for the comparison below: `agent_cargo.py test t5531_real_saves_hold_invariants --
   --ignored --nocapture` (NYC and Tallinn day 77, "N running").

## Changes
- **invariants.rs**
  - `stop_gaps` and `stop_gap` take a "set only" switch. When it is on, a miss by a stop that isn't set doesn't
    count: the scan goes on from the same entry. Run 0's first stop counts by `end_pin`.
  - New `Network::set_stops_off(runs, paths, balloon)`: `dead_step` none and some set stop off its path. It is
    `pub(crate)` for validate.rs. `runs_off_path` and `line_breaks` keep the full check (switch off).
  - `stops_off_path` drops its `invariant_line` test (which reads `line_broken`) for line_ok, rail, non-empty path.
    Without that, `migrate_runs`' T-5533 re-derive would never see an old exact line the gate now breaks.
- **net/validate.rs**
  - `pinned_open` becomes `set_stops_hold`. Its doc: every set stop still has its platform and the path stands at it.
    It adds `!set_stops_off(line_runs, [line_path, back_path], line_balloon)`, run only when `runs::any_pinned`.
  - `check_line` calls it and keeps `Issue::LinePath` (the reason players already see for a gone set platform).
- **invariants_tests.rs `i2_catches_a_stop_where_no_train_stands`**
  - Its second part (a set side the train doesn't arrive on) now shows `check_line` Err(LinePath),
    `line_broken`, and `line_breaks` empty.
  - Its first part (swapped stops) moves to `scene_line(2, false)`, Auto stops, and still shows I2. If that shape
    doesn't keep the line running in 2 tries, assert it broken instead and say so.
- **wasm/balloon_tests.rs** (the First-pinned-on-leaving-side part): `stops_off_path` still true; the line is now
  broken (LinePath) and `line_breaks` empty, in place of the I2 assert.
- **docs/track-rules.md**: one row after R48, with the next free R number. Rule: "A line whose route doesn't stand at
  one of its set stops shows as broken." Kind rule; code `net/validate.rs` `set_stops_hold`, `invariants.rs`
  `set_stops_off`; check: the test above and `t5414_option_a_real_saves`.

## Readers, from a search
- **`check_line` (owner of `line_broken`):** net/derive.rs:299 (the write). Decisions: wasm/mend.rs:67, :70, :84,
  :125, :127; wasm/saves.rs:176, :180, :188; world/impact.rs:210, :220, :243, :268, :308; world/reroute.rs:355, :364;
  world/load.rs:202, :238; loops.rs:471, :488; passing.rs:442, :445; net/validate.rs:49, :79; wasm/snapshot.rs:334;
  bin/lanes_parity.rs:354. All want "the line runs", so each gains the gate unchanged. impact.rs:210/:220 make an
  edited line with a missed set stop `Why::Broken` and reroute it honouring pins (R33), which exact lines
  never got from `reroutes_off_path` (impact.rs:85).
- **`stops_off_path`:** save/migrate_runs.rs:186 (needs the redefinition); world/load.rs:178 (behind :163's
  `invariant_line`, unchanged); tests: balloon_tests.rs:459, :465, mend_tests.rs:108, :114, impact_tests.rs:752 (all
  keep their meaning).
- **`invariant_line`:** invariants.rs:156 (redefined away), :179; wasm/invariants.rs:42; world/impact.rs:85;
  world/load.rs:163; tests/scenes.rs:75.
- **`pinned_open`:** net/validate.rs:316 only.
- **`stop_gaps`:** invariants.rs:162, :198.

## Deletes
- `pinned_open` (folded into `set_stops_hold`).
- The temporary dump in wasm/saves.rs.
- `stops_off_path`'s `invariant_line` test.

## What the player will see
A line whose route no longer reaches a platform the player set, or that an exact line first ran at, shows as broken
with the existing "No track joins these stations in this order." instead of running trains past that platform. On her
level-68 Tallinn save, Line 4 either still runs at the platform it had (if the mend can lay a crossover that reaches
it) or stops, listed in T-6111's notice of lines left with no crossover. NYC and the day-77 Tallinn save don't change.
No new strings. One changelog fix item, e.g. "A line that can't reach a platform you set shows as broken, instead of
running past it." (`--fix`, the lines area).

## Edit time and derived state
- **Edit time ok.** For lines with a set stop, `check_line` gains one pass over the path and stops, the same order as
  `check_run`'s `match_run`, and one `back_path` copy. No whole-world scan, no loop over lines or stops, no cache
  skipped.
- **Derived state: none new.** `line_broken` stays derived from `check_line` in one place.

## Production files
- `trainworld/sim/src/track/invariants.rs#stop_gaps#stop_gap#set_stops_off#stops_off_path`
- `trainworld/sim/src/track/net/validate.rs#check_line#pinned_open#set_stops_hold`
- `trainworld/sim/src/track/invariants_tests.rs#i2_catches_a_stop_where_no_train_stands`
- `trainworld/sim/src/track/wasm/balloon_tests.rs` (the First-pinned test whose asserts are at :459-467)
- `trainworld/docs/track-rules.md`
- Temporary, not landed: `trainworld/sim/src/track/wasm/saves.rs#load` (the dump).

## Done command, tests, budget
- Step 1 as above. Then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`. It changes which lines
  run, so the full suite runs. **Only the two tests named above may change. Any other failure: stop at the first and
  report it** (test, expected, got, which side you think is right).
- `agent_cargo.py test t5414_option_a_real_saves -- --ignored --nocapture` passes; report line 7's end state.
- `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` passes, with NYC's and Tallinn's
  "N running" equal to step 1.4's figures from the same run. **If either count drops, stop and report the lines.**
- `agent_cargo.py test t5533_migrate_runs_exact_off_path` passes (the redefinition).
- `node trainworld/checks/gates.mjs --change fix`.
- Fixtures: `scene_line(2, false/true)` (invariants_tests.rs), the balloon scene already in balloon_tests.rs, the two
  real saves. No new fixture.
- Budget row "Trip figures, sim" (full suite). The orchestrator's NYC figure diff should show no change.

## Overlap
- **t6080** (open; T-6080 landing B and T-6108 L2) shares no file with this plan. It does change net/derive.rs (beside
  the `line_broken` write), net/conns.rs (load-time port derivation, T-6111's area) and world/reroute.rs (a
  `check_line` reader). It may change what line 7 does at load, so **launch T-6128 after t6080 lands**, so the
  step-1 dump reads the master it lands on.
- t5900: no overlap found.

## Estimate and builder
- Similar landings: t6094 (+68/-33) took about 30 min from launch to landing, and t6122 (+96/-100) about 67 min
  (launches.jsonl, landings.jsonl).
- Step 1 is about 25 min: three test runs, two of them in fresh trees. The change is about 40 lines plus two test
  rewrites and a doc row, about 20 min. The full suite and the real-save runs take about 20 min.
- **About 65-75 min**, or **about 25** if a step-1 stop rule fires. **Gemini Neon** (track work). If the worker's
  rules refuse `agent-tree.mjs new <name> <commit>`, it stops and asks.

VERDICT: simplest
edit time ok
derived state: none
visible: a line that misses a set stop shows broken (existing reason text); Tallinn Line 4 on her old save either keeps its platform or stops with T-6111's notice
gaps: the writer of line 7's side-1 path is unknown until step 1, and a relabelling reading (no writer) stops the plan there
