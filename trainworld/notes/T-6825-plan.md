# T-6825 plan: an open line ends where its trains turn back

**Call made mid-build, 12-17 12:23 (orchestrator, to t6825):** Fixture staged: C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6825/fetched/trainsworld-berlin-day-48-1.save (her Downloads 'trainsworld-berlin-day-48 (1).save', copied by the orchestrator). Load it from there as t6551_her_berlin_save_node1 does, mark the test ignored like that one, confirm the cause (step 1), then build the plan, run agent_cargo.py test --full plus the ignored test by name, and report. On failing tests: fix your own code and carry on; ask before changing an expected result beyond the plan's t5199 change, loosening a check, or changing a rule.

**Call made mid-build, 12-17 12:50 (orchestrator, answering t6825's question 1):** Yes, adjust the setup that way. Her rule is: the clicked platform is exact, and trains turn wherever the track lets them. On a double whose tracks are each one way, a train can't run past and come back on the same track, so offering a crossover there stays right; on two-way track (as in Berlin) the run-past end is taken. So: the success case uses two-way tracks, and keep a one-way case asserting the crossover offer as today. Name both in your report. No routing rule change. Question: "T-6825: Berlin replay confirmed cause and now passes. t5199 bare end expects success but gets LinePath in Pick platforms. Tracing shows route_on_track returns no cycle for every candidate BEFORE on_track_ok. edge builds a directional double with each track one way, unlike the two-way track in Berlin. I recommend setting the test tracks two way for the bare-end success case while preserving the original directional crossover half and checks, keeping the one-way rule intact. OK to adjust that setup, or do you want a different routing rule or stop?"

**Call made mid-build, 12-17 13:01 (orchestrator, to t6825):** Review findings: artifacts/trainworld/gemini/t6825-review.md (Neon, FIX - 1). Mid-build call, settled by orchestrator 11: accepted. end_past_turn must not treat a run's last stop as an interior next stop: on a 2-stop run (next == the run's last stop) it does not apply, so bare ends and tail crossovers on 2-stop runs are taken as before. That is no new refusal (goal Track 4/9). Add a test for a 2-stop line ending at a bare end and one with a tail crossover, run agent_cargo.py check, the full suite and the ignored Berlin test, and report Fate: done if all pass. Same failing-test rule as before.

**Her call, 12-17 (a-2026-12-17-30):** take the new end. The platform she clicks is exact: trains pull into that
platform and stop there. Where they turn (a crossover before it, or running past to a track end and back) is the
game's choice. Her words: "'clicking the westbound platform' does literally mean that exact platform. i dont want to
relax that ... trains pull in to that platform and stop ... they shoudl be able to turn wherever."

Written 12-17 against master 0a7bec493, read-only. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Nothing here was run; step 1 of the build confirms the cause before any code changes.

## What actually happened at 428 s (read from the code)
- `plan_click` made two candidates for her click on Paul-Lincke-Ufer westbound, north track (platform 0):
  - **extend the end** (`end_exts`): run 0 F, G, H, U, PLU; run 1 starts at PLU.
  - **insert into run 1** (`run_inserts(1)`): run 1 U (copy), PLU, H, G, F.
  - Both are the same trains: past PLU eastbound on the north track, turn at the bare track end just beyond (edge 300 to
    node 323), back into PLU westbound on the same track.
- On a tie the extend wins already: `beats_choice` prefers a candidate "appended after the last stop" (D4's "Ties go
  after the last stop"). It lost because it was **refused**, not outpriced:
  - `on_track_ok` calls `runs_turn_back_past_end`, which refuses a run that **ends** at a station new to the line, passes
    it and comes back on the same track (t5195, T-5416; it keeps t5199 part 1's "offer a crossover" result).
  - The insert puts the same bounce in the middle of run 1, whose last stop (F) is old, so that guard never looks at it.
- So the guard is dodged by storing its route under the other label, and the label it leaves says the line ends at
  Urbanstrasse. Fixing `open_end` alone would hide the A at U without putting it at PLU (diagnosis, agreed).

## Simplest model and invariant
- **Invariant (I-end): a run that starts at a line's end never turns back past its next stop to reach it.**
  - Precisely: on an open line, in a run whose first stop is a shared end (`departing`), the first hop does not pass
    the next stop's station (or start at it) before its first reversal and then come back to stop there.
  - Plain: the stop just after an end's turn is the end. No stop of the way back lies past the turn.
- **One owner: `on_track_ok`**, the gate every stop edit's routed runs already pass before they are stored (commit,
  slot pricing, loop offers, and the crossover planner's `build_pending_line`). It is applied to next stops new to the
  line, like the guard's "fresh" test, so lines saved with the old shape stay editable.
- **The guard goes; I-end takes its place.** The guard is a divergence with no row: R27 lets a train turn at a track
  end, and players already get this bounce through the dodge. With I-end in the gate the insert candidate is refused
  and the extend is the only one left: her click stores the end at PLU **by construction**, not by a tie.
- The A then sits at PLU by itself: `open_end` reads run 0's last stop. Numbering starts at PLU.

## Fix from the plan check (notes/T-6825-check.md, Neon, PASS WITH FIXES)
- `end_past_turn`'s "new to the line" exemption is by station (like the guard's `fresh` test), which contradicts "Ready
  for T-6826" below: the end's own station is already on the line, so a station test skips it. Exempt instead only a
  next stop the old run already had at the same (node, side). Saved lines stay editable, and a new arrival at a station
  already on the line, T-6826's case included, is caught.

## Why nothing simpler works
- **Diagnosis's re-split after routing (next to `resplit_routed`):** `resplit` skips exact lines outright, so it is new
  code. It would have to move path entries between `d.path` and the stored return, keep pins and re-share ends, on
  every routing, pricing included. It repairs after the fact, and it would hand the guard the very shape the guard
  refuses, so the guard question comes up anyway. The only extra it gives is fixing saved lines (Not asked for, 1).
- **Drop the guard alone:** the extend then wins only on D4's tie order. Any price difference between the two labels,
  or a "+ after" on the way back's first row, still stores the old shape.
- **Keep the guard and add I-end:** both candidates are refused, and her click becomes a crossover offer or a "no
  room" refusal, where today it is taken. That is the fallback if she says no (Her yes needed first).
- **Diagnosis's "removes the carry-on end on open lines":** it doesn't. The right shape is itself a carry-on end
  (trains reach PLU westbound after the turn and leave westbound), which R95 already covers. So `open_end`, end twins
  and numbering stay as they are.

## Rows
- Added 0, removed 0. I-end is the only sane reading of R100 ("every run stands for the line's turnaround at its
  end") with R22; the guard it replaces had no row.
- R100's Code cell adds `wasm/platforms.rs` `on_track_ok`; its Check cell adds the new test (the gate requires every
  new test named; R22's cell is full at five). Rule text unchanged.
- Goals: no goal made less true. No goal's list covers stop edits. T6 holds: no pick changes, a refused edit stores nothing.

## Her yes needed first (changes a test's expected result)
- t5199 part 1 (plats_tests.rs, in R67's Check cell) asserts that on a double with a bare end past C and no crossover,
  clicking C's opposite platform is refused or offers a crossover. With the guard gone it is taken: the line ends at C
  on the clicked side, trains running past C to the track end and back.
- Ask Anita: "A click on a new end station's other-way platform, on the track trains arrive on, with a track end just
  past it: take it (trains run past to the track end and come back in, as her A line did at Paul-Lincke-Ufer), or keep
  offering a crossover / refusing as now?" Recommended: take it.
- If no: build the fallback (keep the guard, add I-end beside it). Her 428 s click then offers a crossover or is refused.

## Changes
1. **Confirm the cause first (stop rule).** In the new test, on master's code, replay the click and show the extend
   candidate is the one `runs_turn_back_past_end` refuses and the insert is the one stored. If not, stop and report:
   this plan's model assumes it.
2. **wasm/platforms.rs**
   - New `end_past_turn(net, id, d)`: true when, for either run that starts at a shared end, the next stop is new to
     the line and the first hop passes its station (or starts at it) before its first reversal. Hop bounds come from
     `serve_walk` (stand_list and `cycle_vias`, as `settle_auto` builds them), reversals from `path_reversals`.
   - `on_track_ok` calls it in place of `runs_turn_back_past_end`; make `on_track_ok` `pub(super)`.
   - Delete `turns_back_past_end` and `runs_turn_back_past_end`.
3. **wasm/crossovers.rs `build_pending_line`:** one `on_track_ok` call replaces its own `new_dup_refused` and guard
   checks (a hand-kept copy of `on_track_ok` today).
4. **Tests**
   - t5199 part 1: the no-crossover click is taken, C is run 0's end on the clicked side and run 1 starts there, and no
     stop of run 1 lies past the turn. The crossover half and part 2 keep their asserts. Only after her yes.
   - New `t6825_her_berlin_end_at_turn` (mend_tests.rs, ignored like t6551): load her save, take line "Line 11" (loaded
     id 10 in the diagnosis scratch), remove run 1's PLU stop and its Urbanstrasse westbound stop (the line as it was
     at 428 s), click PLU side 1 platform 0. Must show: run 0 ends at PLU side 1 platform 0, run 1 starts at its copy,
     Urbanstrasse has no A button, and any A is at PLU.
   - Any other test whose expected result moves: stop and report it with what it expected and got.

## Readers, from a search
- **`runs_turn_back_past_end`:** wasm/platforms.rs:608 (`on_track_ok`), wasm/crossovers.rs:1959 (`build_pending_line`).
  After: none; `end_past_turn` has one reader, `on_track_ok`.
- **`turns_back_past_end`:** wasm/platforms.rs:936 only.
- **`on_track_ok`** (owner of I-end): platforms.rs:672 (`route_existing`), :832 (`price_slots`), :1070 (`commit_order`);
  plus `build_pending_line` after the change.
- **`route_existing`:** wasm/route_search.rs:68, :136 (loop offers): they gain I-end too, keeping R36's preview parity.
- **`new_dup_refused`:** crossovers.rs:1574 (`run_line_turnbacks_core`, unchanged), :1956 (folds into `on_track_ok`),
  platforms.rs:608, :867 (unchanged).
- **Read, not changed:** `departing` runs.rs:240 (readers runs.rs:251, :304, :332, :344, :443, :820); `serve_walk`
  runs.rs:144 (readers net/cycle.rs:407, :1310, net/validate.rs:755, :821, runs.rs:851, service/build.rs:95);
  `path_reversals` net/validate.rs:651; `open_end` platforms.rs:145, which reads `made(d)` and needs no change.
- **Known gap, same as today's guard:** `commit_order` hands a candidate that doesn't route on existing track to
  `run_line_turnbacks_kind` unfiltered (platforms.rs:1072), and `lay_line` routes it with new crossovers. A candidate
  only gets there after `price_slots` picked it, where the extend still wins ties. Not widened, not built.

## Deletes
- wasm/platforms.rs `turns_back_past_end`, `runs_turn_back_past_end` (replaced by `end_past_turn`, about the same size).
- wasm/crossovers.rs `build_pending_line`'s separate dup and guard checks (one `on_track_ok` call).
- t5199 part 1's "refused without a tail crossover" asserts (rewritten, after her yes).

## What the player will see
Clicking the other-way platform of a new end station, on the track the trains come in on, with a track end just past
it, makes that station the line's end: trains run past it to the track end and come back in, and the A and the first
number sit there. Her Berlin click at Paul-Lincke-Ufer would now put the A at Paul-Lincke-Ufer, not Urbanstrasse. On a
plain double with no crossover past the station, that click is now taken instead of offering a crossover. A rare
"+ after" on the first row of the way back, for a station past the end, is now refused (Not asked for, 2). Her
day-48 save keeps line 11's old shape until that end is clicked again. No new player text; one changelog fix item.

## Not asked for (out of the build until she says yes)
1. Should a saved line that already has a stop past its end's turn (her day-48 Berlin line 11) fix itself on load,
   rather than waiting for her to click that end again?
2. Should "+ after" on the first row of the way back, for a station past the line's end, extend the line to that
   station instead of being refused?

## Ready for T-6826
`end_past_turn` counts a next stop at the end's own station after a turn. Today `no_adj` keeps that from happening,
so it changes nothing now. Once T-6826 lets a cross-direction click at an end add an arrival after a turn, the new
arrival becomes the end (the extend shape), not a run-1 copy, so T-6826 can drop `move_target` branch (b) without
deciding again where the end goes.

## Edit time and derived state
- **Edit time ok.** Per candidate already routed: one `serve_walk` and one reversal scan over each run's path,
  linear in the path. No whole-world scan, no loop over lines or pairs, no cache skipped, no whole-save work per edit
  or preview. It replaces the guard's own path scan.
- **Derived state: none.** Nothing new is stored; the gate decides what gets stored.

## Production files
- trainworld/sim/src/track/wasm/platforms.rs#on_track_ok#end_past_turn#turns_back_past_end#runs_turn_back_past_end
- trainworld/sim/src/track/wasm/crossovers.rs#build_pending_line
- trainworld/sim/src/track/wasm/plats_tests.rs#t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks
- trainworld/sim/src/track/wasm/mend_tests.rs#t6825_her_berlin_end_at_turn
- trainworld/docs/track-rules.md (R100 Code and Check cells only)

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6825_her_berlin_end_at_turn -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- **Fixture:** copy `C:\Users\anita\Downloads\trainsworld-berlin-day-48 (1).save` to
  `artifacts/trainworld/scratch/t6825/trainsworld-berlin-day-48.save`; load it as `t6551_her_berlin_save_node1` does
  (`save_net`, `convert_save_frame`, `set_load_level`, `load`), with a `T6825_SAVE` env override. Scene test: t5199
  part 1's own double (`crate::track::tests` `world`, `edge`, `station`).
- **Budget:** "Trip figures, sim" without `--full`: only new clicks store differently, so no existing line moves and
  the NYC figure diff can be skipped. No WASM build, no game run; held-saves not needed (load path untouched).

## Estimate and builder
- Similar finished exact-stop and her-save track fixes on Astra: T-6543 22.7 min, T-6551 29.0, T-6669 32.1
  (agent-tokens.jsonl). About 40 lines changed, most of it tests.
- **30-40 min, one landing, Astra.** The t5199 question is asked before launch so the builder doesn't stop on it.

VERDICT: simplest
