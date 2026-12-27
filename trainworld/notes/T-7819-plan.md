# T-7819 plan: a longer platform takes the free side before it moves a crossover

**Call made mid-build, 12-27 (orchestrator, to t7819):** in the first try, a shift that would put a built station's middle on an unbuilt piece doesn't count as room; it falls through to moving the crossover, so a running line keeps running. t6522 stays unchanged.

**Call made mid-build, 12-27 10:35 (orchestrator, to t7819):** The review of T-7819 (artifacts/trainworld/review/t7819-T-7819-code-written-20261227103226037196-opus.md, read it): the core matches the plan; two cases to fix, both by making the first try stricter so that it falls through to today's path. FIX 1: in the first try a stop that is a crossover needs spread_need[side] like any other junction (a crossover can hide a branch at the same joint or just behind it, and an island is then refused where today it is accepted). If that room isn't met, fall through. Add to the table test a row for an island with the branch at the crossover's joint, and one with it just behind the crossover: accepted, same result as on master. FIX 2: extends_loop answers false on a passing loop that a BUILT crossover cuts, so the station slides toward the turnout and the loop no longer grows. Judge the loop as if its crossovers were not there, so the answer is the same before and after clearing; prefer a change inside extends_loop over a second special case. Run row 7c with the crossover built as well (the review's figures: loop 1800 to 2240, 120 m station at 2020, crossover 2100 to 2180, lengthened to 280 m): the loop grows both ways as on master. General rule for both: whatever works today still works, with the same result, unless the free side has the whole wanted room. If a fix grows past about 25 lines, stop and report instead. Then run what is left: full suite plain and --next, gates, changelog item, edit-work typical then big, the play.mjs run. A second short review follows, so report 'Code written' again when the two fixes and the table test pass, before the long runs finish if you like.

**Call made mid-build, 12-27 10:50 (orchestrator, to t7819):** The second look (newest artifacts/trainworld/review/t7819-*-opus.md, read it): both fixes do their job but also change answers outside the first try. The one rule for all of it: only the new first try is stricter; every other path gives master's answer to the bit. 1. The spread room for crossover stops applies only in the first try's own call of compute (shift.rs about line 353), by its own argument, not by !xos_go: with automatic crossovers off that is also the ordinary path. Table row: automatic crossovers OFF, two-track rail, built 100 m island, branch joint 140 m west of its middle, a crossover's near joint 150 m east, lengthened to 260 m: accepted with the same shift as on master (about 12 m east). 2. resize_op asks the plain on_loop (on_loop(net, node, false) with the shared loose-end test); only the skip of the first try in platform_shift ignores crossovers. Table row: automatic crossovers OFF, built 120 m side-platform station, loop's west end 160 m from its middle, built crossover's near joint 140 m east, lengthened to 280 m: accepted as on master. 3. Row 7e doesn't test what it names: use a crossover so short that the branch is inside the spread need, and see it fail with the new room taken out; if no such layout can be drawn, drop the row. For each new row, run it against master's behaviour too (take the change out, note the result, put it back) and write both results in the notes. Then finish: full suite plain and --next, gates, changelog item, edit-work typical and big, the play.mjs run, and report ending 'Fate: done'. I read the last diff myself.

**Call made mid-build, 12-27 11:27 (orchestrator, answering t7819's question 1):** Option A, yes. In the first try only: a shift that would put a built station's middle on an unbuilt piece doesn't count as room, so it falls through to today's path (the crossover moves). Running lines stay running: 'existing routes staying put' comes before the cheapest choice in docs/track-rules.md. t6522 stays exactly as it is. Judge it by what is true of the piece the middle lands on, for both sides, and only when the station itself is built; a planned station may move onto planned track. Name this in notes/T-7819.md, then go on with the full runs. Question: "t6522_train_at_line_end_stands_only_on_built_track failed: built station Av E at 2000 (len 120) has a built crossover west (~1938) and an unbuilt planned piece east starting at 2030. Lengthening Av E to 200 (h=40) now slides its middle ~39 m east to 2039 onto the unbuilt piece to avoid moving the crossover, which stops the running line. Option A: in platform_shift first try only, reject a shift that moves a built station middle onto an unbuilt piece (falls through to moving the crossover, keeps running lines running, t6522 passes unchanged). Option B: leave platform_shift as planned and treat "

**Call made mid-build, 12-27 12:05 (orchestrator, answering t7819's question 2):** (1) Option A: rebase t7819 onto master now with agent-tree.mjs rebase (drawn bridges and the curve target are in; tram_tests.rs and platforms code moved a little), build the WASM, then edit-work typical, then big; the full Rust run once more after the rebase, plain and --next. Runs take their turn in the queue, that's fine. If a conflict needs more than choosing lines, stop and report. (2) Skip the picture: the table test shows it. Then the closing report with Fate: done. Question: "Two quick questions before finishing: (1) edit-work.mjs t7819 --saves typical refused because t7819 branched from an older sim/ than master and asks to rebase first; the brief says rebase only when the orchestrator says. Option A: rebase t7819 onto master now, rebuild wasm, and run edit-work typical + big. Option B: skip edit-work here and let landing run it. (2) For the play.mjs picture, no game stays open across tool calls here: should I run a one-shot scratch script starting Vite+Playwright for the picture, or skip it since sim-only changes have no UI/app edits? I would pick Option A for (1"

**Rule:** with automatic crossovers on, a longer platform first looks for a place that touches no crossover, and moves one only when there is none.
Second part of T-7818. Worth doing (P3): it follows "existing rails staying put > cheapest automatic choice", saves the player the price of a new
crossover, and skips a search for where to lay it. Read in code on master aac3fdada; nothing was built or run.

## What is true today
- `net/stations/shift.rs` `platform_shift(node, platform, remove_xos)` already is the one owner of which side a platform grows to. The fault is one line in
  its `compute`: `if !(remove_xos && nearest_xo)`. A side whose nearest obstacle is a crossover counts as open, so the platform grows equally over it even when
  the other side is free.
- Everyone asks that owner first: `reached_crossovers` (which crossovers are in the way), `clear_crossovers` (loops on it), `resize_op` (slides the station).
- **The price and the click agree already** (R36: "A preview is a dry run of the real edit, so the preview and the edit always agree."). `platform_cost` runs
  the same `lengthen_op` as the edit, and Expand all's price and its no-room list come from it. The + button has no hover (Anita 12-25). No app change, no strings.
- T-7959 (track stores its ramps), T-7950 and T-7970 landing 1 are in. They make laying a crossover again cleaner. None changes which side a platform grows.

## Steps
1. **shift.rs `platform_shift`**, same signature. Turn the gathering of obstacles into a closure over `walk_over`. `compute` takes `xos_go` in place of
   capturing `remove_xos`, and also says whether the *wanted* room was met.
2. When `remove_xos` and a crossover is among the obstacles, first compute with `xos_go = false`. If the wanted room is met, that is the answer.
   Otherwise today's path, unchanged. A blueprint station's walk passes over built crossovers (`walk_over`), so it won't list them: when that walk passed
   one, gather again with `walk_over = false` for this first try only.
3. **Passing loops stay as today.** `resize_op` grows a loop station both ways (`extend_loop_op`) unless it is at a loose end. Move that test into one helper
   (on a loop, and no loose end in reach), used by `resize_op` and by `platform_shift`, which then skips step 2.
4. Tests, then the two docs.

What gives way, in order: nothing; then crossovers; then planned branches, last, as today. Unchanged: Construct (the length is the same, so no shift), automatic
crossovers off, stations at a node, shortening. Waypoints have no length, so there is nothing to match.

## Traps
- **Wanted room, not the 1 m minimum.** An island with a crossover on one side and a branch on the other could fit by 1 m, then be refused with `NoRoomToSpread` where
  today it is accepted. Compare the wanted limits *before* `compute` clamps them into the hard ones; after the clamp they always look met.
- **A planned crossover on a passing loop**: without step 3 the answer is "keep it, slide away", nothing is cleared, the loop grows both ways into it: a new refusal.
- **After one crossover is cleared** `clear_crossovers` asks again and may now keep a farther one. That is right.
- **Expand all**: more stations shift, so two close ones can want the same room. The second then moves its crossover as today and isn't refused, but the
  quoted total can be under the charge, since each station is priced alone. Known limit (T-7846, "reopen on one"): put it in the report, don't build for it.

## Rule row
E32 today: "With automatic crossovers on, lengthening removes the crossovers its platform reaches and re-lays the lines that used them."
E32 new: "With automatic crossovers on, a longer platform that fits nowhere else removes the crossovers it reaches and re-lays the lines that used them."
Anita said yes to this wording on 12-25 (ask `a-2026-12-25-6`). Add `platform_shift` to its code column; its five tests stay. E31 is unchanged: "A longer platform takes the
place nearest to today's that fits and keeps covering all of today's; a shorter one at a loose track end keeps that end."
`docs/track-and-service.md` "With automatic crossovers on, lengthening removes every crossover in the way": add "when the platform fits nowhere else", and that a
passing loop grows both ways.

## Tests
**New cases, no new test:** in `t7818_a_longer_platform_takes_the_side_with_room`, run row 6 (crossover one side) with automatic crossovers on too: same shift, crossover
still there, charged for the platform only. Add an island with a crossover one side and a branch the other, and a planned crossover on a passing loop: both still accepted.

**Setups that need the free side blocked** so they still test a moved crossover. No expected result changes; any that does is a question, not an edit. Put a built station on
that side (a second built crossover for an island). L = new length, a = middle to the crossover's near end, minus 1. The obstacle's near edge goes between
middle + L/2 + 1 and middle + L - a. Worked out on paper; metres along the test's track:
| Test | Near edge |
|---|---|
| `t7329_scene_at(360, 440, 520)` at L 340 (`t7329_blueprint_lengthen...` without a waiting one, `t7329_prices...` 2, `t7339_moved_crossover...`) | 692 to 780 |
| `t7329_prices...` 1; `t7329_island_blueprint...`; `t7329_island_quad...` a; `t7329_island_facing...` a, b; `t7329_beside_station...` | 1191 to 1281 |
| `t7329_prices...` 4: second station; its first station | 921 to 941; lengthen to 340 instead |
| `t7329_prices...` 5, second station | 991 to 1091 |
| `t7329_reload...` 1; 2 "twice" | middle + 171 to middle + 340 - a; 830 |
| `t7339_lengthened_station...`; `t7339_two_blueprint_stations...` | 1101 to 1120; 1081 to 1100 |
| `t7339_lengthened_terminal...`; `t7319_lengthen_over_waited...` first station | start the track at 195; L 300 |
| `t7319_lengthen_over_waited...` Mid | just over 419 - the waiting crossover's near end + 199 |
| `over_a_crossover` (edit_table_tests.rs); `t7760_longer_platform...` | north, about 250; middle + 121 to middle + 141 |

**Proof:** `agent_cargo.py test --full`; `agent_cargo.py wasm` and the app typecheck; `edit-work.mjs <tree> --saves typical`, then `big` (expect the same or less work); one
`play.mjs` picture, a crossover near one end, + pressed; `gates.mjs --change feature`. Changelog: "Making a station longer no longer moves a crossover when the platform has room on the other side."

## Production files
- `trainworld/sim/src/track/net/stations/shift.rs#platform_shift`
- `trainworld/sim/src/track/wasm/stations.rs#resize_op`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t7818_a_longer_platform_takes_the_side_with_room#t7329_scene_at`
- `trainworld/sim/src/track/wasm/tram_tests.rs#t7319_lengthen_over_waited_crossover#t7339_moved_crossover_keeps_the_line_off_a_drawn_bypass`
- `trainworld/sim/src/track/wasm/turns_tests.rs#t7760_longer_platform_moves_a_crossover_across_singles`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#over_a_crossover`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`

No file here is held by t7993; t7964 holds `tram_tests.rs` (one line) and `track-and-service.md` in other places, so only a text merge. Can start now.
## Estimate
About 40 lines of Rust and 15 setups. 60 to 75 min, Neon (sim only). Safe stop: after step 1, which changes no answer.

VERDICT: simplest
