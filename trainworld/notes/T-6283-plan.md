# T-6283 plan: stops on a loop keep the order clicked, the loop runs once

**Mid-build call (12-12, orchestrator 11, from her words):** the worker reproduced S2 on the two-track island fixture
(clicked First, Mid, L1, L3, End; got First, Mid, L3, L1, End) and asked whether D4 keeps click order when a second
island stop would be slotted before the first. Yes: her goal is "the order clicked is the order kept" (DECISIONS.md
Track 12-12) and "AXBC goes around once". A clicked stop goes after the stops already clicked; D4's slot choice may
pick the run and platform, never a place earlier in the order. Only Sort stops reorders. Fix the Sort stops failure
([6,7,10,8,9] against [6,7,9,8,10]) in the same run; its expected result stays as the plan gives it.

**Third mid-build call (12-12 14:20, orchestrator 11, narrowing the first):** append-only clicks apply only where a
loop gives the click a choice of place (a stop on a loop or ring, and the loop part of a balloon). On ordinary lines and
on a balloon's stem, a click keeps today's quickest insertion (R47 as before; `t3651`, `t5685`, `t4909`, the turned-stem
test keep their expected results). The task's goal says "on a loop"; the first call's "a clicked stop goes after the
stops already clicked" was wider than her ask. Shift-click on a fresh station stays as before (`t5686`). R75 (a stop
edit moves no other stop to the other trip) holds everywhere.

**Second mid-build call (12-12, orchestrator 11, from notes/T-6283-diagnosis2.md):** (a) Read run 3's
`t6283_through_islands_to_terminus` trace in the tree's `sim/target/agent-test.log` first (no rerun needed). (b) If the
old end (L1) changes run or place at the next click: in runs.rs `autofill_in`, a stop that was the line's end and
becomes interior keeps run 0 at its place; R50/E23 decide only whether run 1 also stops there (her words: "the order
clicked is the order kept"; the R50 row wording goes to her separately, the build doesn't wait). (c) Restore what the
build removed beyond this plan: `one_way_stop`'s (None, None) branch (shift-click on a new station makes a one-way stop,
R49, T-3711), the balloon stem growth (T-3122) and the reversed circle lap (T-3840). Keep `click_slot`.

Written 12-12 against master c709b9e62 by an Opus planner. Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. Rules: R47, R50, E23, R51, D4. Nothing here was run. Her goal (DECISIONS.md Track 12-12,
Fable v0.5 change 5): "On a loop the order clicked is the order kept, with a Sort stops button for the quickest order,
and the loop runs once." Evidence: Discord bug-reports 12-12 (read with `tools/ops/discord_reader.py --full`):
Noyaxae 1581238422339723305 (a line through a city loop of one-way stations: with 2+ loop stations it "passes track
twice or more"; with 5 it runs about 100 km past its last stop; in exact mode a click adds Balmoral a second time and
"shifted the order of everything"); 1581238914193039471 ("Update also broke one of the older lines"); weik
1581293316354347183, 1581297024035328060, 1581301243505156271 (the "N stations passed" add says "No track joins these
stations in this order").

## Simplest model and invariant
- **I-kept: which run serves a stop is written once, by the edit that adds it; a later stop edit never moves another
  stop to the other run or to another place in the order. Only Sort stops and a track edit decide it again.**
- **Why this is the fault.** `runs.rs#autofill_in` is called by every stop edit and every click candidate
  (`lines.rs#slot_cands`). For each interior station on one-way track (`way_limited`) it throws the old split away
  (`keep` starts as `!passable`), routes a fresh cycle (`route_keep`, `plain_cycle`) and chooses run 0 or run 1 again,
  station by station (R50, then E23's "quicker round trip"). Only a player-set one-way stop (`one`, `player_one`)
  and, on the no-path branch, `keep_split` survive. So one click re-decides every loop station's run, and
  `LineData::sync_stops` then derives `stops` (the order the panel shows and the next edit reads) from the new runs. On a
  one-way loop both runs can reach a loop station, the greedy choice puts neighbours in different runs, both runs go
  around the loop, and the order shifts. This matches every report: reordered stops, the loop run twice, "shifted the
  order of everything", and an old line broken after an edit.
- **How I-kept is stored.** Nothing new: `runs[0]` and `runs[1]` already store which run serves each stop, in order.
  What changes is that `autofill_in` reads that stored split instead of working it out again.
- **Which stops are re-decided.** The station the edit adds, and a station that was an end before the edit and is
  not one now (an end is in both runs by definition, `share_ends`). Every other interior station in `old` keeps the
  runs it is in, and its node (stand-in) per run, as the `player_one` branch does today.
- **The switch is R50's own "when given".** A caller that passes a path hint (load, track edits, `resplit`) means "the
  line's route decides", as R50 says, so that path is unchanged. A caller with no hint (every stop edit) gets I-kept.
  No new parameter, and no edit to the hint callers (two are T-6299's files).
- **Sort stops re-decides.** `sort_stops` passes `slot_cands` a base holding only the stops the player set (Pinned or
  `one`), so its replayed clicks choose every other split afresh. Her "Sort stops for the quickest order".
- **Nothing simpler.** Storing the clicked list as a second order beside `runs` (instead of reading the split already
  stored) adds state that must agree with `runs` and touches every writer of `runs`. Dropping D4 (a click always goes
  after the last stop) does not stop an existing stop moving to the other run, which is what reorders the line, and on
  a loop it makes a station clicked behind the last stop send the line around twice.
- **On the edge.** A station clicked out of loop order still goes in the quickest slot (D4), so it lands where the line
  passes it, not after the last stop. That keeps "the loop runs once". If she meant clicks always go after the last
  stop on a loop, that is D4 changed for loops, her call (see "Ask").

## Step 1, before any production edit: the test that shows the cause (Rust)
Fixture from docs/test-scenes.md: `teardrop(TeardropShape { loop_tracks: 1, ..Default::default() })` (a stem into a
single loop, K on the arc), varied only by player edits: two more stations with `add_station_as` and `TEMPLATE_SINGLE`,
L1 on `loop_out` and L3 on `loop_back`; the whole loop set one way round with `set_tracks_way` (the arrow tool), so all
three loop stations are on one-way track. `api_rich` as built. The orchestrator may first save Noyaxae's four
screenshots (`discord_reader.py --save`, message 1581238422339723305) for the builder to compare with this shape.
- **`t6283_loop_clicks_keep_order_and_run_once`** (wasm/tests/route_tests.rs, beside T-6073's): new line on First, then
  `toggle_stop` Mid, L1, K, L3. Before asserting, print after every click: `stops`, both runs (`serves`, `node`, `one`),
  every earlier stop that changed run or place, and per run how many times each loop piece is run each way. Assert after
  every click: earlier stops keep their order and runs; finally `stops` is [First, Mid, L1, K, L3], each loop piece
  appears at most once across both runs' paths, and no path entry lies beyond the junction except loop pieces. Then
  `order_stops` [First, Mid, K, L1, L3] and `sort_stops`: back to the loop order, the loop once.
- **`t6283_exact_loop_clicks_add_no_second_visit`**: the same clicks with `set_line_exact` on after First: `line_visits`
  lists each station once, in click order.
- **`t6283_passed_add_takes_the_passed_stations`**: a line clicked First, Mid, L3 passes L1 and K; do what the "N
  stations passed" button does (LineInspector.tsx `addGaps`: `set_stops` with L1, K inserted after Mid): returns 0,
  stops [First, Mid, L1, K, L3], the loop once.
- **Premise:** on unfixed code the first test fails with an earlier stop changing run (the print shows which). What the
  print decides:
  - **S1, expected: an earlier stop changes run or place.** Build the changes below.
  - **S2: earlier stops hold, but the clicked station's slot is the fault.** Stop and report the print: a D4 change.
  - **S3: no stop changes, but a run turns back far past L3.** Stop and report: the router (`net/cycle.rs`, T-6299's
    file).
  - **The first test passes on master.** Retry once with `loop_tracks: 2` and one-track stations on the outer track
    (one-way stations on double track, Noyaxae's "or island?"). Still passing: stop, report both prints; the orchestrator
    asks for Noyaxae's or weik's save.
  - **The third test still refuses after the fix:** stop and report the refusal (the button's own path, app logic).

## Changes
- **runs.rs `autofill_in`**: with `path_hint` None, an interior station of `order` that `old0`/`old1` holds as an
  interior stop keeps the runs it is in and its node per run (the `player_one` branch's shape, generalised); it is kept
  in `route_keep`'s `keep` arrays as it stands, not dropped as `passable`; `needs_split` counts only stations not kept
  (new ones and ex-ends), so a click that adds a two-way station routes nothing here. The no-path `keep_split` case
  folds into this. With a hint: unchanged. Doc comment states I-kept.
- **runs.rs `set_only` (new, beside `any_pinned`)**: a copy of runs keeping only Pinned or `one` stops.
- **wasm/lines.rs `sort_stops`**: `slot_cands` and the seed's `autofill_in` take `set_only(&d.runs)` as base, not
  `d.runs`. Doc: "decides again which run serves each stop the player did not set".
- **No app change** unless step 1's third test says so.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `autofill_in` / `autofill`, no hint: I-kept applies | runs.rs:411 / :407 | wasm/lines.rs:55 `set_stops_data`, :111 `order_stops`, :149 `sort_stops` (seed), :367 `stop_passed`, :574 `one_way_stop`, :1013 `open_loop`, :1435 `edited_stops`, :1469 `slot_cands`, :1570 `refill`; wasm/platforms.rs:501, :971, :996; wasm/route_search.rs:101; wasm/standin.rs:75; net/edit.rs:379 (stops-only `Op::Line`) |
| same, empty `old`: no change | | wasm/lines.rs:84, :1170; net/edit.rs:375; net/cycle.rs:148 `filled`; wasm/crossovers.rs:1741 |
| same, with a path hint: no change | | runs.rs:401 `seed_empty_lap1`, :890 `resplit` (-> world/impact.rs:217, :287, :331; world/load.rs:276); world/impact.rs:330; world/load.rs:64; wasm/onetrack.rs:222; wasm/mend.rs:192 (`cycle_line`, tests and bench) |
| `slot_cands` | wasm/lines.rs:1458 | lines.rs:158 `sort_stops`, :604 `one_way_stop`, :1174 `best_runs` |
| `sort_stops` | wasm/lines.rs:118 | app/src/workers/clockEdits.ts:472; bin/edit_fuzz.rs:398; tests: oneleg (3), scan (1), stop_edit (4), stop_order (1), tests/route_tests (1) |
| `sync_stops` (unchanged; reads the kept runs) | runs.rs:1008 | net/edit.rs:382 `set_line` (every rail edit); net/cycle.rs:178, :217; passing.rs:416; wasm/lines.rs:167, :572; wasm/onetrack.rs:225 |
| "N passed" add (unchanged unless step 1) | app/src/ui/inspector/LineInspector.tsx:643 `addGaps` | :661 `addPassed`, :976; reads `passed_stations` (lines.rs:803) via stateRowsParts.ts:623, also GroupInspector.tsx:152 |
| rule rows | docs/track-rules.md | :123 R50, :124 E23, :128 R47, :129 R51; docs/track-and-service.md:1594-1599 |

## Deletes
- runs.rs `autofill_in`: the `keep_split` case and the two `player_one` choice branches, folded into the one
  kept-runs branch (`player_one` stays for `old_ones`, the routing rules).

## What the player will see
Clicking stations around a loop keeps them in the order clicked, and the line goes around the loop once. Adding a stop
no longer moves the line's other stops: a one-way station keeps the way it is served (on the way out or the way back)
from when it was added, so a line through a city loop stops at its stations in the order given instead of turning back
or running the loop again to reach one. A station clicked out of order still goes where the line passes it, as today.
Sort stops still puts the stops in the quickest order, and now also decides again which way each one-way station is
served. The "N stations passed" button adds its stations without saying no track joins them. No new controls or text.
This changes how lines route (R50), so it gets an ack; one changelog item (lines, `--fix`).

## Edit time
Less work per edit: `autofill_in` routes a cycle only when the edit adds a station on one-way track or turns an end
into a through stop; today every interior station on one-way track makes every click candidate route one cycle plus
two per such station not on it (E23). No scan inside a loop over stops or lines, no cache skipped, nothing per save.
Sort stops: unchanged in shape (one replayed click per stop). One `edit_bench` asked, NYC `--only stop`, this tree
against master in the same run: a figure at least twice master's goes to her.

## Derived state
None new. `stops` stays derived from the runs by `sync_stops`; I-kept makes the runs it reads stable.

## Production files (for `--files`)
- `trainworld/sim/src/track/runs.rs#autofill_in#set_only`
- `trainworld/sim/src/track/wasm/lines.rs#sort_stops`
- `trainworld/sim/src/track/wasm/tests/route_tests.rs#t6283_loop_clicks_keep_order_and_run_once#t6283_exact_loop_clicks_add_no_second_visit#t6283_passed_add_takes_the_passed_stations`
- `trainworld/docs/track-rules.md` (R50: "... when given, else the run it already had, else its quickest ..."; E23 and R51
  check and code columns; R47 check column adds the first test), `trainworld/docs/track-and-service.md` (the Sort stops
  and one-way-station sentences, :1594-1599), `trainworld/notes/T-6283.md` (step 1's print), changelog via
  `tools/changelog.py add`.
- **T-6299 (building now: LineData, net/cycle.rs, wasm/turns.rs `lay_line`, wasm/mend.rs):** no shared function. Its
  files call `autofill` only with an empty `old` (cycle.rs:148) or a path hint (mend.rs:192), which this keeps as
  they are. Shared files, different places: wasm/lines.rs (a new LineData field there would touch
  `set_line_with_trains`' literal at :85, not `sort_stops`) and docs/track-rules.md (its D6 row, not these). Rebase only.
  S3 would land in its net/cycle.rs: that is why S3 stops.

## Done command, tests, fixture
- Step 1's tests first, on unfixed code; the print goes in notes/T-6283.md. A test of yours failing other than as stated:
  stop and ask (trainworld/CLAUDE.md).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move). Must pass unchanged:
  oneleg_tests.rs `t3651_passing_tracks_click_order_never_matters`, `t3672_lines_saved_before_the_rule_load`;
  stop_edit_tests.rs `t5684_stop_edits_keep_the_order_given`, `t5686_sort_stops_picks_quickest_round_trip`,
  `t5685_click_path_is_the_commit`; perdir_tests.rs `t5686_shift_click_fresh_matches_add_then_one_way`;
  stop_order_tests.rs `t6024_drag_hint_is_the_drop`; tests/route_tests.rs `t6073_ring_clicked_in_order_keeps_its_order`;
  runs_tests.rs `t6029_one_way_keeps_picked_platform`; stand_in_tests.rs. One whose expected order or split changes
  because a stop edit no longer re-splits: stop and ask with its name and both results.
- `node trainworld/checks/track-rules.mjs --enforce`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim" (full suite) plus the one edit_bench above, run by the orchestrator's bench builder;
  NYC figure diff at landing (moves routes).

## Estimate and builder
- Similar, launch to landing: T-6073 109 min (+88/-47), T-5684 113 min (+49/-171), T-5686 85 min (+171/-272), T-6144
  149 min over two runs (+116/-70) (launches.jsonl, landings.jsonl).
- This: about +200/-40 (fixture and three tests, one branch in `autofill_in`, `set_only`, `sort_stops`' base, rows), one
  full-suite run: **about 120-130 min**, one landing. **Astra** (sim/ only). If step 1 stops at S2 or S3, about 35 min.

## Ask (for the orchestrator to put to her)
- A station clicked out of loop order goes where the line passes it (D4), keeping the loop to one lap. Or should a
  click on a loop always go after the last stop, even if the line then goes around twice?

edit time ok (fewer cycles routed per click; one edit_bench asked)
derived state: none new
visible: loop clicks keep their order and run the loop once; other stops never change way when one is added; Sort stops re-decides; the passed button works
gaps: the reported shape is unseen (no save; screenshots not downloaded), so step 1 can stop for a save; S3 (the far turn) belongs to the router
VERDICT: simplest
