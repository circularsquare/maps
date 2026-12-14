# T-6474 plan: the flip's question names a platform change only when a stop changes platform

## Settled after the check (orchestrator 9, 2026-12-14; these win over the text below)
Neon's check (notes/T-6474-check.md) passed the model and found two places where a real move could go unsaid.
1. **A platform edit that moves a line itself** (`run_station_platform_edit`, wasm/onetrack.rs, sends `Op::Station` with `Op::Line`
   ops whose runs change platform). `follows` keeps such a line out of `info.lines`, so `hold` would copy runs that have already
   moved. `Frozen::capture` therefore copies the runs, before the edit, of every line an `Op::Line` in the edit names, except a pure
   `carry_lines` rename. Test: a platform edit that moves a line's stop still reports `StopMoved`.
2. **A plain swap stays quiet on purpose, at any number of tracks.** When a two-way line's two directions trade platforms, the
   line stops at the same platforms as before, and the question already says it "takes another way". Keep the "set is
   different" half. Test: a swap on `four_track()` gives the "takes another way" row and no platform row.

Written 2026-12-14 against master 017a1cd8f. Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `notes/`. Read from the code only: nothing was built or run, so the cases below are traced, not reproduced.

## Cause
**The question already reads the real edit. What is wrong is how the edit's own report compares platforms before and after.**

From click to question to edit:
1. `directTracks` (app/src/game/blueprintPick.ts) calls `setTrackWays` or `setOneWays` (app/src/game/oneWay.ts). `confirmWays` there asks the sim once, on the click.
2. `track_way_effects` / `oneway_effects_many` (wasm/oneway.rs) run `set_tracks_way` / `set_edges_oneway` inside `dry` (wasm/edits.rs). That is the same function the confirmed click runs, through the same `apply_rerouted_inner` (world/reroute.rs). So where each line stops is the same in the preview and the edit (R36); `t4038_one_track_reversed_its_lines_moved_and_undone` already compares the two reports.
3. `diff_impact` (world/impact.rs) writes the `StopMoved` rows, `effect_rows` turns them into kind 2, and oneWay.ts shows `oneWay.platform`.

Where each line stops after the edit is in its stored runs: a line still valid keeps its stops, and only lines the edit breaks or leaves off their platform are routed again (`affected_lines`, `rederive_ops`).

**The fault is in `line_plats_snap`.** It does not list where a line stops. It lists a stop only if two or more platforms serve that stop's direction at that moment (`side_places(..).len() >= 2`). `diff_impact` compares that list before and after. Changing a track's way changes how many platforms serve each direction, so a stop can enter or leave the list while the train stops exactly where it did. The lists differ, and the row appears.

Her case: double track with one track already two-way, the other then made two-way.
- Before, one direction has two platforms and the other has one, so one of the line's two stops is listed.
- After, both directions have two, so both stops are listed.
- Nothing moved, and the question says it did.

Candidates from the brief:

| Candidate | Verdict |
|---|---|
| Preview and edit run under different rules | Ruled out: one function, one pass. |
| Compares ids or directions where the platform is the same | Confirmed, in two smaller ways: the list includes the side trains arrive from, and the stand-in check (`picks_of`) finds only the first stand-in of a station. |
| Looks at one run of a two-way line only | Ruled out as stated: both runs are read. But the filter often drops one of them, which has the same effect. |

## Where the row is wrong today
Platforms serving (one direction, the other), before and after. The line runs both ways unless said.

**False rows**

| Edit | Platforms |
|---|---|
| Second track of a double made two-way (first already is) | (2,1) to (2,2) |
| One track of a fully two-way double made one way, on a line that keeps its platforms | (2,2) to (2,1) |
| One track of a quad reversed, for a line on the other tracks | (2,2) to (1,3) |
| A middle two-way track of three made one way, for a line on the outer two | (2,2) to (2,1) |
| Any way change at a station where the line's two runs use two different stand-in stations | any |
| A line that now reaches the same platform from the other side, with a choice of platforms that way | any |

**Missing rows**

| Edit | Why |
|---|---|
| A two-way track made one way, moving the line to the other track, with one platform left per direction | (2,1) to (1,1): the list after is empty, and an empty list is skipped |
| Both tracks of a double reversed under a line that runs one way only (a one-way loop) | (1,1) to (1,1): never listed |
| A way change that makes a run use a station beside for the first time | only stand-ins that existed before are checked |

**No row today, and none after this plan:** both tracks of a double reversed under a two-way line. Its two runs swap platforms, so the line uses the same two platforms as before. See "Not asked for".

## Other rows
- **"{line} has no other way" (kind 0):** not affected. It compares the stored broken mark before and after.
- **"{line} takes another way" (kind 1):** not affected by this fault. It compares the routes themselves, with no filter.
- **The delete question** (`removal_rows`, wasm/links.rs) does share it: it counts `StopMoved` as "takes another way". Deleting one unused track of a quad, (2,2) to (1,2), can list a line that nothing happens to. The same fix covers it.

## Invariant
**A line is named at a station exactly when its stored stops there change: the set of platforms it stops at is different, and some run stops at one that run did not stop at before.**
- "Platform" is the stop's `(node, place)` from the runs, grouped by the station it `serves`. The arrival side and the number of platforms are not read.
- The "set is different" half keeps a plain swap quiet. The "some run" half keeps quiet a run that only stopped serving the station.
- A stop stored with no platform (`place` None) matches any platform of its node: unknown is never a move.

**"Before" is read once the edit has renamed things, right before lines are routed again.** Joins, handed-over stations and new home pieces rename platforms, and they rename the lines' stops in the same ops. Reading after that means old and new use the same names, so nothing has to be translated. A line the player edits directly (`OpInfo.lines`) is read before the edit, because its own op is the change.

**Why nothing simpler works**
- Dropping only the filter: the comparison then meets the renames, which `Frozen::carry` follows for handed-over stations and home pieces but not for joins.
- Applying the filter from either side of the edit: still misses the one-platform cases.
- Deciding it in oneWay.ts: a second estimate.

## Changes
1. **runs.rs**: new pure function `stops_moved(before, after)`, returning the stations the invariant names, in stop order. It reads two `Runs` and nothing of the network.
2. **world/impact.rs**
   - `Frozen`: `plats` and `picks` are replaced by one `runs` store. `capture` fills it for `info.lines`; new `Frozen::hold` fills it for the rest of the pool.
   - `diff_impact`: the two loops over `was.plats` and `was.picks` become one over `stops_moved`. Its conditions stay: not broken before or after, no `Bridged` row, and the station still among the line's stops.
3. **world/reroute.rs `apply_rerouted_inner`**: call `hold` between `affected_lines` (which gives the pool) and applying `rederive_ops`' ops. Both `carry` calls go.
4. **Left without a reader, so removed:** `Touch.handed` (net.rs, net/derive.rs, world/ops.rs, `merge_derived`), and the remaps `home_ops` returns (world/remap.rs), which then returns only its ops.
5. **docs/track-and-service.md**, the paragraph on setting the way: one clause for the invariant. **docs/track-rules.md** E35: add the new tests to its Check column; the rule's text stays.
6. No app change and no string change. One changelog item, `--fix`, area track.

## Deletes
- `line_plats_snap`, `Frozen.plats`, `Frozen.picks`, `Frozen::carry`
- `Touch.handed` and its five uses
- the remap half of `home_ops`' result

`picks_of`, `side_places` and `TrackRemap::stop_place` keep other callers and stay.

## Readers (from a search)
- **`StopMoved`**, written only by world/impact.rs `diff_impact` (:371, :377). Read by wasm/oneway.rs:263 (`effect_rows`), wasm/links.rs:716 (`removal_rows`), overtake/tests.rs:586.
- **`effect_rows`**: wasm/oneway.rs:82, :240. Tests that call the two effects functions: wasm/oneway_tests.rs, wasm/trackflip_tests.rs, wasm/oneleg_tests.rs:525, runs_tests.rs:228-233, wasm/t5466_tests.rs:63-64, invariants_tests.rs:442, bin/edit_fuzz.rs:412, :417.
- **`edit_impact`**: no app code reads it, only tests.
- **`line_plats_snap`**: world/impact.rs:46, :366.
- **`Frozen::carry`**: world/reroute.rs:85, :121.
- **`handed`**: net.rs:1097, net/derive.rs:13, :18, world/ops.rs:889, world/reroute.rs:85, :673.
- **`home_ops`**: world/reroute.rs:116.

## What the player will see
When you change a track's direction, the question lists "{line} will stop at another platform at {station}" only where that happens. If nothing changes for any line, there is no question and the track just changes. In a few cases where a line did move and nothing said so, it is now listed. The delete question stops saying "takes another way" for lines that stay as they are.

## Not asked for
- Reversing both tracks of a double: the question says each two-way line "takes another way", though it keeps its route and only changes sides. Should it say something else there, such as nothing at all? Left as it is in this plan.

## Edit time and derived state
- **Hover: nothing.** No hover asks the sim for these rows.
- **Click: the same one dry run as now, then the edit.** No second dry run is added.
- **Each edit and dry run gets cheaper.** Today `Frozen::capture` looks up the platforms serving every stop of every line in the save. After, it copies the stops of the lines in the pool, with no platform lookups. No whole-world scan, no cache skipped.
- **Derived state: none.** `runs` lives only inside one edit.

## Tests
New, in wasm/trackflip_tests.rs. All use one helper: take the kind 2 rows from the effects function, commit the edit, and compare them with what the stored runs of every line did. Each also states the expected rows, so the helper cannot agree with itself by accident.
- `double_line()` (wasm/tests/scenes.rs): Mid's tracks made two-way one after the other, then one way again. No kind 2 row at any step where the stops stay. This must fail on master at the second step; if it doesn't, stop and report, because the cause above is then wrong.
- `four_track()`: one of the Express's tracks reversed. Local, on the outer tracks, is not named.
- A real move with one platform left per direction: the line is named at that station.
- Both tracks of `double_line()` reversed: no kind 2 row.
- A one-way loop line added on `double_ring()`, both tracks reversed: its stops are named.
- `four_track()`, one track that Local doesn't use deleted: `removal_report` has no row for Local.

In runs_tests.rs: `stops_moved` on hand-written runs, for a swap, two stand-ins, an unknown platform, and a run that stops serving the station.

Must pass unedited (if one fails, stop and report it):
- `t4772_way_change_lists_a_line_moved_to_another_platform`
- the three `t5356_*` tests
- `t5417_no_silent_change`, `t5496_removal_report_parity`
- `t6111_*` and `t6146_*` in trackflip_tests.rs
- the passing-track test at overtake/tests.rs:586
- the empty-impact asserts in wasm/platpic_tests.rs and save/tests.rs (hand-overs and joins)

Done command:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`

No `--full`, figure diff or benchmark: no route, stop or capacity changes, only the report. For the one game run, `agent_cargo.py wasm`, then make a double two-way one track at a time under a line: no question either time.

## Production files
- `trainworld/sim/src/track/runs.rs#stops_moved`
- `trainworld/sim/src/track/world/impact.rs#Frozen#capture#hold#carry#line_plats_snap#diff_impact`
- `trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#merge_derived`
- `trainworld/sim/src/track/world/remap.rs#home_ops#stop_place` (`stop_place`: its comment names `carry`)
- `trainworld/sim/src/track/world/ops.rs#apply_raw`
- `trainworld/sim/src/track/net.rs#Touch`
- `trainworld/sim/src/track/net/derive.rs#is_empty`
- `trainworld/sim/src/track/wasm/trackflip_tests.rs`, `trainworld/sim/src/track/runs_tests.rs`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`

Overlap: tree t5900 also has changes in net.rs, and t6460 in docs/track-and-service.md. Both are small; whichever lands second rebases.

## Estimate
**35-50 minutes, Gemini Neon.** About +30/-60 lines of code and +130 of tests, one landing. T-6392, a similar size of rule in the same files (+41/-13), took one worker 18 minutes; the rest is for six scenes, the WASM build and the game run.

VERDICT: simplest
