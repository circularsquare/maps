# T-5866 plan: forward runs stand in at non-leg stations

Revised 12-09 after Neon's check (notes/T-5866-check.md). All six findings hold. Planned against master 13b36e79e as it will be once T-5675 lands (notes/T-5675-plan.md; tree .tw-trees/t5675 read 12-09). Line numbers are master's. "(T-5675 edits)" marks a function T-5675 changes or shifts; the builder re-greps those by name. Paths are under `trainworld/sim/src/track/`. Builder: Gemini Neon. It stops at Code written for an Opus review.

## Simplest model and invariant
- **One rule for both runs (R44 as written):** at a through stop whose own station doesn't serve a run's way, that run stands at the nearest station of the complex that does.
  - Today run 0 is held back to stations its path already passes (runs.rs:464-466, "until T-5866"). That limit exists only because readers worked out run 0's stops from the listed stops.
  - After T-5675 they read `run_nodes`, so the limit goes and nothing replaces it.
- **Invariant:** every reader takes run 0's stop at stop j from `run_nodes(line_runs(l), line_stops(l), 0)[j]`, and run 1's from `run_nodes(.., 1)[j]`. Both lists are in stop order; reverse the second for run 1's own order. A part of a line slices these whole lists and never calls `run_nodes` on a slice of the stops.
- **The writer needs to know which kind of hint it has.** autofill reads each stop's way from a path hint, and there are two kinds:
  - Re-splits, load, mend and one-track pass run 0's stored path, which goes through its stand-ins.
  - Stop edits pass the old stop router's route of the listed stops (`edited_stops`, wasm/lines.rs:28).
  - Fix: a type, `PathHint::Stops(path)` / `PathHint::Run0(path)`. Each kind is matched by its own list, and the compiler flags every call site.
  - On the edge: `Stops` exists only because edit hints come from the old router. It folds into `Run0` when T-5684 makes every edit's order a routed cycle.

## What the player will see
- **Both ways now.** Take a station whose platforms sit on two track pairs (a quad's express and local). If the line lists the platform that only serves the return direction, trains now stop there going out too, at the station's other platform. The track chip shows both platforms. Before, the outward run passed.
- **Saved lines of this shape gain the outward stop when the save loads** (the re-split on reload). The NYC figure diff shows how many.
- **Tapping the station's other platform where run 0 now stands in removes the stop instead of moving it there.** One undo brings it back with its boarding-only setting. This changes what a click does, not what can be built; per design3 it is a tell-after to Anita.
- **Until T-5685:** on such a line, the hover for adding a stop elsewhere can draw run 0 on the listed platform's track, while the click routes it via the stand-in (`insert_path` draws the old router's path, wasm/lines.rs:389-393).
- A loop offered by turning such a line lists the platform each pass stops at. A station's own platforms share its name.
- No new player text. One changelog item: "Trains now stop both ways at a station whose listed platform serves one direction, using another platform of the station on the way out."

## Changes
- **runs.rs `autofill_in`** (T-5675 edits):
  - Drop `on_path` at :464-466 and the parameter of `pick_alt` (:416, :419, the None at :443).
  - The hint match at :381-395 becomes `Run0(p)` → run 0's old nodes, `Stops(p)` or none → `order`. The T-5675 tree's handling where the matched node isn't the listed one stays.
  - Callers:
    - `Run0`: runs.rs:308, :645; world/impact.rs:308; world/load.rs:67; wasm/mend.rs:154; wasm/onetrack.rs:260.
    - `Stops`: wasm/lines.rs:30, :56, :92, :123, :516, :553, :1080, :1317, :1390; wasm/platforms.rs:425.
    - Tests: runs_tests.rs:585 and wasm/balloon_tests.rs:287 are `Run0` (they pass `cy.runs[0]`). save/tests.rs:2129 and balloon_tests.rs:222, :363 are `Stops` (their old runs are empty, so either kind gives the same runs).
- **wasm/onetrack.rs:255-268**, the shortcut for a route that still holds:
  - After `autofill_in` and `settle_auto`, take the shortcut only where `net.runs_off_path(&d.runs, [&d.path, &back_path], balloon)` is false (invariants.rs:161, the same test as world/impact.rs:75).
  - Otherwise fall through to `plan_removal_ops` with the re-split runs, which routes them.
  - This also fixes the existing case of a run 1 stand-in that is off its stored return.
- **perdir.rs `partner_back`** (:871-924, T-5675 shifts it about -27):
  - Takes `nodes: [&[u32]; 2]`: run 0's stops in stop order, and run 1's own stops in run 1's order. `back_own` (:862) goes.
  - The shortcut at :887 compares `own` with run 0's nodes reversed, not with `rs` (the listed stops reversed, :872). Otherwise it accepts a return run on run 0's pair that never reaches run 1's station.
  - `platform_misses` for run 0 (:895) reads run 0's nodes. `legs_on` (:884) keeps the listed stops.
  - Callers:
    - `part_back`, from `line_stretch_with_back` (net/paths.rs:419-424 → :478, :483): `fwd[a..=b]` and `bwd[a..=b]` reversed. These are the whole line's `run_nodes(.., 0)` (already worked out at :391 in the tree) and `run_nodes(.., 1)`. `route_hops_t(&own)` at :484 uses the same reversed list.
    - `keep_backs` (perdir.rs:965, T-5675 edits): run 0's nodes from T-5675's branch. Run 1's are `run_nodes(.., 1)` reversed, or `way_stops(..).1` reversed for a line with no runs (the same call that branch makes).
    - wasm/route_search.rs:171 (a candidate with no runs): the stops, and the stops reversed.
    - Tests: world/impact_tests.rs, six calls at :800-1002, built the way `keep_backs` builds its lists.
- **wasm/polylines.rs:312** `line_spines`:
  - Spine 0 is built from `run_nodes(.., 0)`. Otherwise `stop_places` fails and the line is not drawn at all.
  - Then :378-384 uses `s.stops` for both runs, and its r == 0 branch goes (T-5675 edits :380).
- **wasm/detour.rs:72:** hops of `run_nodes(&d.runs, &d.stops, 0)`.
- **wasm/route_search.rs, turn offers:**
  - `open_end` (:356-376) takes an outward and a backward node list in the same stop order. It matches the outward one on `end_path`, and builds `new` from outward nodes up to the branch, then backward nodes on the way back.
    - Run 0's end (:381): `run_nodes(.., 0)`, then `run_nodes(.., 1)` where there is a stored return (else run 0's own).
    - Run 1's end (:382): `back_stops`, then `run_nodes(.., 0)` reversed where the two line up (an asymmetric exact line keeps today's naming). This fixes the same fault that already exists for run 1.
  - A turned line is a one-way loop, whose stops are the nodes it stops at (runs.rs:351-357). So `every_pass` (:322) now matches `lap`, and `every_pass` and `turn_data` stay unchanged.
  - The balloon branch (:338-348) and `unturn_at` (:404-410) match and name by run 0's nodes. These equal the listed stops unless a balloon has `one_way` false; that this happens is a guess.
- **Already moved by T-5675** (check only; move any it left): `check_route_with`/`check_run`, the `stop_ways` and `stand_in` headings, `line_stretch_with_back`'s `stop_places`, `stop_platforms_built`, service/build.rs:75, `vias_now`, `via_slot`, `passed_stations`, `stopped_at`, `line_places`, `routed_back_stops`.
- **Left alone** (fresh routes of a candidate order, or no stand-ins possible): `edited_stops` (lines.rs:1289), `stop_spread` (route_search.rs:831), `route_legs_with`, wasm/legs.rs, `branch_end` (net/edit.rs:314), migrate_runs.rs:34.
- **wasm/stand_in_tests.rs** (design3 point 4):
  - `t4909_tap_…`:
    - Line listed at west. Run 0 stands at east, run 1 at west, and the chip shows (east, west).
    - Run 0's path is on the express pair, the return on the local.
    - `stand_in_tier(l, east) == 0`; a tap on east takes the stop out; one undo brings it back.
    - Then: the line is drawn, `resplit` on its own path is None, and `set_stops_data` with the same stops gives the same runs.
    - Call T-5675's `readers_agree` at each step (move it to wasm/test_util.rs if it is private).
  - `t4909_what_a_stop_keeps…`: boarding-only goes with the tap and comes back with the undo.
  - `t4909_a_node…`: unchanged.
  - New `swap_in` test (t4938's quad with Span3, mirrored): line [T0, both, T1]. A tap on `east_only` is a swap (tier 2): stops [T0, east_only, T1], run 1 at `both`, one undo.
- **docs/track-rules.md:**
  - R44's text is unchanged; its Check cell gains `wasm/stand_in_tests.rs` `t4909_*`.
  - New R45: "A tap on another node of a stop's station takes the stop out where a run of the line stands there; else it is the return run's stand-in where it serves only that run's way; else it takes the stop's place." Code: `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap`. Check: `wasm/stand_in_tests.rs`. T-5685's click-slot row then takes R46.
- **docs/track-and-service.md:**
  - :1552-1553: delete "Run 0 takes another station only where its path passes it". "its return run" becomes "the run its station doesn't serve".
  - :1554-1559: lead with "a node a run stops at already takes the stop out".
  - No wiki page states the tap.
- **notes/T-5866.md** Deletes: `symbols: back_own` (plus `fwd_stops_of` if T-5675 left it). `swap_in` stays.

## Deleted, kept, handed on
- **Goes:** the `on_path` limit, `back_own`, polylines' r == 0 branch.
- **`swap_in` stays.** It is still reachable at ends, at stops trains turn back at, at stops run 0 passes, and on a tap on a free node that serves run 0's way while the stop's own node does too.
- **State left for T-5685:**
  - standin.rs code unchanged: Out, Pick, Swap.
  - One test per outcome: Out in t4909_tap, Pick in t4938, Swap in the new test, no stand-in in t4909_a_node.
  - T-5685's parity tests write against R45.
- **Handed on:**
  - The hover on stand-in lines: T-5685.
  - `PathHint::Stops`: T-5684.
  - `way_stops` is left only in keep_backs' no-runs branch, `old_picks` and migrate_runs: T-5677. T-5680's list loses `back_own`.

## For T-5675
- **service/build.rs:75** calls `run_nodes(net.line_runs(l), on.stops, 0)` on a part's slice (`s.stops(..)`, build.rs:330).
  - That walk starts at run 0's first stop, so a part beginning at a later visit of a station the line lists twice (a turned line's stem, `every_pass`) is matched to the earlier visit.
  - Fix: slice the whole line's `run_nodes(.., 0)` at the stretch's stop range.
- **Check, no change expected:** a stop edit on the t3348_one_track_pair, t4715 and t5066 setups keeps their forward stand-in. The tree matches every hint, including an edit's route of the listed stops, by run 0's old nodes (runs.rs:381-389).

## Edit time and derived state
- **Edit time ok.**
  - The hint kind is a tag on a value already passed.
  - The reader swaps replace a `match_run` on the listed stops with one walk of a run. `partner_back` loses `way_stops`' match.
  - The onetrack shortcut adds one `runs_off_path` per line already being re-split.
  - Lines of this shape re-split once on load, as any re-split line does.
- **Derived state: none new.** One guard (`on_path`) is removed.

## Done command, fixture, budget
- **Gates.** All six are runnable by Neon (worker_allowlist.py:146 allows `tools/*.py`; :158-160 allows every checks/*.mjs but agent-tree.mjs and smoke.mjs):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5866.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:** no scene in the library has a station split across two track pairs. Use `rig()` (stand_in_tests.rs:41) and t4938's `quad()` with Span3 (:133-146); `kerbside_complex` (runs_tests.rs) stays green.
- **Stop rules:**
  - More than 10 failures on the first run: write the cause table and hand back.
  - A test outside t4909 that fails because run 0 now stands in where it passed: rewrite it only if the shape is a non-leg station with an off-path station in its complex. Otherwise, cause table.
  - A failure that doesn't reproduce on the two rigs within 2 runs: stop and report the shape needed.
- **Budget row:** "Trip figures, sim". The orchestrator runs the NYC figure diff at landing.

## Production files
- Code: runs.rs, perdir.rs, net/paths.rs, world/impact.rs, world/load.rs, wasm/{lines, platforms, mend, onetrack, polylines, detour, route_search}.rs.
- Tests: wasm/stand_in_tests.rs, world/impact_tests.rs, runs_tests.rs, save/tests.rs, wasm/balloon_tests.rs, and wasm/test_util.rs if `readers_agree` moves.
- Docs and notes: docs/track-rules.md, docs/track-and-service.md, notes/T-5866.md.
- Read but unchanged: wasm/standin.rs, net/validate.rs, service/build.rs, invariants.rs.

## Neon's check, finding by finding
1. The `own == rs` shortcut (perdir.rs:887): holds. It now compares with run 0's nodes reversed.
2. Order of `run_nodes(.., 1)`: holds. It returns stop order (tree runs.rs:631-639), so the callers reverse it, and `part_back` slices the whole lists. The same slice fault in service/build.rs:75 is listed under For T-5675.
3. onetrack.rs:260: holds. The shortcut now checks `runs_off_path` and otherwise falls through to routing.
4. The five test callers: hold, and are listed with their kinds.
5. `every_pass` in `turn_offers`: holds. The fix is in `open_end`'s naming, so `every_pass` needs no change.
6. Done command: holds. Prefixes added, and all six gates are runnable.

## Estimate
- Similar finished tasks:
  - T-4909 (the tap itself): 97 min.
  - T-5674's redo after design3 (t5674n): about 61.
  - T-5833: about 80 over three runs.
  - T-5814: 103.
- This task's work:
  - A 3-line writer change and 21 hint tags.
  - Five reader swaps and the onetrack check.
  - `partner_back`'s signature, with 9 callers (6 of them tests).
  - Turn-offer naming.
  - Three test rewrites, one new test, two doc sections.
- **About 120 minutes, Gemini Neon, one landing.** Under 150 with a rebase onto T-5675.

VERDICT: simplest
edit time ok
derived state: none
visible: trains stop both ways at a station whose listed platform serves one direction, using the station's other platform outward; saved lines of this shape gain the outward stop on reload; tapping that other platform where run 0 stands in removes the stop instead of moving it (a tell-after for her); until T-5685 the add-stop hover can draw run 0 on the listed platform while the click routes via the stand-in
gaps: one, handed on with an owner: the add-stop hover on stand-in lines (T-5685). The edit-hint kind `PathHint::Stops` is on the edge until T-5684. One slice fault in the T-5675 tree is listed under For T-5675 (service/build.rs:75). Readers were found by grepping `stop_nodes_for(`, `match_run(` and `match_stops(`, and all six check findings are folded in
