# T-6122 plan: a both-ways ring that can't run both ways shows broken

**Recorded after landing (orchestrator 2; the close check named it):** `route_cycle_in` (cycle.rs) skips lap 1 only for
a balloon it finds itself under `LapMode::Either`; a line asked for as `LapMode::Balloon` or set both ways needs lap 1.
This is the plan's invariant (a both-ways ring runs two laps or none) applied to the balloon search, not a new rule.

Written 12-11 against master 5bbca6aa7. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or
`docs/`. Nothing here was run. Her answer (rules review S1): "either one is reasonable. lets do whatever is more
straight forward from the systems we have". Rows: D3, E9, E13, E26, R33, R32, the precedence's "what the player set
stays".

## Simplest model and invariant
- **Invariant (I-laps): how many laps a loop runs is read from its setting alone.** A closed rail line runs one lap iff
  it is set one way or is a balloon. A ring set both ways runs two laps or none: its cycle is lap 0 plus lap 1, and
  where lap 1 can't be routed or no longer runs, `check_line` fails with a new `Issue::NoLapBack` and the line is broken
  through the existing path (derive.rs `line_broken = check_line(l).is_err()`, R33).
- **What is derived and repaired today:** the lap count is the setting OR "no stored lap 1" (`runs_once_with`'s
  `!has_back`, E9). Four places make and undo that state: `route_cycle_in` falls back to lap 0 alone, `keep_backs`
  drops a failing lap 1 on load, `rederive_ops` writes the one-lap ring, and `Why::RingLap1` re-routes every such ring
  on every track edit to win lap 1 back (E13). Reading the setting alone deletes the derived half, so the repair has
  nothing to repair.
- **Why nothing simpler works:** changing only `runs_once` leaves `route_cycle_in` handing back lap 0 alone, so an edit
  would rewrite her ring as one lap (dropping its stored lap 1) and then mark it broken. The cycle search is the one
  place laps are made, so "two laps or none" goes there, and it also absorbs the special case for pinned run-1 stops
  and return waypoints (cycle.rs:907-913).
- **One new player act rule (needed, not optional):** the direction toggle shows only on loops, so a train line is
  always "both ways" while open. Closing a loop on track that goes around one way only would then be refused with no
  way out. So the closing act sets it: **a loop closed where track takes trains around only one way is closed set to
  One way**, stored like her own toggle and shown in the panel. Nothing changes it later. Both ways is tried first.
- **Mending** is the existing path: a broken line is retried when an edit adds track (impact.rs `affected_lines`,
  `allow_mend && info.adds_track`, `Why::Broken`). Making a piece two-way again is such an edit.

## Changes
1. **net/paths.rs.** `runs_once` reads the setting only (the body of `set_once`). Delete `runs_once_with`, `set_once`
   (fold its callers onto `runs_once`) and `ring_needs_lap1`. Doc of `line_runs_once` loses "no lap 1".
2. **net/cycle.rs `route_cycle_in`.** When lap 1 is asked for (`!c.one_way && stops_closed(c.runs[1])`) and it fails,
   return None. The `None if c.vias[1]... || c.exact[1]... => return None` arm and the `None => (l0, d0)` fallback
   become one arm. Module doc (:14) drops "E9" for the setting rule.
3. **net/validate.rs `check_route_with`** and **net.rs `Issue`.** New variant `NoLapBack { line }`. On a closed line not
   run once: no stored return gives `NoLapBack` (where it now gives `NoWayBack`), and a stored return failing
   `check_run` gives `NoLapBack` too (whatever the inner issue). Open lines are unchanged. **wasm/copy.rs `named`:**
   add it beside `NoWayBack` (a line issue).
4. **perdir.rs `keep_backs`.** Delete the closed-ring branch that drops a failing stored lap 1 when run 0 passes
   (`if closed && ... { self.line_back[i] = partner(); }`): a ring's failing return is replaced by a passing partner
   or kept, as an open line's is. `back_run` doc drops "ring with no stored lap 1: E9".
5. **world/impact.rs.** Delete `Why::RingLap1` (doc and variant), the `ring_needs_lap1` pool push in
   `affected_lines`, its `affected.push`, and in `rederive_ops` every `lap1_only` / `ring_lap1` use: `route_once`
   loses its `lap1` parameter and the `runs[1].is_empty()` check; `Kept | RingLap1` becomes `Kept`; the two
   `lap1_only && d.back.is_none()` exits go; the Settle branch's `ring_lap1` goes. The T-5671 resplit before routing
   stays for `Kept`.
6. **world/load.rs.** `reload_with`'s return fill (:50-79) stays: it is T-3954's fill for any two-way line saved
   without a passing return, and a ring is now no different from an open line there. Only `set_once` -> `runs_once`
   and its comment. `settle_lines` the same rename.
7. **wasm/lines.rs `set_stops_data`.** In the `was_open && closed(&order)` branch, after `autofill`: if `!d.one_way`,
   `CycleInput::route` finds no cycle, and the same data with `one_way = true` (runs[1] cleared, as
   `set_line_one_way` does) routes, keep that: `d.one_way = true`. `close_offer` (route_search.rs) already previews
   through `set_stops_data`, so the marker and the click agree (R36). **`set_line_with_trains`** with a closed order:
   the same, through one shared helper in lines.rs (name it for what it decides, e.g. `close_way`). Existing track
   only: a ring that would need a new crossover for lap 1 but runs one way on existing track closes one way (note it
   in the R row; D1 would not have laid one for a cycle that exists).
8. **wasm/lines.rs `line_one_way_by_track`:** doc only. It is now true only for a balloon set both ways (E9 until
   T-5723).
9. **wasm/onetrack.rs** (:219, :266): `runs_once_with(.., ld.back.is_some())` and `runs_once` both become `runs_once`.
   **save/migrate_runs.rs** (:162), **perdir.rs** (:648, :679): the `set_once` rename.
10. **Docs.** docs/track-rules.md: E9 loses "or without a stored return lap (until T-6122)" and its stale
    `wasm/turns.rs` code entry; E13 deleted; E26 filled in (code: `route_cycle_in`, `check_route_with`; check: the
    tests below); a new R row (next free number) for the closing rule, kind rule, code `set_stops_data`.
    docs/track-and-service.md "One way by its track" paragraph (:1824-1829) rewritten to the setting rule, the broken
    state and the closing rule. wiki/scheduling.md :11 "and so does one where one-way track lets trains around only
    one way" becomes the closing rule.

## Deletes
```
paths.rs: runs_once_with, set_once (folded into runs_once), ring_needs_lap1, the !has_back clause
cycle.rs route_cycle_in: the lap-0-only fallback and the pinned/return-waypoint guard arm
perdir.rs keep_backs: the closed-ring drop of a failing lap 1
impact.rs: Why::RingLap1, lap1_only, ring_lap1, route_once's lap1 parameter, two lap1-only exits, the pool push
docs: track-rules E13; E9's "without a stored return lap" case
```

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `runs_once` / `line_runs_once` / `set_once` / `runs_once_with` | paths.rs:158, :199, :207, :266-295, :366; validate.rs:315; perdir.rs:648, :679, :728; build.rs:348; passing.rs:371; migrate_runs.rs:162; vias.rs:258, :335; wasm/lines.rs:1493; wasm/onetrack.rs:219, :266; wasm/snapshot.rs:401, :489; wasm/vias.rs:255; load.rs:56, :140, :184; impact.rs:273; tests: exact_tests.rs:12, :1626; plats_tests.rs:267; polylines_tests.rs:906; stop_edit_tests.rs:322; impact_tests.rs:838 | `Network::runs_once` (setting) |
| `ring_needs_lap1` | impact.rs:200, :227, :316 | deleted |
| `Why::RingLap1` | impact.rs:18, :21, :228, :279, :290 | deleted |
| `route_cycle_in` lap result | cycle.rs:214, :220, :821, :849, :873; propose.rs:248; wasm/detour.rs:95-111; wasm/platforms.rs:452, :566, :587; wasm/turns.rs:237, :246, :337, :384; wasm/vias.rs:229-234, :374; impact.rs:54, :283; via `CycleInput::on_track`: passing.rs:416, wasm/crossovers.rs:1853, :2285, :2354, wasm/mend.rs:162, wasm/saves.rs:71, wasm/turns.rs:301, load.rs:71, :148, :180, :661 | `route_cycle_in`; all treat None as "no cycle" already |
| `Issue::NoWayBack` (closed rings move to `NoLapBack`) | validate.rs:411; copy.rs:96; app/src/game/issues.ts:85; app/src/game/oneWay.ts:20 | `check_route_with` |
| `oneWayByTrack` (now balloons only) | wasm/lines.rs:1002; touched.rs:104; edit_fuzz.rs:516; app: stateRowsParts.ts:224, :283; stateRows.ts:401, :937; clockSnapshot.ts:570; protocolState.ts:397; types.ts:366; networkLines.ts:1017; LineInspector.tsx:242-243 | unchanged |

## What the player will see
A loop set to run both ways never quietly runs one way any more. If an edit leaves no way around the other way, the
line stops running and shows as broken, its setting still Both ways; setting it to One way runs it again, and laying
track back mends it as it does any broken line. Choosing Both ways on a loop whose track goes around one way only is
refused with the reason. Closing a loop on track that goes around one way only closes it set to One way, which the
panel shows. In the app, making track one way under a both-ways loop is refused naming the loop ("{line} has no other
route between its stations"), as it is today for any line left with no way; set the loop One way first. Loops in an
old save that were running one way by their track load broken, unless the stop rule below finds none.

## Edit time
Less work per edit: the per-line `ring_needs_lap1` test inside `affected_lines`' loop over all rail lines goes, and
so does the re-route of every lap-1-less ring after each track edit. `route_cycle_in` stops earlier on a failed lap 1.
New work only where an open order becomes closed: one more route of that line in `set_stops_data` (two where only one
way goes around), so a closing check or click routes the line two or three times instead of once. No whole-world scan,
nothing per stop or pair, no whole-save work per edit or preview.

## Derived state
None added. One removed: the lap count no longer follows `line_back`. `LineData::one_way` (and the balloon kind) is the
one owner.

## Two landings
- **T-6122, "A both-ways ring shows broken when one way can't run"** (sim, tests, docs): steps 1-10. About 85-95 min,
  Gemini Neon.
- **New task {after:T-6122}, "A broken loop says why"** (app only, Sonnet: a pattern to copy, the `noTurn` reason):
  - `app/src/game/issues.ts` entry `NoLapBack` -> `issues.noLapBack`.
  - `app/src/game/oneWay.ts#brokenReason`: `NoLapBack` -> new reason `noLap`.
  - `app/src/ui/inspector/LineInspector.tsx` `BROKEN_TEXT` and the T-3835 comment at the toggle (now "a balloon runs
    once until T-5723"); `app/src/ui/TroubleList.tsx` `BROKEN_TIP`, and `noLap` skips `troubleList.fixBroken` as
    `noTurn` does.
  - en.json and context.json, drafts for her:
    - `issues.noLapBack` (new, refusal): "This loop's track only goes around one way."
    - `lineInspector.brokenNoLap` and `troubleList.brokenNoLap` (new, broken alert): "This loop's track only goes
      around one way. Set the line to One way to run it."
  - Translations after her "text acknowledged" (`checks/l10n.mjs batch`/`merge`).
  - About 20-25 min. Until it lands, a broken loop reads "No route between these stops" and the refusal is the
    generic one; both land before the next publish.

## Tests (each shows one claim; fixtures from the files named)
- **wasm/loop_way_tests.rs**, `triangle()` (`crate::track::tests::single_triangle`) and `line()`:
  - `a_loop_its_track_takes_round_one_way_runs_one_way` becomes `t6122_both_ways_ring_on_one_way_track_is_broken`:
    AB one way leaves the line broken, `check_line` is `NoLapBack`, `line_one_way` storage still false, `line_back`
    as before the edit, `CycleInput::route` None. Set One way: runs one lap, no termini, the counts kept (the old
    test's asserts). Both ways while AB is one way: refused, `NoLapBack`, still One way. AB two-way again: still One
    way (nothing repairs her setting).
  - `t5668_one_way_drops_lap1_and_two_way_regains_it` becomes `t6122_broken_ring_mends_when_track_allows`: AB one way
    breaks it; AB two-way again mends it (edit impact `Mended`), lap 1 stored, two laps.
  - `a_loop_with_a_way_back_of_its_own_runs_both_ways`: its last step (both legs east) now asserts broken with
    `NoLapBack`, setting both ways.
  - New `t6122_loop_closed_on_one_way_track_is_set_one_way`: open A, B, C on the triangle with AB one way;
    `loop_tiers` offers the close at A (tier 5); `set_stops([A, B, C, A])` gives a running loop stored one way. On the
    two-way triangle the same close stays both ways with two laps.
- **wasm/vias_tests.rs** `t6022_one_way_by_track_loop_with_forward_via_stays_running`: the loop is set One way before
  the arc goes one way, then keeps running with its run-0 waypoint; the both-ways version is broken with `NoLapBack`.
- **world/impact_tests.rs** `t5668_ring_without_partner_return_loaded_with_none_and_stale_lap1_drops`: the first half
  (regains lap 1 on load) stays; the stale-lap-1 half now loads broken with `NoLapBack`, setting both ways, its stored
  lap 1 kept. Rename to `..._stale_lap1_loads_broken`.
- Any other test that fails on "runs one way by track": stop at the first unexpected one and ask (CLAUDE.md).

## Done command, stop rule, budget
- **Stop rule, before step 1 and after step 10, in the same tree:** `venv/Scripts/python.exe
  trainworld/tools/agent_cargo.py test t5414_option_a_real_saves -- --ignored --nocapture`. Compare the "running"
  count and the "not running" list for NYC and Tallinn with master's from the first run. A line newly not running
  (`NoLapBack`) is an old-save ring: stop and report names and counts (the orchestrator then decides on a
  level-gated load step storing those rings One way; not in this plan).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move for lap-1-less rings).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". The NYC figure diff can be skipped if the stop rule shows no line changed state.
- Changelog: one raw item (lines, `--fix`): a loop set both ways whose track goes around one way shows as broken; a loop
  closed on such track is set one way.
- Ack for her (changes how lines route): filed by the orchestrator.

## Production files
- `trainworld/sim/src/track/net/paths.rs#runs_once#runs_once_with#set_once#ring_needs_lap1#line_runs_once`
- `trainworld/sim/src/track/net/cycle.rs#route_cycle_in`
- `trainworld/sim/src/track/net/validate.rs#check_route_with`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/perdir.rs#keep_backs#back_run#partner_offer`
- `trainworld/sim/src/track/world/impact.rs#Why#affected_lines#rederive_ops`
- `trainworld/sim/src/track/world/load.rs#reload_with#settle_lines`
- `trainworld/sim/src/track/save/migrate_runs.rs#derive_legacy_runs_raw`
- `trainworld/sim/src/track/wasm/lines.rs#set_stops_data#set_line_with_trains#line_one_way_by_track`
- `trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `trainworld/sim/src/track/wasm/copy.rs#named`
- tests: `trainworld/sim/src/track/wasm/loop_way_tests.rs#*`, `trainworld/sim/src/track/wasm/vias_tests.rs#t6022_one_way_by_track_loop_with_forward_via_stays_running`, `trainworld/sim/src/track/world/impact_tests.rs#t5668_ring_without_partner_return_loaded_with_none_and_stale_lap1_drops`
- docs: `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`, `trainworld/wiki/scheduling.md`
- Read only: wasm/route_search.rs (`close_offer`), net/derive.rs, wasm/oneway.rs, app/src/game/oneWay.ts.
- **Overlap:** T-6124's plan will change cycle.rs (`NEW_XO_REUSE_MAX_M`, near `route_cycle_in`'s callers); T-6123's
  wasm/vias.rs and route_search.rs. Land in either order; whichever is second rebases. No open tree touches these files
  today (t6111: ends.rs, bundle_ways.rs, save.rs, clockClient.ts; t6107: clockClient.ts, exact_tests.rs).

## Estimate
- Similar: T-5668 (the E13 task, delete, +117/-66) 53 min launch to landing; T-6021 83 min; T-6022 (vias, +102/-141)
  115 min (launches.jsonl:436, 615, 621; landings.jsonl:272, 426, 434).
- T-6122 about +110/-120 lines with tests and docs: **85-95 min**, Gemini Neon. The app task: **20-25 min**, Sonnet.

## Odd old items
- `lineInspector.oneWayTrack` ("Part of this loop's track runs one way") is the hover on a both-ways balloon's greyed
  Both ways, where it isn't true: a balloon runs once by its kind. T-5723 owns it.
- `wasm/turns.rs CycleInput::of` in E9's code column doesn't exist.

VERDICT: simplest
