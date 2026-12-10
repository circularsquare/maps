# T-5684 design 2: the six failures after the review fix (Opus, 2026-12-09)

Read-only round on tree t5684 (uncommitted diff on d84510bb0; report r-4efb4b64). Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

## The one rule

On a line that isn't exact, every place the game picks is priced on the whole cycle by the one pricer (`best_runs`),
and no pick moves a stop already on the line. That covers a click, a shift-click, a pass, and a load after the track
changed. Only Sort stops reorders. Which run serves a one-way station comes from its track, read by the writer
(`autofill` / `resplit_routed`), never from where it sits in the stop list.

This is her 12-09 "in nonexact mode whatever" (cost decides, R46's ties go after the last stop) together with the
plan's R47. All six failures break it in one of three ways: a placement that skips the pricer, a writer step that
load skips, or a fixture that depended on the re-sort.

## Simplest model; the tree's code keeps

The plan's model stands: order stored once, in the runs, and only `best_runs` and Sort stops choose an order. It
leaked in three places that `legs::ordered` and `straighten_legs` used to cover up after the fact:
1. `best_runs` takes `stopped_at`'s pass as the only candidate (E22). The pass is found on run 0 only, and it
   assumes the station costs nothing more than its stop there. But the stop also goes into the flat list, so a
   two-way station lands in run 1 at the mirrored place, and an end on a one-way leg stays an end when ending
   elsewhere is cheaper.
2. A shift-click on a station on one-way track prices its slot with `one_way_insert` -> `best_insert_with` ->
   `best_slot`. That is the old router's stop-to-stop path for run 0 only, plus T-1899's metre charge.
3. Load's way repair (`saves.rs` `reroute_against_ways`) routes the saved runs as they are (`CycleInput::on_track`).
   The live pass (`world/impact.rs` `rederive_ops`, about :335-358) routes and then `resplit_routed`s, so an Auto stop
   whose platform no longer serves a run leaves that run (R44, E11).

**Every deletion in the tree keeps:** `legs::ordered`, `straighten`, `straighten_legs`, `legs::insert`,
`keeps_order` and the `hand` parameter. The fixes are small additions in other places. No derived state is added,
and nothing is repaired after an edit.

## Per test

| Test | Verdict | Fault, and the general fix | Assert |
|---|---|---|---|
| t4037 `t4037_turn_at_middle_anchor_as_split` (derived_route_tests.rs) | Fixture obsolete | It made the line with `set_line_with_trains([a, m, b0])`, which master quietly straightened to `[b0, a, m]`, then `order_stops` set the order the test is about. A new line with 3+ given stops is test-only: the app's addLine sends at most the two ends (`app/src/game/lineActions.ts:98-102`). The worker's cause is wrong: `allow_dup` only matters on exact lines (`runs.rs` `new_dup_refused`). The likely cause is `runs_turn_back_past_end` (platforms.rs), which counts every end of a brand-new line as new. No code change. | Make each line in track order (`[b0, a, m]`, `[m, c, d]`), then `order_stops(id, &stops)` as now. Every assert stays. |
| t3565 `t3565_click_order_never_matters`, `t3565_three_and_one_three_and_none`; t3651 `t3651_passing_tracks_click_order_never_matters` (oneleg_tests.rs) | Right in substance; the strict "same runs" claim is obsolete | Fault 1. **Fix:** the pass is one more candidate, never a shortcut. Everything is priced together by `choose_runs`, and `beats_choice` puts an equal-cost append ahead of the pass. Traced: on `[ar, lo, ns, ss]` + e12, the append ends at e12 with its turnaround run-on. The pass keeps ss as an end reached by reversing partway at the far turnback, so the append is cheaper. The 21.7 km lines come from passes taken without pricing next to a one-way end. | R46 breaks ties by click order, so equal-cost lines may be listed differently. `same_line_every_order` drops the runs comparison and keeps the metres check and `assert_all_served`. It takes the legs and runs `assert_served_once` on **every** order's line, not only the last. |
| t4748 `t4748_leg_end_served_once_by_the_arriving_run` (oneleg_tests.rs) | Right | Fault 2: `[9, 4, 5]` wins on run 0's metres alone, and the full cycle has two extra reversals. **Fix:** a shift-click on a station that is one way by its own track (`leg_stop`, not `can_one_stop`) is a plain click with no stand-in pick (T-3960). It goes through `add_stop_with` -> `best_runs`, and `fill`'s "adds no stand-in" filter applies when the line is exact **or** the click is a shift-click. That is one rule in place of a second path. Expected: the end on the run-0 leg with the turn as its run-on, cheaper than the far turn as a partway reversal; ties go after the last stop. | Unchanged |
| t3672 `t3672_lines_saved_before_the_rule_load` (oneleg_tests.rs) | Right | Fault 3: the north leg turns one-way on load, and line 5 keeps N in run 0. A live way change would re-split it. **Fix:** one writer, so load routes and re-splits as the live pass does. | Unchanged |

## Files

- wasm/lines.rs: `best_runs` (the pass joins the shortlist; a `no_pick` input for `fill`), `add_stop_with`
  (passes it on), `one_way_stop`'s neither-run branch (a leg station goes to `add_stop_with`).
- wasm/saves.rs `reroute_against_ways`; net/cycle.rs, beside `CycleInput::on_track`: one function that routes and
  then re-splits, shared with `rederive_ops`' last branch.
- Tests: derived_route_tests.rs (t4037 fixture); oneleg_tests.rs (`same_line_every_order` and its callers).
- docs/track-rules.md E22: "A stop click prices the four slots nearest in a straight line, plus the slot where the
  line passes the station." docs/track-and-service.md: the shift-click lines for stations on one-way track (grep
  `one_way_insert`).

## Waits on her?

No. None of the six touches something she sets by hand on a normal line (audit 4.2): t4748's stations are one way by
their track; a two-way platform made one-way (`can_one_stop`) stays on `one_way_insert`, stored Pinned, until T-5686;
`resplit_routed` keeps a player's one-way stops (`player_one` in `autofill_in`). If 4.2 comes back "hints", that check
and the Pin change in a later task. This assumes 4.1 reading A (a reversal costs its real time), as her 12-09 says.

## Edit time

A click on a passed station prices up to 5 candidates where it priced 1 (one more than any other click); a shift-click
on a leg station up to 5 full cycles in place of two `best_slot` runs; load one re-split per line whose ways changed
(old saves only). So "stop click" and "stop hover" counts may rise in `edit_scans_real_nyc`: the fix's price, not a
regression. Report both runs; any other count rising is a stop.

## Resume note for the worker (tree t5684, keep everything already done)

1. derived_route_tests.rs `t4037_turn_at_middle_anchor_as_split`: create each line with its stations in track order
   (`[b0, a, m]`, `[m, c, d]`), then `order_stops(id, &stops)` as now. Record it in notes/T-5684.md as a restated
   fixture.
2. lines.rs `best_runs`: orders are always `shortlist(slot_orders(..), 4)`, plus `stopped_at`'s pass order as a fifth
   when it isn't among them, all priced in the one `choose_runs` call. Keep `stopped_at`: `stop_passed` (the group
   panel's explicit "stop where it passes") still uses it.
3. lines.rs: `best_runs` gets a `no_pick` input; `fill` drops new stand-ins when `d.exact || no_pick` (today's
   retain; its comment names both cases). `add_stop_with` passes it on (`add_stop`: false). In `one_way_stop`'s
   neither-run arm, a `leg_stop` station that is not `can_one_stop` returns `self.add_stop_with(id, station, true)`
   before `one_way_insert`. Update `one_way_stop`'s doc line on one-way stations.
4. net/cycle.rs: add a function beside `on_track` that routes line `l` on existing track, then `resplit_routed`s
   against the routed runs, seeds an empty lap 1 and applies, as `rederive_ops` does at world/impact.rs about
   :335-358. Call it from saves.rs `reroute_against_ways` in place of `on_track`. Fold `rederive_ops`' last branch onto
   it if it fits without its Bridged and lap-1 cases. If it doesn't, leave `rederive_ops` and name the copy in your
   report.
5. oneleg_tests.rs `same_line_every_order`: add `legs: &[u32]` and run `assert_served_once(a, l, legs, ..)` on each
   order's line when non-empty; delete the runs comparison and its `first` bookkeeping; keep the metres check and
   `assert_all_served`. Doc: "every click order makes a line of the same length, each one-way station served once by
   its own leg's run". Callers pass the legs they now give the `assert_served_once` after the call and drop that call
   (keep `assert_off_centre`); sets with an end on a leg pass `&[]`.
6. docs/track-rules.md E22 text as in Files; track-and-service.md shift-click lines; notes/T-5684.md: these six, each
   with its verdict.
7. Then the plan's done commands: `agent_cargo.py test --full`, the second `edit_scans_real_nyc`, the gates, the
   changelog item.

**Stop rules (in addition to the plan's):**
- A click order that still makes a longer line: report the order, the click where it parts from order 0, and each
  priced candidate with its cycle cost. Say whether the cheaper line needs a stop already on the line moved. If it
  does, that is the rule working and the orchestrator's call. If it doesn't, it's a pricing fault.
- t4748, if the far turn priced as a partway reversal costs the same as or less than the end with its run-on: report
  both cycle costs. That is a cost-model question (what a line end costs where the train doesn't reverse). Don't
  touch beats_choice.
- t3672 still turning back: report whether `resplit_routed` returned a candidate, and why it refused.

## Round 2: the two stop rules hit (r-612cf69b)

- **t4748 asserts a tie-broken shape: restate.**
  - `[4,5,8,9]` and `[4,5,9,8]` run the same track and stop at the same stations in the same order, at exactly the
    same cost (593.4057 s). The only difference is which stop is listed last, and whether the turn at the far
    turnback counts as the end's turn or as a reversal partway along the line.
  - On a normal line R46 gives the tie to the append. Her 53rd St ask is met by both shapes: each one-way station is
    served once, the end by the run arriving there, and no stand-in picks.
  - Restated: drop the `k == n - 2` "way back's" assert. Instead, each one-way station has exactly one run stopping
    there, and the end is stopped at by the run arriving there. The ends-on-a-leg, no-picks and drawn-one-way asserts
    stay.
  - The alternative is a new tie rule in R46, "a line ends where its trains turn back". That only changes a label and
    whether Sort stops shows, so I'd not add it.
- **t3672: the fault is real, but it isn't this landing's.**
  - The saved stops `[p, n, s, q]` need no re-sort: the right runs are `[[p, s, q], [q, n, p]]` in the same order.
  - On load the stored path no longer runs, so `resplit` has no hint. `autofill_in` (runs.rs, its no-hint `net.route`
    fallback) then routes the flat order stop to stop on the old router. That route stops at `n` on run 0 by turning
    back, so `n` lands in run 0 and `on_track_resplit` can't help.
  - This is exactly plan section 11 item 1 (Carbon fix 2a): with no hint, route the order without its one-way
    stations, both ways, as one cycle on the one router, and split the one-way stations by the run passing each.
  - Restate t3672 here: every line loads, is not broken and passes `check_line`. Move its no-turnback loop, with a
    comment naming the follow-up, into that follow-up's done-when.
  - `on_track_resplit` goes: it is a second copy of `rederive_ops`' branch and fixes nothing until that item lands.
    The follow-up adds the shared re-split step to load.
  - Old saves of this shape load running, with a partway reversal and Sort stops showing, until the follow-up
    (saves are a nicety, her rule).

## For the orchestrator

- **T-5686 shrinks:** shift-click on stations on one-way track lands here; left there: shift-click on a two-way
  platform made one-way, Sort stops, drag hints.
- **Plan section 11, item 3** (`stopped_at` reading `d.back`) matters less once the pass is only a candidate (the
  shortlist covers run 1's passes); re-weigh it when filing the follow-up.
- **Bulk markers:** tiers for stations on one-way track come from `best_slot` until T-5683, so they may differ from
  the click; hover is right (the click's dry run). No ask for Anita.
