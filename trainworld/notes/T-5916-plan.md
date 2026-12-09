# T-5916 plan: an edit that closes no cycle lays crossovers before routing; route_runs goes

Read-only round (Opus, 2026-12-09), written against master 2daa6d3cb (no sim/ change since 56a4941a3). Landing 2 of
notes/T-5486-plan.md. T-5486 (landing 1) and T-5875 have landed. **T-5971 (tree t5971b) lands first**; this plan is
written on top of it. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `notes/`. Line
numbers are master's; T-5971 shifts wasm/platforms.rs after :1007 by about +4 and rewrites `pick_best_runs`
(:1098-1140). The worker re-greps every number.

## Context

- **What `route_runs` is** (wasm/platforms.rs:364-406). When no cycle closes on existing track, it routes each run
  stop to stop with the old hop router (`route_exact_hops`, `route_hops_t`), once with platforms and once without. The
  result is a placeholder: run 0 and run 1 do not join into one cycle.
- **Who reads it today**, all through `route_on_track_in` (:431-457, the chain at :451) or directly:
  1. **Stop commits** (`commit_line_in` Add, :735-779, through `route_existing`). The placeholder is sketched, and
     `run_line_turnbacks_core` → `lay_line` repairs it: it lays the turnbacks from the runs (`CycleInput::line` reads
     runs, not the path), then `write_cycle_runs` rewrites the path as the cycle.
  2. **Stop removals** (`commit_line_in` Removal, :691-720, through `plan_removal_ops` :655). This is what keeps a
     line running when its new end needs a turnback. The T-5486 plan's worry ("removals stop running") holds only
     if `route_runs` is deleted without a replacement.
  3. **Stop-click pricing, pass 1** (`choose_runs` :559, through `route_existing_in`). A candidate that needs only a
     turnback is priced on its placeholder (`line_cycle_cost` prices a path that does not join). So it competes with
     candidates that close on existing track.
  4. **Pass 2** (:579-600, turnbacks off): ranks candidates by the placeholder's entry count.
  5. **`other_end_follows`** (:1085, :1090, exact lines). "No route" there means no placeholder either, so in practice
     it fires only where not even a stop-to-stop route exists.
  6. **Batch removals**: station delete (links.rs:1265) and one-track station (onetrack.rs:290, :311), through
     `plan_removal_ops`.
  7. **Loop offers**: `close_offer` (route_search.rs:265) and `turn_offers` (:324). Unaffected: both already refuse a
     lap that does not close (`cycle_gap`).
- **Three gaps once the placeholder goes** (all in `lay_line`, wasm/turns.rs:331-341):
  - (a) `write_cycle_runs` bails on an empty path (:290), so a line sent with no path would never be routed.
  - (b) `ensure_terminal_scissors` reads the arrival track from the path (`line_turns` :370-371), so a Terminal end
    gets no scissors before a path exists.
  - (c) An Add that still closes nothing would commit a line that does not run: an empty path skips the line check
    (reroute.rs:351).
- **A fourth case `route_on_track_in` folds in today: a cycle that closes on existing track but fails `fits`** (:449).
  That happens on an edit that only moves platforms, where the cycle would reverse partway more often than now. It is
  not "no cycle". Sent to `lay_line` with no path, `lay_input` would see that cycle close and lay nothing (the turns-only
  state of `MidRun::UntilClosed`). `write_cycle_runs` would then commit the very reversals `fits` refused. So it keeps
  its own outcome and goes to the planner, as a cycle refused by `on_track_ok` does (plan check finding 1).

## 1. Simplest model and invariant

- **Model: a line's stored path is only ever a cycle the one router found.**
  - An edit whose stops close no cycle on existing track goes to `lay_line` with no path at all.
  - `lay_line` lays the proposer's crossovers from the runs, then routes the line on the track as laid.
  - A stop click prices each candidate at the cycle its commit will run: on existing track where one closes, else the
    proposer's cycle with the crossovers it lays.
- **Invariant:**
  - Nothing writes a path that is not a cycle from `route_cycle`.
  - A line sent with no path either ends up routed, or the edit is refused (an Add) or left not running (a removal,
    R35).
  - Crossovers are kept only for a line that then runs.
- **Why nothing simpler works.**
  - *Send every no-cycle edit to the planner* (`plan_crossovers_for_edit_inner`, which also lays from runs and then
    routes). That would be fewer lines. But it is the common path for extending a line past its end, and the planner
    lays with `MidRun::Lay`, so R30 lane changes would be laid where today they are a detour offer. It also skips
    `with_detour_offer`, and it does nothing for removals.
  - *Delete `route_runs` and keep `choose_runs`' pass order* (existing track first, proposals only when nothing
    closes). Smaller, but a candidate that needs one turnback would then always lose to one that closes on existing
    track. On exact lines that is a backtrack insert beating an extension past the end. Today's placeholder prevents
    that, and T-5971's own test (`t5971_platform_click_past_end_keeps_old_end_both_ways`) depends on it.
  - *Derive the Terminal arrival track from the runs* so scissors can go first. A pinned stop names its track, but an
    Auto stop's track is known only after routing. So scissors wait for the path (step 3).
- **How the three gaps are settled.**
  - (a) `write_cycle_runs` on an empty path: it routes when forced, and `lay_line` forces it for a line it was sent
    with no path. Its other callers pass `force = false` and are unchanged: the load join (saves.rs:162) and Terminal
    bought (crossovers.rs:2160).
  - (b) Terminal scissors before a path exists:
    - A line that has a path gets them before the cost search, as today (D2).
    - A line sent with no path gets them right after its first routing, then its cycle is written once more over
      them.
  - (c) Removals keep running: an unrouted removal also goes through `run_line_turnbacks_kind`. Where `lay_line`
    routes it, it runs; otherwise it is committed not running, as today. An unrouted Add that stays unrouted is
    refused with `NoWayBack`, so `commit_line_in`'s existing fall-through to the planner runs unchanged. Today the
    placeholder fails the line check with that same issue.

## 2. Steps (one landing)

**Step 1. wasm/platforms.rs: one router result, no placeholder**

1. New free fn `unrouted(net: &Network, d: &LineData) -> LineData`: a clone with `path = vec![]`, `back = None`, then
   `sync_stops`. It replaces four hand copies: :660-662 (`plan_removal_ops`), :712-714 (removal fallback),
   :726-728 (one station), and the new `Unrouted` arm below.
2. New free fn `on_track_ok(net, id, ld, allow_dup) -> bool` =
   `!runs_turn_back_past_end(net, id, ld) && !net.new_dup_refused(id, ld, allow_dup)`. This is the filter at :466;
   `route_existing_in` and `commit_line_in` share it.
3. New free fn `proposal(net, id, ld) -> Option<Proposal>` =
   `CycleInput::of(net, id, ld, false).and_then(|i| net.propose_cycle(&i.runs(), &mut Candidates::default()))`.
   It is `choose_runs` pass 3's body (:609-610); the new pricing and `other_end_follows` read it.
4. New `pub(super) enum OnTrack { Routed(LineData), Reverses, Unrouted(LineData) }`. `route_on_track_in` (:431)
   returns it, and the tail at :451-456 becomes three arms:
   - `CycleInput::route(net, id, base)` closes and `fits` → `Routed`, through `apply_runs` as today;
   - it closes but fails `fits` → `Reverses`;
   - it closes no cycle → `Unrouted(unrouted(net, base))`. Here `base` is the post-`simple_split` line, so the runs
     `lay_line` and the pricing see are the ones the router saw.

   Rewrite the doc at :425-430 (no `route_runs`; say what each arm means). `route_on_track` (:459) returns the same
   type.
5. `route_existing_in` (:465) = `Routed(ld)` filtered by `on_track_ok(net, id, &ld, allow_dup)`, else `None`. The
   signature is unchanged.
6. **Delete `route_runs`** (:364-406) and `Arrived` from the import at :7.

**Step 2. wasm/platforms.rs: the commit sends an unrouted line to `lay_line`**

1. `plan_removal_ops` (:655-664): `Routed(ld)` → `ld`; `Unrouted(un)` → `un`; `Reverses` → `unrouted(net, &d)`. A
   removal changes the stop nodes, so `fits` never applies (`moved` is false) and that arm is only for completeness.
   Doc at :652-654: "its cycle on existing track, else the line with no path for `lay_line`".
2. `commit_line_in` Removal (:701-710): call `run_line_turnbacks_kind(.., EditKind::Removal)` when
   `!ld.path.is_empty() || self.turnbacks_enabled()`. Drop the `.filter(|ld| !ld.path.is_empty())`. The fallback
   (:711-719) stays, using `unrouted`.
3. `commit_line_in` Add (:735-753): replace `route_existing(..)` with `route_on_track_in` (fresh `HopMemo`), still
   inside `pre_ops`' sketch:
   - `Routed(ld)` → `on_track_ok(.., allow_dup).then_some(ld)`. A refused cycle goes to the planner, as today.
   - `Reverses` → `None`: the planner. It lays with `MidRun::Lay`, so a lane change that avoids the extra reversal is
     offered or laid. Today this case reached `lay_line` only when a stop-to-stop placeholder happened to fit, and
     then `write_cycle_runs` stored the refused cycle anyway.
   - `Unrouted(un)` → `self.turnbacks_enabled().then_some(un)`. With turnbacks off it goes to the planner, which
     offers `NeedCrossovers`, as today after the placeholder's `NoWayBack`.
   - Everything after (`with_detour_offer`, the OneTrackStop/NoWayBack fall-through, the planner) is unchanged.
     Rewrite the comment at :735-736.
4. `other_end_follows` (:1084-1091): one predicate,
   `closes = |runs| matches!(route_on_track(net, id, &with(runs)), OnTrack::Routed(_)) || proposal(net, id, &with(runs)).is_some()`.
   `fits` stays in force here through `Routed`, as today's `is_none()` test had it.
   - Free the ends only where `!closes(moved)`, and keep `freed` only where `closes(&freed)`. This keeps today's
     meaning ("no way at all"), so a pinned other end is never unpinned to avoid laying a crossover (precedence: a
     player act first).
   - Update its doc at :1072-1075.
5. File doc :2: drop "(or `plan_removal_ops` for atomic delete batches)" only if it is no longer true. It still is, so
   keep it.

**Step 3. wasm/turns.rs: `lay_line` routes a line sent with no path**

1. New `fn terminal_scissors(&mut self, l, built, out)`: the body of :332-335, moved unchanged (the `existing` cycle,
   `cycle_has_terminal_scissors`, `ensure_terminal_scissors`).
2. `lay_line` (:331-341):
   ```rust
   let unrouted = self.w.net.line_path(l).is_empty();
   if !unrouted { self.terminal_scissors(l, built, out); }          // D2: before the cost search
   let Some(inp) = CycleInput::line(&self.w.net, l) else { return Ok(()) };
   let before = out.singles.len();
   let res = self.lay_input(&inp, built, mid, out);
   self.write_cycle_runs(l, unrouted || out.singles.len() > before, Some(out));
   if unrouted && !self.w.net.line_path(l).is_empty() {
       // (a Terminal end is known only once the line has a path: its scissors, then its cycle again over them)
       let n = out.singles.len();
       self.terminal_scissors(l, built, out);
       if out.singles.len() > n { self.write_cycle_runs(l, true, Some(out)); }
   }
   if refuse { res } else { Ok(()) }
   ```
   Doc at :328-330: add "a line with no path is routed after its crossovers are laid, then gets its Terminal scissors".
3. `write_cycle_runs` (:290): the bail becomes `if !force && (d.path.is_empty() || self.runs_join(l))`. With `force`
   and no path, `CycleInput::on_track` routes it, or it stays unrouted. Doc at :286-287.
4. Module doc :7-9: replace "A line keeps its own routed runs where they already join into one cycle, and otherwise
   takes the cycle's" with: "...; a line sent with no path (an edit that closed no cycle on existing track) takes the
   cycle found once its crossovers are laid."

**Step 4. wasm/crossovers.rs `run_line_turnbacks_core` (:1860-1930): keep what was laid only for a line that runs**

1. At the top, before `d` moves into `base_ops` (:1883):
   `let sent_unrouted = d.path.is_empty() && CycleInput::of(&self.w.net, id, &d, false).is_some();`
2. Right after `lay_line` (:1904), before `sketch_cleanup_turnbacks`:
   ```rust
   if sent_unrouted && self.w.net.line_path(id).is_empty() {
       self.unsketch_laid(&mut laid);
       self.release(&laid.nodes, &laid.edges);
       return Err(no_room.map_or(Issue::NoWayBack { line: id }, |(from, to)| Issue::NoRoomForCrossovers { line: id, from, to }));
   }
   ```
   A removal that gets here is committed not running by `commit_line_in`'s fallback, which never refuses (R35).
3. The disabled branch (:1899-1902) is unchanged. `commit_line_in` never sends an unrouted line with turnbacks off;
   say so in the doc at :1810-1816.

**Step 5. wasm/platforms.rs `choose_runs` (:532-621) and `beats_choice` (:493-530): one ranking**

1. `choose_runs(net, id, d0, cands, one_track, memo) -> Option<(usize, f64, Option<LineData>)>`. The
   `turnbacks_enabled` parameter and the pass number go. One loop over the candidates:
   - `settle_edit`, then `route_on_track_in`.
   - `Routed(r)` with `on_track_ok(net, id, &r, false)` → the `base_no_rev` check on `r`, then `line_cycle_cost` →
     `(cost, Some(r))`.
   - Anything else (`Unrouted`, `Reverses`, or a cycle the commit refuses) → skip when `new_dup_refused`. Otherwise
     price the proposer's cycle → `(p.cycle.cost_s, None)`:
     - on the line the commit will send, which is `un` for `Unrouted(un)` (post-split, so pricing and commit see the
       same runs: plan check finding 3) and `ld` otherwise (the planner splits for itself in `build_pending_line`);
     - filtered to `!p.laid.is_empty()` and the `base_no_rev` check on `p.cycle.runs`.
   - **Why `!p.laid.is_empty()`:** a candidate that needs no crossover and still does not commit on existing track
     is refused at commit, so it is not priced.
   - Rank with `beats_choice` exactly as pass 1 does today (`b.1.min(cost)` kept).
2. `beats_choice(net, id, d0, old: (f64, Option<&LineData>), old_spread, new: (f64, Option<&LineData>))`: the
   pass-number lines (:506-511) go. Doc: "a candidate priced by the proposer carries no routed `LineData`, so a tie
   with it keeps the earlier candidate".
3. Doc at :532-533: "each candidate at the cost of the cycle its commit runs: on existing track where one closes, else
   the proposer's with the crossovers it lays".
4. Callers:
   - lines.rs:1082 `let (i, r1, ld) = ...` and :1088-1091 (`(_, r2, ld2)`, `beats_choice(.., (r1, ld.as_ref()), .., (r2, ld2.as_ref()))`).
   - `pick_best_runs` after T-5971: drop `self.turnbacks_enabled()` from its `choose_runs` call. `best.map(|(i, _, _)| ..)`
     still fits the 3-tuple.

**Step 6. Tests**

1. **New, in wasm/stop_edit_tests.rs** (or turns_tests.rs, beside its `double_line`), from the scene library's
   `straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")])` (wasm/tests/scenes.rs:413):
   - **`t5916_end_stop_removed_keeps_running`**:
     - Set each track one way, opposite ways (`set_tracks_way`, R12), so no train reverses on its own track.
     - Line A-B-C-D with auto crossovers on.
     - Assert first that `CycleInput::route` for runs A-B-C finds no cycle. This proves the edit takes the unrouted
       path.
     - Then `take_stop(l, D)` returns 0; the line's stops are A, B, C; `check_line` is ok; and a turnback crossover
       now serves C (`line_crossovers` grew).
   - **`t5916_terminal_end_gets_scissors_after_routing`**: same scene, with C bought as a Terminal before the removal.
     Both arrival-side legs at C are there afterwards (`throat_crossover(&need, Some(false/true))` is `Some` for C's
     `TurnNeed`) and the line runs.
   - **If either shape doesn't reproduce in 2 runs** (a cycle closes on existing track anyway), stop and report the
     shape you need. Don't add switches.
2. **Restated only if they move:** tests that set auto off (`wasm/tests/util.rs:35` `auto_off`) and asserted pass 2's pick
   now see the proposer's pick. Name each one and its old and new pick in notes/T-5916.md. Don't relax an assert that
   the click is refused or offers crossovers.

**Step 7. Docs**

- **docs/track-rules.md**
  - Part A "Editing and turnbacks" (:36-40): after "A separate proposer runs after the plain search ...", add "A stop
    edit that closes no cycle on existing track lays the proposer's crossovers first and is then routed; a new
    Terminal end gets its scissors once the line has a route."
  - R46 Code: add `net/propose.rs` `propose_cycle`.
- **docs/track-and-service.md:1756-1758**: "...on the one cycle router: its cycle on existing track (`route_existing`
  + `line_cycle_cost`) where one closes, else the proposer's cycle with the crossovers it lays (`propose_cycle`)...".
- **docs/ui-building.md:1207**: the same clause.
- **notes/T-5916.md**: the worker's notes, the Deletes block below, and a pointer here.

## 3. Readers, found by search (owner first)

| Thing | Owner | Readers |
|---|---|---|
| `route_runs` (goes) | wasm/platforms.rs:367 | platforms.rs:451 (twice, `route_on_track_in`), :588 (`choose_runs` pass 2); `pick_best_runs` :1124 (gone with T-5971); doc mentions :364-366, :426, :533, :653, :735. No test calls it (private) |
| `route_on_track_in` / `route_on_track` (return `OnTrack`) | platforms.rs:431, :459 | :466 `route_existing_in`; :657 `plan_removal_ops`; :1085, :1090 `other_end_follows`; new direct calls in `commit_line_in` and `choose_runs` |
| `route_existing_in` / `route_existing` (same signature, no placeholder) | platforms.rs:465, :470 | :559 `choose_runs` (replaced), :739 `commit_line_in` (replaced); wasm/route_search.rs:265 `close_offer`, :324 `turn_offers` (both refuse a lap with a `cycle_gap` already: no change) |
| `plan_removal_ops` | platforms.rs:655 | platforms.rs:697; wasm/links.rs:1265 (station delete batch); wasm/onetrack.rs:290, :311 (one-track station; `plan_bad` already treats an empty path, and a placeholder failing the check, as bad) |
| `choose_runs` (loses `turnbacks_enabled` and the pass number) | platforms.rs:534 | wasm/lines.rs:1082, :1089; `pick_best_runs` (T-5971: platforms.rs:~1113). T-5877 will add `via_slot` (wasm/vias.rs) |
| `beats_choice` (no pass number) | platforms.rs:496 | platforms.rs:570; lines.rs:1091 |
| new `proposal` | platforms.rs | `choose_runs`, `other_end_follows` |
| new `OnTrack` | platforms.rs | `route_on_track_in`, `route_on_track`, `route_existing_in`, `plan_removal_ops`, `commit_line_in`, `choose_runs`, `other_end_follows` |
| new `unrouted`, `on_track_ok` | platforms.rs | `route_on_track_in`, `plan_removal_ops`, `commit_line_in` (three places); `route_existing_in`, `commit_line_in`, `choose_runs` |
| `lay_line` (routes a line sent with no path) | wasm/turns.rs:331 | crossovers.rs:1904 (`run_line_turnbacks_core`), :2491 (`apply_offer_inner`, a routed line: no change); mend.rs:99 (`mend_one`: lines with a path, no change); mend.rs:164 (`cycle_line`, fixtures and `bench::synth`: a fixture line with no path that closed nothing on load is now routed after its crossovers; 7 callers) |
| `write_cycle_runs` (bail) | turns.rs:288 | turns.rs:339 (`lay_line`); crossovers.rs:2160 and saves.rs:162 (both `force = false`: unchanged) |
| `ensure_terminal_scissors` / new `terminal_scissors` | turns.rs:406 | turns.rs:334 (moves into `terminal_scissors`); crossovers.rs:2159 (Terminal bought: lines with a path, via `line_turns`: unchanged) |
| `line_turns` | turns.rs:368 | :407, :409, :436; crossovers.rs:2148, :2158. All read a path; an unrouted line gives `[]`, as today |
| `run_line_turnbacks_core` (new unrouted check) | crossovers.rs:1860 | through `run_line_turnbacks_kind`: platforms.rs:706, :745, turns_tests.rs:266; through `run_line_turnbacks`/`_inner`: crossovers.rs:1818, exact_tests.rs:1406, vias.rs:85, :169. **`drop_line_via` (vias.rs:160-169)** can send a not-running line with no path: it is now routed when `lay_line` closes it, or refused `NoWayBack` (was: a silent commit that left it not running) |
| `route_exact_hops`, `route_hops_t` | net/paths.rs | lose their last callers in wasm/platforms.rs (:391, :393). Tests in exact_tests.rs still call `route_exact_hops`. Deleting them is T-5687's, not this landing's |

## Deletes

symbols: route_runs
net lines: <= -25

- **What goes:**
  - `route_runs` (43 lines);
  - `choose_runs`' pass 2 and pass 3 loops, merged into one (about -35);
  - three hand copies of an unrouted line;
  - `plan_removal_ops`' body;
  - the pass number in `beats_choice`;
  - `Arrived` from platforms.rs' imports.
- **What each removed thing held up, and what holds it now:**
  - **`route_runs`** gave a line that closed no cycle a path to sketch, so that `lay_line` could read its Terminal
    ends, removals kept running, and pass 1 could price a turnback-needing candidate. Now `lay_line` routes a line
    sent with no path (step 3), unrouted removals still go through it (step 2.2), and `choose_runs` prices such a
    candidate on the proposer's cycle (step 5).
  - **Pass 2 (turnbacks off: fewest placeholder entries)** matched what that commit stored: the placeholder, then a
    `NoWayBack` refusal and a `NeedCrossovers` offer. The offer is laid from the proposer's cycle, so pricing by that
    cycle now matches the commit.
  - **The pass order** (existing track before proposals) held nothing beyond the placeholder. With turnbacks on, a
    turnback-needing candidate was already ranked by raw cost in pass 1. Candidates that needed a lane change only
    reached pass 3; now they compete by raw cost too (see "On the edge" below).
- **Gate kind:** `--change delete`.

## 5. What the player will see

Almost nothing. Adding a stop past the end of a line, or removing an end stop where the new end has no way to turn
back, still lays the turnback the new end needs and leaves the line running, as today; what changes is inside the
game, which no longer stores a rough stop-to-stop route and repairs it afterwards. When the new end is a Terminal
station, its scissors are now laid just after the line's route is found instead of before, and the route is found once
more over them, so the line ends up with the same scissors. When a clicked station could go in several places, a place
that needs new crossovers is now compared on the round trip it really gets with them, so in rare cases a click picks a
different place than today. With automatic crossovers off, the crossovers a click offers are those of the quickest such
round trip, where before they were those of the place with the shortest rough route. Removing a waypoint from a line
that isn't running now either gets the line running or is refused with "no way back", where before it went through and
changed nothing. Moving a stop to another platform where the only route on existing track would reverse partway more
often than now offers or lays a crossover, as when no route exists; in the rare case where this used to go through, the
extra reversals were stored. No new player text, no changelog item.

In the plan check's words: rare different click placements where a place needs new crossovers (priced on the
proposed cycle instead of a rough route, auto-off offers included), and `drop_line_via` on a not-running line now
routes it or refuses `NoWayBack`.

## 6. Edit time

- **Commits:** the same `lay_line` run per edit as today. Each edit that closes no cycle skips two old hop searches
  (`route_runs`, with and without platforms).
  - A line sent with no path and with a Terminal end adds one `route_cycle` (the `terminal_scissors` check), and one
    more cycle write where scissors were laid.
  - No whole-world scan in a loop over stops, pairs or lines; no cache skipped; no whole-save work.
- **Clicks and hovers** (the hover runs the click since T-5875): a candidate that closes no cycle on existing track,
  or whose cycle the commit refuses, is priced by `propose_cycle` instead of `route_runs`.
  - Today pass 3 already runs `propose_cycle` on every candidate when none closes. What is new is proposing for the
    failing candidates when another one closes: at most the shortlist (4 slots, plus pinned variants on platform
    clicks, up to about 12).
  - This is **on the edge** for edit time. The guard is the scan counts in the stop rules (section 9).
- **`other_end_follows`:** one `propose_cycle` on an exact-line end move whose cycle does not close on existing
  track.

## 7. Derived state

None. The unrouted line exists only inside one edit's sketch. A removal can commit it not running, which is a state
lines already have.

## 8. Production files

- **Code:** wasm/platforms.rs, wasm/turns.rs, wasm/crossovers.rs, wasm/lines.rs (the `choose_runs`/`beats_choice`
  calls only).
- **Tests:** wasm/stop_edit_tests.rs (or wasm/turns_tests.rs) for the two new tests; any auto-off test restated per
  step 6.2.
- **Docs and notes:** docs/track-rules.md (Part A :36-40, R46 Code), docs/track-and-service.md (:1756-1758),
  docs/ui-building.md (:1207), notes/T-5916.md.
- **Untouched:** net/cycle.rs, net/propose.rs, net/validate.rs, world/, wasm/mend.rs, wasm/saves.rs, wasm/vias.rs,
  wasm/links.rs, wasm/onetrack.rs, app/.

## 9. Done commands, tests, fixtures, stop rules

- **Commands** (all allowed for Gemini, checked with `tools/worker_allowlist.py`):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` while working; `--full` once at the end, since a
    click may now pick another place.
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`, quoting the
    "drop end stop", "stop hover" and "stop click" lines.
  - `node trainworld/checks/track-rules.mjs --enforce`
  - `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5916-plan.md`
  - No WASM build, no typecheck, no game run, no benchmarks (budget row "Trip figures, sim"). Stored cycles on load
    are untouched: `write_cycle_runs` with `force = false` and `mend_one` behave as before. So the orchestrator's NYC
    figure diff at landing should show no change.
- **Must hold as they are:**
  - wasm/stop_edit_tests.rs `t5685_click_path_is_the_commit`, `t5545_open_line_end_is_one_stop_on_removal_and_click`;
  - wasm/plats_tests.rs `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks` (both cases);
  - exact_tests.rs `t5971_platform_click_past_end_keeps_old_end_both_ways` (from T-5971);
  - turns_tests.rs `t5415_terminal_scissors_with_tail`, `t5415_terminal_facing_leg_used`, `t5415_terminal_ports`;
  - crossover_tests.rs `t5462_terminal_overlapping_x_scissors`, `t5181_four_track_terminal_local_and_express_plain_click`,
    `t5350_terminal_upgrade_two_way_scissors_and_both_platforms_invariant`;
  - wasm/stop_pass_tests.rs `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`;
  - runs_tests.rs `t5416_can_equals_click_and_dry_is_clean`, `t5475_previews_leave_the_game_as_it_was`;
  - quad_edit_tests.rs `drop_stop_end_line_and_stop_passed_keep_the_path`; tests/quad_tests.rs
    `removing_past_a_station_stops_at_its_platform_end`;
  - world/impact_tests.rs and wasm/mend_tests.rs as a whole.
- **Fixtures to copy:**
  - wasm/tests/scenes.rs:413 `straight` (Scene 9, for the new tests);
  - wasm/tests/scenes.rs:111 `double_line` (Terminals with scissors);
  - wasm/plats_tests.rs:281 `quad_stations`;
  - wasm/stop_edit_tests.rs:25 `y_fixture`, :88 `detour_fixture`;
  - wasm/turns_tests.rs:30 `double_line(auto, l)`.
- **Stop rules:**
  - **Scan counts** in `edit_scans_real_nyc` ("drop end stop", "stop hover", "stop click") are compared with master's
    from the same test. Its comment records them (scan_tests.rs:10-11: drop end stop 1 5 0 6 2 7, stop hover
    0 0 0 0 0 4, stop click 1 6 0 6 4 11), and they are deterministic. If any count is higher, stop and report the
    scan, the old and new count, and which shortlisted candidates closed no cycle on existing track. Don't raise
    `BUDGET`. Seconds are printed, not a stop rule (the `MOST_SECS` backstop stays).
  - **A click test that picks another place** (stops in another order or another platform): stop and report the test,
    both picks and both costs. Don't add a pass back, and don't relax the assert.
  - **A removal that no longer runs** where it ran before: stop and report the shape.
  - **A test that fails because a fixture line built with `cycle_line` is now routed**: report it. That is the change
    in section 3, not a fault to patch around.
- **Budget row:** Trip figures, sim. The Rust suite, `--full` once at the end.

## 10. Estimate and builder

- **Similar landings, launch to landing:**
  - T-5682 111 min (delete, +171/-180);
  - T-5875 80 (+112/-122);
  - T-5661 63 (delete, +103/-157);
  - T-5475 63 (delete, +223/-278);
  - T-5667 128 (+297/-238).
- **This task:** about +160/-150 lines, including about 90 lines of tests. **About 110 minutes**, one landing.
- **Builder:** Gemini Neon, with the usual review at Code written.
- **No safe split.** `route_runs` has readers on both the commit side (steps 1-4) and the click side (step 5), so
  both go in one landing. If step 5 moves a click test, stop per section 9 and hand back. The orchestrator decides
  whether step 5's ranking needs its own design round.
- **Rebase and launch order:**
  - **After T-5971 lands.** Nothing here touches T-5971's hunks (plan_click's extension candidates :1007-1070,
    `pick_best_runs` :1098-1140, exact_tests.rs). The overlaps are one line each: both edit the platforms.rs import at
    :7-8 (keep T-5971's `runs` import line, and drop `Arrived` from the `net` one), and T-5971's `choose_runs` call in
    `pick_best_runs` loses its `self.turnbacks_enabled()` argument (step 5.4).
  - **Not alongside** T-5684 (`route_on_track_in`, `simple_split`), T-5686 (lines.rs `best_runs`) or T-5877 (a new
    `choose_runs` caller in vias.rs). The one that lands second re-greps. If T-5684 lands first and the split step in
    `route_on_track_in` is gone, step 1.4 is only the tail.
  - T-5687 waits on this landing. `route_exact_hops` loses its last production caller here.

## For the orchestrator

- **Not what the T-5486 plan's L2 line said, in one place:**
  - Removals already keep running today, through the placeholder. The work is to keep that once it goes (step 2.2),
    not to add it.
  - The click side (step 5) is also part of `route_runs`' readers. That plan didn't name it.
- **On the edge, not a question for her:** a candidate needing a new lane-change crossover now competes with ones that
  close on existing track by raw cost. Today only turnback-needing candidates did, through the placeholder. R30's
  20 s margin applies inside one candidate's cycle, not across candidates. Applying it across candidates would be a
  new rule, so it was left out.
- **Tell Anita after landing:** nothing to test by hand. A click that needs crossovers is now compared on its real
  round trip, and a Terminal end added by an edit gets its scissors after the route is found.

VERDICT: simplest
edit time ok (one propose_cycle per shortlisted candidate that closes no cycle on existing track; on the edge for clicks and hovers, guarded by edit_scans_real_nyc's counts against master's)
derived state: none
visible: rare different click placements where a slot needs new crossovers (priced on the proposed cycle instead of the placeholder, auto-off offers included), and drop_line_via on a not-running line now routes it or refuses NoWayBack; a platform move whose on-track cycle adds reversals goes to the planner
limits: ok (route_runs, pass 2 and the pass order each say what they held up; stop rules compare scan counts with master's, no fixed speed number)
gaps: batch station deletes (links.rs, onetrack.rs) still lay no turnbacks and leave a line whose new end can't turn not running, as before; T-5687 deletes route_exact_hops after this
