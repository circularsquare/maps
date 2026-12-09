Write is turned off in this session, so I couldn't save the plan file. Everything is below for the orchestrator to save. I only read code; nothing was edited or run. Master is the base, and "tree" means `.tw-trees/t5685`. Paths are under `trainworld/sim/src/track/`.

## Simplest model first

- **Root cause.** An open line stores its shared end twice: run 0's arriving copy and run 1's departing copy.
  - `share_ends` (runs.rs:768-790) copies the arriving copy, pin included, onto the departing one.
  - When a click extends the line past that end, the departing copy becomes a through stop in run 1.
  - It still carries run 0's arrival side as a pin, which nobody chose for that direction.
  - So run 1 can only stop there by reversing (`stand_at` refuses another side, runs.rs:57-60), or it duplicates run 0's platform and the commit refuses it (`exact_stops_has_new_dup`, runs.rs:160-198).
  - Pricing never checked for the duplicate, so hover and click disagreed.
- **Fix inside T-5685.** When a shared end stops being an end, its departing copy goes Auto and the router settles it. The arriving copy keeps its pin.
  - This is one small function, called in the prep step that pricing and commit already share (where `unset_moved_kind` runs now).
  - With it, [s0, t, b3] routes with no reversal and wins on cost, so no reversal slot can win and nothing needs a special case.
- **On the edge.** The release step only exists because the shared end is stored twice. The simpler model stores the pin once, on the arriving copy.
  - The existing Auto role reset in `keep_role` (runs.rs:337-343) would then free the departing copy with no new code.
  - But it changes how runs are stored, so it is its own landing, not T-5685. It touches `share_ends`, `pin_with_twin` (platforms.rs:348), the step 2a pin reads (platforms.rs:700-709), the pin column in `line_visits` (lines.rs:190), and the rule that every stop of an exact line is Pinned (lines.rs:162-167).

## Q1: t's side, and what the click does

- **What t is.** In the fixture, both copies of t are `Pin::Pinned`.
  - `set_line_exact` pins every stop (lines.rs:162-167) at the side `settle_auto` read off the routed path (:157-161).
  - On a real exact line the ends are Pinned the same way, through `pin_with_twin` on both copies (platforms.rs:348-353).
  - So `Pin` can't tell "the player picked it" from "the router settled it and exact mode froze it".
- **Why that doesn't decide the answer.** R22 says the arriving copy's pin wins at a shared end, and `share_ends` (runs.rs:769) writes it over the departing copy. The departing copy was never a separate choice. What the player picked is "trains arriving at t stop at (side X, place)".
- **The answer is the same in both cases: commit [s0, t, b3].**
  - Run 0's t keeps (X, place), Pinned. Nothing the player clicked flips (her 12-09 call).
  - Run 1's t, the former departing copy, becomes Auto (`EXACT_ONLY`, no place) and the router settles it.
  - In track-rules order: the player act is kept whole, existing rails stay put, and the cheapest choice settles the copy that has no player act.
- **Refusal.** Only where run 1 can't stand at t at all once freed. The hover is empty and the click gets the existing `LinePath` reason ("no route", shown as `stopMarkers.platNoRoute`, lineTool.ts:280). No new string.
- **[s0, b3, t] loses on cost either way**, because each new partway reversal is charged max(300 s, 2 × cycle).
- **Platform clicks have the same cause** (master platforms.rs:856-904).
  - Today candidate 1 (t kept in both runs) is always filtered out as a duplicate, so candidate 2 or 3 wins and t is served one way only.
  - After the release, candidate 1 routes, but 2 and 3 are still cheaper by one dwell and would still win.
  - So 2 and 3 are tried only when no keep-both candidate prices. This is the same two-stage pattern as the `pinned` fallback in step 3 (:786-795).

## Q2: one duplicate predicate

- **Home.** runs.rs, beside `exact_stops_has_new_dup`:
  `impl Network { pub fn new_dup_refused(&self, id: u32, d: &LineData, allow_dup: bool) -> bool }`.
  It returns `d.exact && rail && !allow_dup && exact_stops_has_new_dup(self, line_runs(id) or empty, &d.runs)`.
- **Callers:**
  1. `route_existing_in` (tree platforms.rs:458; master `route_existing` :453). It gains an `allow_dup` argument and filters next to `runs_turn_back_past_end`, so pricing checks the routed runs the same way the commit does.
     - `commit_line_in` passes its own value (tree :696, master :577).
     - `route_search.rs:265` and `:324` pass false.
     - `choose_runs` pass 1 passes false.
  2. crossovers.rs:1870-1878. This one stays, because `run_line_turnbacks` (:1818) gets there with raw data.
  3. The crossover planner, crossovers.rs:2313.
  4. `choose_runs` passes 2 and 3, on the raw candidates (tree platforms.rs:540-575).
- **Copies deleted:**
  - tree platforms.rs:510;
  - the duplicate half of master platforms.rs:903 (tree :1019), once `plan_click` prices through `choose_runs`.
- **Commits that allow a duplicate stay as they are** (found by grep): `order_stops` (lines.rs:93), `set_line_one_way` (lines.rs:935), `add_stop_after` (platforms.rs:320).
- **Where the release lives.** `settle_edit(net, id, &mut d, keep_kind)` replaces `unset_moved_kind` at its call sites. It runs `unset_moved_kind`, then `runs::free_passed_ends(old, &mut d.runs)`.
  - `free_passed_ends` acts on open two-way runs only.
  - Callers: `commit_line_in` (tree :645), the three passes of `choose_runs` (tree :508, :545, :563), and the relaxed fallback in `add_stop_with` (tree lines.rs:1116-1119).
- **Commit refusals that pricing doesn't apply.** All of them are decided after something is applied or laid, so pricing can't check them on the candidate:
  - `OneTrackStop` (net/validate.rs:467, :476, :491) and `NoWayBack` (:418, :430), which hand off to the planner (tree platforms.rs:706-709). The check reads the stored line's kind and shape (validate.rs:412, :449, :462), so it isn't pure on the candidate.
  - A line left broken after the commit: `take_back`, then `LinePath` (crossovers.rs:1889-1896).
  - `NoRoomForCrossovers` from `lay_line` (crossovers.rs:1899, :1907-1913).
  - With turnbacks off (a non-default setting), `cycle_on_track` re-routes after a `NoWayBack` trial (crossovers.rs:1843-1858, :1903) and commits a different cycle from the one priced.
  - `fit_kind` (:1879) changes dwell and turnaround only. The cost moves, the path doesn't.
  - These belong to T-5875. T-5685's invariant names them as its exceptions.

## Q3: the test, invariant only

- **Fixture.** `y_fixture` (stop_edit_tests.rs:25) for the restored subcase. It isn't in docs/test-scenes.md, and moving it there is T-5599's job.
- **Library scene to add:** `single_loop()`, whose East is a one-platform single-track end that trains turn back at.
  - The test extends it as a player would: the route tool from (6000, 0) to (8000, 0), then a station at 7700.
  - Then it sets the line exact and clicks the new station.
- **`check_click`:**
  - Empty hover: the click must be refused (`code != 0`), give a crossover offer, or lay track (edge count grew).
  - Non-empty hover: `code == 0`, the committed stops equal the hovered stops, and the committed path plus return equals the hover.
- **Subcases:**
  - Exact y line restored to `[s0, t]`, then clicks b3, b1, b2, s1. Afterwards the stops are `[s0, s1, t, b1, b2, b3]`, run 0's t keeps its pinned side, t is in both runs, and there are no reversals.
  - In the `single_loop` case, East keeps its pinned side in run 0 and both runs stop there.
  - Delete the subcase that writes down whichever slot the router picked (tree :331-341).

## Amended plan section (replaces Steps items 3, 4 and 6 where they differ)

1. runs.rs: add `free_passed_ends` and `new_dup_refused`.
2. platforms.rs:
   - `settle_edit` replaces `unset_moved_kind` at its call sites;
   - `route_existing(_in)` gets `allow_dup` and the duplicate filter;
   - `choose_runs` passes 2 and 3 use the predicate;
   - the :510 copy goes.
3. crossovers.rs:1870-1878 and :2313 call the predicate.
4. route_search.rs:265 and :324 pass false.
5. lines.rs: the relaxed fallback calls `settle_edit`.
6. L1b only, in `plan_click`:
   - terminus candidates 2 and 3 (master :866-875, :886-895) are tried only when candidate 1 doesn't price;
   - the duplicate half of :901-904 goes.
7. Tests as in Q3.
8. docs/track-rules.md gets a new row: `E21 | When a shared end becomes a through stop, its departing copy turns Auto and the router settles it. | exception to R22 | runs.rs free_passed_ends | wasm/stop_edit_tests.rs t5685_click_path_is_the_commit`. Plus one sentence in track-and-service.md section 6.1, and notes/T-5685.md.

**Files:** runs.rs, wasm/platforms.rs, wasm/crossovers.rs, wasm/route_search.rs, wasm/lines.rs, wasm/stop_edit_tests.rs, docs/track-rules.md, docs/track-and-service.md, notes/T-5685.md.

**What the player will see:** On an exact line, clicking a station past an end makes it the new end, and the old end becomes a stop in both directions. Trains heading out still stop at the platform the player picked there, and trains coming back stop at the platform on the side they come in by. Before, the hover drew a path but the click said there was no route. Clicking a platform past an end now keeps the old end served both ways too; before, it lost one direction.

**Estimate:** the plan's 100 min plus about 80 for this (release and predicate 35, test 25, the L1b change 10, docs 10), so about 180 in all. That is past 150, so it splits:
- **L1a, about 130 min:** best_runs, hover, scan phases, release, predicate, test, docs.
- **L1b, about 50 min:** plan_click onto choose_runs, terminus candidates demoted, the :903 copy removed.
- The apply-time refusals go to T-5875.

VERDICT: simplest (PASS). On the edge: storing a shared end's pin once, on the arriving copy, would make the release step unnecessary. File that as its own landing.
