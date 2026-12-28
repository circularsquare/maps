# T-8115 plan: a waypoint one row off its place no longer runs the route search to its limit

**Call made mid-build, 12-28 08:45 (orchestrator, accepting t8115's last report):** The rule that lands: a trip found under a time limit that waits on something unbuilt may hide a slower built one (`may_hide`), so the search runs once more without the near limit; the built-only test I had approved is not built, since it leaves waypoints out. Accepted with it: where every trip waits, an edit costs 1.65 to 1.7 times master's work (1 to 2 s on the typical save), over the 10% I had set, and a running line with a near waiting trip gets no speedup. The waypoint on or behind blueprint track that freezes the big save is on master too and is its own task.

Built on T-7781's tree (`t7781`), which lands first. Paths below are under `trainworld/sim/src/track/` unless whole.

**Read this first: it removes the runaway, not all of the wait.** Expected click in plain WASM: line 227 about 33 s -> 5 s, line 35
about 43 s -> 15 s. These are worked out from counted states, not measured on a build of the fix. What is left is a different fault
(see "What stays slow"). Size: about 100 lines of code and 50 of test.

## Asked during the build: the player takes a new crossover out (track lead, 12-28; by reading, nothing run)

**Keep it as built.** On a line whose waypoint makes it double back, with its only existing trip over twice the least time, the game lays another crossover 20 m along when the player takes one out, and goes the long way once that is out too.

- R63 keeps the game off the same spot only. A line with no other way already gets its crossover somewhere else when one is taken out (`lay_input` puts that candidate aside and searches again). A way of over twice the least time now counts the same.
- A condition for that one click wouldn't last: the line's next stop edit has the near limit again and would lay the crossover then. To last, it would have to hold for every line with a removed crossover.
- It would also bring the full search back on just that click, where the line may have no trip left on its track: the runaway this task removes.
- A player who wants no crossover takes the second one out as well, or switches automatic crossovers off.

**`end_trip` is right as a rule:** what is laid stays only if the final trip crosses it, the same as `T-7751-plan3.md`. The review looks at one thing: that it never takes off a crossover the line waits for (`waits_for`), on a running line with a planned station at its end.

## The cause

- `Pass::search` (`net/cycle.rs`) looks for a trip on existing track. With a waypoint one row late, the line must double back, and on
  existing track the search finds no trip. It then runs until its memory limit, `CYCLE_SETTLE_MAX` (3,600,000 labels).
- **It happens twice per click**: in `price_vias` (`wasm/vias.rs`), which has no limit where there is only one place to try, and again
  in `existing_cycle` at the start of `lay_input` (`wasm/turns.rs`), because the waypoint edit hands no answer on.
- The answer the player gets is the crossover trip, which `propose_cycle` finds in about 69,000 states (line 227).
- Why nothing stops it: `broken_hop`, the early "no way" proof, leaves waypoints out. `build_aims`' estimate (`net/aims.rs`) counts any track in
  any direction, so it doesn't know the line has to turn. The search went on from 15,167 s to 195,140 s of trip time.

Counted on the big save (temporary counter in `Pass::search`, plain WASM in Node; row 47 and row 77 are the right rows):

| Line, row | Click | States, all searches | Largest search | Trip on existing track | Least time |
|---|---|---|---|---|---|
| 227, 46 | 5.0 s | 809,169 | 256,787 | 25,599 s | 14,837 s |
| 227, 47 | 0.1 s | 4,514 | 1,136 | the right row | |
| 227, 48 | 36.0 s | 7,645,472 | 3,599,531, twice | none found | 15,167 s |
| 227, 49 | 37.8 s | 7,647,786 | 3,599,511, twice | none found | |
| 35, 76 | 9.2 s | 1,508,906 | 351,137 | 39,609 s | 21,645 s |
| 35, 77 | 0.4 s | 9,670 | 1,392 | the right row | |
| 35, 78 | 43.3 s | 8,743,836 | 3,350,499, twice | none found | 22,006 s |
| 35, 79 | 45.7 s | 8,776,956 | 3,366,983, twice | none found | |

States settled when the search passes a multiple of the least time:

| Line, row | 1.5 times | 2 times | 3 times | today |
|---|---|---|---|---|
| 227, 48 | 22,878 | 124,724 | 458,818 | 3,599,531 |
| 35, 78 | 67,832 | 250,312 | 629,404 | 3,350,499 |

**The freeze is real for a player:** arm "Add a waypoint" on a row, click track elsewhere. `lineTool.ts` `addVia` sends the row, and
`add_line_via_at` runs this.

## The rule

> For a trip with a waypoint, where the game may build crossovers: look on existing track up to twice the trip's least possible
> time, then for a trip with new crossovers, and only then on existing track without a limit.

Twice the least time means the line may waste up to one whole extra round trip. The limit is in trip time, so the answer is the same
on every computer. The least time is `Network::cycle_floor`, which exists. A click with several possible places has one limit for all of
them: twice the least of their least times.

**A cut search can't be mistaken for "no way", because it is never stored.** `Known` and `CycleSeed` hold only finished answers, as they do
today (`route_with` already drops the seed of a cut search). So no stored answer needs a flag or a third case, and their types don't change.
The price is that a cut near search may run a second time in one click: 125,000 to 250,000 states, in the figures below.

**Why nothing simpler works**
- *Hand the first answer on, so it isn't searched twice*: halves the wait, still about 20 s.
- *An answer type with three cases (a trip, no way, not known yet)*: safe too, but every reader of the stored answers changes.
- *Teach `broken_hop` about waypoints*: built twice in a scratch tree. Same lines, but still 33 to 37 s. The proof can't say no, because
  it finds a way with the waypoint reached on the other track.
- *A lower state limit*: makes the answer depend on the size of the network, and gives up on trips found today.
- *Limit to the crossover trip's time*: needs the crossover search on every waypoint click, and changes which trip wins.

No track rule row is added, removed or reworded. R25, R36 and R53 stay as they are.

## What changes, by function

1. **`net/cycle.rs`, new `near_limit`**, beside `route_cycle_bounded`: twice `cycle_floor` for a trip with a waypoint. No limit without a waypoint or
   without a floor (`no_partway`). It is the one owner of the rule. It shares its `HopBounds` with the search that follows.
   Every caller drops a trip over this limit in all test modes, also under `Bound::Off`, which ignores limits: this limit is a rule, not a
   shortcut, and `Bound::Check` compares the two modes.
2. **`wasm/vias.rs` `price_vias`**: a single place gets its floor too. With Auto-build crossovers on, the steps are: least + 60 and
   least + 600 (each only where under twice the least), twice the least, the crossover pass, no limit. A trip found at the twice step is
   taken: the "too near the limit, look further" test must not send it on to crossovers. With the setting off: the steps of today.
   Both halves of its `Bound::Check` comparison run the same steps up to the same last limit.
   `ViaAsk` holds the setting (`auto_crossovers`), so a kept pick can't outlive a change of it, and `via_slot` reads it there.
3. **`wasm/vias.rs` `try_via`**: where the crossovers of a pick can't be laid, it searches that place on existing track without a limit and, if there
   is a trip, commits it the way it commits a pick with runs. This is needed: `sketch_pending` says no when nothing was laid, so the
   crossover plan alone would refuse a trip today's game takes.
4. **`wasm/turns.rs`, new `existing_near`**, beside `existing_cycle`: the stored answer if there is one, else a search up to `near_limit`. It
   stores the answer only if the search wasn't cut. "None" from it means "none near", and only these three read it, all for an edit (`MidRun::Lay`):
   - `lay_input`, each round.
   - `lay_rest`, where "none" already means "lay them one at a time".
   - `terminal_scissors` when `lay_line` calls it. It runs before `lay_input`, so a full search there would bring the runaway back.
5. **`wasm/turns.rs` `lay_input`, its ends**: before it says no trip closes (its three ends without a closed trip), it asks `existing_cycle`, the full
   search. If that finds a trip, the edit is fine. Where the crossover search itself returns a trip with nothing to lay, it takes the
   existing trip from `existing_cycle` too, so `lay_far_end` still gets its turn. If the near search wasn't cut, the full answer is
   already stored and costs nothing.
   `write_cycle_runs` keeps asking for the full answer. Loading, mending and `relay_broken` keep the full search throughout.
6. **`wasm/slot_price.rs` `price_slots`** (stops): each place is routed up to the lower of its limit and `near_limit` (no near limit with Auto-build off).
   - Cut, and crossovers give no price: route it again up to its own limit, as today. Without this the place would be dropped.
   - Cut, and it wins over crossovers: today it is routed again without a limit. That becomes `near_limit`, or the runaway is back.
7. **`wasm/platforms.rs` `commit_order_body`** (stops): asks `route_on_track` up to `near_limit`. `route_on_track` uses the kept route whenever it is given one,
   and its test check searches afresh without a limit where the kept route is a trip, else up to `near_limit`. An unrouted line there means "lay
   crossovers for it", and `lay_input` still ends with the full search.

If a near search is cut and the crossovers can't be laid, the player still gets today's answer. No refusal is added (Goals Track 4 and
9 are untouched).

## Other edits that reach the same case

From reading, except the rows, which were counted.

| Edit | Same case? | After |
|---|---|---|
| Waypoint a row off, moved waypoint, free click on track | yes, `price_vias` | covered |
| Stop added a row off, or moved, on a line **with** a waypoint | yes, `price_slots`, `commit_order_body`, then `lay_input` | covered |
| The same on a line without a waypoint | no: `broken_hop` proves "no way" | unchanged |
| Undo, redo | no: they don't route (`world/history.rs` `Apply::Restore`) | unchanged |
| Opening a save | only a line with no working route and a stranded waypoint | unchanged on purpose (goal Saves 1) |
| Taking a waypoint out (`drop_line_via`) | possible, if one left is out of order | unchanged: a cut there would keep the old path |
| One way line, or waypoint on the wrong way's track | yes, same search | covered; a one way loop's floor may be missing, then as today |

Stops and waypoints: both get the same rule. They still differ in one thing, unchanged here: a stop weighs crossovers against existing track by
cost, a waypoint takes existing track first.

## Readers of what changes

- `existing_cycle`: `turns.rs` 777 (to `existing_near`), 816, 898 (to `existing_near`), 945 (`write_cycle_runs`, full), 973 (`terminal_scissors`: near from `lay_line`,
  full from `relay_broken`).
- `lay_input`: `crossovers.rs` 822, `turns.rs` 1013 (both edits), `detour.rs` 187 (has its full answer stored), `turns.rs` 1106 (`relay_broken`).
- `price_vias`: `vias.rs` 272, 282 (`via_slot` only). `ViaAsk`: `vias.rs` 64 to 70 (`stop_memo.via`).
- `route_on_track`: `platforms.rs` 1247 only; it ignores the "cut" it gets back. `route_base`: `platforms.rs` 789, `slot_price.rs` 297.
- `RouteMemo`: made in `slot_price.rs` 306, passed through `order_table.rs`, read by `route_on_track`.
- Not changed: `Known`, `CycleSeed`, `route_with`, and the check in `existing_cycle` that a stored answer equals a fresh one.

## Deletes

- `price_vias`' special case that gives a single place a floor of 0.
- `route_on_track`'s condition that a kept route counts only without a limit.

## What the player will see

Putting a waypoint in a row that makes the line double back no longer stops all edits for most of a minute. The line comes out
the same in all eight rows counted.

**When the answer can change:** only if the trip on existing track takes over twice the least time and a new crossover gives another.
Today a waypoint takes the very long trip; after this the line gets the crossover, as a blueprint. With a free click the
waypoint may also take another of its possible places. In the counted rows the longest existing trip was 1.83 times the least (line
35, row 76), so it stays. For a stop, the crossover trip must also be the quicker one, as today; only the platforms it starts from can differ. A line already running is never rerouted by this.

## What stays slow

- States left, worked out: line 227 row 48 about 0.7 million (from 7.6), line 35 row 78 about 2.5 million (from 8.7). Rows 46 and 76 don't
  change.
- What is left is the crossover search, up to 305,000 states each, five times on line 35. The estimate doesn't know about the doubling back, so
  every stop before the waypoint is searched wide.
- **Follow-up worth a task:** an estimate for the hop with the waypoint that knows which way trains go. Not designed or measured here. It is what
  would bring line 35 under a few seconds.

**The hover in a row: no, it can't come back with this.** Expected about 14,000M instructions on line 227 (limit 2,924M) and about 60,000M on line
35 (limit 7,892M), scaled from T-7781's counts by states. Even the third row hover, which has no runaway, is over the limit today (16,610M
and 13,725M). It needs the follow-up.

## Not asked for

Nothing is added. No player text and no wiki change. The builder adds one raw changelog item.

## Done when

1. On the big save, the eight rows above give the same line as master in the same run (path, tracks and waypoints).
2. No search in those eight clicks reaches `CYCLE_SETTLE_MAX`, and rows 48, 49, 78 and 79 settle fewer states in total than master's. Count with a
   temporary counter, taken out before landing. `artifacts/trainworld/scratch/t8115/rows.mjs` is the click script: copy it to your own
   tree's scratch folder and change the tree name in it.
3. The test below passes, with the crate's other tests: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`.
4. `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`: no edit does more work than on master, beyond what the tool allows.

**One test:** more cases in `t7727_a_waypoint_takes_a_place_it_can_build` (`wasm/vias_tests.rs`, rule R53), on `detour_line`, whose tracks are double: a
waypoint put one row late, so the line must double back. Its switch `REFUSE_PLACES` is no use for the last case: it stops `try_via` before anything is laid.

| Scene | Expected | On master |
|---|---|---|
| No place to turn on the way | the same line with `Bound::On` and `Bound::Off`; fewer states with `On` (`Network::take_search_counts`) | the count fails |
| The same, with a crossover far past the last stop, so the existing trip is over twice the least | the line takes a new crossover | fails: it goes the long way |
| As above, but the player took that crossover out (`drop_auto_crossover`) and adds the waypoint again | the line runs the long way | passes |

The last row is the one that proves the full search still happens. If the game finds another spot for the crossover there, take that one out as well.

**Stop and report** if any of the eight lines differs from master, or if an existing test expects a trip this changes.

## Order, builder, estimate

- **The track lead decides the order with its crossover promise change**, which also touches `net/cycle.rs`. There this plan only adds `near_limit`; the
  overlap to look at is `lay_input` and `lay_rest`.
- **T-7805 edits the same `via_slot` and `price_vias`** and plans one list of limits for both passes. It is held behind T-8017. Land
  T-8115 first; T-7805 then builds on this order.
- **Builder: Claude Opus.** A wrong reading of "none near" changes routes without an error, in code with several fallbacks.
- **Edit time:** clicks in the right row do one extra floor, which the search's own estimate already works out: share it.
- **Derived state:** none kept.
- **Estimate:** 100-130 min, about +100/-20 lines of code and 50 of test (T-7735, one of these functions: +44/-11).
- **A smaller version** (items 1 to 5, about 70 lines) would leave stops added or moved on a line whose waypoint makes it double back: still a full search
  for each, by reading. I'd build all of it: it is the same rule, and stops and waypoints should work the same way.

## Production files

- `trainworld/sim/src/track/net/cycle.rs#route_cycle_bounded` (only the new `near_limit` beside it)
- `trainworld/sim/src/track/wasm/vias.rs#ViaAsk#price_vias#via_slot#try_via`
- `trainworld/sim/src/track/wasm/turns.rs#existing_near#lay_input#lay_rest#terminal_scissors#lay_line` (`existing_near` is new)
- `trainworld/sim/src/track/wasm/slot_price.rs#price_slots`
- `trainworld/sim/src/track/wasm/platforms.rs#route_on_track#commit_order_body`
- `trainworld/sim/src/track/wasm/vias_tests.rs#t7727_a_waypoint_takes_a_place_it_can_build`
- `trainworld/docs/track-and-service.md` (the waypoint paragraph: the order of the three searches)
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

VERDICT: simplest that removes the runaway. Handing the first answer on is simpler, but leaves about half the wait.
