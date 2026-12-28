# T-8115 plan: a waypoint one row off its place no longer runs the route search to its limit

Built on T-7781's tree (`t7781`), which lands first. Paths below are under `trainworld/sim/src/track/` unless whole.

**Read this first: it removes the runaway, not all of the wait.** Expected click in plain WASM: line 227 about 33 s -> 5 s, line 35
about 43 s -> 15 s. These are worked out from counted states, not measured on a build of the fix. What is left is a different fault
(see "What stays slow").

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
on every computer. The least time is `Network::cycle_floor`, which exists.

**Why nothing simpler works**
- *Hand the first answer on, so it isn't searched twice*: halves the wait, still about 20 s. (Done here as part of the fix.)
- *Teach `broken_hop` about waypoints*: built twice in a scratch tree. Same lines, but still 33 to 37 s. The proof can't say no, because
  it finds a way with the waypoint reached on the other track.
- *A lower state limit*: makes the answer depend on the size of the network, and gives up on trips found today.
- *Limit to the crossover trip's time*: needs the crossover search on every waypoint click, and changes which trip wins.

No track rule row is added, removed or reworded. R25, R36 and R53 stay as they are.

## What changes, by function

1. **`net/cycle.rs`, new `route_cycle_near`**, beside `route_cycle_bounded`. It searches up to twice `cycle_floor` and says whether it was cut short.
   Without a waypoint, or without a floor (`no_partway`), it is `route_cycle` as today.
2. **`wasm/vias.rs` `price_vias`**: find the floor for a single place too. The order becomes: the two small limits it has, twice the
   least, the crossover pass, no limit. With Auto-build crossovers off, the no-limit pass stays before the crossover pass, as today.
   `via_slot` passes the setting in.
3. **`wasm/turns.rs` `existing_cycle` and `lay_input`**: for an edit (`MidRun::Lay`), each round asks near. Where `lay_input` would end with no
   closed trip after a near search was cut, it goes around once more without the limit. `Known` and `CycleSeed` also hold
   "cut short", so such an answer is never read as "no way". `write_cycle_runs` and `terminal_scissors` ask near, then without
   the limit where that was cut. Every other `MidRun` (loading, mending) searches as today.
4. **`wasm/vias.rs` `try_via`** hands the pick's answer on as the seed where the input is the same one. The crossover plan drops platform
   picks (`without_plats`), so it may not match: then the near search simply runs again (125,000 to 250,000 states).
5. **`wasm/platforms.rs` `commit_order_body` and `wasm/slot_price.rs` `price_slots`**: where they ask `route_base` with no limit, they ask near when crossovers may be built.
   `price_slots` searches again without a limit when a cut place wins by crossovers: a near cut must not set that off, or the
   runaway is back.

If a near search is cut and the crossovers can't be laid, the player still gets today's answer. No refusal is added (Goals Track 4 and
9 are untouched).

## Other edits that reach the same case

From reading, except the rows, which were counted.

| Edit | Same case? | After |
|---|---|---|
| Waypoint a row off, moved waypoint, free click on track | yes, `price_vias` | covered |
| Stop added a row off, or moved, on a line **with** a waypoint | yes, `commit_order_body` then `lay_input` | covered |
| The same on a line without a waypoint | no: `broken_hop` proves "no way" | unchanged |
| Undo, redo | no: they don't route (`world/history.rs` `Apply::Restore`) | unchanged |
| Opening a save | only a line with no working route and a stranded waypoint | unchanged on purpose (goal Saves 1) |
| Taking a waypoint out (`drop_line_via`) | possible, if one left is out of order | unchanged: a cut there would keep the old path |
| One way line, or waypoint on the wrong way's track | yes, same search | covered; a one way loop's floor may be missing, then as today |

Stops and waypoints: both get the same rule. They still differ in one thing, unchanged here: a stop weighs crossovers against existing track by
cost, a waypoint takes existing track first.

## Readers of what changes

- `existing_cycle`: `turns.rs` 777, 816, 898 (`lay_rest`), 945 (`write_cycle_runs`), 973 (`terminal_scissors`). In `lay_rest`, "cut" means "can't judge
  yet", its present `else` answer.
- `Known` / `CycleSeed`: `turns.rs` 134-137, 245, 1006, 1101; `crossovers.rs` 14, 238, 286, 810, 821; `platforms.rs` 700, 739, 788, 793; `detour.rs` 186. The
  answer in `detour.rs` is a full one.
- `price_vias`: `vias.rs` 272, 282 (`via_slot` only). `lay_input`: `crossovers.rs` 822, `detour.rs` 187, `turns.rs` 1013, 1106.
- `route_base`: `platforms.rs` 789, `slot_price.rs` 297.
- Owner of the rule: `route_cycle_near`. No caller works out the limit itself.

## Deletes

- `price_vias`' special case that gives a single place a floor of 0. Nothing else.

## What the player will see

Putting a waypoint in a row that makes the line double back no longer stops all edits for most of a minute. The line comes out
the same in all eight rows counted.

**When the answer can change:** only if the trip on existing track takes over twice the least time and a new crossover gives another.
Today a waypoint takes the very long trip; after this the line gets the crossover, as a blueprint. With a free click the
waypoint may also take another of its possible places. In the counted rows the longest existing trip was 1.83 times the least (line
35, row 76), so it stays. A line already running is never rerouted by this.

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
   temporary counter, taken out before landing. `artifacts/trainworld/scratch/t8115/rows.mjs` is the click script; change its tree name.
3. The test below passes, with the crate's other tests: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`.
4. `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`: no edit does more work than on master, beyond what the tool allows.

**One test:** extend `t7727_a_waypoint_takes_a_place_it_can_build` (`wasm/vias_tests.rs`, fixture `single_bypass_line`; `REFUSE_PLACES` is its switch for places
that can't be laid) with a waypoint one row off.
- Crossovers allowed: fewer states than with `Bound::Off` in the same run (`Network::take_search_counts`), and the same line.
- Laying refused: the line is what `Bound::Off` gives, so the last search still happens.
- On master the state count fails and both line checks pass. If this fixture can't be made to double back, use `detour_line` in the same file.

**Stop and report** if any of the eight lines differs from master, or if an existing test expects a trip this changes.

## Order, builder, estimate

- **T-7805 edits the same `via_slot` and `price_vias`** and plans one list of limits for both passes. It is held behind T-8017. Land
  T-8115 first; T-7805 then builds on this order.
- **Builder: Claude Opus.** A cut answer read as "no way" would quietly change routes, and that is the main risk.
- **Edit time:** clicks in the right row do one extra floor, which the search's own estimate already works out: share it.
- **Derived state:** none kept.
- **Estimate:** 75-100 min, about +90/-20 lines (T-7735, same functions: +44/-11; this one adds `turns.rs` and the seed).

## Production files

- `trainworld/sim/src/track/net/cycle.rs#route_cycle_near#route_cycle_bounded` (`route_cycle_near` is new)
- `trainworld/sim/src/track/wasm/vias.rs#price_vias#via_slot#try_via`
- `trainworld/sim/src/track/wasm/turns.rs#existing_cycle#lay_input#lay_rest#write_cycle_runs#terminal_scissors#seed_known`
- `trainworld/sim/src/track/wasm/platforms.rs#commit_order_body#route_base`
- `trainworld/sim/src/track/wasm/slot_price.rs#price_slots`
- `trainworld/sim/src/track/wasm/vias_tests.rs#t7727_a_waypoint_takes_a_place_it_can_build`
- `trainworld/docs/track-and-service.md` (the waypoint paragraph: the order of the three searches)
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

VERDICT: simplest that removes the runaway. Handing the first answer on is simpler, but leaves about half the wait.
