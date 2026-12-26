# T-7877 plan: a line keeps its trains when a stop comes off

**After the check (notes/T-7877-check.md, PASS WITH FIXES; the three reads found nothing); these win over the text below:**
- No new tests: extend `t7517_a_line_rerouted_onto_full_track_takes_nothing` and an existing `fill` test in capacity/tests.rs, or the track test cap fails the landing.
- The replay scripts (`off.mjs`, `on.mjs`) are copied with their `lib.mjs` and `load.mjs`, without the prototype call `a.t7859`, pointed at the tree's own WASM and writing to its own scratch folder.
- `debug_assert!(next.is_empty() || next.len() == want.len())` in `Capacity::fill`.

Written 2026-12-25. Production code unchanged. The rule was built as a small prototype and replayed on the three saves of T-7859 (`artifacts/trainworld/scratch/t7877/proto.patch`, 45 lines added): the replays on 95df2d375 and 7346b07eb, the tests and `edit-work` on master 907e3a9a0.

## Cause
T-7517's first come rule gives a line whose stops or route an edit changed no place on full track. Room is handed out in two rounds: every line's place, then what is left, shared by all who want more in proportion to what they ask. The edited line stands in the second round with every line that waits for room, so they take part of what it ran a moment before, although it asks for nothing new.

## The rule
**The room on full track goes out in three rounds, not two:**
1. Every other line gets what it ran just before the edit. As today.
2. **New: a line whose stops or route the edit changed gets up to what it ran just before the edit.**
3. What is left is shared by all who want more. As today.

It still takes nothing from a line that was there first, so a line moved onto full track gets no trains there, as today.

## What it does (47 pairs of a line and a stop, stop taken off)
| Save | Pairs | Line loses today | With the rule |
|---|---|---|---|
| sandbox-day-73 | 15 | 12 | 4 |
| 7dtde7br | 12 | 8 | 0 |
| game-day-324 | 20 | 2 | 0 |

(Loses: 0.2% or more of its trains an hour in some period.) Examples, trains an hour in the worst period: line 260 of 7dtde7br 100% to 0, its line 361 41% to 0, sandbox line 0 44% to 0.

**The four left are real refusals:**
- **Line 2, 18%** (8% and 10% at two other stops). It is held at one merge. With the stop gone the merge carries 26.2 trains an hour, not 27.9 (why wasn't looked into). The other two lines there keep theirs, so line 2 bears the whole drop: it loses 1.68 an hour, and the merge 1.68. Today it loses 24%.
- **Line 16, 50%.** Stop 253 is on the way out only. Without it the line goes out over the same track it comes back on, and that track is full (11.1 trains an hour). Every train now passes it twice, so half as many fit. Taking off either stop before it costs nothing. The route is the cause, so no sharing rule mends it; undo does, and so does T-7859's click.

## What other lines pay
**No line runs a train less than with today's rule, in any of the 47.** What they lose is the speeding up they got today from the edited line's room:

| Trains an hour against today's rule | Cases |
|---|---|
| under 1% less | 37 |
| 1 to 5% | 43 |
| 5 to 20% | 16 |
| over 20% | 2 |

- The two largest are line 260 of 7dtde7br, 25 and 27% less than today when line 542 loses a stop. It stays exactly at what it ran before the edit; today it speeds up by a third. Next is sandbox line 16, 11%.
- **Against what they ran before the edit, the most any line loses is 0.9%**, and no train.

Stop put on (27 pairs, the first two saves; each stop goes back on after it came off): the edited line loses in 17 pairs, against 23 today. One other line runs 2.1% less than before the edit (542, when 260 gets stop 2409), with all its trains. Full track doesn't hold it: line 260 keeps 2 trains instead of 0, the track is busier, and 542's round trip gets 5 minutes longer.

**So the rule does not move room away that a player had.** They could notice that a waiting line no longer speeds up when another line loses a stop. That is the way of Anita's 12-25 decision, that no line gets trains because of an edit to another line.

**Not measured:** a track edit that moves lines to another route. The rule covers those lines too, all in the second round together.

## The change
- **`capacity/fill.rs`**: `fill` and `fill_pass` take one more list, `next`: per line, what it ran before the edit where the edit moved it, 0 elsewhere, empty where there is none. The last part of `fill_pass` (today one `grow` for `more`) becomes a loop over two targets, `next` and then `all`. A line cut short in one round gets nothing in a later one, as today.
- **`world/settle.rs`**:
  - `FirstCome` gets `moved: Vec<(u32, [[f32; SLOTS]; 2])>`: the lines of `routed` that ran, with their weekday and weekend rates. `new` fills it, `saved` leaves it empty, `swap_days` swaps it.
  - `before(l, lev)` reads it. The prototype searches it from the start for each line; use a binary search, `routed` is sorted.
  - `fill_rates` passes `next`, but not for a probe, nor once a cut has set `placed` (what a line got is then its place).
  - `snap_once`: `ran` is also true where the line has a rate now and ran before, so such a row keeps at least one train. Where it gets no room at all its box goes to 0, as today. Leaving the count there would make its trains come back by themselves later, which Anita took out on 12-25.
- Loads and undo don't use it: a load sets every line's place from its saved rates, and undo puts rates back.

**Stops and waypoints:** both come through `route_lines`, so a waypoint put in or taken out follows the same rule. Nothing separate to do.

## Cost
`edit-work`, prototype against master: typical save, same work in all 93 steps. Big save, 92 of 93 the same; a waypoint on a long line 1% more (70.5 to 70.9 G instructions).

## Tests
- In wasm/t1071_tests.rs, beside `t7517_a_line_rerouted_onto_full_track_takes_nothing`: a line on full track with another waiting for room loses a stop and keeps its trains an hour, the waiting line gets only what is over, and the lines with a place don't change. The same on weekends.
- In capacity/tests.rs: `fill` with `next`, one line, two lines that don't both fit (cut by the same percent), and a line with a place beside them.
- The sim's own tests on the prototype: 1,426 pass, one fails, `t7118_her_warsaw_joints_heal_on_load`, which master 907e3a9a0 fails too by its own handoff note (a load, where this rule does nothing). So no existing expected result should change. If one does, stop and ask.
- Replay `off.mjs` and `on.mjs` (copied from `artifacts/trainworld/scratch/t7859`) on the three saves: the tables above. Then T-7852's other eight saves, and one track edit that moves several lines on a full stretch: no other line below what it ran by more than its longer round trip.

**Figures expected to change:** lines whose stops or route an edit changes on full track, and the lines waiting there. No load, no save, no save format change.

## Overlap
- **T-7859:** still needed. With this rule alone, off and on again still costs trains in 20 of the 27 pairs, and all of line 361's at one stop. No file in common but the test file and the doc paragraph. Either order. T-7859's replay is easier to read if this is second.
- **T-7738 landing 2** leaves a line out of the train work when it comes out the same. It never does that for a line in `t.route_lines`, which are the only ones this rule touches. No production file in common, unless its rebase after T-7852 brings settle.rs in. Either order.

**Docs:** docs/track-and-service.md, "Full track is first come, first served": the bullet "A line whose stops, route or run times the edit changed starts over with the room left" becomes: it gets the room left before any line gets more, up to what it ran.
**Changelog:** "Taking a stop off a line on full track no longer gives its trains' room to other lines."
**Goals:** none further away. No new refusal.
**Time:** 45 to 60 minutes, Claude Opus, plus review.

## Production files
- trainworld/sim/src/track/capacity/fill.rs#fill#fill_pass
- trainworld/sim/src/track/world/settle.rs#FirstCome#new#saved#swap_days#before (new)#fill_rates#snap_once
- trainworld/sim/src/track/capacity/tests.rs
- trainworld/sim/src/track/tests.rs (the new argument)
- trainworld/sim/src/track/wasm/tram_tests.rs#fill_tram_crossing (the new argument)
- trainworld/sim/src/track/wasm/t1071_tests.rs
- trainworld/docs/track-and-service.md (one bullet)
