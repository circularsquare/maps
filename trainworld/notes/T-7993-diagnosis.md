# T-7993: two stop clicks on Boston's line 94 take minutes

12-27, agent t7951. Boston day 1287, master's sim at fd305ec1b. No code changed. G = billion instructions, counted.

## Cause
Line 94 runs 5069 - 7651 - 7650 - 7546 - ... - 7392. The player put a waypoint on the way back, between 7651 and the end stop 5069 (piece 7193).
Taking 5069 off keeps that waypoint and moves it to the hop 7546 - 7650. No route was found that passes it there. **The line stops running (path 0, `LinePath`)**, after the longest search the game allows.
With the waypoints taken out first, the same two clicks take 0.5 s and 0.1 s (uncounted) and the line keeps running. So this is a wrong result as well as a slow one.
With only 7193 left on the line, the first click is slow and breaks it again (143 s, uncounted). So it is this waypoint, not 7095 on the way out.

## Counts
| Click | G | Searches |
|---|---|---|
| 5069 off, Auto-build off | 144.1 | 1 of 142.3 |
| 7651 off after it, off | 519.5 | 4: 146.0 twice (same question), 114.6 and 112.4 with crossovers |
| 5069 off, Auto-build on | 401.4 | 3: 142.3 twice (same question), 114.9 with crossovers |
| Pointing at 5069 first, off | not counted | 1, the click's own search: 106 and 115 s beside other jobs. The click then searches again |

- Not measured: 7651 with Auto-build on (stopped after 12 minutes), and hovers with it on.
- Few huge searches, not many small ones. No crossover was laid or hidden, and no other place for a stop was priced.
- Each search printed (Auto-build off, both clicks) stops at the cap of 3.6 million labels (`CYCLE_SETTLE_MAX`), so "no route" is not proved. It had looked at most ways up to 3 times the shortest conceivable round trip.
- `broken_hop`, the proof asked at 20,000 states, leaves waypoints out and says "maybe". Only 21,118 different track entries are involved. They multiply by 23 layers, 6 starts and the last turn made after a waypoint (`State::bare`); the hop after the waypoint holds 2.4 of 3.6 million states.
- Two things that would not help, tried in a temporary build: without `State::bare` the search still hits the cap; a proof that includes the waypoint would still say "maybe" (4 arrivals at 7650 can be reached from it if track may be repeated).

## Existing tasks
None cuts it, by reading. T-7970 landing 2 is about crossovers that can't be laid; none is tried here. T-7973 B and T-7987 are about adding stops. T-7977 pauses a hover between two places; this hover is one search, so a click still waits behind it.

## Fix
1. **A waypoint goes with the stretch it is on.** When an open line loses its end stop, waypoints between the new end and the old one come off, on both runs. Undo, or clicking the stop straight back on (`row_back`), should bring them back. A stop removed mid-line keeps its waypoints.
   Must run before the stops are refilled and reordered: afterwards `hop_vias` can't tell where the waypoint was. A function in `vias.rs`, called from `line_without_in` (`wasm/lines.rs`) and `recut` (`ring.rs`, exact lines). About 30 lines and a test. Other ways to shorten a line (`ended_at`) need the same look.
   `wasm/lines.rs` is at its line limit and held by T-7928. Rule rows: R25 and `docs/track-and-service.md` ("only a waypoint whose track is gone is dropped").
   Risk: a player who takes the end off to put on another one loses the waypoint. It is a set thing (rule of 12-09), so this needs Anita's yes.
2. **Don't ask the same question twice in a click.** The removal branch of `commit_order_with` ignores the route it is handed (`known`), and `lay_input` asks again what `plan_removal_ops` just asked. Saves 146 of 519 G and 142 of 401 G. About 20 lines in `wasm/platforms.rs` and the crossover code, same answers. Risk: an answer kept from before the network changed.
3. **Not a shorter limit.** Other waypoints that can't be reached will still cost about 142 G a search. Stopping at 3 times the shortest conceivable trip would save roughly 80% (by share of states), but a player who uses a waypoint to force a long way round would see that line stop running. T-7618 raised the cap because giving up early stopped running lines.

Order: 1 alone should bring both clicks under a second here. 2 is worth it only if other slow removals turn up.
Scripts: `artifacts/trainworld/scratch/t7951/slow.mjs` (counts), `probe.mjs` (needs a build with prints for the state figures).
