# T-6088 cousins: other places that size service on a trip trains don't run

Read-only sweep, 12-12, master 08d3b0034. Paths under `trainworld/sim/src/track/` unless `app/`. Invariant: every
fleet, rate and charge is sized on the trips trains are drawn with (service.rs:923, `trip_len_var` of the departure's slot and variant).

## Real, same fix (size on the drawn trip)
**A. Exact daily lines size their fleet on the Medium slot's trip.** `daily.fleet_needed(row, trip_len)` is fed
`trip_len(.., MEDIUM)` in three copies: wasm/money.rs:617 (cars bought), wasm/schedule.rs:553 (the timetable's
"fleet needed"), world/load.rs:679 (`ls.trains`). Trains are drawn per departure on that slot's own profile (each slot
has its own capacity delay) plus its variant. `hand_over` has no cap for daily lines (`count_fleet` None), so where a
rush trip runs longer than Medium's, a departure no train is ready for starts one more train. Player sees: the map
draws more trains than the timetable says and than were bought; or, where Low trips are shorter, fewer. Size: 0 on
uncongested lines, likely +1 train in the busy hours on a daily line whose High delay is a minute or more over Medium.

**B. Count lines' timed trains that run late (passing waits).** `timing::floor` (timing.rs:568-614) checks a run's
waits on average (:574); its per-train rule (:590-599) covers moved or `lost` trains only. Count lines get no
`end_wait` by design (timing.rs:411). So an unmoved train whose variant runs more than (turn minus `TURN_MIN_S`) over
the slot's trip is late: before plan 5 a second train started (the T-6088 symptom); now its next departure is dropped
and it stands a headway, while money and riders still count that departure. Not seen on her day-118 Friday (plan 5's
test found no drops outside stretch windows); size elsewhere unknown. Fix: the per-train floor for every count-line
train, so each drawn trip fits the round trip its rate is sized on.

**C. Headway lines' `end_wait` on their own weekend headway (narrow).** `end_waits` is sized over the weekday pattern
in whole weekday headways (timing.rs:454-495) and snapped with the weekday rate (service.rs:396-404), but every
trip is drawn with it, weekend ones too, which run variant 0 and need none. The weekend reverse offset leaves it out
(lattice.rs:591), so weekend trains reach the end off the weekend grid and wait for the next departure; `hand_over`
(uncapped for headway lines) starts trains beyond the weekend fleet sized on the round trip (lattice.rs:546,
world/settle.rs:657). Player sees more weekend trains than shown/bought. Needs a headway line with timed passing waits
and its own weekend headway; not checked on any save. Fix: `end_wait` per kind of day (0 on a weekend stretch, whose
trips run the slot's timetable), read through the trip's `row`.

## Real, a different problem
**D. Money and riders count departures `hand_over` drops.** Running costs are rate x length
(`running_cost_with`, wasm/money.rs:358, `line_tph_on`) and the boarding account lays out `run_deps` without the
hand-over, so both count every dropped departure. Plan 5 accepted the stretch-change part (at most one round trip per
end per change). The big part is old saves: `weekend_as_saved` (world/load.rs:120) keeps a stale weekend rate settled
before plan 4. Her Helsinki Line 61 is charged and boarded at 9.84/h on weekends while one tram runs 4.56/h, about
2.2x its weekend train-km, until an edit re-settles its weekends. Fix: on load, a count line whose saved weekend rate x
drawn trip exceeds its weekend count by more than `SETTLED` is put in the first weekend settle's scope. Old-save
nicety (her rule: saves are hers), so it is her call.

## Not real for a player
- E. The block's "trains now" (boarding/day.rs:136-139, `under_way`) counts account departures, not drawn trips; only
  bridge.ts (agent API) reads it. Agents probing trains should read `line_trips`.
- F. app/src/workers/clockState.ts:141 rebuilds the sim's period lead (service/lattice.rs:601) from the round trip;
  differs on loops and `end_wait` lines, moving a running-cost tail by seconds a day. Duplicate rule, no task.
- G. Unverified: world/history.rs:1296-1301 picks the off-history re-share on weekday rates and copies it to weekends.
- Checked, fine: the panel's round trip, trains, delay and weekend rate (wasm/schedule.rs:443-470,
  app game/world.ts `restTphShown`) read `svc`'s round trip, the drawn one. Cars bought for count and headway lines read the counts
  (`trains_from_counts`). Headway fleets and weekend counts use `fleet_for` on the drawn round trip. `svc_rest` is
  read only for weekend capacity (wasm/crowding.rs:57). Move rooms read variant 0, but `floor` puts moved trains on
  variant 0. Buses and ferries go through the same build (service/build.rs:738).

## Suggested tasks
1. **Daily lines' fleet from the trip lengths trains run** (A). Context: an exact daily line's fleet (cars bought,
   timetable's "fleet needed") uses the Medium slot's trip for every departure; busier hours run longer, so the map
   draws trains nobody bought. Three copies of the call. Goal: one helper gives `fleet_needed` each departure's drawn
   length; all three callers use it; a test with a longer High trip. About 35 min.
2. **Late timed trains on count lines run the slot's timetable** (B). Context: a count line's train whose passing
   waits run over its turnaround misses its next departure; since 12-12 that departure is dropped, before it a second
   train ran. `floor` checks only the average and moved trains. Goal: count every such case on NYC and her Helsinki
   save first; then the per-train floor for all count-line trains. About 45 min.
3. **Weekend trips of headway lines without weekday end waits** (C). Context: a headway line's extra end stand is
   sized in weekday headways but drawn on weekend trips too, off the weekend grid, so weekends can draw more trains
   than the weekend fleet. Goal: first find whether any save has such a line (stop if none); then `end_wait` per kind
   of day. About 40 min (15 if none).
4. **Old saves re-settle stale weekend rates of count lines** (D, her call). Context: saves from before 12-12 keep a
   weekend rate sized on the wrong trip; one tram runs but money and riders count 2.2x its weekend departures (her
   Helsinki Line 61) until she edits it. Goal: on load, such lines join the first weekend settle. About 30 min.
