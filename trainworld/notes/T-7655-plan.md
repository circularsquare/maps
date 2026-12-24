# T-7655 plan: lines set by train count wait at their ends too

Written 12-24 against master 828b058d5 (Opus, read-only: nothing built, no code changed). Figures: Node on master's track model
(app/src/wasm/track, 16:28 today), five kept saves, in memory only. Scripts: scratchpad `t7655/e.mjs`, `sum.py` (temporary).

**This differs from what Anita agreed to, so it waits for her answer.** She said yes to whole gaps on 12-20. Taking the junction test
out and nothing else would give these lines whole gaps, and on real saves that makes most of the ones it reaches run half as often.

Ask Anita: On a line set by number of trains, slow trains held up on the way can miss their next trip. May the line stand extra minutes at its ends, as many as its latest train needs, and not whole gaps between trains? You said yes to whole gaps on 12-20, from an example with 12 trains where each end costs 1 in 12. In the saves we keep these lines mostly have 2 to 11 trains, and a whole gap or two makes them run about half as often. Minutes cost about 4%, at worst 24%. Minutes were turned down because the numbers never settled. That was fixed later the same day, when the wait became part of the save. I'd do minutes.

## Is the reason for the junction test gone?
**The technical reason is gone.**
- Put in on 12-20 13:40 (T-7192-plan.md, mid-build call 3): the wait was worked out at every step, and wait, rate and junction queue
  went around in a circle. From 14:54 that day it is stored and searched once per edit (a-2026-12-20-43), so it can't.
- The other link, lines held to one headway at a junction, was deleted today (T-7654). Headway lines at junctions are searched already.

**But it hides a cost nobody had counted.** Each line was set to the headway it runs, so the headway search (no junction test) gave its gaps:

| | 13 lines, 4 saves (typical save, Shanghai, sandbox, day 212) | 77 lines, day 324 | all 90 |
|---|---|---|---|
| Lines that need a gap in some period | 12 | 37 | 49 |
| Of them, too few trains for it (would stay as today) | 0 | 11 | 11 |
| Fewer trains an hour with whole gaps, worst period: middle line | 50% | 50% | 50% (17 to 67%) |
| Lines that lose a third or more | 11 | 24 | 35 of 38 |
| With whole minutes, worst period: middle line | 11% | 2% | 4% (0 to 24%) |
| Lines that lose over 10% | 6 | 5 | 11 of 49 |

- Example: day 212's Abashiri - Kitami line has 3 trains, one every 43 min. Two gaps would make that one every 128 min; 21 minutes of waiting, about 50.
- Estimates: the count search tries longer headways, so its own numbers can differ. In 18 of the 49 the final trains needed no minutes. Loops, one-way
  and daily lines are left out (6 on day 324).

## Rule
**A line set by number of trains stands, at each end and in each period, as many whole minutes as its latest train needs to make its next
trip.** Its round trip gets that much longer, so the same trains run a little less often.
Exceptions, all there today and kept: loops and lines run one way; exact daily timetables; periods whose hours share two counts; one train;
a train that was moved, or whose next trip is in another period, doesn't count.

**Invariant:** a line's end wait is stored once per period and end, in gaps on a headway row and in seconds on a count row, written only by
the search an edit owes, and read unchanged by everything else.
- **Why not only delete the test:** see the table. **Why not whole gaps only where cheap:** nearly every line has too few trains, so it would reach none.
- **Why seconds can settle now:** stored, like gaps. The search goes up only: start at none, time the trains at the headway that wait gives, raise
  each end to its latest train's miss (rounded up to a minute), stop when nobody misses. If 12 tries don't do it, the row keeps averages as today.
- **Why a minute:** the settle after the search moves queues by seconds; rounding up leaves room for that.

## One rule with T-7266? No. Two landings.
- **A count line has no spare time to split.** `Service::spare` is 0 for it: its headway is its round trip over its trains. Its end wait
  isn't shared out either: each end gets what its own trains need. So "always split by the lines it shares track with, however its
  trains are set" would say something untrue about count lines.
- Different owners: the split is `spacing::place` (chosen with the departure times), the wait is `timing::search_end_k` (from the trains' lateness).
- They meet in one place, and it already works: `spacing::end_room` reads a neighbour's whole stand, so a count line's minutes take room from a
  headway line at the same end. That line is split again at its next edit or a neighbour's, the limit T-7266 already accepts.
- **T-7266 stays as planned, about 45 min, and can go first; it needs no answer.** Out of date in its plan: `line_pace` is gone (T-7654),
  t7505 has landed. t7661 now holds world/load.rs and docs/track-and-service.md, so it goes after t7661.
## What the player will see (if yes)
- **Trains:** the same number. **Headway:** longer, about 4% on the middle line that needs it, at most 24% here. Adding a train gets it back.
- **Riders:** down a little on those lines, from longer waits. Not measured; the landing's figure diff shows it. Lines with no such wait don't change.
- **On the map:** where a direction ran average waits (up to 17 of the 90 lines), expresses now pass its trains at stations with passing tracks.
  Fewer trains end their run late and drop out.
- **The panel:** the "Waiting at the ends for faster trains" row (T-7200) shows on these lines, in minutes. No new text.
- **Opening an old save: nothing changes.** Count rows are not searched on a load. The change comes at the first edit of the line, or of one it
  shares a passing station with, so an edit to an express can make a local run a little less often.
- v0.5.1's changelog already says expresses pass locals in both directions on these lines. For lines at a shared junction that isn't true yet.
- Changelog, scheduling, `--fix`: "Express trains also pass local trains in both directions where a line set by number of trains shares a junction."
## Steps
1. **Stored wait.** `Network::line_end_k` becomes `line_end_wait`, per row None, `Gaps([u32; 2])` or `Secs([u32; 2])`. Readers go by what is stored,
   so a line just switched to headways never reads seconds as gaps. The plumbing (undo, slots, delete, mend) stays one field.
2. **service.rs.** `gaps_s` returns stored seconds, or gaps x headway. `round_trip_at`: run + turn + seconds on `Secs`; the `N / (N - k)` formula and
   its `k < N` guard go. `trip_parts`: `Secs` has no whole trains, so `(trip, 0)`. `end_waits`: the seconds. `count_own_end_slot` loses `shares_merge`.
3. **service/lattice.rs `off_at`:** run 1 leaves `Secs[0]` later, weekdays and weekends. Headway lines keep today's sum, to the bit.
4. **timing.rs.** `missed_gaps` splits into seconds missed (shared) and, for headway rows, gaps. `count_end_wait_k` becomes the upward search above.
5. **world/load.rs, world/history.rs.** `owe_end_k` and `was_end_k` drop their junction (`wire_kind == 12`) half: only a passing station matters now.
   On an old save's search count rows are neither searched nor written, so its weekend filter for count lines goes.
   In `retime_with`, count lines that moved run a new headway: the second timing searches the headway lines sharing a passing station with
   them, once (T-7653's plan asks for this). Headway waits move no rate, so it ends there.
6. **Save.** `LEK1`'s bytes stay; a level file says count rows are seconds from here. At the end of decoding, an older save's gaps on a count row
   become `gaps x 3600 / saved trains an hour`, the same round trip. No kept save has one; 0.5.1 saves could.
## Deletes
`Capacity::shares_merge`; `N / (N - k)`, its guard, the count branch of `end_gap`; the gap search in `count_end_wait_k`; the junction half of `owe_end_k` and
`was_end_k`; gaps on count rows (converted on load, no fallback kept); "whole gaps for both kinds" in the docs. `floor` stays for the exceptions and failed tries.
## Readers, from a search
- `end_k_of` / `line_end_k`: service.rs:538, 553, 571, 602; timing.rs:230, 862; world/load.rs:617-626; world/history.rs:1184, 1206; world.rs:149, 237;
  net/service.rs:22, 67, 80, 254, 304, 324, 340, 491, 692; net/edit.rs:623; net/store.rs:169; save/blocks/late.rs:744, 767-770; wasm/mend.rs:31, 43, 52.
- `gaps_s`, `end_stand` (seconds, no change): boarding/day.rs:469; gap_pass.rs:553; timing.rs:544; service.rs:548, 585; spacing.rs:228.
- `trip_parts`, `busy_trains`: world/settle.rs:469, 489; wasm/service.rs:466. `end_waits`: wasm/schedule.rs:447. `shares_merge`: service.rs:511 only.
## Edit time, derived state, rules, goals
- An edit touching such a line now runs its search and one more settle, as headway lines do. Previews, trials and undo search nothing. No whole-save scan.
  Junction partners are no longer searched. `node trainworld/checks/edit-work.mjs <tree>`: more work is expected only on edits of these lines or lines sharing
  a passing station with them; **stop and report** if any other edit counts more than master in that run.
- Derived state: none new. Track rule rows: 0 added, reworded or dropped. Goals: none further away; no refusal, no undone edit.
## Tests (Rust; fixture `shinkansen()` + `set_passing`, overtake/tests.rs)
- New `t7655_count_line_at_a_junction_waits_minutes` (timing/tests.rs): a third line joins the local's track at a junction. At each of 24 phases:
  both directions keep their own waits, no bad pass, no lost local, waits are whole minutes, round trip = run + turn + waits, and a second `retime`
  moves nothing. Master runs averages there. If the shape doesn't come in 2 tries, stop and report the shape you need.
- Same test: undo puts the wait back without a search; save and load give the same bytes and rates; gaps on a count row read below the new level give the
  same round trip within 1 s; the junction line's own edit searches nothing on the local.
- `t7192_count_pairs_wait_both_ways_at_every_phase`: same asserts. **Changed result, approved here:** `t7192_end_k_survives_a_reload` expects an old
  save to work the wait out on load; now it loads with none and the rates it had, and the next edit of the local stores one.
- `t7202_*`, `headway_*`: same results. **Stop and report** if one moves, or a local is lost at any phase.
## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test timing`, then `test --full`, then `wasm`; `edit-work.mjs`; `node trainworld/checks/held-saves.mjs --landing`
  (master 12-24: 11 saves, 407 lines, 0 failures); `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim". Figure diff: the orchestrator's.
- Proof on master and tree: trainsworld-game-day-324.save and player-typical.save load with the same rates on every line. Then one train more and back on
  Ogaki - Nagoya (line 17, typical save): report headway and waits. The estimate is 1 to 4 minutes.
- **After T-7653's second landing** (same search, and it raises `END_GAPS_LEVEL`). About **105 min**, one landing (T-7202, the same functions, 107; T-7203, 90). Opus or Neon, Opus review.
- **If Anita says no:** close T-7655 without code. Don't take the junction test out alone.
## Production files
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/service.rs#seed_slots#end_k_of
- trainworld/sim/src/track/net/edit.rs#write_line_with_service
- trainworld/sim/src/track/net/store.rs#new
- trainworld/sim/src/track/service.rs#count_own_end_slot#gaps_s#trip_parts#end_gap#end_waits#round_trip_at
- trainworld/sim/src/track/service/lattice.rs#lattice
- trainworld/sim/src/track/timing.rs#missed_gaps#search_end_k#search_headway_end_k#count_end_wait_k#cluster_key#floor
- trainworld/sim/src/track/capacity/limits.rs#shares_merge
- trainworld/sim/src/track/world.rs#LineRates
- trainworld/sim/src/track/world/load.rs#owe_end_k#retime_with#rebuild_service
- trainworld/sim/src/track/world/history.rs#services_begin#line_rates_of#put_rates
- trainworld/sim/src/track/wasm/mend.rs#SavedFleet
- trainworld/sim/src/track/save.rs#END_WAIT_SECS_LEVEL (new)
- trainworld/sim/src/track/save/decode.rs#decode_read_at
- trainworld/sim/src/track/save/blocks/late.rs#write_lek1#read_lek1
- trainworld/sim/save-levels/T-7655.level (new)
- trainworld/sim/src/track/timing/tests.rs#t7655_count_line_at_a_junction_waits_minutes#t7192_end_k_survives_a_reload
- trainworld/sim/src/track/wasm/t1071_tests.rs
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-inspectors.md
- trainworld/wiki/slower-trains.md

VERDICT: simplest
