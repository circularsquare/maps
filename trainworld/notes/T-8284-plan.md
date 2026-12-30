# T-8284 plan: a button's price and its edit ask the same question

From reading the code at 253e5262e; nothing was built or run.
**Fault.** At Al Fanniyah St (node 11397, big save) Passing tracks shows a price, and the click is refused with `SplitPoint`
(notes/T-7667.md). It is one of 4,708 priced stations there, and none of the 510 on the typical save.

**Where they differ.** `passing_cost` (`wasm/upgrades.rs:165`) has two ways:
- A station on one track is priced by the edit's own steps, tried and taken back (`passing_ops`, then `trial`).
- Any other uses `passing_quote`, then `station_add_quote` (`addtrack.rs:522`). It finds how far the new tracks reach and adds up prices.
  Each cut is tested alone on today's track. It never makes the cuts, joins the new tracks to the line or places the platforms.

The edit does all of that (`station_add_ops`, `addtrack.rs:679`): both cuts together, then `meet_across`, then `passing_platforms`.
Any refusal in those three gives a price the click doesn't keep. T-3972 chose this split on purpose: the full trial took 46 ms a
station (200 at worst), and line crowding asks for every station of a line.

**Rule.** A price is shown only where the edit's own plan goes through. The quick sum may work out the amount, never whether it can be done.

**Steps**
1. `passing_cost`, for a station on two or more tracks with a finite `passing_quote`: also run `passing_ops(node, false)` and release the
   ids it took. Refused: NaN, so the button isn't offered, as at any station that can't have them. The slow part T-3972 removed, the
   `trial` and the plan's `sketch`, stays out. Both kinds of station then share one `passing_ops` call.
2. The same split at a junction: `flyover_cost` (`wasm/edits.rs:1366`) answers 0 when the trial is refused, so the panel would say the
   flyover costs $0. It answers NaN, and `JunctionInspector.tsx` leaves the price blank. No case is known in play.

**The one look, first, by the builder.** Run `passing_ops(11397)` on the big save and print which cut fails, its place, and the piece's
length before and after the other cut. The code leaves this open: `joint` (`net/paths.rs:57`) refuses a cut under 5 m from an end, and
the two cuts are 250 m apart. It settles two things:
- No longer refused (cuts have changed since T-7667, e.g. T-7549 and T-7959): then do step 2 only and close the station.
- The cuts are good and the edit trips over its own first cut: report it. The station could have its tracks, a better answer than no
  button. That repair is a task of its own; step 1 holds either way.

**If step 1 is slow.** In the same run, time the line crowding question (`upgradeCosts`, passing tracks) for the line with most stations.
Up to 100 ms more: keep it. Over that: only the station panel (`upgradeCost`) asks the plan, and line crowding keeps the quick sum. Its
bulk click already skips refused stations.

**Other priced buttons, read for the same split**
- Same question as the edit: longer platforms, Construct, add a track, rebuild, moved track, station building.
- Priced without trying: one track or two at a station (`station_tracks_cost`), passage, Terminal, Waiting room, Parking lot. A real
  split was found only for Parking lot in a complex with a port or bus station, which T-8305 mends.
- Bus and ferry quotes say themselves whether the route works.

**Can go wrong.** `passing_ops` makes the cuts for a moment and takes them back, inside a question. One-track stations do so already.
The test checks that the save is unchanged after a price.

**Tests**
- `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge` (`wasm/spread_tests.rs`): in its cases the price is still the charge,
  and the save is the same before and after asking.
- `assert_passing_refused` (`wasm/offset_tests.rs`) keeps its answers: infinity where only room is missing, else NaN.
- `wasm/tests/blueprint_tests.rs:882`, the flyover price, unchanged.
- Once, not kept: price and edit asked for every station on both player saves. No station has a price and a refusal. No new test
  function; if the look gives a shape that can be laid in a few lines, it goes into the first test.

**Worth it?** Small: one station known, nobody has reported it, no money is lost. Do it when a track build is open anyway.
**Size:** about 15 lines of code, 10 of tests, one sentence in the docs. **Astra**: each outcome of the look has its answer above. Player text: none.

## Production files
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/app/src/ui/inspector/JunctionInspector.tsx`
- `trainworld/docs/track-and-service.md`
