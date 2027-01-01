# T-8598: a waypoint past a ring line's end

Worth building, as a small fix for after 0.6: only lines on track that leads round to their other end have it, but there one click sends every train 10.7 km too far. Measured on master, January 1, on the 13.3 km ring of the task's notes (`artifacts/trainworld/scratch/plan-ringvia/try1.mjs` to `try8.mjs`).

## The rule

**A waypoint past a line's end belongs to the end where the trip grows least. Trains go out to it from there and turn at the nearest place past it, also where the track leads on round to the rest of the line.**

"Past" means: on track that leaves the end on the far side from where its trains come in, and not on the line's own way. A plain line does this already, because it has no other way back, so the game lays a crossover. On a ring the long way round counts as a way back, so no crossover is laid, and the places are then compared by that long trip.

| Waypoint 600 m past C, line B, A, D, C | Today | With any crossover drawn past C |
|---|---|---|
| no waypoint | 1284 s, 16.5 km | the same |
| Shift+click, either track | put at B: 1738 s, 27.2 km | put at C: 1361 s, 18.1 km |
| from C's row, one track | 1738 s, 27.2 km | 1361 s, 18.1 km |
| from C's row, the other track | refused, "One-way track runs the wrong way" | 1361 s, 18.1 km |

The right column is the wanted state, and master reaches it by itself once it sees a place to turn: it then lays the near crossover. So the fault is in what counts as turning far off. Line D, C alone shows it too: 539 s becomes 791 s round the whole ring, 616 s with a crossover.

**Stops.** A station clicked past C goes in after C and turns there (1495 s): right. Its other platform goes to B's end, as a platform sets the direction: right. One case has the fault: put after C by the row, on the platform for trains coming back, trains run on round past B (1812 s, 29.8 km), where a plain line turns close behind. Step 1 covers it, since it starts from the last thing trains have to pass, stop or waypoint.

## Build

1. `far_end_turns` (edits only): from the last stop or waypoint to pass at an end, the far stretch runs to the first place trains turn in that hop, of any kind, also after another of the line's own stops; where they go round without turning, to the next stop. Today only a turn at the end of a run counts. `far_pieces`: where trains never come back along that piece, take its partner track (`partner_entry`). `lay_far_end` then lays and judges the crossover as now: kept only if it saves over 20 s. The save-opening call (`edit` false) sees no change.
2. `via_slot`, free click, automatic crossovers on: take the place with the least estimate first (`floors`, already worked out, which count a free turn at the waypoint). Where that place is beside an end the spot is past, price only that end's places; if none gives a trip, price all as today. Fewer searches.
3. `via_slot`, from a row: a spot past the end isn't "the wrong way" because the other run has a trip. It goes on to the past-the-end asking, as on a plain line.
4. `waypoints_past`: a spot on the line's own way into the end, on either track, is never past it. The shortest track decides only where the line has no way yet. This is the third finding in the notes. I could not reproduce it by clicking, so its test comes first, with picked platforms; if it can't fail on master, leave step 4 out and say so.

**Nothing simpler**: always asking `lay_past_ends` would try crossovers on every waypoint edit, and comparing only the line's own way (the notes' first idea) fixes the signs but not the 10.7 km.

With automatic crossovers off, or no room for one, all stays as today. Lands after t8463, which only adds a parameter to `via_slot` and `price_vias`.

**Readers**: `far_end_turns`: `far_ends.rs` `lay_past_ends`, `lay_far_end`; `mend.rs` (edit false). `far_pieces`: the same two. `waypoints_past`, `waypoint_past`: `passed_end.rs`, `platforms.rs` `TurnEnd::at`. `WrongWay`: `vias.rs` only.

**Track rules**: R25, R53, R80 and D1 are touched, none reworded, none added or removed. R53 ("A free click picks the quickest round trip (run 0 wins ties), on a stopped line the nearest hop; one from a row goes in that hop, in passing order.") comes out truer: 1361 s where today's pick is 1738 s. Nothing for Anita to approve.

**Derived state**: none. Nothing new is saved; old saves open as before. Goals: none made less true.

## Deletes
The comment in `a_waypoint_on_the_longer_way_round` that explains why Shift goes to B, and its row-only click for that case.

## Proof
- `a_waypoint_on_the_longer_way_round` grows to: Shift and row, both tracks, 600 m past C. Each leaves the waypoint at C, no signs at C, a turn within 450 m past it, and a trip shorter than the same line's with crossovers off. Same for line D, C; for the stop on C's returning platform; and step 4's case. First run on master: each new case fails.
- No other expected result changes. If one does, stop and ask.
- `agent_cargo.py test --full`; `edit-work.mjs <tree> --saves typical`, then once `--saves big`: no more work than master on waypoint edits. One game run with Shift+click on a ring, one screenshot.
- Docs: "Only a line's ends turn its trains" and "Waypoints" in `docs/track-and-service.md`. One changelog item.

## What the player will see
Shift+click just past the end of a line that nearly closes a ring: trains now run on to the waypoint, turn just behind it and come back. The round trip in the example goes from 1738 to 1361 s, 22% shorter. The game lays a crossover there and charges for it, as on any line. Clicking the other track works too, where it was refused. Lines made before keep their way until their next edit, and then may get the crossover. No text changes.

## Estimate
90 minutes: 40 code, 25 tests, 25 checks (T-8580 and T-8583, the same code, took about that). Builder Neon or Astra, with an Opus review, as step 1 feeds every line edit.

## Production files
trainworld/sim/src/track/net/validate.rs
trainworld/sim/src/track/wasm/far_ends.rs
trainworld/sim/src/track/wasm/vias.rs
trainworld/sim/src/track/wasm/passed_end.rs
