# T-8158 and T-8159 plan: automatic ramps use the room they have

Written 12-28 from reading master and from replays on master's WASM (09:19), on Anita's save and on small made-up scenes. Nothing is built.
How the causes were found: notes/T-7581-maglev-ramps.md. **Where that note's "fix I'd plan" differs, this file counts.**

## At the top

- **One landing, both tasks.** About 45 lines of code, 60 to 75 min. They change the same three functions.
- **Anita's words.** T-8158: "was placing maglev track and saw that its autoramps are 160km/h". T-8159: "the rejection doesnt show up if i put
  the endpoint on land on the near side of the water, or sufficiently far on the fire side of the water. if i put it near the water, it's
  like assuming something about how i want the ramp and then saying a platform blocks it."
- **She was told** (12-28): when lifting the earlier track doesn't work the game tries shorter ramps, and if none fit it says "Not enough
  space for bridge ramps". Crossings that build today should come out the same. The plan keeps to that, but for ramps that get longer.
- **High speed track is in it.** Run on master now: the same fault, with another wrong message (table under Tests).
- **No new strings, no change to `Issue`, `issue_kind`, issues.ts or en.json.**
- **Goals:** none further away. No new refusal. Track 4: fewer refusals.
- **Track rule rows:** 0 added, 0 removed, 0 reworded. R114 (a ramp stays put) is untouched: this is about where a new ramp is laid.

## The one rule

**An automatic ramp is as long as the target speed wants, or as long as there is room for, down to the kind's shortest.**
The wiki says this already (train-speed, "Ramps"), and drawn level changes already do it (`Ramps::floor`, `heights::decide`). Only bridges and
ramps over track don't: `bridge::lay` takes the full length or nothing.

Two things come before a shorter ramp, both as today:
1. A new loose end with no room for the full ramp stays up at +1 (Anita, T-656 and T-2414).
2. A blueprint loose end with no room for the full ramp is lifted, its piece ramping up to it (T-2414). **New: only if the lifted piece passes
   the checks.** If it hits something, it stays where it is and the drawn piece gets a shorter ramp.

Shortening before lifting would be a little simpler, but it slows crossings that run at full speed today, and she was told they stay.

## What changes

1. **`bridge.rs` `over` and `lay`** take `least`, the shortest ramp per level allowed.
   - First ramp: the full length if it fits; else, at an end that may stay up (`lift`), it stays up; else the room there is, if at least `least`; else
     no room. The last ramp is the mirror of it.
   - Between two crossings nothing changes: room for two full ramps and the track comes down, else it stays up.
2. **`wasm/bridges.rs` `shaped`, `ramped`, `bridged`** pass it on. `ramped` tries, in order: full length with room for a station, full length without,
   then the same two with `least` = `geom::ramps().floor`. Work the padded crossings out once: `station_room` reads every node.
3. **`wasm/route.rs` `route_op_at`**, where the drawn line gets its ramps:
   - No existing end is a blueprint loose end (`dead_end_on_ground`, cheap): `shaped` with the floor, done.
   - Else `shaped` with full lengths only. If that has no room, the raises in today's order (one end, the other, both), **each only if its own ops
     pass a checked `World::sketch`** (taken back at once). None left: `shaped` again with the floor.
   - `route_levels` is also set when an end was raised. Today a raise that leaves the drawn piece all at +1 leaves it unset, so `route_op` stops at the
     first refusal and never tries the shorter lengths.
   - The old quad's express pair: the floor.
4. **Kept at full lengths** (`least` = the full length):
   - `raise_end`: the lifted piece ramps by its own stored length, as today.
   - `wasm/flyover.rs` `ramp_leg`: a flyover picks its shape and its ramp length together, and its legs are slow curves. Changing that
     would move flyovers nobody complained about.
5. **`ramp_tries` stays.** It still serves a ramp that is refused for what it crosses (a platform on it, say). No step is added.

**What is stored:** nothing new. A piece keeps its aimed length (`EdgeData::ramp`) and each ramp's own place (`EdgeData::ramps`). Speed limits and labels
read each ramp's own length (`geom::ramp_limits`), and the checks take any length down to the kind's floor (`net/validate.rs`, `heights::issues`). Drawn level
changes already save such ramps, so old and new saves need nothing.

## Readers (grep, 12-28)

| Thing | Callers | What happens |
|---|---|---|
| `bridge::over` | wasm/bridges.rs `bridged`, `raise_end`, `ramped`; wasm/flyover.rs `ramp_leg`; bridge_tests.rs:287 | each passes `least` as above; the test the full length |
| `shaped` | route.rs:1006, :1082 | as in 3 |
| `ramped` | `shaped`; route.rs:1019 (after a raise) | after a raise: full lengths, as today |
| `raise_end` | route.rs:1011 | unchanged; the caller checks what it gives |
| `route_levels` | route.rs `route_op`, `route_op_ramped`, `route_op_at`; crossings.rs:723 | one more place sets it |
| `bridge_refused` | draw.rs:400, :814 (words); flyover.rs:291 (kept aside); route.rs | must be false when the shorter ramps fit, true when nothing did |

## Deletes

- In `route_op_at`: nothing whole goes. The comments on `lay`, `over` and `route_op` that say "`ramp` m long each" are rewritten.
- Docs: the sentences that say one refused ramp lays them all at 200 m, where they mean "no room".

## What the player will see

| Drawn at full target speed | Today | After |
|---|---|---|
| Maglev from a station, water 400 m on, more water at 4 km | every ramp 160 km/h | the first 308, the rest 600 |
| The same on high speed track | every ramp 160 | the first 308, the rest 320 |
| Water 300 m from the station | every ramp 160 | the first 228, the rest full |
| Regular track, water 180 m from the station | 128 | 132 |
| Anita's piece by Fitler Square, ending close behind the river | "A platform blocks this track." | builds: about 308 up from the start, the far end at +1 |
| The same, ending 2 km on | builds, every ramp 160 | builds: about 308, then 600 |
| Water under about 135 m from such a start | "A platform blocks this track." | "Not enough space for bridge ramps" |
| A loose end whose piece can be lifted | lifted, full speed | the same |

A first ramp's speed is 0.8 km/h for every metre between the start and the water, minus 14.5 m of shore. Her river's distance is read from her
pictures (about 400 m), so her two "after" figures are estimates.

**What stays slow, on purpose:** a long ramp with a platform on it still makes the whole piece fall back to 200 m ramps. Say so in the report; no task until a
player meets it.

Track already laid keeps its ramps. She would draw it again to get the longer ones.

## Edit time and derived state

- **Derived state: none.**
- `over` is arithmetic on a handful of spans; it runs at most twice where it ran once.
- The checked sketch of a lifted end is one piece of track, and only where a drawing from a blueprint loose end has no room for its full ramp. At
  most three a pass, against a whole-route plan and sketch that pass makes anyway. It doesn't grow with the save.
- Fewer tries on the whole: a short first ramp now fits on the first length, where master went through up to four lengths.
- Budget row: Edit speed (`edit-work.mjs` typical, then big before the report). It must not be above master's count in the same run.

## Tests

No new `#[test]`: cases go into three that exist, so the count of track tests no row names stays the same.

**Master's results, run 12-28.** A 619 m stub at ground level, a +1 station's track crossing over its middle, water 150 m wide, drawn on from the stub's end:

| Kind, target | Water from the end | Ending 100 m past the water | Ending at 3 km |
|---|---|---|---|
| maglev, 600 | 60 m | `TrackPlatformBlock` | `TrackPlatformBlock` |
| maglev | 170 | `TrackPlatformBlock` | builds, slowest 96 |
| maglev | 300, 385 | `TrackPlatformBlock` | builds, slowest 160 |
| high speed, 320 | 60 | `Crossing:120` ("One track is still on its ramp where they cross...") | `Crossing:120` |
| high speed | 170 | `Crossing:120` | builds, slowest 96 |
| high speed | 300, 385 | `Crossing:120` | builds, slowest 160 |
| regular, 160 | all four | builds | builds |
| any, without the station | all four | builds at full speed | builds at full speed |

1. `bridge_tests.rs` `an_end_on_track_over_water`: that scene, on maglev and high speed.
   - 60 m: refused `BridgeNoRoom`, and the stub is still at ground level.
   - 170, 300, 385 m, both ends: builds, the first ramp is the water's distance minus 14.5 m long, the stub is still at ground level.
   - Without the station: the end is lifted, as on master.
2. `water_gap_tests.rs` `cases` F (a station at the start): add maglev at 400 m with a second river at 4,000 m. First ramp 385.5 m, the others 750. On
   master all are 200 m.
3. `ramp_tests.rs` `at_grade_the_route_ramps_over_and_off_it_crosses_flat`: high speed drawn on from a loose end over track 300 m and 4,000 m
   away: first ramp 285.5 m, the others 400. On master all are 200 m.

**Expected result that changes, approved here:** `water_gap_tests.rs` F at 180 m asserts a stored ramp of 160 (`RAMP_AIM_FLOOR`). It becomes a laid first ramp of
165.5 m. Any other assertion that moves only because a first or last ramp got longer than 200, 160 or 120 m at an end that can't stay up: change
it and list old and new. Anything else that moves: stop and ask.

**In the game, once:** load `C:\Users\anita\Downloads\trainsworld-north-america-day-883.save` (`play.mjs`), maglev, two tracks, target 600, from the loose end northeast of
Fitler Square over the real Schuylkill: end just past the river, and 2 km on. Both build, one screenshot each, with the speed tags. If the
save is gone from Downloads, say so and use the scene of test 1.

Commands: `agent_cargo.py test --full` (routes move), `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `big`. All pass the worker allowlist.

## Order with other tasks

- **T-8161** (short refusals): no shared function. It edits route.rs at `drawn_crossover`, `drawn_tail_merge` and `merge_ops`, this one `route_op_at`; it owns
  `Issue`, `issue_kind`, issues.ts and the texts, this one leaves them alone. **T-8158 first if both are ready** (it is the smaller one, with no texts to
  review), but neither has to wait: the second rebases. Both edit docs/track-and-service.md, in different paragraphs.
- T-8161 reworks the `Crossing` text and drops its number. Test 1 names no figure from it, so it holds either way.

## Docs and changelog

- docs/track-and-service.md: "A bridge by itself" (the ramp's length, and a lift only where the lifted piece passes) and "Ramp length per level" (shorter
  tries are for what a ramp crosses, no longer for want of room).
- Wiki: train-speed and levels-and-tunnels already say it. No change.
- Changelog, area track: "automatic ramps on fast track are as long as there is room for, and one short ramp doesn't slow the others". One with `--fix`: "fixed
  track over water being refused because of a platform behind it".

## Production files

- `trainworld/sim/src/track/bridge.rs#over`
- `trainworld/sim/src/track/bridge.rs#lay`
- `trainworld/sim/src/track/wasm/bridges.rs#bridged`
- `trainworld/sim/src/track/wasm/bridges.rs#raise_end`
- `trainworld/sim/src/track/wasm/bridges.rs#shaped`
- `trainworld/sim/src/track/wasm/bridges.rs#ramped`
- `trainworld/sim/src/track/wasm/route.rs#route_op`
- `trainworld/sim/src/track/wasm/route.rs#route_op_at`
- `trainworld/sim/src/track/wasm/flyover.rs#ramp_leg`
- `trainworld/docs/track-and-service.md`

## Not checked

- That a lifted end's ops can be sketched on their own in the middle of `route_op_at`, with the drawing's new nodes already set aside. The same is done
  between tries in `route_op_ramped`. First thing to try: test 1 at 385 m. If it can't, raise after those nodes are released and plan again.
- The figures under "After" are worked out from the rule, not run.
