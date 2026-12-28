# T-8158 and T-8159 plan: automatic ramps use the room they have

**Call made mid-build, 12-28 11:15 (orchestrator, to t8158):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t8158-T-8158-code-written-20261228111318449730-opus.md. Check each finding against the code, fix the real ones and name the others.

**Call made mid-build, 12-28 11:36 (orchestrator, to t8158):** Good work. One thing is left before it lands: route_op_as now makes a checked sketch per candidate lift, so count what an edit costs. Build the WASM (agent_cargo.py wasm) and run edit-work.mjs t8158 --saves typical and, at the same time, --saves big. Change no code unless a step's work goes up by more than a few percent; then say which step and why before changing anything. Do not run the full Rust tests again on unchanged code. Report the two verdicts in 10 lines, ready to land, with Fate.

Written 12-28 from reading master and from replays on master's WASM (09:19), on Anita's save and on small made-up scenes. Nothing is built.
**Checked 12-28 (notes/T-8158-check.md: simplest, pass with fixes); the fixes are in, see "The check's points" at the end.**
How the causes were found: notes/T-7581-maglev-ramps.md. **Where that note's "fix I'd plan" differs, this file counts.**

## At the top

- **One landing, both tasks.** About 60 lines of code, 70 to 85 min. They change the same three functions.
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
2. **`wasm/bridges.rs` `shaped`, `ramped`, `bridged`** take `full: bool`: only full lengths over water, for a drawing whose end might be lifted.
   - `bridged`: `least` is the full length if `full`, else `geom::ramps().floor`.
   - `ramped`, where it crosses track, never holds back (nothing is lifted for a track crossing). It tries, in order:
     1. full length, with room for a station beside a crossed track's station (T-1708)
     2. full length, without
     3. at least 200 m (`RAMP_PER_LEVEL`, or the full length if shorter), with that room
     4. at least the floor, without

     On regular track 3 is the same as 1. Work the padded crossings out once: `station_room` reads every node.
   - Where it crosses no track it hands `full` to `bridged`. So `bridge_refused` is only ever set with no track crossed, and the second `shaped` below never
     reads the stations again.
3. **`wasm/route.rs` `route_op_as`**, where the drawn line gets its ramps. The first that fits:
   1. No end is a blueprint loose end (`dead_end_on_ground`, made `pub(super)`), or it is an old quad: `shaped` down to the floor, and that's the answer.
   2. Else `shaped` with full lengths over water.
   3. A lift, in today's order (one end, the other, both), the drawn piece at full lengths. **An end counts as liftable only if `raise_end`'s own ops pass a checked
      `World::sketch`**, taken back at once. Work that out once per end and use it in 5 too.
   4. No lift: `shaped` down to the floor.
   5. The lifts again, the drawn piece down to the floor (one end too near the water, the other short of a full ramp).
   6. Refused, with the bridge's own words.

   Reset `bridge_refused`, `ramp_found` and `ramp_failed` before each, as the lifts do now. The old quad's express pair: down to the floor.
4. **Kept at full lengths** (`least` = the full length):
   - `raise_end`: the lifted piece ramps by its own stored length, as today.
   - `wasm/flyover.rs` `ramp_leg`: a flyover picks its shape and its ramp length together, and its legs are slow curves. Changing that
     would move flyovers nobody complained about.
5. **`route_levels`** (whether `route_op` tries the next length) no longer counts `bridge_refused`, and counts a lift instead.
   - A bridge refused at the floor has no room at any length, so the other lengths aren't run.
   - A lift that leaves the drawn piece all at +1 leaves it unset today, so `route_op` stops at the first refusal, whatever it was.
6. **`short_end`** measures its reach by the floor, not the full length, now that the refusal comes on the first try. Else it could name a
   station with 500 m of room when the junction at the other end is the one too near.
7. **`ramp_tries` stays.** It still serves a ramp that is refused for what it crosses (a platform on it, say). No step is added.
8. **`station_room` gives ground metres** (added 12-28 after the build, from its one failing test: a first ramp of 340.28 m, 375.5 expected). **375.5 is
   right, and the fault is on master.** `station_room` multiplies half the platform and its 10 m by `k`, but `ramped` adds the answer to places along the line, which
   are ground metres (geom.rs, "Plane and ground"). In New York `k` is 1.32: 110 m became 145.2, and 500 - 14.5 - 145.2 is the 340.3 the test got.
   - Fix: `h = h.max(p as f64 / 2.0 + 10.0)`. `reach` keeps its `k`: it is held against node places, which are plane metres. The test stays as it is.
   - A player sees: over track with a station beside the crossing, the level stretch is half the platform and 10 m each way everywhere, no longer a third longer in New York and twice
     as long at 60 degrees north. The ramps start that much nearer the crossing. Only newly drawn track.
   - Read in the code, not run. If another test's figure moves by exactly this, change it and list old and new.

**What is stored:** nothing new. A piece keeps its aimed length (`EdgeData::ramp`) and each ramp's own place (`EdgeData::ramps`). Speed limits and labels
read each ramp's own length (`geom::ramp_limits`), and the checks take any length down to the kind's floor (`net/validate.rs`, `heights::issues`). Drawn level
changes already save such ramps, so old and new saves need nothing.

## Readers (grep, 12-28)

| Thing | Callers | What happens |
|---|---|---|
| `bridge::over` | wasm/bridges.rs `bridged`, `raise_end`, `ramped`; wasm/flyover.rs `ramp_leg`; bridge_tests.rs:287 | each passes `least` as above; the test the full length |
| `shaped` | route.rs `route_op_as`: the drawn line, and the old quad's express pair | as in 3 |
| `ramped` | `shaped`; route.rs `route_op_as` (after a lift) | after a lift: full lengths first, down to the floor in step 5 |
| `raise_end`, `dead_end_on_ground` | route.rs `route_op_as`; bridges.rs | unchanged; the caller checks what `raise_end` gives |
| `short_end` | route.rs `route_op_as` | the floor for its reach |
| `route_levels` | route.rs `route_op`, `route_op_ramped`, `route_op_as`; crossings.rs:723 | set by ramps, a lift or a track crossing; no longer by a refused bridge |
| `bridge_refused` | draw.rs:400, :814 (words); flyover.rs:291 (kept aside); route.rs | must be false when the shorter ramps fit, true when nothing did |

## Deletes

- `bridge_refused` goes from the line that sets `route_levels`. Nothing whole goes. The comments on `lay`, `over` and `route_op` that say "`ramp` m long each" are rewritten.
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
| Maglev, start lifted, a station 300 m past the water at the far end | the last ramp 160 | 228 |
| Maglev over track 500 m away that has a station there | ramps 160, with a flat stretch beside that station | the first 300, the rest 600, with the same flat stretch |

**Two crossings fairly close together stay up as one viaduct more often.** Where one short ramp made the whole piece fall back to 200 m, the track came down between
two crossings 430 m apart or more. With full ramps it needs about 1,530 m on maglev and 830 m on high speed, as it already does on a piece with no short ramp. So
there is more viaduct to pay for, and it runs at full speed. Kept (the orchestrator, 12-28).

A first ramp's speed is 0.8 km/h for every metre between the start and the water, minus 14.5 m of shore. Her river's distance is read from her
pictures (about 400 m), so her two "after" figures are estimates.

**What stays slow, on purpose:** a long ramp with a platform on it still makes the whole piece fall back to 200 m ramps. Say so in the report; no task until a
player meets it.

Track already laid keeps its ramps. She would draw it again to get the longer ones.

## Edit time and derived state

- **Derived state: none.**
- **A drawing that builds:** the same work as master, plus at most one more fit and water reading before a lift is looked for. From a blueprint loose end with no room
  for the full ramp, also one checked sketch of one piece per loose end (two at most). None of it grows with the save.
- **A bridge that is refused:** at most eight tries at the line (1 full, 3 lifts, 1 floor, 3 lifts) and one route plan. Master does four tries at each of up to four
  lengths, sixteen, with four route plans and four whole-route sketches.
- **Track crossings:** two more rounds of arithmetic at most in `ramped`, on spans already found. `station_room` once, as on master.
- Fewer lengths on the whole: a short first ramp now fits on the first one.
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
   Also there, a loose start 60 m from water and a station 300 m past it, on maglev: the start is lifted and the last ramp is 285.5 m. On master the start is lifted too and
   that ramp is 200 m.
3. `ramp_tests.rs` `at_grade_the_route_ramps_over_and_off_it_crosses_flat`, each drawn on from a loose end (master's figures run 12-28):
   - High speed over track 300 m and 4,000 m away: first ramp 285.5 m, the others 400. On master all are 200 m.
   - Regular over track 195 m away with an 80 m station on it: first ramp 180.5 m. On master 160 m. (Padded for the station it would be 130.5 m, slower than today: why
     the floor is only tried without that room.)
   - Maglev over track 500 m away with a 200 m station on it: up by 375 m or so, and level for 110 m on either side of the crossed track. On master the same level
     stretch, with 200 m ramps. (Why step 3 of `ramped` is there.)

**Expected result that changes, approved here:** `water_gap_tests.rs` F at 180 m asserts a stored ramp of 160 (`RAMP_AIM_FLOOR`). It becomes a laid first ramp of
165.5 m. Any other assertion that moves only because a first or last ramp got longer than 200, 160 or 120 m at an end that can't stay up: change
it and list old and new. Anything else that moves: stop and ask.

**In the game, once:** load `C:\Users\anita\Downloads\trainsworld-north-america-day-883.save` (`play.mjs`), maglev, two tracks, target 600, from the loose end northeast of
Fitler Square over the real Schuylkill: end just past the river, and 2 km on. Both build, one screenshot each, with the speed tags. If the
save is gone from Downloads, say so and use the scene of test 1.

Commands: `agent_cargo.py test --full` (routes move), `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `big`. **Done:**
`node trainworld/checks/gates.mjs --change fix`. All pass the worker allowlist.

## Order with other tasks

- **T-8161** (short refusals): no shared function. It edits route.rs at `drawn_crossover`, `drawn_tail_merge` and `merge_ops`, this one `route_op_as`; it owns
  `Issue`, `issue_kind`, issues.ts and the texts, this one leaves them alone. **T-8158 first if both are ready** (it is the smaller one, with no texts to
  review), but neither has to wait: the second rebases. Both edit docs/track-and-service.md, in different paragraphs.
- T-8161 reworks the `Crossing` text and drops its number. Test 1 names no figure from it, so it holds either way.

## Docs and changelog

- docs/track-and-service.md: "A bridge by itself" (the ramp's length, and a lift only where the lifted piece passes), and in "Levels" the part that starts "Ramp length per level" (shorter
  tries are for what a ramp crosses, no longer for want of room).
- Wiki: train-speed and levels-and-tunnels already say it. No change.
- Changelog, area track: "automatic ramps on fast track are as long as there is room for, and one short ramp doesn't slow the others". One with `--fix`: "fixed
  track over water being refused because of a platform behind it".

## Production files

- `trainworld/sim/src/track/bridge.rs#over`
- `trainworld/sim/src/track/bridge.rs#lay`
- `trainworld/sim/src/track/wasm/bridges.rs#bridged`
- `trainworld/sim/src/track/wasm/bridges.rs#raise_end`
- `trainworld/sim/src/track/wasm/bridges.rs#dead_end_on_ground`
- `trainworld/sim/src/track/wasm/bridges.rs#short_end`
- `trainworld/sim/src/track/wasm/bridges.rs#shaped`
- `trainworld/sim/src/track/wasm/bridges.rs#ramped`
- `trainworld/sim/src/track/wasm/bridges.rs#station_room`
- `trainworld/sim/src/track/wasm/route.rs#route_op`
- `trainworld/sim/src/track/wasm/route.rs#route_op_as`
- `trainworld/sim/src/track/wasm/flyover.rs#ramp_leg`
- `trainworld/docs/track-and-service.md`

## Not checked

- That a lifted end's ops can be sketched on their own in the middle of `route_op_as`, with the drawing's new nodes already set aside. The same is done
  between tries in `route_op_ramped`. First thing to try: test 1 at 385 m. If it can't, raise after those nodes are released and plan again.
- The figures under "After" are worked out from the rule, not run.

## The check's points, and what was done with each

1. **Order in `ramped`: taken, with one step added.** The floor is tried only without room for a station. But dropping that room for every shorter ramp would take away
   the flat stretch fast track gets today beside a crossed station (maglev at 500 m, run on master), so 200 m or more is tried with it first.
2. **Track crossings from a loose end: the point is right, solved without a retry.** Only water can lead to a lift, so only `bridged` holds back; `ramped` goes down to the floor at once.
   A retry on `ramp_failed` would do the same work twice, stations included.
3. **The far end after a lift: taken, after the floor without a lift.** Else a start with 300 m of room would be lifted just because the far end is short too, which
   moves track that stays put today.
4. **Refused at the floor, no other lengths: taken**, by taking `bridge_refused` out of `route_levels`. `short_end` reads the floor.
5. **Names, `pub(super)`, the done command: taken.**
6. **Longer viaducts between crossings: kept**, under "What the player will see".

None rejected.
