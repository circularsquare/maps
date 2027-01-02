# Plan: a train reversing partway stands on its platform

Track lead, 2027-01-01, read from master 5fed04d52. No task id yet: rename to `T-####-plan.md` when it is filed. Nothing was built or run.

**Report:** Qiufen, Discord 01-01, picture 1 (`artifacts/trainworld/feedback/discord/bug-reports/1588716898638372864-1-bug1.png`): at a station where a line reverses partway
the train's front stops at the platform's middle. Half the train stands outside the station and blocks the line behind it.

## Cause

`build_run` (`sim/src/track/service/build.rs`) stands a turning train's middle `train_len / 2` short of the station's node, because the run's path ends its way in there: the two path
entries meet at the node and the train can't be drawn past it. T-3053 fixed the same fault at a line's ends, where the drawing lays the train on past the run. Partway has no such thing.

## The rule

**A train reversing at a stop stands with its middle at the stop, as at a line's end, wherever the track under the platform is built.**
Track rules: 0 added, 0 removed. R40 (a stand point lies on its platform's track) becomes true of the whole train here. Goals: none less true.

## The model

**The run goes on past the stop until the train's middle is at it, and comes back.** That is the shape a shunt already has in a run: `[a, h, h back, b]` with the two legs
cut to `rem` m (`shunt.rs`, `shunt_window`). Profile, samples, path tables and the train guard already read it. So nothing new is drawn and no offset is faked.
- In `build_run` only. The line's stored path, the router, its price, the line check and saves don't see it.
- `rem = min(train_len / 2, built_past(stop, far side))`, `Network::built_past` being what `end_short` uses. With 0 (planned track, a dead end, no track on) the run stays as today.
- The stop keeps its index at the first pass. Its stand is unchanged in form: turning point at `node + rem`, middle `train_len / 2` before it, jump `train_len`.
  With a full `rem` the middle is at the stop. With less, the front is at the end of built track, as `end_short` gives at a line's end.

**Why nothing simpler works:** moving the stand to the node without the legs folds the front half back over the rear half in the drawing. Shifting only the drawing needs a new number per
turn in the shader, the guard, clicks and the hover.

## Changes

1. `build_run`: after the run's entries are known and before distances are summed, put the two legs in at each stop reversal and move every index past it (`stop_idx`, `reversals`, `end_back`, the stops'
   visits, `shunts`, `turns`). Do it in one helper that owns the shift. `run.turn` is set from the reversals found before the legs go in.
2. `capacity.rs` `build_nodes`: the turn is booked where the stop has `turn`, no longer where two entries turn back at it. The reversal at the legs' far end is skipped, as a shunt's is today.
3. The two legs hold no track section. They lie on the platform, which the turn holds already (E7, `CROSS_TURN_S`). `throat::use_dir` would else make the track beyond single track for
   every other line there and cut their trains per hour. This is the one place they differ from a shunt: a run needs to say which of its `shunts` are a stop's.
4. Overtaking and following (`capacity.rs` 1053-1119) break shared track at `d_turns_back`: it now breaks at the legs' end, half a train on. Check that no shared stretch gains the legs.

## Readers to go through before coding

`stop_idx` and `turn`: `capacity.rs`, `capacity/sections.rs`, `net/stations.rs`, `runs.rs`, `service.rs` (`visits`, `stands`, `platform_span`, `segment_at`), `wasm/`: `crossovers.rs`, `demand.rs`, `kept.rs`,
`lines.rs` (868, 1567), `money.rs`, `polylines.rs`, `runrows.rs`, `service.rs` (1129), `snapshot.rs`, `wasm.rs` 733. `shunts`, `shunt_leg`: `capacity.rs` 473, `throat.rs` 110, `service/build.rs`, `service.rs` 282-288.
Any that pairs `run.segs[i]` with the line's stored path entry `i` breaks with two entries more. `polylines.rs`, `kept.rs` and the map's line strokes are the likeliest.
**If more than three of these need their own correction, stop and report:** then the legs are the wrong place for it.

## Figures

A round trip gets a train's length longer each way at such a stop, about 10 s. Nothing at lines without a partway stop reversal. Expected: no change in trains per hour at the turn.
Count first, on the typical and the big save: lines with a stop reversal partway, and how many of them change trains or trips.

## Edit time, derived state

No search, no scan of the world; two entries in a run that is built anyway. None kept.

## Deletes

The comment's rule in `build_run` that a turning train stands half a train short of a through station's node. No saved model changes.

## What the player will see

A train reversing at a station partway stands in the station, and the track behind it is free as soon as it has pulled in.

## Not asked for

Nothing. Qiufen also wrote that only one platform is used there. That is the rule today (a partway turn uses the platform it arrives on) and stays.

## Tests

- `sim/src/track/tests.rs` `a_line_reversing_at_a_mid_stop_runs`: the stand is at the stop, no longer half a train short. It is the one expected result that changes: old x `train_len / 2` from T, new 0.
  Its T has to keep platform track on both sides; the dead end case in the next test stays as it is.
- Same test: a line through on that same platform track keeps its trains per hour to the bit with and without the other line's legs.
- Same test: track beyond the stop planned only, so the stand is as today.
- `agent_cargo.py test --full`; `edit-work.mjs` typical, then big. One screenshot at a switchback laid in the game.

Changelog: "trains turning back partway along a line stop fully inside the station".

## Production files

- `trainworld/sim/src/track/service/build.rs#build_run`
- `trainworld/sim/src/track/service.rs#Run`
- `trainworld/sim/src/track/capacity.rs#build_nodes`
- `trainworld/sim/src/track/throat.rs#use_dir`
- `trainworld/sim/src/track/tests.rs#a_line_reversing_at_a_mid_stop_runs`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json`

Estimate: 180 minutes to landed, like other track fixes in the sim. Builder: Opus; indexes that are off by two are quiet.

VERDICT: simplest
