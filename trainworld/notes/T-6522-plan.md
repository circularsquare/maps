# T-6522 plan: a train at the end of its line stands only on built track

**Build it with the two fixes in item 5 of notes/T-6522-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.**

**Mid-build call (orchestrator 4, 12-15, from the Opus review artifacts/trainworld/review/T-6522-review.md finding 3):** end_short is worked
out per run end, from that run's own stop node and direction, not once per line end. At a complex end where run 0 arrives at anchor X and
run 1 leaves from anchor Y, each reads its own anchor's built track; where X and Y are the same it gives the same number as before. This
replaces "worked out once per line end, both directions read that one number".

Written 2026-12-14 from master's code and T-6362's diff (its code and docs; its test changes were not read). Nothing was built or run.
Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Gemini Neon, about 60 minutes, one landing, after T-6362.

Anita, 12-14 11:45, on T-6362's "The lie": "ok great. i think thats fine. why dont we just fix the main risk? it seems fixable".

## What decides it today
- **Where a train stops** (service/build.rs `build_run`): its middle stands on the stop's node, and an inside-a-piece station's node is the platform's middle. Where a
  station's node has one built end, the whole platform lies on that built side and trains stand half a platform back from the node.
- **Turning back partway along a line:** its front stands at the platform's middle and the rest behind, on track it came in on.
- **Train length** (shunt.rs `cars_fit`): the most cars the line's shortest platform holds, or the length the player set if that is less. So no train is longer than any
  platform it stops at (one car is the least). Platform length reaches capacity through this, through how far before a platform a train holds, and through
  `shunt_m`, how far past a switch a train reverses.
- **A line runs** (net/paths.rs `line_constructed`) when its route, stations and platforms are built. It never asks about track past the last stop.

**So only one place goes wrong: the two ends of a line.** Everywhere else a train's whole length lies on its line's own route, which is built. At an end, the half of the
train past the platform's middle lies on track the route doesn't include.

## Model and invariant
**At the end of its line a train stands with its front no further than the built track goes.**

How far short of the middle it stands = half the train, less the built track past the middle, never below zero. It is worked out once per line end, and
both directions read that one number, so the train leaves from where it arrived.

**Why the line never has to wait, and no train gets shorter.** A train can always stand further back: the track behind it is its own route, at least a
train long, since two platforms on one track can't overlap and neither is shorter than the train. So `line_constructed` and `cars_fit` don't change, and no lengthening or placing can stop a line.

**Why nothing simpler, and the others weighed**
| Option | What goes wrong |
|---|---|
| (a) stand on the built part, and wait for the track when the train doesn't fit | The first half is this plan. The wait is not needed, and it would let a lengthening stop a running line once trains grow to the new length. |
| (b) a platform counts only as long as its built track | `cars_fit` also decides where trains reverse (`shunt_m`), so routes could change with a blueprint. A joint just past the middle leaves room for no car, so the line would have to stop anyway. It shortens trains and cuts capacity. |
| (c) Construct or Lengthen on the station also builds the track under it | Undoes T-6362: the station's price includes track again, and it builds track the player switched off. Lengthening a built station charges for track at once. Track planned there later, and games already saved that way, stay wrong. |
| (d) the line waits until the track under its platforms is built | Lengthening a platform stops a running line. Against the goal. |
| (e) refuse to lengthen a built platform over planned track | Brings back the refusal T-6362 removes, and doesn't cover building piece by piece. |

## Changes
1. **net/stations.rs, new `built_past(n, side)`**: for an inside-a-piece station, how far from its middle toward that side the first planned track under its
   platform starts, or none if it is all built. It walks with `platform_walk_from` on the station's platform tracks that are built on its home piece, and a hop counts as planned when its piece is not
   built or any of those tracks is planned there. It looks at every such track, not only the line's, because trains at a Terminal also use the other platform.
   None for a station on a joint (see "Not covered").
2. **service/build.rs, new `end_short`**, called by `build_line` for each of the line's two ends, the result carried in `Served`:
   - zero for a planned line (its preview shows the whole plan), and for a circle;
   - zero where trains carry on past the station into the other run rather than turning back there (`turns_back` of the arriving entry and the other run's first one, the
     test `line_polylines_in` and `terminal_alt_ends` already use): that track is on the route, so it is built;
   - a balloon's one end is both its first and last stop, so both read the same number.
3. **service/build.rs `build_run`**: the `ports == 1` branch becomes "stand back by this much": half a platform as today where the node has one built end, else
   `end_short` at the run's first and last stop, else nothing. The existing limit (never past halfway to the next stop) covers both.
4. **world/history.rs `lines_touched_with`**: a line is also rebuilt when an edit changes track under the platform of its first or last stop. It takes
   `anchors_covering` of `der.moved`, which holds every piece an edit sets, so constructing the missing piece moves the trains at once. Without this they stay short until the next edit to that line.
5. **Docs.** docs/track-rules.md, "Lines and trains", new row (next free number, R89 today): "At the end of its line a train stands with its front no further than the built track goes." Owner
   service/build.rs `end_short`, net/stations.rs `built_past`. docs/track-and-service.md 6.1 Stations, beside "trains stop at its middle", one sentence.
   DECISIONS.md Stations: T-6362's entry loses its lie and gets this one: "A train too long for the built part of its last platform sticks out past the platform's near end,
   as one turning back partway already does. It keeps its length, and the line keeps running."

## Readers (from a search)
```
Run::stop_s            service/build.rs:244 257 (owner) 266 281 285 292 308 316 319 330 346 347 397 617   service.rs:128 138 483
                       capacity.rs:774 1232 1233 1239 1240 2145   timing.rs:1174 1175   boarding.rs:1691   boarding/hour.rs:112 237
                       wasm.rs:724   wasm/money.rs:447   wasm/service.rs:933   wasm/snapshot.rs:483   wasm/polylines.rs:642   wasm/crowding.rs:76
cars_fit               shunt.rs:24 (owner) 33   service/build.rs:434          not changed
line_constructed       net/paths.rs:136 (owner)   service/build.rs:413 584    not changed
built_ports in a run   service/build.rs:235   service.rs:176                  not changed
lines_touched          world/history.rs:1474 1478 (owner) 791 1249 1551
anchors_covering       net/stations.rs:1352 (owner)   world/impact.rs:133
platform_walk_from     net/stations.rs (owner)   wasm/draw.rs:1152   wasm/polylines.rs:520 704   wasm/stations.rs:884 1001 1493
the drawn place        app/src/map/rendererShaders.ts:1505   app/src/map/networkEval.ts:327   app/src/map/terminalBays.ts:208
```
Every reader of `stop_s` already takes an end that stands back from the node, because stations with one built end do that today. The map draws a train at
`stop_s` and only limits it at the line's ends by `endClear`, which is zero at a platform that runs on both sides. So no app change.

## Deletes
None. The one number replaces no stored state, and `build_run` keeps one branch for standing back instead of two.

## Tests (wasm/tests/blueprint_tests.rs)
Scene `straight(2, 3000, ...)` from wasm/tests/scenes.rs, with `add_point` at 1100 and 2030 as T-6362's test has it. Av E's middle is at 2000 and its platform is 120 m, so the far piece starts
30 m past the middle. Build the route, both stations and the trains, and leave the far piece planned.
- **Short trains don't move:** with 3 cars, both runs stand at the platform's middle, the same as with the far piece built.
- **Longer trains stand back:** with 4 and then 6 cars, the train's front is at the joint in both runs, the two runs stand at the same place on the ground, the line runs, and its cars are not cut.
- **Constructing the far piece** puts the trains back at the middle in that same edit, and undoing an edit that moves them restores where they stood.
- **Lengthening** both built stations, Av E's over planned track: the line still runs, its trains grow, and no train's front passes the joint.
- **Planned track only beside the line's own:** with one of the far piece's two tracks planned, trains at a Terminal stand short on both platforms.
- **Unchanged:** a planned line's preview, and a line whose trains go on past the last platform to turn, stand where they do without this change.
- **Rebuild check:** after constructing the far piece, the line's service equals one built from scratch (`laid_afresh`, service/build.rs, does this comparison).
- **Stop rule:** any existing test that fails. No test should change, because nothing before T-6362 could have planned track under a running line's last platform.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`, then one game run after
  `agent_cargo.py wasm`: a line ending over a mixed platform, one screenshot before and one after constructing the far piece.

## What the player will see
1. You build a line piece by piece and leave blueprint track under the far half of its last platform. The line runs. Its trains stop a little before the platform's middle, with
   their front where the built track ends.
2. Trains that need no more than the built part stop in the middle, as now.
3. Trains longer than the built part stick out past the platform's near end, over built track. Example: a 200 m platform with 30 m built past its middle holds
   130 m, so a 10 car train sticks out 70 m and a 5 car train fits.
4. You lengthen a built platform over blueprint track. The line keeps running, and trains that grow stop the same way.
5. You construct the missing piece, and trains stop in the middle again.

Nothing is refused, no line stops, no price changes, and there is no new text. Changelog: one fix item, hidden with `--note "fixes unreleased T-6362"`.

## Not asked for
Ideas only, not in the build:
- Should a station whose platform has blueprint track under it say so in its panel, with a button that constructs that track?

## Not covered
- **A station placed exactly on a joint** is the older kind, with its node on the joint. If the far piece is planned it is already right: trains stand wholly on the built side.
  If the far piece is built and only an added track on it is planned, a line ending there on that track still overhangs by half a train. T-6485 turns
  joint stations into the kind this plan covers, so it needs no task of its own. Check it there.

## Edit time and derived state
- **Edit time:** `anchors_covering` adds one bounded walk out from the edited pieces per edit, the kind `validate` already does with `anchors_near`. Each rebuilt line adds two platform walks.
  No whole-world scan inside a loop, no cache skipped, no whole-save work. An edit to track under a running line's last platform now recalculates that line.
- **Derived state:** none stored on the network or in the save. `end_short` lives in the line's service and is worked out when the line is rebuilt. Change 4 keeps it in step.
- **Figures:** no line changes unless planned track lies under its last platform, which the check T-6362 removes used to refuse.

## Overlap
- **T-6362** edits `stations.rs`, `links.rs` and the same docs. Start after it lands. It does not edit `build_run` or `lines_touched_with`.
- **T-6515** (a broken line shows where its track is missing) is about lines that don't run. These lines run, so it has nothing to mark.

## Production files
Plus wasm/tests/blueprint_tests.rs.
```
trainworld/sim/src/track/net/stations.rs#built_past
trainworld/sim/src/track/service/build.rs#Served#build_run#build_line#end_short
trainworld/sim/src/track/world/history.rs#lines_touched_with
trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md, trainworld/changelog/next.json
```

## Estimate
About 60 minutes, Gemini Neon: code 15 (about 50 lines), tests 25, full suite, gates and game run 20. Similar track tasks took 70 to 100 minutes from launch to landing, waits
included (T-6418 71, T-6390 75, T-6467 79, T-6340 102).

VERDICT: simplest
