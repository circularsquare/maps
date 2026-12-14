# T-6571 plan: no new track changes its spacing beside a platform

**Build it with the fixes in item 5 of notes/T-6571-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins:** the room order and the room cap apply only in EndsState::PushFree, and change 4 is dropped.

**Calls after the code review (orchestrator, 12-14 17:05; artifacts/trainworld/claude-reviews/t6571-code.md):**
- **Finding 1 is in this task:** a station standing on a piece's end node (a terminus, a plain joint) counts as a platform there, as `hit_end` in passing.rs already reads it. Test: a passing loop at a terminus.
- **Loop run-out stays 20 m** (finding 2). On rail and high speed the least radius needs a little more, so the last metres beside the platform may be short of 4 m: about 0.4 m on rail, 1.5 m on high speed. The loop test expects at least 3.6 m on rail and the full 4 m within 0.05 m on tram. Longer loops cost more, so they are Anita's call.
- **Finding 3 belongs to T-6570**, which lands after this.
- **Finding 4 stays as it is:** pieces too short for two bends. Name it in the notes.
- **Finding 5, keep the code:** where both ends at a joint are new, the one with more room bends, platform or not. "The same stored bends as master" holds for joints with one new side.

One landing, Gemini Neon, about 60 minutes. After T-6501. **Beside T-6551 and T-6570: no shared function.** Before T-6554.
Paths are under `trainworld/sim/src/track/`. Diagnosis: notes/passing-tracks-shape-2026-12-14.md, part 2; numbers for Add a track from notes/T-6554-plan.md. Read from T-6501's tree (70a0d0678); nothing new was built.

## Cause
`end_eases` (ends.rs) bends a new track's end onto the rail it meets, over 80 m or more (`ramp_lens`, lateral.rs). It knows the piece's length and not where the platforms are. Three things a player sees come from it:

| | Beside the platform today | Should be |
|---|---|---|
| Passing tracks, a joint 30 m past the platform | 1.2 m island, 7.3 m side | 4, 10 |
| Passing loop on single track, at the platform ends | tram 1.4 m, rail 0.6 m | 4 |
| Add a track at a side or outer platform, a joint 30 m past it | 6.2 m | 10 |

In the last one both pieces at the joint are new track, and the end that bends is the first in the joint's list, here the one beside the platform.

## Model and invariant
**New track changes its spacing only between a platform's end and the next platform, never beside one.**
One function owns the length and the place of every such bend, so the rule goes there once, for Add a track, passing tracks, loops and drawn track alike.

Why not simpler: giving passing tracks more room (T-6570) mends only those with room to run on. Loops and Add a track keep the fault.

## Changes
1. **ends.rs, new `end_room`.** For a piece's end: the distance to the first platform on that piece, those that run on onto it from the next piece included; the whole piece where there is none.
2. **ends.rs `end_eases`:**
   - A bend is no longer than its end's room, and no shorter than the track type's least radius allows for that move. Where both can't be had, the least radius wins.
   - A piece with a platform never takes one blend over its whole length: each end has its own bend.
   - Where both track ends at a joint are new, the end with more room bends. Single track still goes first, as today.
   - Only for new edits. The old ramps used when an old save is opened stay as they are.
3. **lateral.rs.** The least length for a move and a radius, beside `ramp_lens`, which itself stays as it is.
4. **wasm/crossings.rs `drawn_added_track`**, the other caller: the same cap through the same function.
5. **Docs.** track-rules.md: a row for the invariant. track-and-service.md: the passing loop and end bend paragraphs.

## Deletes
None.

## Readers (from a search; tests left out)
```
end_eases     ends.rs:211 (owner)  world/reroute.rs:407 (end_ops: every edit)  world/load.rs:222 (old saves, drawn places)
ramp_lens     lateral.rs:90 (owner)  ends.rs:284  wasm/crossings.rs:495
old_ramp      lateral.rs:106 (owner)  ends.rs:286  drawn.rs:42  save/blocks/late.rs:328 (old saves)
end_target    ends.rs:156 (owner)  ends.rs:228
platforms_on  net/stations.rs:1392 (owner; read here, not changed)
```

## Tests (wasm/offset_tests.rs; loops in wasm/passloop_tests.rs)
- **First, failing today:** Add a track at a side platform station of 2, 4 and 6 tracks, a plain joint 30 m past the platforms, each side. Expected: the new track keeps its distance to the platform's track along the whole platform and changes spacing past the joint; its two ends meet.
  (At stations with side platforms inside, 4 and 6 tracks, the neighbour is also pushed. Compare the new track with its own place there; the gap to the neighbour is T-6554's.)
- **A passing loop** on single track, tram and rail, platform 60, 100 and 200 m: 4 m between its tracks along the whole platform. It is no longer than on master.
- **Passing tracks** with a branch 30 and 50 m past the platform, where they can't run on: 4 m along the platform.
- **Two stations close together** (platform ends 60 m apart) on one piece: both bends between them, neither beside a platform.
- **No platform on the piece:** the same stored bends as master, byte for byte, on the double into four, four into double and passing loop scenes.
- **Opening a save changes nothing:** the old save tests as they are.
- **Speed:** print the new track's speed limit beside the platform and past it, before and after, in the first two tests. A shorter bend can be slower; trains there are stopping or starting, so a drop is reported, not mended.
- **Stop rule:** an existing test that fails and states another rule. Report it, old and new line. Tests that pin an 80 m bend on a piece with a platform are expected to change.

## What the player will see
Passing loops, passing tracks and added tracks run straight along the whole platform and move over only past its end, a little more sharply where there is little room.
Changelog (track, fix): "new track no longer cuts across the ends of platforms". No new in-game text.
**Saves:** track already laid keeps its shape. Laying it again gives the new one.
**What stays:** passing loops on high-speed track keep their 20 m past the platform and need about 25, so their last 5 m still lies beside the platform end.

## Not asked for
- Make passing loops on high-speed track about 5 m longer at each end, so they run straight along the whole platform? They would cost slightly more.

## Edit time and derived state
One look at the platforms of each piece an edit lays. No world scan. Derived state: none.

## Order
**After T-6501. Beside T-6551 and T-6570.** T-6570 reads `ramp_lens` and doesn't change it. T-6554 changes `end_eases` (only the new track bends) and `drawn_added_track`, so it comes after.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`, then `agent_cargo.py wasm` and one game run: a passing loop on single track, one picture.

## Production files
```
trainworld/sim/src/track/ends.rs#end_eases#end_room
trainworld/sim/src/track/lateral.rs#ramp_lens
trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```
Plus wasm/offset_tests.rs and wasm/passloop_tests.rs.

## Estimate
About 60 minutes, a guess (the diagnosis says 45; the joint with two new ends is extra): first tests 15, the bend 20, full suite 25.

VERDICT: simplest
