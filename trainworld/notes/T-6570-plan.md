# T-6570 plan: passing tracks run straight beside the platforms, and the line stays joined

**Call made mid-build, 12-16 07:17 (orchestrator, answering t6570's question 1):** Agreed. Keep legacy_windows and the current 10 m whole-metre search as they are (old saves load as saved). For live edits, try at least the ramp length independently on each side, else base or the last eligible plain joint, per the plan; keep stored spread reach as stored. The invariant to hold and state in your report: along the whole platform the passing track lies a full track away, and the line's own track never moves (docs/track-rules.md precedence: existing rails stay put before the cheapest automatic choice). On island branches: if master now builds them and the result meets that invariant, the test expects success. GOALS Track 4 allows refusals only for overlap, running into a platform, or the place's own limits, so a StationCurve refusal there was the wrong expectation. Change it, and give the test's name with old and new expectations in your report. Question: "T-6570 master now has T-6554 and addtrack.rs station_segment already crosses joints with full reach and merges rings, searches whole metres symmetrically to base for outward strips (10 m), keeps 4 m at base, legacy_windows uses old lengths. Plan says 80 m wanted per side else base, last plain joint if blocked, old tests expect island branch StationCurve but passing no longer recomputes spreads. I propose preserve legacy_windows and current 10 m search, for live edits try at least ramp_lens for 4 m independently per side else use base or last eligible joint per plan, preserve existing stored sp"

**Call made mid-build, 12-16 07:35 (orchestrator, to t6570):** Review findings: artifacts/trainworld/gemini/t6570-review.md. No PLAN CHANGE; the simplicity check agrees with your model (optional: drop Way::pruned for b.legs.is_empty()). Fix findings 1-4 and add the regression tests it names for 1-3, then run the full suite (agent_cargo.py test --full, since this moves routes) and agent_cargo.py check, and report. The general rule holds: fix your own code and keep going; ask with question.py before you change any existing test's expected result, loosen or skip a check, or change a rule. Ignore the patch-hygiene note about game json (market-rows, zones, zone-successors): that is the tree's base sync, not your change; don't edit those files.

**Call made mid-build, 12-16 07:37 (orchestrator, answering t6570's question 1):** OK, your rule, not strictly arm zero: cap when the main itself is truncated or every direct continuation was lost at that same joint; never for a lost arm with surviving siblings; check each arm's length in retain. Add a test for each side of it: a normal narrowing merge keeps its clamp, and a lost arm with a surviving sibling does not cap the claim. Say in your report that you departed from the review's wording and why. Question: "T-6570 finding 4: track_partner_inner stops at every trailing merge in normal play. Even a sole continuation onto a shared track is stored as a branch by way_out. Setting joint_cap only for arm zero would therefore remove the clamp from normal narrowing merges. I propose applying the cap when the main itself is truncated OR all its direct continuations have been lost at that same joint, never for a lost arm with surviving siblings, and checking each arm length in retain. OK or strictly arm zero?"

**Call made mid-build, 12-16 07:49 (orchestrator, answering t6570's question 2):** Agreed: full Rust suite, agent_cargo.py check and gates, with the rebuilt Paulstrasse shape measured by the Rust test. No 16 edits on the old Berlin save (old saves test conversion only). Add one game picture, since she reported this from a picture and a change she sees gets a visual review: build your tree's WASM once (agent_cargo.py wasm), lay a station with passing tracks and a plain joint close past the platform the game's way on a new map (play.mjs), and save one screenshot at a zoom where the passing tracks and the line's own track are both clear. Put its path in your report. Question: "T-6570 verification scope: approved plan lists wasm and game picture and 16 edits on the old Berlin save, but todays worker budget says Rust only, CLAUDE says old saves test conversion only, no game open and resume asks full + check. I propose full Rust and check and gates only, with rebuilt Paulstrasse measured by the Rust test. Agree or want the game picture or other verification?"

**Call made mid-build, 12-16 08:08 (orchestrator, to t6570):** The Opus visual review failed the picture (artifacts/trainworld/claude-reviews/t6570-visual.md): the level 1 picture is too far out and has no line on the track, so it can't show the line's own track unmoved; it seems to show two straight tracks running under the island; and Paulstrasse's own case, at ground level, where you said the stretch didn't cross the joints, has no picture. Do this: at ground level, lay the Paulstrasse shape (a station with a plain track joint close past the platform), add the passing tracks, run a line through it, and take one screenshot zoomed in so the platform, both passing tracks and the line's own track fill the frame. If at ground level the passing tracks still stop short of a full track away along the whole platform, or the line's track moves, that is the bug this task is for: find why ground level differs from level 1 and fix it, with a Rust test of that shape. Also check the 'two straight tracks under the island' in your level 1 picture and say what they are. Then the full Rust suite and check again, and report with the new screenshot's path.

**Call made mid-build, 12-16 08:16 (orchestrator, answering t6570's question 1):** Agreed. Add the Rust test for the real ground shape (28/45 m, the automatic-ramp side, a line running through) checking actual track positions and gaps to 1 mm. Leave the renderer's sampling alone: 7 mm is under a pixel and outside this task. In your report give the flat-ground screenshot's path and one sentence on the ramp side (where the passing track stops and why the plan allows it). Question: "T-6570 visual: flat ground and level 1 match with 4 m platform gaps, screenshot at 10 px/m with running line. Earlier station selected as ground had auto bridge ramps at the far cuts: one site actually elevated 8m, the other level zero with one ramp and fallback to joint at 45m. Rendered polylines re-sampled by Rail::chainages show up to 7 mm interpolation delta outside joints after cut, and ground ramp-side gap ~3.99 m at platform tip, while stored geometry looks exact. I propose add a Rust test for actual ground 28/45 m with automatic-ramp shape and through service checking 1 mm actual track"

**Calls after the second review (orchestrator, 12-14 18:27; artifacts/trainworld/claude-reviews/t6570-code2.md); these win over everything below:**
- **1 and 2, one change that makes it simpler:** a track that loses a contest with the same push keeps its way and its curve as on master; the one push per track is decided where the pushes are written. Only a loser with a different push is cut. So equally pushed tracks meet, and `stop` never names a piece the way no longer has.
- **3:** the parting's 80 m is wanted, never required. On each side, where it doesn't fit (another platform, a ramp, a joint under the platform), that side uses master's length, decided in one place for a side on the station's own piece and one past a joint. Nothing master lays is refused, and no new track ends under a platform.
- **4 is its own task.**
- Tests: an island station with passing tracks, joint 28 m out and the next platform at 58 m, rails meet within 1 mm at the joint; an old save without stored spreads where a narrower piece joins past the station, opened; a station with another platform 60 m out, accepted and same length as on master; the island with a branch at 10 and 30 m checks that its refusal is `StationCurve`.

**Calls after the code review (orchestrator, 12-14 17:08; artifacts/trainworld/claude-reviews/t6570-code.md):**
- **Findings 1, 2 and 3 are in this task**, at the place the review names: a contest is told apart by the end it enters by, a ring piece reached from both sides gets one plan with both windows, contests at or past the lane's own stop don't count, and a refresh treats a merge that another of the station's tracks wins as a joint cap, never a refusal.
- **Finding 4, with finding 3 of T-6571's review (claude-reviews/t6571-code.md): where the stretch ends.** It ends either far enough past the last joint it crosses that its last piece holds the whole parting, or at a plain joint. It runs on as far as it needs, and where that isn't possible (a neighbor's platform, a ramp, a joint it can't cross, a last piece too short), it ends at the last plain joint at least `RUN_OUT_M` past the platform, as on master. So nothing master accepts is refused, but for the one exception in the plan.
- **No new refusals** (Anita, 12-14 17:53: "dont want new refusals"): the plan's refusal under 20 m before a joint it can't cross is dropped, for a branch and a crossover alike. The stretch ends at that joint, as on master. This replaces change 3's last sentence, "the one exception" above and "What the player will see" line 4.
- **Finding 5 stays:** with platforms on both sides and a joint very close, the line's own track gets a tighter curve. Rails meet. Name it in the notes with its speeds.
- **Finding 6 is in this task:** the room is measured on the curve before any joint clamp.
- **Finding 7:** the plan's tests, plus a ring with a second station, two close stations before a merge, and a refresh after a short clamp.

**Build it with the fixes in item 5 of notes/T-6570-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins:** a clamped outer track never makes an inner one refuse, dead ends decided like uncrossable joints only where a train would need to pass, and the quote test covers where the pushes agree.

One landing, Gemini Neon, about 75 minutes. After T-6501 (same functions). **Beside T-6551 and T-6571: no shared function.**
Anita, 12-14, with a picture of Paulstrasse: "passing tracks looks really bad. i think this a regression?" It is, since 0.5.0.2.
Paths are under `trainworld/sim/src/track/`. Diagnosis: notes/passing-tracks-shape-2026-12-14.md, part 1. Read from T-6501's tree (70a0d0678); nothing new was built.
Probes: `artifacts/trainworld/scratch/passinglook/` (`placed`, `shape`), `artifacts/trainworld/scratch/t6554plan/merge.mjs`.

## One rule for this and T-6554?
**For Add passing tracks, yes, and it lives in T-6554:** an add works no station out again, so the line's own track can't be pushed by it, once or twice.
**It doesn't remove the fault here.** `spread_group` (net/spread.rs) pushes a track past a joint once for each station track leading into it, whoever asks. Two ways to it without adding track:
- A station with passing tracks made longer. From 200 to 400 m: the line's rails end 1.7 m apart at the joints.
- An island placed on two tracks that run into one, 30 or 60 m past it: the one track gets two pushes.
So this landing mends `spread_group` itself and the room, and puts her station right without waiting for T-6554.

## Model and invariant
**A station writes at most one push on a track past a joint: the push of the track that carries straight on into it. And passing tracks part from the line only in the room past the platforms, which runs on over plain joints as if they weren't there.**

Why not simpler: the longer room alone closes the curve before the joint for a new pair, but a longer platform uses that room up again. One push alone keeps the rails together, but the passing tracks still overlap beside the platform.

## Changes
1. **net/spread.rs `spread_group`.** Before the curves are sized, find the tracks past a joint that two or more of the station's tracks lead into, tracks with no push included.
   - The one that carries straight on is the one whose own place is nearest that track's own place. It alone goes on past the joint.
   - The others end at the joint. With the same push they simply meet there. With another push they close up to it in the room there is, as short as needed.
   - **Never a refusal for this.** Where the curve can't close, the extra track keeps today's short link. The line's own rails always meet.
2. **net/spread/parting.rs `Leaving`.** It counts the tracks that stay put too, so a bundle is "even" only if all its tracks are pushed alike. Today a side platform's passing track passes its 6 m on to the line's track.
3. **passing.rs `passing_windows`.** The stretch goes on over plain joints (`passing_joint`) until it has its room: the most of turnback, the station's curve plus 21 m, and the parting (`ramp_lens`'s own length for 4 m, 80 m; read from it, no second copy).
   At a joint it can't cross it ends there, as today. With under 20 m left past the platform (`RUN_OUT_M`): refused with today's message, as in 0.5.0.1.
4. **net/stations.rs `anchor_stretch`.** It takes how far to walk. Today it stops at the last joint the platform itself reaches. Its two callers in loops.rs and the "crowded" check keep today's reach.
5. **Docs.** track-rules.md: a row for the invariant. track-and-service.md: the passing tracks paragraph (the stretch runs on over plain joints).

## Deletes
The note in passing.rs's head that only pieces the platforms run on onto are cut.

## Readers (from a search; tests left out)
```
spread_group      net/spread.rs:1012 (only caller, spread_groups)
spread_groups     net/spread.rs:574 601 962 1003 1697
Leaving           net/spread/parting.rs:216 (owner)  net/spread.rs:1073 1149 1159 (spread_group)
pushed_legs       net/spread/way.rs:225 456  net/spread.rs:1267
anchor_stretch    net/stations.rs:1515 (owner)  loops.rs:162 200  passing.rs:47 69
passing_windows   passing.rs:31 (owner)  182 (quote)  202 (the edit)  259 (spread_room)
ramp_lens         lateral.rs:90 (owner)  ends.rs:284  wasm/crossings.rs:495
```

## Tests (wasm/spread_tests.rs; passing in overtake/tests.rs)
- **First, failing today: the rebuilt station** (`placed.mjs`, `shape.mjs`): two tracks, tram and rail, side and island, plain joints 28 and 45 m past the platforms; also 60/60 and 100/100. Expected: every old rail past the joints within 1 mm, joined rails meet, at most one push a track, no links, gap 4 m (10 m at side platforms) along the whole platform. Undo to the byte.
- **Then made longer:** platforms 200 to 240, 280, 320, 400 m with passing tracks there: the line's rails meet at every joint.
- **Without passing tracks:** 4 tracks into 2, 2 into 1, 6 into 4, 3 into 2, side and island, joint 30, 60, 200 m: the track that carries straight on meets its partner, one push a track, **and no case refused that master accepts**.
- **A joint it can't cross** (a branch) 10, 30 and 100 m past the platform: refused, laid, laid.
- **Quote equals charge** for a stretch over a joint.
- **Her save:** the 16 stations that take passing tracks. Expected: joined rails meet at all, no track has two pushes (3 stations today), and none of the 16 becomes refused unless change 3 says so; list them. Placed track may still move a little here: that is T-6554's.
- **Stop rule:** an existing test that fails and states another rule (t6414, t6433 and t5722 are the near ones). Report it, old and new line.

## What the player will see
Passing tracks lie a full track away along the whole platform and join the line further out, past a plain joint if one is in the way. The line's own tracks stay joined, with no thin links, also when the station is made longer later.
Where a branch lies within 20 m of the platform, Add passing tracks says it can't, as it did before 0.5.0.2.
Some stretches get longer, so passing tracks cost a little more there.
Changelog (track, fix): "passing tracks no longer overlap the line beside the platforms". No new in-game text.
**Saves:** nothing moves on load. A station already broken this way is put right by undoing, or by changing its platforms (its length, say).

## Not asked for
Nothing.

## Edit time and derived state
A few joints of one station per edit. No world scan. Derived state: none.

## Order
**After T-6501. Beside T-6551 and T-6571.** T-6554 comes later and changes `passing_windows` again (parting for 10 m) and other functions of net/spread.rs.
**For T-6551's builder:** "a new track never merges into a track already joined across" must leave out Add passing tracks. They join the line at both ends, or they are dead ends.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`, then `agent_cargo.py wasm` and one game run: the rebuilt station, Add passing tracks, a picture beside `passinglook/today-and-proposed.png`.

## Production files
```
trainworld/sim/src/track/net/spread.rs#spread_group
trainworld/sim/src/track/net/spread/parting.rs#Leaving
trainworld/sim/src/track/net/stations.rs#anchor_stretch
trainworld/sim/src/track/passing.rs#passing_windows
trainworld/sim/src/track/loops.rs#anchors_reaching#station_pieces
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```
Plus wasm/spread_tests.rs and overtake/tests.rs.

## Estimate
About 75 minutes, a guess (the diagnosis says 60; stations that join into fewer tracks add to it): first tests 15, one push 25, the room 15, full suite 20.

VERDICT: simplest
