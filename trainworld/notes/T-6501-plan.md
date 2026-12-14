# T-6501 plan: extending track never moves a station's placed track

**Mid-build calls (orchestrator, 12-14, after the code review, artifacts/trainworld/claude-reviews/t6501-code.md): both PLAN CHANGE findings are taken. Where they differ from the text below, they win.**
1. Hold or close is decided once per stroke, for all its tracks: hold to the middle only when every track's push matches; if any track has a far push that doesn't, all of them close over the same available length. Both ends sum the pushes on a rail the same way. `even_stop` uses one shared stop for tracks leaving together.
2. `even_stop` ignores a push that already runs where its walk starts, and stops only at one that begins ahead (R85, "through later stations").
3. (Second code review, 14:40, t6501-code2.md finding 2, taken.) A push ahead that leaves no room for a full curve never refuses a station placement and never forces a short, slow curve: the hold carries on past it, as master does. Her principle: refusals basically 0.
4. (Same review, finding 1.) When a station's stored pushes are rewritten, every station whose zero-length end met its old pushes is refreshed too, with the test `spread_affected_by` already has. Placed rails may move here: it is a station edit.
5. (Same review, finding 3.) A push found past the reach (R85's four full curves) doesn't stop or extend the hold, on one long piece or several.
No rule changes: all keep R85 and R86 true.

**Build it with the two fixes in item 5 of notes/T-6501-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.**

On top of T-6478 as it stands in `.tw-trees/t6478` (work commit e6d9a22c9 on master a9f1ea019, not landed). Line numbers are that tree's. Paths are under
`trainworld/sim/src/track/` unless they say otherwise. Nothing was built or run: what follows is from reading the code.
**Two landings, Gemini Neon.** Landing 1 (about 90 min) is planned whole. Landing 2 (about 40) is a paragraph at the end; file it as its own task.

## Anita's answer (12-14)
"when you extend straight on fro a track yes already placed should stay put". So placed track stays exactly where it is, even where its curve stays tighter and slower.
Keeping tracks wide at close loose ends instead is out.

## Model and invariant
**An edit that only lays new track changes no stored push on placed track. Each new track end stores, in the station's list, the push its
rail has at the joint and the rest of that curve.** Carrying straight on is then the same case as a branch, with one function for both.

What may still change a placed push, all of it on purpose:
- A station or platform edit, and the refresh of stations next to it.
- A change of track count or shape on the station's own piece (`resized_edges`, `followed_stations` in world/ops.rs). R8 keeps this.
- A split or a join, which copy the push (`slice_lateral`, `Op::JoinSpread`).
- Carrying on from an old save's station that sits on the end node itself: `end_station_shift` re-cuts its platform, so it counts as a platform edit.

**Why nothing simpler works.** Dropping the re-lay alone leaves a step at every dead-end station, whose rails are held wide to the loose end.
Storing the drawn offset in the new track leaves a kink when the station is removed (T-6478 turned that down).

## The study's claims, checked
| Claim (section 4a) | Found |
|---|---|
| T-6478's change 3 "already does what that needs" | **Mostly.** `carried_pushes` already takes one-to-one ends (reroute.rs:105-134 feeds it siblings). Three gaps: A, B and C below |
| It deletes `even_hold` on edits | **No.** The stroke needs it to end on the click (`end_target_offs`). It loses its special case |
| It deletes `apply_spread_updates` on track edits | **Only the `opened` part.** Track count and shape changes still use the rest |
| The refusal is "No room to spread out tracks here" | When drawing it is now "Too close to a station for its tracks to come back together." (T-6395) |
| It removes the wait behind T-6479 | **No.** The page waits whenever the new piece's drawn end is off its own slot (`drawn_off_line`, wasm/draw.rs), and a carried push still does that. Only starts on a closed curve get instant |
| It would have prevented 17 | Fewer. T-6443 was two stations' curves meeting, with no track drawn. The re-lay itself came in to fix T-5127 |

**Gaps in `carried_pushes` for carrying straight on**
- **A. When to hold.** It holds the push along the whole stroke whenever all its tracks have the same push. Right for a branch. For a bundle
  carrying on at full width, the station's own rule closes the curve just past the platforms (`first_even` needs the tracks to part). Held
  instead, a later platform edit would move the whole extension sideways. `even_hold`, which aims the ghost, already knows this, so the two would disagree.
- **B. A push at both ends.** It looks at one station at a time, so a stroke joining two stations' held tracks gets both pushes at once. See the next section.
- **C. A curve that closed early.** `even_hold` still promises the re-lay's push there (`within_full_spread`). With no re-lay the ghost would miss the click by up to 3 m.

## Two stations' pushes on one stroke (gap B): real, and on master too
From reading the code, about 90% sure; not run. **T-6478 doesn't cause it and needn't wait for it.**
- **Shape.** Each stroke end joins a track one station holds aside, in the middle or at its loose end. Typical: an island double with a single leaving one of its tracks. Such a single is held to its loose end
  when it was drawn after the station, or when it ends within about 600 m of the parting. Both pushes must be to the same side of the stroke. 1 or 2 tracks alike. Opposite sides cancel out and look fine.
- **Why.** `even_profile` holds a push until 20 m plus a full curve before the far end. Each station does so from its own side, and `push_at` adds them up.
- **What shows**, for 3 m at 160 km/h (full curve 147 m):

| Stroke | Rail |
|---|---|
| under about 57 m | straight. T-6478 lays it with a speed limit it doesn't need; master refuses it ("Too close to a station...") |
| 57 to 187 m | pinches in by up to about 2.4 m, with a speed limit it doesn't need |
| 187 to 334 m | begins to swell |
| over 334 m | 6 m aside instead of 3 all along the middle, a smooth sideways swell at full speed. Both ends still join |

- **Master does the same** from 57 m up: the branch goes to both stations' re-lay (`plan.opened`), each works alone from the network before either is stored, and `even_stop` stops hard at the other's track.
- **Editing either station's platforms brings it back**, even if drawing is fixed, and runs the push on into the other station's single: `even_stop` with no `allowed` list doesn't look for another station's push.
- **Smallest fix for drawing alone** (about 10 lines, if it's ever wanted in T-6478): a track with a push from another station at the stroke's far end never holds; it takes the branch `carried_pushes` already has for
  uneven tracks, and curves back from the joint. Two such curves never add up to more than one push. It doesn't cover platform edits, so the fix belongs here.

**Failing test, in words** (`t6501_a_single_between_two_stations_is_pushed_once`). Build `t6478_branch_off_held_single_loose_and_onto_track`'s `setup` twice in one world: A as it is (double 0 to 400 m, island at 280, a single off
its north track from 400 to 700), and B its mirror image, 100 m further north (double 2,000 to 2,400, island at 2,120, a single off its north track from 2,000 back to 1,700). Assert first that both singles are pushed over 1 m at their
loose ends, to the north. Then draw 1 track from A's single at x 520 to B's at x 1,880. Assert, for the ghost and the edit, that the summed push (`spread_push_at`) at every 5 m of the new track is at most 3.001 m. Both ends joined
within 1 mm and placed rails kept within 1 mm pass already. Expected today, on master and T-6478: 6 m in the middle. Again with 2 tracks, with the two loose ends joined instead, and after lengthening A by 20 m.

## Step 0: prove it on T-6478's code (10 minutes, probe removed after)
In wasm/spread_tests.rs: a double, an island whose platform ends 100 m before the loose end, then the double extended 600 m. Print the station's
stored pushes on the placed piece before and after, and the largest move of its rails.
- **Proved** if the curve's length on the placed piece changes (about 80 m to 147 m) and the rails move.
- **Stop and report** if nothing moves.
- Also print the summed push along the two-station stroke above. If it isn't 6 m in the middle, report it and leave gap B out.

## Changes, landing 1
1. **ends.rs `opened_spreads`**: the `branched` list becomes every laid end joined to a track with a push at the joint, one to one or not, each marked which
   (rename `BranchedSpread`). The old one-to-one list stays for world/load.rs only. The refused list stays (E29).
2. **world/reroute.rs `apply_rerouted_inner`**: that list goes straight to `carried_pushes`, all stations in one call. An edit no longer fills
   `SpreadPlan::opened`. The block that turned siblings into entries goes.
3. **net/spread/parting.rs `even_hold`**: the only place that decides whether a push is held on past a joint; the ghost and `carried_pushes` both ask it (gap A).
   Held if every new track leaves a track holding the same push, and either the new tracks part from that bundle (a branch, another width, or other track
   there), or the push already ran in over the piece's far end. It looks only at the new tracks, not every track of the piece, as T-6491 needs. `within_full_spread` goes from here (gap C).
4. **net/spread/way.rs `carried_pushes`**: asks `even_hold` instead of its own `even_ends` and `held_sum`. Gap B, for a track with a push at each end of the stroke:
   - the same push, and either held or with less room than both curves need: both hold to the middle, at full speed, as two stations facing each other do today;
   - otherwise each curve closes within its own half.
   - `even_stop` gets the same rule, so a platform edit gives the same rails: its walk ends where the track ahead already holds another station's push.
   - A stroke to a loose end shorter than its curve keeps the rest, and the next stroke goes on with it. So a line drawn in short clicks gets the same gentle curve as one long click.
5. **wasm/route.rs `end_target_offs`**: the one-to-one flag on its `even_hold` calls goes, if step 3 can tell without it.
6. **wasm/mend.rs `keeps_mend`**: refuses only entries that aren't one to one, as now.
7. **Docs.** docs/track-rules.md: R8 loses "one-to-one extensions"; R59 becomes "New track off a station's curve takes the rest of that curve, and nothing placed
   moves"; R85 names the one hold rule. docs/track-and-service.md, the S paragraph and `StationThroatRoom`'s sentence. One DECISIONS.md line with Anita's answer.

## Deletes
- The sibling block and the `opened` fill in `apply_rerouted_inner`.
- `even_ends` and `held_sum` in `carried_pushes`; the one-to-one branch and `within_full_spread` in `even_hold`.
- Landing 2 takes the rest.

## Readers (from a search of the t6478 tree, tests left out)
```
opened_spreads       ends.rs:323 (owner)  world/reroute.rs:98  world/load.rs:269 280 293  wasm/mend.rs:252
BranchedSpread       ends.rs:68 (owner) 329 385  world/reroute.rs:125  net/spread/way.rs:213
SpreadPlan::opened   world/ops.rs:987 (owner) 196 291  world/reroute.rs:155  world/load.rs:284
carried_pushes       net/spread/way.rs:213 (owner)  world/reroute.rs:135
even_hold            net/spread/parting.rs:174 (owner)  wasm/route.rs:1717 1739 1807
held_push            net/spread/parting.rs:167 (owner) 191
within_full_spread   net/spread.rs:1482 (owner)  ends.rs:354  net/spread/parting.rs:187
even_profile         net/spread/parting.rs:139 (owner)  net/spread.rs:1160  net/spread/way.rs:282
even_stop            net/spread/way.rs:130 (owner)  net/spread.rs:1161
StationThroatRoom    net.rs:1053 (owner)  world/ops.rs:303  wasm/copy.rs:93  wasm/rebuild.rs:974  app/src/game/issues.ts:41
drawn_off_line       wasm/draw.rs:637 (owner) 216
```
Stored pushes keep their one owner, `Station::spread`.

## Tests, in wasm/spread_tests.rs (helpers there: `route`, `place`, `island_across_joint`, `quad_end`, `straight_double`, `assert_branch_joined`, `assert_rails_kept`)
- **Nothing placed moves.** Island on a double with the loose end 10, 40, 100 and 300 m past the platform; extended by 1 and 2 tracks, straight and bent, drawn from either
  end, ghost and edit. Each shows every stored push on placed track unchanged, placed rails kept within 1 mm, and each new end on its rail within 1 mm. The 100 m case must fail before the change.
- **In pieces:** 600 m in one stroke, and as 80 m plus 520 m, give the same rails.
- **Between two stations:** the test above, and the loose ends 60, 100, 200 and 1,000 m apart. No rail is further out than the larger of its two pushes. Where both hold, the rail is straight and no speed limit is added.
- **Into a platform just past the loose end:** laid, not refused.
- **Full width:** a pair pushed alike carries on, ends on the click, and lengthening the station afterwards leaves the far end where it is.
- **After each:** lengthen the station, remove it, undo: still joined.
- **Tests that state the old rule and change with it:**
  - `t6395_carrying_on_into_a_platform_just_past_a_station_says_why`: now laid.
  - `t5127_extending_past_dead_end_island_station_keeps_station_s` case 5 (an 80 m stub back at normal spacing): now partway through the curve.
  - `t6183_*` and `t6197_*` only where `assert_refresh_matches` compares placed track with a fresh re-lay: use `assert_rails_kept` there.
  - `t6443_*`, `t6414_*`, `t6433_*`, `t6121_*`, `t6115_*`, `t5880_*`, `t6478_*` pass unedited, but for the changed return type. Any other failure: stop and report the rule it states.

## What the player will see
Extending track from a station never moves track already there, in the ghost or once placed, and is no longer refused for being too close to the station. The new
track starts on the rail and curves back by itself. Where the new piece is short and ends on other track or a platform, its curve is tight and trains slow for it: for a 3 m
shift, about 45 km/h in 40 m, 85 in 80 m, full speed (160) from 147 m.
**The cost:** a station placed with a loose end about 57 to 167 m past its platform already has a tightened curve there, and it stays after you extend. Closer than that
the tracks are held wide, so the new track gets the full curve. Editing the platforms re-lays it.
As with a branch in T-6478, the new curve isn't checked against track beside it, so it can run close to a neighbour where today it is refused.
Saves keep the kinks they have. Changelog (track, fix): "fixed extending track from a station moving the track already there". No new in-game text.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time:** less. No re-lay, and no check of the station's neighbours, per extension or ghost. No whole-world scan, no cache skipped.
- **Derived state:** none new. The pushes are in the station's stored list, which any later station edit writes whole.

## Other plans
- **T-6476** (next, P1): its model stands. Amend three lines: "a plain extension must store exactly what it does now" means what T-6501 stores, if that is in first; its `StationThroatRoom` row
  goes; its "a repeated end counts as a fan" goes into `even_hold`'s one rule. Both edit `end_target_offs`, so one after the other; T-6476 first is fine.
- **T-6491**: run this before it. Its change 5 is then already done (added track goes the same way), `LaidEnds` needs no mark for added ends, and ends.rs and reroute.rs leave its file list.
- **T-6479**: stays open and gets easier. The push is now a fixed function of the distance from the start, so the worker can send it once and the page can draw with it. About 45 min, Astra plus a small sim part.
- **T-6304**: its form 5 (refused when carrying on) ends here. The orchestrator can check whether anything is left of it.
- **T-6500**: its sim half starts after this.

## Landing 2, to file: nothing re-lays a station for new track, old saves included (Neon, about 40 min)
World/load.rs `ends_push_free` is the last user of the one-to-one re-lay, for saves from before T-6070. It stores carried pushes instead. Then `SpreadPlan::opened`, its loop in
`apply_spread_updates`, `within_full_spread`, the old list in `opened_spreads`, `Issue::StationThroatRoom` and its text (en.json, context.json, issues.ts) all go, and the rows R8, R59, R66 and
R85 are folded. `SpreadAsk`'s `allowed` stays: `old_partners` uses it. Test: `t6070_old_station_ends_lose_the_push_on_load`, plus the held old saves opened on both builds; stop if a
line that ran stops running.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (a push sets train speed), `node trainworld/checks/gates.mjs --change fix`, and one game run on
`artifacts/trainworld/scratch/t6478/fetched/trainsworld-helsinki-day-121-branch.save` after `agent_cargo.py wasm`: a loose end near a station extended, ghost and placed.

## Production files, landing 1
Plus wasm/spread_tests.rs.
```
trainworld/sim/src/track/ends.rs#opened_spreads#BranchedSpread
trainworld/sim/src/track/net/spread/parting.rs#even_hold
trainworld/sim/src/track/net/spread/way.rs#carried_pushes#even_stop
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
trainworld/sim/src/track/world/ops.rs#SpreadPlan
trainworld/sim/src/track/world/load.rs#ends_push_free
trainworld/sim/src/track/wasm/route.rs#end_target_offs
trainworld/sim/src/track/wasm/mend.rs#keeps_mend
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/DECISIONS.md
```

## Estimate
Landing 1 about 90 minutes: step 0 10, code 40, tests 25, full suite and game 15. About 120 lines in, 90 out. T-6478, the nearest, was planned at 50 and ran past 80; T-6433 (+185/-96) is similar in size. Landing 2 about 40.
**Least sure of:** change 3, one hold rule for before laying (the ghost) and after (the store). If the two can't share it, stop and report rather than keep two.

VERDICT: simplest
