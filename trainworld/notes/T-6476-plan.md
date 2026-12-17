# T-6476 plan: new track always joins the track clicked

**Call made mid-build, 12-17 12:56 (orchestrator, to t6483):** Note: your plan is 3 days old, and T-6820 landed today (56a647301) in wasm/draw.rs and wasm/route.rs: carry_on, Y length selection, the shared laying core, the straight-on exception removed. Re-read those functions on master before editing and fold the plan onto them. Also in scope per the task Context: a fresh stroke started on a double's end gets a track picked by app trackSnap.ts joinPoint/pickTrackEnd; that pick is one of the guesses. If the plan no longer fits the code, stop and report what changed rather than patching around it.

**Amended (orchestrator, 12-14): T-6501 lands first.** "A plain extension must store exactly what it does now" means what T-6501 stores; the `StationThroatRoom` row goes; "a repeated end counts as a fan" goes into `even_hold`'s one rule.

For master with T-6478 landed. Checked against master 1eb05dedf and her save; revised after notes/T-6476-check.md. Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. No build or test was run. Gemini Neon.
**Two tasks, since together they take about 115 minutes:** **A, this task** (about 70): new track joins the clicked track at a joint or a loose end. That fixes her report.
**B, to file, after A** (about 45): a start that has to move off a platform stays on the clicked track.

## Cause (from the code; step 0 proves it)
Nisu's north joint holds the station's double and one single. The double's west track carries on into the single; its east track is loose. The platform ends 4 m from the joint.
She clicked the east track and drew a double, and it came off the west one:
1. The app sends the east track as the pick. It may add the west one as `slot2`, which only means "the next nearest" (`pointerJoin`, app/src/map/trackSnap.ts).
2. `joins_only_loose_tracks` (wasm/draw.rs) asks `bundle_pick` for 2 tracks of that 2-track piece and gets both. West is joined, so the answer is "this is a branch".
3. A branch must clear the platform by 5 m, so `branch_end` slides the start 5.1 m up the only track that goes on: the west single.
4. Later steps ask again on that piece, where the east track doesn't exist, and centre the double on the west single.

## Model and invariant
**The pick is the one fact about an end. One function, `clicked_ends`, turns it into the list of placed track ends the new tracks meet, and every later step at that node reads that list.**
`TrackPick` (`pick_at`) already holds the fact, so no new struct. The list has k entries for k tracks drawn, left to right, and always holds the clicked track:
- **Which side first.** New track joins ends across the node from the way it leaves. A pick on the route's own side (a joint clicked, then dragged back over that piece) is followed to the track it is joined to across the node; where it joins several, the straightest on. Around that track the list is built. A pick already across stays.
- **Clicked end loose:** it and the loose ends right beside it, up to k. Where fewer than k are loose, the other new tracks join the nearest of those, so an end can appear twice. With one loose end, both tracks of a double join it (settled; R13's fan).
- **Clicked end joined:** the k ends side by side that include it (R69). Wider than all the ends across (every piece at the node): ends repeat only then; otherwise the window extends over neighbouring pieces, one to one (R57). (Mid-build call 12-15, orchestrator 0, from artifacts/trainworld/review/T-6476-diagnosis-2026-12-15.md.)
- `slot2` only breaks ties. It never brings in a joined track beside a loose one.
- **Nothing to choose:** where the clicked piece is the only one at the node and all its tracks are in the list, there is no list, and today's steps run as they are. A plain extension must store exactly what it does now.

Every end in the list loose means carry on, and the start stays at the node. Otherwise it is a branch.

**Why nothing simpler works.** Fixing step 2 alone stops the slide, but `nearest_pairs` then pairs by position and the second new track joins the west one.

## Step 0: prove it on unchanged code (10 minutes, probe removed after)
An ignored test that loads `artifacts/trainworld/scratch/t6478/fetched/trainsworld-helsinki-day-121-branch.save` as `wasm/mend_tests.rs` `load_real` does, run with
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test <name> --save <the save> --ignored --nocapture` (the path arrives as `T6179_SAVE`).
Find the station named "Nisu", its north joint and the double's loose track there. Draw a double to a point 90 m north-northeast with that track picked, once without `slot2` and once with it.
Print: the joint's pieces, track counts and joins; what `joins_only_loose_tracks` answers; the end `branch_end` returns; the node the new piece starts at; `joined_ends` of the clicked track.
- **Proved** if the answer is false, the start is on the single and not at the joint, and the clicked track joins nothing.
- **Stop and report** if the double already starts at the joint, or `branch_end` returns the joint unchanged.

## Changes, task A
1. **net/conns.rs**: new `clicked_ends`. `bundle_pick` loses `picked` and answers only when no track was picked (zoomed out, rails drawn as one).
2. **wasm/draw.rs**
   - `end_pick`: `clicked_ends` when there is a pick, else `bundle_pick`. It is the only way to get the list, **for one track drawn as for two or four**.
   - `joins_only_loose_tracks`: asks for that same list and says whether all of it is loose. Its own heading, aim and pick lookup go.
   - `pick_window`: always answers for a piece it holds. Today an even count without `slot2` drops the pick.
3. **wasm/route.rs**
   - `bundle_ends` and `end_target_offs`: at a node, **one track drawn with a pick reads `end_pick` too**. Today it goes through `single_track_pick`, which looks only at pieces of 2 or more tracks, so a clicked single beside a double loses to the double, and of two singles across the pick is ignored.
   - `single_track_pick` keeps two jobs: a start in the middle of a piece, and no pick. Its node lookup by pick, with that call to `carry_pick_across`, goes.
   - `link_ends` stays for a single onto a loose or hand-linked end: it already obeys the pick.
   - `bundle_ends` joins from the list, repeats included, whatever the counts. A listed end skips `end_widen` and `pair_route_ends`.
   - `end_target_offs` centres on the list. Its left-to-right check compares different ends only. Today a repeated end fails it when the list spans several pieces (4 tracks off 2 loose singles), and the old ladder picks for itself. A repeated end counts as a fan for `even_hold` (T-6478).
   - **`pick_at` is never written after `route_op`.** One click is tried several times (`route_op`, `route_op_at`, `route_op_ramped`), and `drawn_added_track` reads the pick after a try.
4. **Docs.** docs/track-rules.md: R57 and R66 say "around the clicked track"; R13's fan covers one loose track beside a joined one; R6's Code column names `clicked_ends`. docs/track-and-service.md: the pick paragraphs.

## Deletes, task A
`picked` in `bundle_pick` and the branches that read it; `include_whole`, if the no-pick call of `joins_only_loose_tracks` can do without it; `single_track_pick`'s node lookup by pick and one `carry_pick_across` call.

## Readers (from a search; tests left out)
```
bundle_pick              net/conns.rs:580 (owner)  wasm/draw.rs:825 1005
end_pick                 wasm/draw.rs:820 (owner)  wasm/route.rs:1669 1737 2072
joins_only_loose_tracks  wasm/draw.rs:993 (owner) 1046
link_pick                wasm/draw.rs:954 (owner)  wasm/route.rs:1723 1883
single_track_pick        wasm/route.rs:1534 (owner) 1728 2052
pick_window              wasm/draw.rs:1017 (owner) 1059 1198  wasm/route.rs:1786 1792 1915
carry_pick_across        wasm/route.rs:1499 (owner) 828 1555 1634
bundle_widen             net/conns.rs:757 (owner)  wasm/draw.rs:834 (end_widen)  wasm/route.rs:2202
pick_at                  wasm.rs:188 (owner)  wasm/route.rs:60 66 78 373 386 396 696 824 1120 1121 1458 1696 1915 2046  wasm/crossings.rs:345 351
branch_end               wasm/draw.rs:1041 (owner) 947 948 1220 1228  wasm/route.rs:1122 1130  test wasm/spread_tests.rs:4773
back_on_bare             wasm/draw.rs:1308 (owner) 947 948  wasm/route.rs:1137
route_end_bare           wasm/route.rs:187 (owner) 126
```
(net/edit.rs `branch_end` is another function, for lines.)

## Tests, task A, in a new file wasm/clicked_tests.rs
- **Her case by hand:** a double with an island, one track deleted past the platform's end. Draw 1, 2 and 4 tracks from the loose track: the new piece starts at that node, every new track joins the clicked one, nothing joins the other, no placed rail moves. A double there runs the clicked track's way on both tracks.
- **One track drawn:** a clicked single beside a double at one node; one of two singles across.
- **Own side:** a joint clicked on one piece, then dragged back over it, with 1 and 2 tracks: the new track joins the track the clicked one is joined to.
- **A fan over pieces:** 4 tracks off 2 loose singles, centred on them.
- **Tried twice:** a stroke that needs a second ramp length joins the same track as one that doesn't.
- **One generated test, after the fix:** hosts of 1 to 4 tracks; clicked track loose or joined; at a node and mid piece; 1, 2 and 4 tracks drawn; straight and 30 degrees each way; as start and as end. Each shows that the clicked track (or its two halves) is joined to a new track, that the new rail starts within 1 mm of the rail it joins, that the preview equals the edit, and that any refusal is in the table below.
- **Must pass unedited:** `t6080_*`, `t6081_*`, `t6115_*`, `t6183_*`, `t6188_t6189_*`, `t6197_*`, `t6150_*`, `t5186_*`, `t6452_*`. If one fails, stop and report which rule it states.

## Task B, to file: a start moved off a platform stays on the clicked track
**Invariant:** a start that slides moves along the clicked track, and the pick moves with it.
- **wasm/draw.rs `branch_end`** also returns the pick where the start ends up. Its slide follows the clicked track across joints through `joined_ends`. If that track ends first, the new track carries on from the loose end instead of refusing. At a station on a joint it uses the clicked track's piece on the pointer's side, or the one that track is joined to there; today it takes the first piece on that side.
- **A loose clicked end at a node with other pieces, dragged back over its own track**, has nothing across to join. `branch_end` starts it 5.1 m back along the clicked track, for a start and an end alike. `back_on_bare` and `route_end_bare` stay as they are: they serve only a lone loose end, after a first try fails, and only at the stroke's far end.
- **wasm/route.rs `route_op_as`** keeps the returned picks in a local pair and hands it to `route_end_targets`, `link_ends`, `bundle_ends` and `pair_route_ends`. **It never writes them to `pick_at`**, or the next try would start from the slid pick with the unslid click. `single_track_pick`'s last `carry_pick_across` call goes.
- **Tests:** the clicked track carries on across the joint (the branch is on it); it ends there (carries on from the end); a station on a joint with two pieces on one side; dragged back; a stroke tried at two ramp lengths after a slide. `spread_tests.rs:4773` changes for the new return value.
- **The generated test again, with platforms** (orchestrator 9, 12-14, after Anita asked whether every case is covered): task A's generated test gains a
  platform ending 0, 4 and 20 m from the node, on either side of it, with the clicked track loose or joined.
- **A check on every real draw** (same): after a draw that named a track, the laid track must be joined to that track, or to where a slide moved along it.
  It reports through the invariant banner on 8800 (app/src/game/runtimeInvariants.ts), never to players, so a shape no test has is caught the first time it is drawn.
- **Files:** `wasm/draw.rs#branch_end#resolve_plain_ends`, `wasm/route.rs#route_op_as#route_end_targets#bundle_ends#pair_route_ends#single_track_pick`, wasm/clicked_tests.rs, wasm/spread_tests.rs, docs/track-and-service.md.

## Every refusal left when drawing from or to track
| Refusal | Why it can't simply be laid |
|---|---|
| `BranchNoRoom`: no spot past the platform before the next station's platform | A branch can't start beside a platform. After B it is tried along the clicked track only, and never when that track ends first |
| `SplitRamp`: a branch on a ramp | The branch point needs one height |
| `SplitPoint`: from the middle of a crossover or a track merging beside another | Those are stored by the tracks they join; a cut would leave two halves joined to nothing |
| A piece too short to cut (about 10 m) | Each half needs 5 m |
| `EdgeLoop`: start and end at the same point | No track to lay |
| E29 `StationCurve` | Only with no track picked: one track end can't join two tracks a station holds apart |
| `StationThroatRoom`, `NoRoomToSpread`, carrying straight on into a platform just past | The two platforms need the tracks in different places with too little length between. A slower curve could fit: its own task |
| Too sharp, turns back on itself, no room for a bridge or ramp | The drawn shape, the same on open ground |

All are today's. Nothing laid correctly today becomes refused; report any such case.

## What the player will see
Track drawn from or to existing track joins the track clicked, at every width. A double drawn from Nisu's loose east track starts there, both tracks come from it and run its way (R68, settled), and the west track is left alone.
Changelog (track, fix), with A: "fixed new track joining a different track than the one clicked". No new in-game text. **Not asked for:** nothing.

## Edit time, derived state, overlap
- **Edit time:** one list per end instead of three or four lookups. No scan, no cache skipped, no whole-save work. **Derived state:** none; the pick lives for one request.
- **After T-6478:** both edit `end_target_offs`. **T-6472, T-6474, T-6460:** no shared function.
- **T-6467** edits other functions in the same files (`drawn_tail_merge`, `resolve`, `pair_window`, `drawn_added_track`) and can run beside A or B. `drawn_tail_merge` calls `resolve_plain_ends` and `carry_pick_across`, which keep their names and results.

## Done command, both tasks
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`, and for A one game run on her save after `agent_cargo.py wasm`: the double from Nisu's east track, ghost and placed.

## Production files, task A
```
trainworld/sim/src/track/net/conns.rs#clicked_ends#bundle_pick
trainworld/sim/src/track/wasm/draw.rs#end_pick#joins_only_loose_tracks#pick_window
trainworld/sim/src/track/wasm/route.rs#bundle_ends#end_target_offs#single_track_pick
trainworld/sim/src/track/wasm.rs
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```
Plus wasm/clicked_tests.rs (new; wasm.rs only names it).

## Estimate
**A: about 70 minutes** (step 0 10, the list and joins 35, tests and gates 25), about 170 lines in, 100 out. **B: about 45.** Similar: T-6189 (+120/-82), T-6197 (+96/-99).

## Landing 3, to file: the app sends the pick wherever two tracks can be told apart (Astra, about 40 minutes)
- **Today it sends none** at a piece of exactly k tracks when that is the only one there, nor where only singles meet, even with the pointer plainly on one. Zoomed out with rails drawn as one it keeps sending none: a pick there would be a guess.
- **Files:** `app/src/map/trackSnap.ts#pointerJoin#pickNodeTrack`, `app/src/map/trackDraw.ts#joinReq`. `slot2` goes only where the pointer is between two tracks.
- Can be built beside A, lands after it. Not folded in: another builder, other checks.

## Landing 4, to file: delete what no longer answers (Neon, about 40 minutes, full suite, after B and T-6467)
- **Goes:** the sideways guess in `carry_pick_across`, `link_pick`'s heading search and `link_ends` (the list does both), the aim in `bundle_pick`, the T-3190 block in `trackSnap.ts`, and E29 with `StationCurve` if nothing can reach it.
- **Stays:** `bundle_widen` and `bundle_pick`'s choice for strokes with no pick, which zoomed-out drawing needs (`bundle_pick` gives nothing where the piece is narrower than the stroke); `unpushed_at` with `even_hold` (T-6478).
- **Files:** `wasm/route.rs#carry_pick_across#link_ends#single_track_pick`, `wasm/draw.rs#link_pick#pick_aim_at_node`, `net/conns.rs#bundle_pick`, `app/src/map/trackSnap.ts`.

VERDICT: simplest
