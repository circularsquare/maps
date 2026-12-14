# T-6478 plan: a branch starts on the rail and moves nothing

## Settled during the build (12-14, orchestrator 10; wins over the text below; from Opus's review, claude-reviews/t6478-code.md)
- **A branch copies every push the station stores on the track it leaves**, in the branch's own distances, as `slice_lateral` does for a split. Only the
  outgoing side changes, and only where the track is held, the stroke is too short, or the branch heads back to the platform. One `profile` function, shared
  with `spread_group`; no second walk beside `even_stop`.
- **One-to-one ends keep master's `even_hold` condition.** `held_push` is for branches and splits.
- **`opened_spreads` returns both lists whole.** The move of a branched station's other ends happens in `reroute.rs`.
- **The test scene is one long double with one track deleted past the station**, so the joint is one to one as at Nisu, and the double-to-single joint is
  asserted closed. The old scene (two doubles, both tracks into one single) stays as a 1-track branch test for pushes of both signs.
- **`t6121_a_branch_starts_where_clicked_on_a_station_curve`, case (4, 2), changes one assert:** its loose end holds the pair open past the click, so matching a fresh
  re-lay is the removed rule (a branch re-laid placed track). It asserts instead that the placed rails stay within 1 mm, also after a save and load. (2, 1) and (2, 2) keep theirs.
- **Left for later, on master too:** in that old scene the double-to-single joint is open by about 1.6 m after the lengthening.

Landing 1 of notes/T-6476-design2.md, checked against master e5f8eb722 and against her save. Paths are under
`trainworld/sim/src/track/` unless they say otherwise. No build or test was run. Her save was decoded with a read-only
script, so the figures marked **read** are from the file. One landing, Gemini Neon, about 50 minutes.

## What the save shows (read)
Save: `artifacts/trainworld/scratch/t6478/fetched/trainsworld-helsinki-day-121-branch.save`, taken after the branch was laid.
The other save the design names, `t6473/.../trainsworld-helsinki-day-121.save`, has no Nisu in it. Use only this one.
Piece numbers below are the file's. After loading, find them from the station named "Nisu".

| Piece | What | Stored offset | Nisu's push |
|---|---|---|---|
| 1060 | Nisu's double, 87 m, platform 4-84 m | +2 / -2 | 3 m out on both tracks |
| 1061 | single from the station to the branch node, 84 m | -2 | 3 m, held whole, no curve back |
| 1057 | the same single past the node, 604 m | -2 | **none** |
| 1062 | her branch, 76 m to a loose end | +2 | 3 m, held whole |

So at the node the station's half and the branch sit 3 m west of the far half. That matches both pictures: the far half
is where the rail was, and **the half toward the station moved**. The design has this the wrong way round.

## Cause (from the code; step 0 proves it)
1. Before the click, the station's stored curve had closed 68.7 m past the platform. The click was 88.0 m past it, on
   track with no push. `opened_spreads` (ends.rs) still counts a branch within the curve plus 20 m (88.7 m) as "on the push".
2. `apply_rerouted_inner` (world/reroute.rs) adds the branch to the tracks the station may move, and the station's curve is worked out again.
3. The walk (`even_stop`, net/spread/way.rs) may only use tracks that already hold a push, plus the new one. The far half holds
   none, so the branch looks like the only way on. A single leaving a double is held wide to a loose end (R85), so the
   station's half and the branch are both pushed 3 m, right to the branch's end.
4. The ghost is drawn from a trial of the same edit, so it starts 3 m beside the rail.

How a closed curve came to sit on a single (likely, not proven): piece 1057 carries offset -2 and a Right and a Left
join, which is what deleting one track of a double leaves (`keep_one`, `set_way` in wasm/links.rs). Deleting doesn't re-lay the curve, rightly.

## Model and invariant
**Laying a branch changes no stored push on placed track. The branch is given, as its own stored push, the rest of the
curve its track has at that spot.** The two rails then sum the same numbers at the node, so they meet exactly, ghost and edit alike.

- A split already copies the pushes onto both halves as they are (`slice_lateral`), so the placed rail needs nothing.
- Where the push at the node is zero, the branch gets none and the station isn't touched. That is her case.

**Why not the design's version** (the branch stores its drawn offset and the station never covers it). The next station edit
does cover branches (R59), so the push would count twice, and removing the station would leave the branch aside. The
design relies on "the T-5880 step" re-aiming joined ends. There is no such step: what keeps them joined is the station's
push record covering the branch. So the `Anchor` struct and rewriting `end_target_offs` are not needed here.
**Why not simpler.** Dropping the branch from the re-lay and adding nothing breaks a branch in mid curve.

## Step 0: prove it on unchanged code (10 minutes, probe removed after)
An ignored test that loads the save as `wasm/mend_tests.rs` `load_real` does, run with
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test <name> --save <the save> --ignored --nocapture` (path arrives as `T6179_SAVE`). Print:
- **A. The damage:** at the branch node, each piece's push and drawn position, and the gap between the two halves. Expect 3.00 m, and 0.00 m between the station's half and the branch.
- **B. The edit:** delete the branch, then set Nisu's stored pushes back to the curve closed over 68.74 m (west track: platform
  span, 3 m, pieces 1060 and 1061 only). Print the gap between the halves: expect 0. Draw the same branch again. Print what `opened_spreads`
  returns, the pieces allowed, the stored pushes before and after, and how far the station's half moved.

**Proved** if B lists the branch under `branched`, the far half is not among the allowed pieces, and the station's half moves 3 m.
**Stop and report** if B moves nothing or `branched` is empty: the cause is then something else.

## Changes
1. **ends.rs `opened_spreads`**: each branched entry names its track end and the placed track end it leaves, with the node and
   station it has today. One-to-one ends and the refused list stay.
2. **net/spread/parting.rs**: new `held_push`: the push a track holds at a spot where the curve back hasn't begun. `even_hold` reads it. Its
   second rule (a loose end whose curve closed early) applies only when the new tracks carry on one to one, because only then is the station re-laid.
3. **net/spread/way.rs**: new `carried_pushes`, for one branched track along the whole stroke just laid (a stroke can be several pieces). It places the push with `on_leg` and `pushed_legs`, as `spread_group` does:
   - no push at the node: nothing;
   - held, and all the stroke's tracks hold the same push: held to a loose end; if the stroke ends on track, closed before it as R85 says;
   - held unevenly: the full curve back starts at the node;
   - part way through the curve: the same curve goes on;
   - where the stroke ends on track before its curve would be done: the curve closes over the length there is, with a lower speed. Never refused.
4. **world/reroute.rs `apply_rerouted_inner`**: branched entries no longer join `opened`. Their pushes are added to the station's stored list with `Op::Spread`, before
   `apply_spread_updates`, and into `inv` so undo works. `opened` keeps one-to-one ends only.
5. **wasm/route.rs `end_target_offs`**: where the track across is narrower than the stroke, it reads `even_hold` too, instead of answering 0, so
   a double off a held single ends on the click.
6. **Docs.** docs/track-rules.md R8: "A station spreads again only for platform or track-count changes, one-to-one extensions, or older
   saves." R59: "A branch on a station's curve takes the rest of that curve, and the station moves its first stretch with its own tracks." docs/track-and-service.md, "At a branch the S continues": the same. One DECISIONS.md line.

## Deletes
- The loop in `apply_rerouted_inner` that puts `branched` into `opened`.
- R8's words "or branches on its push".
- Nothing else: `compute_station_spread_in` and `even_stop` still serve one-to-one ends and station edits.

## Readers (from a search)
```
opened_spreads   ends.rs:312 (owner)  world/reroute.rs:98  world/load.rs:269 280 293 (node only)  wasm/mend.rs:252 (is_empty only)
                 wasm/spread_tests.rs:3934 (is_empty only)
even_hold        net/spread/parting.rs:134 (owner)  wasm/route.rs:1721 1743 1806
within_full_spread  net/spread.rs:1527 (owner)  ends.rs:343  net/spread/parting.rs:146
on_leg           net/spread/parting.rs:154 (owner)  net/spread.rs:1284
pushed_legs      net/spread/way.rs (owner)  net/spread.rs:1283  way.rs:145
slice_lateral    lateral.rs:277 (owner)  world/ops.rs:827  wasm/draw.rs:129
```
Stored pushes keep their one owner, `Station::spread`.

## Tests, in wasm/spread_tests.rs beside `assert_branch_joined`
- **Her case, built by hand:** `island_across_joint`'s double, one track of the far piece deleted. First assert the stored curve is closed on the single that is left.
  Then branch 1 and 2 tracks at four spots: in mid curve, just before it closes, between its end and 20 m on, and beyond. Each shows `assert_rails_kept` at 1 mm, preview and edit; the branch
  joined within 1 mm; and the pushes on placed track unchanged. The third spot must fail on master.
- **A single held to its loose end**, branched to open ground (ends within 1 cm of the click) and onto a placed single 40 m aside (joined at both ends, nothing moved). Include one short enough that the curve can't finish.
- **After each:** lengthen the station, remove it, undo: still joined.
- **Must pass unedited:** `t5880_branch_on_station_s_stays_at_click`, the `t6121_*`, `t6395_*`, `t6115_*`, `t6183_*`, `t6197_*`, `t6414_*` and `t6433_*` tests, `t5401_immutable_existing_rails_invariant`. If one fails, stop and report it. Don't change its numbers.

## What still refuses when you branch, and why
- **`BranchNoRoom`, on a ramp, in the middle of a crossover, under 5 m of track**: not touched here, listed in T-6476's plan.
- **E29 `StationCurve`** (one new track joined to two tracks a station holds apart): one track end can't be in two places. It needs a stroke with no track picked, so it can't come from a click on one track. T-6476 removes most of it.
- **Gone for branches:** `StationThroatRoom` and `NoRoomToSpread`, which today come from re-laying the curve. No new refusal is added.
- **Kept, for carrying straight on only:** the same two, when a platform lies just past the loose end (`t6395_carrying_on_into_a_platform...`). It could be laid with a slower, tighter curve. That is a separate task if wanted.

## What the player will see
A branch drawn off any track near a station starts on that track's rail, in the ghost and once placed, and the track already there
stays where it is. A branch that used to be refused for lack of room to curve is now laid.
Her save keeps its 3 m cut at Nisu, since the save stores it. Deleting the branch alone won't close it. Editing Nisu's platforms re-lays the curve.
Changelog (track, fix): "fixed a branch near a station moving the track it was drawn from". No new in-game text.

## Not asked for
- Carrying straight on from a loose end near a station still lets the station re-curve its own placed tracks (R8 keeps this on purpose, for a
  gentler curve). Where the stored curve is closed, as at Nisu, that moves placed rail by up to 3 m. **Should carrying straight on also leave placed track exactly where it is, even if the curve stays tighter?** Change 3 already does what that needs.

## Edit time and derived state
- **Edit time:** less work. A branch near a station no longer re-lays the station or checks its neighbours. No whole-world scan, no cache skipped.
- **Derived state:** none new. The branch's push is in the station's stored list, as today, and any later station edit writes the whole list again.

## Overlap and order
- **Needs nothing from T-6472, and can start now beside it.** It changes none of net/spread.rs, world/ops.rs `apply_spread_updates`, world/history.rs or wasm/across.rs. Both add tests to wasm/spread_tests.rs. The design's "run it before T-6472" isn't needed.
- **T-6474** also edits world/reroute.rs `apply_rerouted_inner`, in other blocks (`carry`, `hold`) and `merge_derived`. Whichever lands second rebases.
- **T-6467** shares the file wasm/route.rs, not the function. **T-6460** shares nothing: start from master once it is in.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the push sets train speed on the curve)
- `node trainworld/checks/gates.mjs --change fix`
- One game run on her save after `agent_cargo.py wasm`: a branch off a single beside a station, ghost and placed.

## Production files
Plus wasm/spread_tests.rs.
```
trainworld/sim/src/track/ends.rs#opened_spreads
trainworld/sim/src/track/net/spread/parting.rs#held_push#even_hold
trainworld/sim/src/track/net/spread/way.rs#carried_pushes
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
trainworld/sim/src/track/world/load.rs#ends_push_free
trainworld/sim/src/track/wasm/route.rs#end_target_offs
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/docs/test-scenes.md
trainworld/DECISIONS.md
```
(docs/test-scenes.md: a row for this save: a branch off a single past Nisu, its two halves 3 m apart.)

## Estimate
About 50 minutes, Gemini Neon: step 0 10, code 20, tests and gates 20. About 90 lines of code. Nearest in size: T-6183 (+38/-4) and T-6395 (+25/-19) are smaller, T-6433 (+185/-96) is larger.

VERDICT: simplest
