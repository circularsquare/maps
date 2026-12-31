# T-8490: track drawn on from a widened double takes its directions

**Call made mid-build, 12-30 23:15 (orchestrator, to t8490):** Track lead: the failure is the test's scene, and the mistake was in my plan. Your change in reroute.rs matches the plan, keep it as it is. Which case fails: read from the scene, it is one track added with three drawn on, not the four. On master's WASM the added track's end stays loose after that drawing, in both running sides, so slot 0 has no partner and there is nothing to copy. With a track added on each side and four drawn on, both added tracks join on master. The pick makes no difference in either. Please change only t8490_continue_widened_double in flip_tests.rs: 1. Take out the two cases with three tracks, (true, 3) and (false, 3), and the count branches. Loop over right-hand and left-hand, always with four tracks. 2. Right-hand: slot_ways(d) and slot_ways(e) are [1, 2, 1, 2], after Automatic [2, 1, 2, 1]. Left-hand: [2, 1, 2, 1], after Automatic [1, 2, 1, 2]. All marks, undo, redo and the line stay as you wrote them, for both sides. 3. Take out set_route_pick and the lines that only feed it: it takes slot numbers, and my plan gave it keys. 4. Name the side in each assertion's message, and the slot in the joined_ends one. 5. The changelog item, through its tool: "tracks drawn on from a double with a track added on each side run the same way as it does, so lines can go through". These expected results are approved: they replace two cases of mine that could never hold. The plan on master (d791ed41b) says the same; your tree has the older copy. Then run the filtered test t3297_flip_keeps_a_flyover_grade_separated and report Code written again. If a four-track case fails at joined_ends, stop and report its side and slot, with the joins of both pieces printed before and after the last batch in lay_joins: then my reading is wrong and it is the code.

**Call made mid-build, 12-30 23:28 (orchestrator, to t8490):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8490-T-8490-code-written-20261230232636420764-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-31 00:14 (orchestrator, answering t8490's question 1):** Yes: defer the big count to the landing after its rebase. Let the held saves finish, then report done with the count named as left for the landing. Question: "Full Rust, gates, WASM passed. Typical edit-work same all 93 steps. Big edit-work stopped before measuring as master WASM stale. Master 9bc892ccc now differs in sim/ from 48ee98e66, so even after master rebuild the comparison requires rebase. Worker cannot rebase or rebuild master. Held saves running. Please handle rebase after held saves or defer big count to landing? I recommend landing runs big after rebase to avoid repeating tests during other landings."

**Track lead, 12-30 night. The task gets smaller and changes its aim.** It was: read a track's side from its directions alone, also where the player reversed it. Counted since: in 36 saves, 42,097 pieces have two or more tracks and
**none is a double that runs on the other side by the player's hand**. That half is dropped (last section). What is left is a fault found by t8473's fourth scene, on master too, that stops lines.
Suggested title: "Track drawn on from a widened double takes its directions". P2, after T-8473 landing 1. One landing, about 40 minutes with checks. Gemini Neon, or Sonnet: the call is made below.

**Mid-build call, 12-30 23:30 (r-102784bc, `joined_ends(e, 0, 0)` empty at flip_tests.rs:409).** The scene is wrong, my mistake; the code matches the plan. The failing case is one track added and three drawn on.
There the added track's end stays loose after the drawing, on master too [run, `sides/loose.mjs`, both sides, `add_track` 1 and -1], so there is nothing to copy. With a track added on each side and four drawn on, both added tracks join.
The pick makes no difference in either (none, the test's own, slots 0 and 1, slots 1 and 2). So the two cases with three tracks go, and a left-hand game with four comes in. Tests below are changed to match.

## The fault
Draw a double, add a track on each side, then draw four tracks on from its end. All four join one to one, and each runs the other way past the joint [run on master and on t8473's WASM, right-hand and left-hand, planned and built: 1212 meets 2121].
A line over the joint [run, `artifacts/trainworld/scratch/track-lead/sides/on3.mjs`]:

| | Automatic crossovers on | Off |
|---|---|---|
| Four tracks, as drawn | refused, no way | stopped |
| The same with the directions matched by hand | runs, 669 s | asks for crossovers, as any double does |

With one track added and three drawn on, the added track stays unjoined (nothing here changes that), the new piece keeps its default directions, and a line still runs.
In the saves: 30,648 joints between pieces with the same number of tracks, one like this with nothing set by the player, a triple (`ho2.mjs`; it finds both known scenes). So it is rare, but a player can see it: with four tracks no train gets through, on track that looks right. (An earlier message of mine gave about 1,100 joints: that count left out pieces on default directions.)

**Cause [read]:** `lay_joins` (`world/reroute.rs`) works in this order: store the drawn joins; `end_ops`, which copies directions; then clear the loose ends that meet the new track and join them (`meet_pairs_skip`).
An added track's end stays loose until something meets it. So when `end_ops` asks, `carried_partner` finds nothing for the outer slots, and `carried_ways` gives up for the whole piece, as it should for a real partial fork. A drawn quad has no loose ends and copies today [run].

## The rule
**New track takes its directions once all its joins are made.** R68 already says a track drawn from existing track takes its direction. No rule row changes, none is added.

## The change
1. In `end_ops`, take out the loop over `laid.runs` that calls `carry_run`. Everything else there stays, in its place: ramps, branch marks, crossover marks, and added tracks' directions (`added_ways`).
2. At the end of `lay_joins`, after the batch that clears loose ends and joins them, one more: `carry_run` for each run, applied only if it gives something. Its undo goes into `inv` as the others do, so one Ctrl+Z takes back the whole edit.
   The early return for `conns_old` comes before that: there the copy has to run too, so put it in a small helper called from both places, or restructure so there is one way out.
3. `end_ops`'s second caller, `world/ops.rs` 373, only ever fills `covered.moves` (310 to 327), never `runs`. It loses nothing [read].
4. `with_flyovers` (`wasm/flyover.rs` 362) calls `carry_run` itself before it plans. It stays.

`carried_partner` and `carried_ways` don't change. Not chosen: letting `carried_partner` treat loose ends as joined. It would decide a second time, by another rule, which loose ends meet; `meet_pairs_skip` owns that.

**A piece that copies today must copy the same after this.** More ends are joined by then, so a slot could find two partners where it found one, and `carried_partner` gives nothing for two. The existing tests cover ends, splits, branches and singles. If one of them
changes, or an end that had one partner now has two, stop and send it to me with the joins before and after.

## Tests
In `wasm/flip_tests.rs`, in place. No new test function with its own `#[test]`.
- A new helper `t8490_continue_widened_double`, called from `t3297_flip_keeps_a_flyover_grade_separated` like the t8473 ones. Landing 1's own version, `t8473_continue_widened_double`, expects the fault: if it is still on master, delete it and its call (approved). The scene: `TrackApi::new(-73.985, 40.758, true)`, automatic
  crossovers on, cash 1e9, `set_quad_by_direction(false)`; `let d = stretch(&mut a, 0.0, 3000.0, 2)`; `add_track(&[d], 1)`, then `-1`; `slot_ways(d)` is `[1, 2, 1, 2]`. No `set_route_pick`: it takes slot numbers, not keys, and changes nothing here. Then
  `let e = stretch(&mut a, 3000.0, 6000.0, 4)`. `joined_ends(e, 0, slot)` is `[(d, 1, slot)]` for all four.
  Expected: `slot_ways(e)` is **`[1, 2, 1, 2]`, all four marked**; after Automatic `[2, 1, 2, 1]`, unmarked. Today it gives `[2, 1, 2, 1]` at once.
  Marked, because the new piece pairs its tracks afresh, neighbour with neighbour, and so reads as the other side than its source (T-8473's rule for copied directions).
- In the same function, the same scene in a left-hand game: `slot_ways(d)` and `slot_ways(e)` are `[2, 1, 2, 1]`, after Automatic `[1, 2, 1, 2]`. No case with three tracks. Each assertion names the side. And one undo after the four: the new piece is gone and the double's outer ends are loose again.
- A line over the four, a station on each side: it runs (`on3.mjs` has the calls).
- See the first and the last fail before the change.
- Unchanged, run them: `t6080`, `t6108`, `t6188`, `t7286`, `t7360`, `t8473`, `t3297`.

## Checks
`agent_cargo.py test` with those filters in one call; compile stages; `agent_cargo.py wasm`; `edit-work.mjs <tree> --saves typical`, then once `--saves big` (the last batch is new work on each stroke that copies: expect no line to change); gates. No timed run, no app change, no screenshots.

## What the player will see
Track drawn on from a widened double keeps running the same way, and lines go through. Its arrows count as set, as they do for track drawn on from a reversed double, and Automatic turns them.
Track already laid like this is not converted: set the new piece's directions, or lay it again. One joint in 36 saves.
Changelog, area track, fixes: "tracks drawn on from a double with a track added on each side run the same way as it does, so lines can go through". No new strings, no wiki change.

## Edit time, state
One more batch, only for a stroke that copies directions, on that stroke's pieces. Nothing new is stored or derived.

## Goals
None made less true. No refusal is added; one a player met wrongly goes.

## Production files
- `trainworld/sim/src/track/world/reroute.rs#lay_joins#end_ops`
- `trainworld/sim/src/track/wasm/flip_tests.rs#t8490_continue_widened_double#t3297_flip_keeps_a_flyover_grade_separated` (the first is new)
- `trainworld/docs/track-and-service.md` ("Stored ways and lay-time copying": when the copy happens, and that `lay_joins` does it)
- `trainworld/docs/track-rules.md` (only R55's list of code places, if `end_ops` is no longer the right name there; not its words)
- `trainworld/changelog/next.json` (through its tool, never by hand)

## Deletes
The copy loop in `end_ops`. Nothing else is replaced.

## Dropped: the side a reversed double runs on
The text is in `T-8473-plan-L1.md`, "Its own landing, before landing 4". What it would have given, and why not:
- **A flyover off a double the player reversed** (today laid flat), and platforms and drawn riders on it: no such double in 36 saves.
- **It would touch quads instead.** 59 quads and 3 triples there have directions set by hand that may read as the other side (paired by neighbours, so an upper figure). For them the change would move which platform a new line takes and how a wider piece joins, with nobody asking for it.
- **The app and the sim agree** since landing 1: the sim sends each piece's side.
- **Games of both sides** (T-8473 landing 4) don't need it: a network's own track carries no mark, so its side is read. Two leftovers there, small: the Automatic button on a 1-2-1 triple of the other side's network may be missing, and Automatic on a branch off such a network gives the game's side. I put both in landing 4's plan as things to look at.
If a player reports a flat flyover off a reversed double, that text is the plan to start from.

Checked by Neon 12-30 (`T-8490-check.md`), pass with fixes, worked in.

VERDICT: simplest
