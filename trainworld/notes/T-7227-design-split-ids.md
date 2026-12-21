# T-7227 design: a cut moves every note taken before it

**Call made mid-build, 12-21 15:59 (orchestrator, to t7227):** The watch saw t7227_a_cut_host_edits_as_its_split_twin fail three runs in a row after the fix went in. Before running it again, write down in notes/T-7227.md, in a few lines, which assertion fails, the two values, and whether you think the fault is in the test scene (it does not build what the design describes) or in the code (the cut twin really differs from the split twin). One more run is fine once that is written and it tests that one reading. If it still fails, stop and report with those lines: the design says to stop and report the shape you need after 2 runs that do not reproduce. Do not change what the test expects to make it pass.

**Call made mid-build, 12-21 16:28 (orchestrator, to t7227):** An Opus diagnosis of scene 2 is in trainworld/notes/T-7227-diagnosis-scene2.md: read it whole. It finds no fault in the cut path: both worlds keep the line on key 0 along both halves of h1. The difference is on the station pieces 2 and 4, where the twin line changes track at plain joints with no crossover, which looks like a master fault in Add track walking two segments meeting at the junction. Do the check it names, once: in both worlds after Add track, slot order, ways and platform tracks on pieces 2 and 4, and whether pieces 1 and 6 were doubled. Decide by the rules it cites (R55, R90, R21, R24). If the cut world is right and the twin breaks them, scene 2 checks the cut world against those rules instead of against the twin (approved here by the orchestrator, for this new test only; say so in the report with old and new), and name the master fault in a few lines with the scene for a new task. If the cut world is the wrong one, stop and report what differs. Then run the full suite, wasm, held-saves, edit-work and gates, and report Code written.

**Call made mid-build, 12-21 16:42 (orchestrator, to t7227):** The watch saw addtrack_tests fail three runs in a row, and your last change narrows scene 2 to pieces 1 and 6. Finish the run you are on, then stop and report before any further run: what the check of pieces 2 and 4 showed in both worlds (slot order, ways, platform tracks), which world breaks R55, R90, R21 or R24 by your reading, which tests still fail and why, and exactly what you changed in the tests since the diagnosis, old and new. Narrowing what a test compares counts as changing what it expects, so it needs that report first.

**Call made mid-build, 12-21 16:45 (orchestrator, to t7227):** Accepted: the key swap was only numbering, since one world had been saved and loaded and the other not, so reloading both and leaving the branch piece 5 out of the pick is right, and nothing was narrowed. Go on: one run of t7227_a_cut_host_edits_as_its_split_twin with scene 3 on move_node (approved, setup only; the count starts again since the cause is known). If scene 3 fails on what it compares, stop and report both values. When it passes: the full suite, wasm, held-saves --landing, edit-work and gates, then report Code written with the Fate line.

**Call made mid-build, 12-21 16:49 (orchestrator, to t7227):** Orchestrator 16 answers your scene 3 report (r-c82cccac): your cause is right, and your first option is approved. MovePlanBefore keeps the (edge, new_edge) pairs of the op's own Op::Split entries, collected in the op walk move_plan_before already does (find_plan), in op order. flat_crossings_of works out the roots from those pairs first and then t.cuts, through the one function TrackRemap::cut_roots (change what it takes, add no second root walk). Don't keep a second list of the op's splits in Touch, and leave the touch.cuts clearing in apply_host_edit as it is. trial_light and the commit path must both get it, so the price shown and the price paid agree. Check by reading that nothing else in MovePlanBefore (old_edges_built, junctions, passages) is keyed by a piece the op splits; say what you found in the report. The cut world of scene 3 must come to the twin's price, 96.45: don't change what the test expects. Then one run of t7227_a_cut_host_edits_as_its_split_twin (the count starts again, since the cause is known), then the full suite, wasm, held-saves --landing, edit-work and gates, and report Code written with the Fate line. If scene 3 still differs, stop and report both values.

**Call made mid-build, 12-21 17:04 (orchestrator, answering t7227's question 1):** Option 2, and well done getting the full suite green: rebasing your own tree is allowed. Run node trainworld/checks/agent-tree.mjs rebase t7227. If it stops on a conflict, keep master's newer rule and your change's model together, then agent-tree.mjs continue t7227 (no git add). List each conflict and how you settled it in notes/T-7227.md. Then agent_cargo.py check, the t7227 tests, wasm and one edit-work run. Don't repeat the full suite or held-saves: the landing runs both. Then report Code written with the Fate line, naming what changed since the first review (review/t7227-T-7227-code-written-20261221144459750619-opus.md), so the last review reads only that. Question: "All closing checks passed (test --full 1262/0, wasm, held-saves --landing 10/382/0, gates ok), except edit-work.mjs t7227 says Tree t7227 branched from an older sim/ than master and asks to rebase and rebuild first. Options: (1) report done now and let orchestrator rebase and run edit-work, or (2) run agent-tree.mjs rebase t7227 myself then rebuild wasm and run edit-work. I would pick (1) because rebase is normally orchestrator-owned and may be outside the worker allowlist, and all other checks are green."

**Call made mid-build, 12-21 17:38 (orchestrator, to t7227):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t7227-T-7227-code-written-20261221173011137734-opus.md. Check each against the code, fix the real ones and name the others.

By reading only: nothing was built or run. Paths are under `trainworld/sim/src/track/` in tree t7227. The first review's finding 1 holds up. I found the same cause in three more places a player can reach, and one related fault for its own task (last section).

## 1. The model
**Invariant: a note that names a piece names it as the network has it now. Whoever cuts the piece moves the note in the same step.**
- **What an edit laid is kept in `Touch`, not gathered from the op beforehand.** `apply_raw` puts each `Op::Laid` into `touch.laid` as it applies. Its `Op::Split` arm moves what is there. Order comes free, and the cut's real chainage is known.
- **Notes read before the edit** (spread plan, line info, kept returns) can't sit in `Touch`. `apply_host_edit` leaves its own cuts in `touch.cuts` as the `TrackRemap::Split` values already built there. Each holder follows that list once, just before it is read.
- **How a note follows a cut of `e` into `e` + `new`:**
  - `added`: `new` goes after `e`, or before it where the run goes b to a.
  - `runs`: `new` goes after `e`.
  - `ends`, `tracks`: a far-end note moves to `new`. If both ends were noted, all four are. The twin does this, and without it a widened host would bend toward a branch at the cut.
  - `moves`: the far end moves.
  - `joints`: past the cut they go to `new`, minus the cut's chainage. At the cut, side 0 goes to `new` and side 1 stays.
- **0 rule rows added, removed or reworded.** No refusal added, no goal less true.

### Is cutting first simpler?
It removes the cause in principle, but it is worse here.
- **Inside `apply_host_edit`: impossible.** The op carries whole-piece records and station places, so cutting first makes them wrong.
- **In the planners:** each one that changes a host (Add track, platform tracks, rebuild, delete, station edits, node drags, Construct) would have to cut, sketch, plan, price and undo the cut on refusal. Any new planner that forgets brings the fault back.
- **Notes read before the edit would still be stale,** unless the cut became a separate edit with its own undo entry.

## 2. Every note taken before a cut and read after it
| Note | Taken | Read | Covered |
|---|---|---|---|
| `LaidEnds.added` | wasm/crossings.rs:473, addtrack.rs:827 | world/reroute.rs:46, :567, :584 | yes: the reported fault |
| `LaidEnds.runs` | wasm/draw.rs:684 | world/reroute.rs:510, :537 | yes: a flyover cuts the new stroke in the same batch (wasm/flyover.rs:245) |
| `ends`, `tracks` | wasm/crossings.rs:476, :633; wasm/rebuild.rs:849; wasm/edits.rs:564, :1081; wasm/links.rs:412; wasm/draw.rs:250; world.rs:164; loops.rs:509 | ends.rs:465; world/reroute.rs:78, :112 | yes |
| `moves` | wasm/draw.rs:1044, wasm/route.rs:2037 | ends.rs:480, :536 | yes |
| `joints` | wasm/stations.rs:1872 | ends.rs:517, :525 | yes |
| `SpreadPlan.added` | world/ops.rs:1175 | world/ops.rs:267, :417 | yes: **new fault**, stations past the first node don't make room for the added track |
| `SpreadPlan` meetings | world/ops.rs:1232 | world/ops.rs:505 | yes: **new**, removing a station leaves the far joint's rails apart |
| `SpreadBefore` (platforms, pushes, partners) | world/ops.rs:1237 | world/ops.rs:402-435, :479 | yes: rare, but leaving it would be the next fault |
| `OpInfo.widened`, `.laid` | world/impact.rs:119, :122 | world/reroute.rs:234; world/impact.rs:280, :291 | yes: **new**, lines on the far part miss their new track |
| `Frozen.backs` | world/impact.rs:52 | world/impact.rs:318, :364, :386 | yes, through `TrackRemap::path`: today a line can be reported rerouted when it wasn't |
| `SpreadPlan.splits` | world/ops.rs:1223 | net/spread.rs:390 | not needed: both parts hold the same tracks |
| `OpInfo.hosts`, `.new_edges` | world/impact.rs:135-136 | before the edit; crossover singles only | not needed |
| Move plan snapshot | world/reroute.rs:149-174 | world/reroute.rs:290 | not needed: it drops cut pieces on purpose |
| Crossover host records | wasm/manual_crossover.rs:604 | same function | fixed already |
| `route_pieces`, a track drawn along a host | wasm/crossings.rs:674 | wasm/draw.rs:295 | **no**: the ghost stops at the first node, the edit is right (last section) |
| Batches inside `apply_spread_updates` that cut another host | world/ops.rs:338, :383 | later in that function | **no**: needs a platform across a joint next to such a host |

`mend_one` (wasm/mend.rs:245) and the load (world/load.rs:301) note pieces after every cut, so they need nothing.

## 3. Changes
- **net.rs `Touch`:** add `laid` and `cuts`. **net/derive.rs `is_empty`:** both.
- **ends.rs `LaidEnds`:** one function that takes in another note, one that follows a cut. The second uses `TrackRemap::end` and `place`.
- **world/ops.rs `apply_raw`:** the `Laid` arm stores, the `Split` arm moves `touch.laid` and records its remap.
- **world/ops.rs `apply_host_edit`:** empties `touch.cuts` after the op and before its own splits. Notes read off the op already know the op's splits, so those edits stay as on master.
- **world/ops.rs `SpreadPlan`, `SpreadBefore`; net/spread.rs `Before`, `Covered`; ends.rs `MeetingPairs`:** each follows a cut. `apply_spread_updates` does this first, so `sketch_spread` gets it too.
- **lateral.rs `slice_lateral`:** its code for cutting one push becomes a helper that `Before` shares.
- **world/impact.rs `OpInfo`, `Frozen`:** follow the cuts. Look for kept returns only on lines over the cut pieces.
- **world/reroute.rs:**
  - `apply_rerouted_inner` takes `t.laid` after the apply, moves the line info just before `rekey_ops`, and empties `t.cuts` at the end so owed clicks don't pile them up.
  - `merge_derived` appends `cuts`.
  - `end_ops` skips a run's pieces that have fewer tracks than its widest one (a flyover's leg). Otherwise the longer run would stop copying directions.
- **world/history.rs `sketch_ended`:** reads `t.laid`.

## Deletes
- The `store_joins` guard in net/conns.rs (the test for end id 0). Master has none. A cut gives its ends ids and pairs, and those ends are no longer listed as added.
- The `LaidEnds` half of `marked`. What remains only gathers outer stations, so rename it to say so.
- No old path is kept beside the new one.

## 4. Undo, redo, master, edit time
- **Undo and redo:** no change. `Op::Laid`'s inverse is empty, so undo ops hold only records and go back raw. No save change.
- **Blueprint branches on master:** fixed too. They use the same `apply_host_edit`, which is the same on master.
- **Edit time:** nothing for an edit that cuts no host. Otherwise a few short lists per cut, at most 15 cuts per piece. No scan over stops, pairs or lines inside a loop.
- **Derived state:** none. Both fields end with the edit.

## 5. Tests
Each is run on the present code first and must fail there. The twin is the same scene with its blueprint nodes made real by `planned_splits`. On the twin, pick every stretch, since a segment stops at a crossover.
1. **`t6491_added_tracks_join_free_tracks_they_line_up_with`, built case:** the 4-2-2-4 chain, constructed, with a crossover drawn on the first double piece, then on the second. Every stretch runs the quad's way, the far end stays loose, the fan is unchanged, and the price equals the twin's.
2. **`t6491_an_added_track_never_merges`, built case:** a crossover on the double between singles. Both outer ends stay loose and both joints keep their pairs, as on the twin. If the loop piece is too short for one, use `chain_with_tracks` with widths 1-2-2-1. If neither works in 2 runs, stop and report the shape needed.
3. **New `t7227_a_cut_host_edits_as_its_split_twin`** (wasm/addtrack_tests.rs, row R32), with `scenes::straight`, an island station on each side of a drawn crossover, and a running line:
   - Add track: drawn rails and `edit_impact` equal the twin's.
   - Undo gives the first save with its nodes on the host; redo gives the edited save.
   - Remove the far station: rails equal the twin's.
   - A built single with a blueprint branch, made double: the line's routes equal the twin's.
   - One direct check of a b-to-a run and a joint past the cut, which no scene reaches.

`t7345_crossovers_left_alone` and every flyover test keep their expected results. **Stop and report** if one changes, with both results.

## 6. What the player will see
- Add track on built track with a drawn crossover or branch gives the same result as on track already split there: one direction throughout, no merge into a single at the far end, and stations make room along the whole track.
- A flyover's new track takes its direction and place from the track it joins at the far end, whichever way it was drawn.
- No new text or control. No changelog item beyond T-7227's own.

## 7. Production files
- trainworld/sim/src/track/net.rs#Touch
- trainworld/sim/src/track/net/derive.rs#is_empty
- trainworld/sim/src/track/net/conns.rs#store_joins
- trainworld/sim/src/track/net/spread.rs#Before#Covered
- trainworld/sim/src/track/ends.rs#LaidEnds#MeetingPairs
- trainworld/sim/src/track/lateral.rs#slice_lateral
- trainworld/sim/src/track/world/ops.rs#apply_raw#apply_host_edit#apply_spread_updates#SpreadPlan#SpreadBefore
- trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#end_ops#marked#merge_derived
- trainworld/sim/src/track/world/impact.rs#OpInfo#Frozen
- trainworld/sim/src/track/world/history.rs#sketch_ended#move_plan_before#move_plan_adjust
- trainworld/sim/src/track/world/remap.rs#TrackRemap
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t6491_added_tracks_join_free_tracks_they_line_up_with#t6491_an_added_track_never_merges#t7227_a_cut_host_edits_as_its_split_twin (new)
- trainworld/docs/track-rules.md (Check column only: E32 gets `t7329_prices_joined_passage_and_scissors` back, R32 gets the new test)

## Done and time
**Done:** `agent_cargo.py test --full`, `agent_cargo.py wasm`, `edit-work.mjs t7227`, `held-saves.mjs`, `npm run check --prefix trainworld/app`, `gates.mjs --change feature`.

**Time:** about 80 minutes for one Neon worker on this tree: 35 code, 25 tests, 20 closing. This is a guess from the size: the token log has no Neon run of this kind to compare with.

## 8. Not in this landing: a task to file
**Planners that sketch their own splits can write back a shortened piece.**
- **Cause:** `sketch` also cuts at the blueprint nodes. The planner then reads a piece that ends at the first node and writes that record onto the uncut piece, so the track past the node would be lost. T-6705 fixed this for crossovers with `sketch_partial`.
- **Still using `sketch`:** addtrack.rs:660 (platform and passing tracks), wasm/rebuild.rs:1531, wasm/links.rs:1290, wasm/route.rs:888, wasm/stations.rs:983 and :1813.
- **First step:** a test that adds a platform track beside a station with a drawn crossover next to it, against the twin. I haven't confirmed the fault by running it.
- **When:** before T-7227 is published. Master has it for branches, but T-7227 puts these nodes in front of most platforms.
- **Also there:** the short ghost from section 2. I did not trace rebuild's kept trials (wasm/rebuild.rs:1237-1306).

VERDICT: simplest
