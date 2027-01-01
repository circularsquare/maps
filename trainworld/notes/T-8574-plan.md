# T-8574 plan: the junctions at the two ends of a short piece become one

Written 12-31 from master's code. Measured on the 63 new plans in `artifacts/trainworld/scratch/real63/out` and the eight rebuilt from old plans in `scratch/real63old/out`, with read-only scripts in
`artifacts/trainworld/scratch/plan-rings/` (`near.py`, `pass.py`, `short.py`, `limits.mjs`). The rule itself has not been tried. Paths start at `trainworld/`.

**Differs from the task's text, in two ways:**
1. **Not "merge nodes under 3 m apart".** In the 63 plans only four pairs of nodes are that close, and three of them must stay apart. The rule below merges only along a piece of track that already joins the two.
2. **The goal is only partly met.** No piece under 3 m is left, but other limits under 5 km/h have other causes (last section). Suggested goal: "No real network has a piece of track shorter than 3 m". The rest becomes its own task.

**No player has this fault today.** It is in the new plan of Saint Petersburg, which was held back. The shipped Saint Petersburg has no piece under 5 m, and neither has any other shipped network.

## What happens
A stop's junction stands some way out along each piece: 15 m, or 40% of the piece if that is more (`track_model`, `side_off`); a junction built arm by arm takes at most 40%. Each end works this out alone. On a piece under
about 30 m the two can meet or pass each other. Between ulitsa Kollontay and Dalnevostochnyy prospekt 11 the piece is 24.5 m: one junction stands 9.8 m from one end, the other 15 m from the other. They have passed each other by 0.3 m,
and the 0.25 m of track between them runs backwards, at 0.1 km/h.

## Simplest model and invariant
**Invariant: along a piece of track, the junction at its near end comes before the one at its far end; where there isn't room for two, they are one junction.**

"No room" means less than `NUDGE` (6 m, already the distance under which `track_model` treats two places as one) both along the piece and between the two nodes. It applies only to junctions, never to a station's platform.
If the joined junction would have more than 8 ends, both stay as they are and the build log says so.

Why nothing simpler works:
- *Merging by distance.* It would join separate tracks (next section). Levels can't guard it either: they are given to nodes only after `track_model`.
- *Putting both junctions nearer their own ends.* That leaves a 5 m piece. Where the two sit 4 m apart sideways it still bends too sharply: two such 5 m pieces there run at 2.9 km/h today.
- *Cleaning up the finished save.* That repairs the result, and every line's path would need rewriting.

**The exact distance doesn't matter.** Over the 32,921 pieces in the 63, three have junctions within 6 m both ways: at 0.3, 4.0 and 4.0 m. The next nearest is 8.4 m (Rome).

## Which networks change
**Saint Petersburg alone**, three pieces, all at that one place:

| Piece | Length | The two junctions | Trams |
|---|---|---|---|
| Kollontay - Dalnevostochnyy 11 | 24.5 m | 0.3 m apart | 23, 27, 39, A |
| the block north of Kollontay, first double track | 24.9 m | 4.0 m apart | 10, 27 |
| the same, second double track | 24.9 m | 4.0 m apart | A |

The last two also end the two 5 m pieces with a 2.9 km/h limit. The other 62 should come out byte for byte the same.

## Does it join tracks that should stay apart?
No, by construction: it only joins two junctions that a piece of track already connects, so no train can go anywhere new except within those few metres. The four pairs under 3 m in the 63, and what merging by distance would have done:

| Where | Apart | What they are | This plan |
|---|---|---|---|
| Saint Petersburg, Dalnevostochnyy | 0.25 m | two ends of one piece | joined |
| Chicago, Clark/Lake | 0.00 m | two stations of one name on separate tracks: Brown and Green, and Purple. Same level | apart |
| Melbourne | 1.58 m | the V/Line track, and the junction of the SHM and WER lines, one branch of which goes 3 levels down | apart |
| Saint Petersburg, Pavlovsk | 2.67 m | two platforms, each for its own two lines | apart |

- **Side by side tracks:** a piece's double tracks are laid 8 m apart. At the block north of Kollontay two of them do meet in the joined junction, but they already meet there, 5 m further on.
- **Stacked tracks:** never looked at by place, so never joined.
- Chicago's two stations at exactly one spot look wrong in their own right. I didn't look into why.

## Changes
1. **`pipeline/realshared.py#track_model`**: after the line ends are moved out and before any edge is laid, go through the pieces once. Where both ends stand on junctions with no room between them, record that the second is the first, and put the
   joined one midway. Chains are followed, so three in a row become one (the two double tracks north of Kollontay share a junction).
   - Every later reader of a node id goes through that one record: where edges are laid (`add_edge`, `conn`) and where paths are put together (`hop`). See the readers.
   - Such a piece gets no edge of its own, and lines pass from the edge before to the edge after. This must come before the branch for a piece with both ends on one node, which would lay a loop there.
   - Joined nodes leave no stray node behind: `realsave` builds every node it is given.
   - The build log counts them: "junctions joined on a short piece".
2. **`docs/architecture.md` "Real networks"**: the invariant, in one sentence.

## Readers
Node ids in `track_model` (grep in `realshared.py`); its owner is `track_model`:

| Thing | Read at |
|---|---|
| `node_of` | 600, 700, 742-743, 785 |
| `g_chain` (the junctions past a platform) | 588, 670, 784 |
| `link_edges`, `link_hv` | 683-684 |
| `leg_edges` | 685-688 |
| `fan_up` | 746 |
| `route_of` | 766-769 |
| `plat_of` | 748: stations only, never joined |
| `moved_ends` | 613-616: stations only, done before this step |
| `piece_edge` | 718, 732, 773 |

Outside it, the model's nodes and edges are read by `reallevels.assign`, `realcorridors.py#build` (1201-1215), `realauto.py` (197, 306) and `realsave.rs`. All take the finished lists, so nothing there changes.
`realauto.py#detours` compares hops, which get shorter by metres.

## Deletes
Nothing. There is no repair for this today.

## Track rules, goals, edit time, derived state
0 rule rows added or removed. No refusal added. No edit or preview code. Derived state: none; the record lives inside one call.
Stops and waypoints: no difference, real networks have no waypoints.

## What the player will see
Nothing by itself. When Saint Petersburg is next built from a new plan, trams 23, 27, 39 and A pass Dalnevostochnyy prospekt at normal speed, where that plan would have cost them about 40 minutes each way.
No changelog item: no player has met it.

## Not asked for
None.

## Tests
`pipeline/test_real_tram.py`, beside `test_a_line_end_has_room_to_turn`, with hand-made corridors as in that file. Comment cites `docs/architecture.md`, "Real networks".
- A 24 m piece between two stops that each have a branch: one junction between them, no edge shorter than 3 m, each line's path joined end to end with its stops as before. It must fail on master's code. If it doesn't in 2 runs, take the real
  shape from piece 628 of `real63/out/sai_real_corridors.json`.
- The same with a 60 m piece: two junctions, as now.
- Two lines on separate pieces whose junctions stand 1 m apart: two junctions stay.

## Done when
- The tests pass: `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_real_tram.py` and `.../test_realcorridors.py`; `node trainworld/checks/gates.mjs --change fix`.
- `track_model` run on the 63 kept plans with master's code and with the tree's, in one run: only Saint Petersburg differs, with three pieces gone. **Stop and report** if another network differs.
- Saint Petersburg built in scratch both ways: no piece under 3 m, trams 23, 27, 39 and A run more trains than with master's code, no line stops running.

## Bringing it to players
- **Network:** `sai` alone, 97 seconds on one core.
- **But not on its own.** The new plan of Saint Petersburg also loses trains on side by side tracks (T-8572) and has too few double tracks near Ladozhsky (T-8573). The shipped one is laid from its old plan for that reason, and this task changes nothing
  in it. So it reaches players when Saint Petersburg is rebuilt after those two.
- **Not for 0.6.** There is nothing to gain in it: no network in 20261231-152131 has the fault, so that freeze stays as it is.

## What stays slow, and why: for a task of its own
Limits under 5 km/h in 0.6's networks. Read from the builds they were resaved from, since my reader can't open the newest save level:

| Where | Limit | Cause |
|---|---|---|
| **Saint Petersburg, Korabelnaya ulitsa**: trams 41, and 52 and 60 | 1.2 and 1.7 km/h | The stop is laid north-south, with its junctions 50 m out each way. Two pieces leave it westward and are only 29 and 40 m long, so the track runs 50 m past and doubles back |
| Stockholm, Sodertalje hamn: 40, 41 | 4.6 km/h | not traced |
| New York, W near City Hall | 4.1 km/h | not traced |
| Rome Termini: FL4 and others | 4.5 km/h | a 44 m piece at a bend, its junctions 13.7 m apart and passed by 4.4 m |

Suggested task: **"Trams don't crawl at Korabelnaya ulitsa in Saint Petersburg"**. Context: this table. Goal: no real network has a limit under 5 km/h on a line's way. Likely fix: a stop with a piece shorter than its junction's distance is
built arm by arm (`arms`), which puts each junction on its own track. That can change neighbouring junctions too, so it needs its own trial. It is worth more than this task, since players have that one now. The time it costs them isn't measured.

## Production files
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/test_real_tram.py`, new test
- `trainworld/docs/architecture.md`

## Estimate
About 25 lines and one test. 40-50 minutes. Similar: T-8551 (76 lines, same function). Builder: Sonnet or Neon. It can go in the same run as the Korabelnaya task if that is planned first, since both change `track_model`.

## After the check (orchestrator, 01-01; goes before the text above)
The check (T-8574-check.md) says "simplest" and that this can be built now: `realshared.py` is shared with neither T-8572 nor T-8573. Only the last proof and the rebuild wait for them. Its gaps, all taken:
- A node with a `fan_up` is left out of the merge, or `fan_up` is keyed by a piece's end.
- The merge comes before `moved_ends`, so its distances and node numbers are measured on the merged nodes.
- `link_edges` and `leg_edges` skip a link whose two ends are one node, and `piece_edge` skips a collapsed piece before the branch that splits loops.
- Goal as suggested above: no piece under 3 m. T-8593's four places are not mended by this; its cause for Korabelnaya ulitsa is right, and its plan comes separately.
- Proof: the 63 kept plans before and after (pieces under 3 m, stops, order of stops, turns), nothing else moving.
