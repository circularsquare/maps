# T-7118 diagnosis: track that looks joined, judged not joined (d7118, 12-19)

Read-only. No report has a save or diagnostics attached, so no WASM probe was run. Raw reads, pictures and
scripts: `artifacts/trainworld/scratch/d7118/` (box.txt, dc.txt; pictures in `artifacts/trainworld/feedback/`).

## The reports, grouped (12-14 to 12-19)

- **Four-track to two-track joints (4):** 秋分 dc 12-18 (0.5.0.3; "No track joins it to this line" at Taikou Dori;
  shift-selecting the two ends selects the track between, so it "is connected"; only on big networks; deleting and
  redrawing nearby fixes it "eventually"; both directional and route-paired quads). Box 1797326185 (0.5.0.2, "a
  quadruple-track section"). Box 1797586849 (0.5.0.3, picture: quad station tracks stopping short of each other).
  Noyaxae dc 12-14 (city loop with a four-track stretch refuses 4 of its 5 stations).
- **Converted saves (3):** mizushin x2 (0.5.0.2, "no route" right after converting from 0.4), box 1797376892
  (0.5.0.3, most lines broke after the update). MaxCheng95 and natteru dc 12-19 say the same of 4000-station saves.
- **Loops (1):** hm1 box 1797495973 (0.5.0.3): stations "not connected" on a loop that 0.4 built in two clicks.
- **No shape given (4):** box 1797336051 (0.5.0.2, picture: Himeji stop edit, "no track joins these stations"),
  box 1797494463 (0.5.0.3, asks for a tool showing how far track joins), box 1797243688 (0.5.0.1, deletes and
  redraws all track), Katia dc 12-18 ("No track joins" at a big junction).
- **Visible near miss (1):** box 1797395674 (0.5.0.3): a single stops just short of another track. A drawing miss.

Why the earlier fixes didn't hold: T-4223, T-6073 and T-6544 changed how a line picks among routes (costs, clicks
during the estimate, loop direction). None changed whether a joint has a move between two tracks.

## Where "drawn joined" and "joined in the model" part

Moves at a joint come only from the joint's stored pairs once both ends have ids (`net/conns.rs` `connector_with`:
`explicit && ids → pairs.binary_search`). The map draws every track up to the joint whatever the pairs say (R37
draws rails, not moves), and shift-select (`blueprintPick.ts` `pathTo`) walks pieces that share a joint, so both
say "joined". R58's badge skips an end with no pair ("an unpaired end says nothing", `compile.rs`
`node_unusable`), and I6 checks only missing ids and crossed pairs. So an end with an id and no pair is a silent
dead end. Four writers leave one, all at a joint where a wider piece meets a narrower one:

1. **Loading a save from before 0.5.0.3** (every 0.4 and 0.5.0.2 save): `settle_old_joins` step 3 keeps "one join
   an end, extra merges dropped". Where Auto fanned a quad onto a double, the two outer quad tracks lose their join.
   Lines that ran at load are mended; any line added or edited later through those tracks finds no track. Fits the
   converted-save group, the big networks, and 0.5.0.3 as the version (stored joins, T-6551, first shipped there).
2. **New edits:** `store_joins` joins "a fresh cut between unequal bundles" only where rails line up within 0.5 m,
   so outer tracks of a new 4-to-2 cut get ids and no pair.
3. **master only:** `lay_joins` (`world/reroute.rs` 78-84) deletes any new pair between 2+ track pieces whose rails
   are still more than 0.5 m apart after easing.
4. **0.5.0.2 too:** at a 4-to-2 joint where any pair is stored, Auto gives tracks without ids no move at all
   (`connector_with`, the `na != nb && stored` line). Ends marked Loose (outer station tracks "stay open") never join.

Redrawing works when the new stroke lands where a different writer runs (a narrower piece drawn onto a placed wider
one gets Auto's full fan), so it fixes the spot "eventually", depending on order.

**Rule:** what the map draws as joined is joined in the model. At a two-sided joint, every non-loose end the map draws
meeting other track has a stored pair; one owner (the joint's pairs, one writer); anything else is drawn as an end.

## The fix I'd plan

1. One fan rule for wider-to-narrower joints, used by `store_joins`, `settle_old_joins` and the master `lay_joins`
   step. Extra tracks merge into the nearest outer track (R66), and nothing is dropped because rails don't meet:
   ease them (`meet_old_joins` and `end_ops` already do).
2. A heal at a new save level: give every unpaired non-loose end at a two-sided joint its fan pair, so saves already
   settled on 0.5.0.3 or 0.5.0.4 heal without redrawing.
3. An invariant beside I6 (no unpaired non-loose end at a two-sided joint) after edits and on load. `held-saves.mjs`
   counts such ends before and after conversion. Today it checks only that existing lines run, which misses this.
4. R58 badges an unpaired end at a two-sided joint, or the map draws it as an end, so a gap is visible.

## Settling it with a save

Needed: a save where a line says "No track joins" at a four-track to two-track joint, with the two station names,
best one first opened from 0.4 or 0.5.0.2. Probe: list that joint's ends and pairs, and check whether the outer quad
tracks have none. Line Anita can paste: "could you send me the save where it says no track joins (Save, then
Download), with the names of the two stations either side, and say if that save started in 0.4 or an earlier 0.5?"

## Round 2 (12-19): fetched saves and a probe on master's WASM

- **Player saves** (T-6547 fetch, deleted after): 1797336051's Kansai game (saved 12-19, level 94): 72 lines, none
  broken, so the player has fixed it since. 1797395674's Tobu game (saved 12-16, 5 h after the report): 223 lines, one
  broken, Ryomo Line, Shin-Maebashi to Maebashi, `route_faults` reason 2 (one-way single run the wrong way), not missing
  track. That report is about single-track direction at a junction (T-7117, T-7128 area), none of writers 1-4.
- **Held and her saves** (42 loaded; Korea and game-day-324 skipped as 8-minute loads): no line breaks with missing
  track (reason 1) anywhere. 15 reason 3 (can't turn back), 2 reason 2; 212 not running with no named fault. As
  expected: loading mends every line that ran, so an orphan end only bites the next line drawn through it.
  Script and output: `artifacts/trainworld/scratch/d7118/faults.mjs`, `sumfaults.txt`.
- **Not done: counting ends with ids and no pair.** Master's WASM exports no joint pairs or per-end moves
  (`track_rows`, `loose_track_ends` and `nodes_info` don't carry them). A throwaway Rust probe test in an agent tree
  was refused by auto mode. Either needs her OK: a small read-only export (`unpaired_ends`, about 20 lines in
  `wasm/snapshot.rs`) or that probe tree. With either, the count per held save plus a before and after on the 0.4 and
  0.5.0.2 held saves would show writer 1 directly.
- **No "No track joins" spot reproduced**, so no writer is pinned to a real case yet. Reproducing one needs a line
  drawn through a four-to-two joint of an old held save, which needs the export first to find the orphaned joints.
