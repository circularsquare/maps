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
tracks have none. All six box reporters were signed in (1797336051 and 1797395674 synced), so the T-6547 route
(`restore_game.py fetch`) could get one without asking anyone. Reading a player's game is Anita's call.

Line Anita can paste: "could you send me the save where it says no track joins (Save, then Download), with the
names of the two stations either side, and say if that save started in 0.4 or an earlier 0.5?"
