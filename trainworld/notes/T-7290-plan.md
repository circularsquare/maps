**Call made mid-build, 12-20 21:03 (orchestrator, to t7290):** Anita's call 12-20 21:07, replacing the plan's conversion: old saves do NOT keep these joins as passages ('i don't think we should build free ordinary passages. they can just reconnect them'). Delete the whole load conversion: the migration flag, keep_straight_joins and anything only it uses, save level 106 (sim/save-levels/T-7290.level) and its tests (t7290_old_save_keeps_its_join and the like), and the doc lines about it. An old save simply loads with those pairs separate, by the one distance rule. Check that a passage or walk that relied on such a join loads cleanly, and count the pairs that part in the held saves for your report. A review of your diff is in C:/Users/anita/projects/maps/artifacts/trainworld/review/t7290-review.md if it exists: findings about the conversion fall away; fix the others that hold. Then run the closing steps and report. The Ask Anita is settled.

**Call made mid-build, 12-20 21:06 (orchestrator, to t7290):** The review is there now: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7290-review.md. Findings about the old-save conversion fall away with it; fix the others that hold.

Her decision, 12-20: "straight segment: delete". No concourse replacement; old saves keep the joins it made as saved links.

# T-7290 plan: complexes read only the platform as drawn

Planner, 12-20, against master 856b3c40a. Rewritten after Neon's check (notes/T-7290-check.md). Paths are under `trainworld/`.
No code was built. The counts come from a read-only script that loaded 14 real saves in master's WASM.

## Read this first: two things the sketch missed
1. **The sim still treats every station placed today as straight.** `building.rs` `platform_line` follows the track only for
   old stations that sit on a node. A station placed today is an anchor (no ports), so it takes the `0 =>` arm: a straight line
   along its heading. The app has drawn anchors along the track since T-5770. Deleting only the "straight" clause would leave
   the straight rule running in the sim. So `platform_line` must follow the track for anchors, in this landing.
   - It shows already: on boblovespi NYC day 511 the map joins stations 904, 1460 and 2860 and the sim splits them; on
     asianita day 633, 7158 and 7236. In the real NYC save 276 of 934 anchors end over 8 m from their straight line.
2. **The effect in new games is smaller than she was told.** An anchor is centred on its own platform, so its straight line
   doesn't reach past the buffers. The buffer case is only old node stations, which run back from a dead end.
   In a new game only curved platforms change.

## Invariant
**Two stations are joined by distance only when their centres are within 100 m or their platforms, along the track, are within 50 m,
by the same rule in the app and the sim. Any other join is a saved link, a building or a shared station.**
- **Old saves:** one pass on load stores a link wherever a complex would otherwise split. The old rule then exists only inside that pass.
- **Nothing simpler works:** without the pass old complexes split. Keeping the rule for old saves alone is a second model.
- **No link per straight pair:** real NYC has 76 such pairs, but 5 links keep every complex whole. A link is a passage and costs upkeep.
- **Track rules:** 0 rows added, 0 removed. No row states this rule.
- **Goals:** none made less true. No new refusal. The existing "passage over 1 km" refusal also covers converted links.

## Changes, sim (`sim/src/track/`)
- **`building.rs` `platform_line`:** for an anchor (`anchor_of`), 13 points evenly along the piece's centre line from half the
  length before its middle to half after.
  - Most platforms lie inside their own piece, and then no walk is needed.
  - Otherwise carry on over the hops of `platform_walk_from`, following the first of `anchor_keys` (`key_on`), and straight on past a
    track end, as the function's `way` already does.
  - The straight arm stays for stations with no track (BRT, ports). That is their platform as drawn.
  - Building membership reads the same line, so it now agrees with the map too.
- **`complexes.rs`:** `Shape.straight` goes, with its lines in `complex_shape` and its clause in `near_shapes`. `Shape.reach` stays (it
  bounds the drawn line). Update the doc comments.
- **`legacy.rs` new `keep_straight_joins`** (this file already holds frozen copies of old rules for loading):
  - Go over the constructed stations first, then all stations. Demand groups constructed stations alone, so a join that runs
    through a blueprint station would otherwise be lost there.
  - Each time, start from `Network::complexes` under the new rule. Candidates are pairs in different complexes, not `is_apart`,
    whose straight lines come within `PLATFORM_GAP_M` at the mean of their scales.
  - Take candidates by `passage_m`, shortest first, then by ids. If the two are still in different complexes, `Network::link` them
    and treat the complexes as one.
  - Pairs already linked, in one station or in one building are in one complex, so they need no skip of their own.
  - Sort by x and stop at the farthest two platforms can reach, so it is not every pair against every pair.
- **`world/load.rs` `reload_with`:** call it once right after `home_saved`, before `migrate_runs`. Several steps after that read complexes
  (`autofill_in`, `drop_no_track_stops`, `settle_lines`), so the end of `TrackApi::load` is too late. `merge_old_stations` keeps node
  ids, so links survive it, as saved ones do today.
- **The flag:** `Network.straight_old`, never saved, set in `save/decode.rs` `decode_read_at` beside `links_old`, false in `Network::new_in`,
  and taken (`mem::take`) by `reload_with`. This is how `unmarked_branches` works.
- **`save.rs`:** `STRAIGHT_COMPLEX_LEVEL` with its `LEVEL >=` assert, and `sim/save-levels/T-7290.level` (one line, no new bytes).
  - Its value is `LEVEL` with that file counted: 106 on today's master (BASE 59 + 46 files + this one).
  - If another level file lands first, raise the constant to match at the rebase.
- **Pasted clips are not converted.** A paste lays new track, so the new rule applies.

## Changes, app (`app/src/game/`)
- **`complexes.ts`:** `straightOffsets` goes. `platformOffsets(s, k)` keeps its fallback inline for a station with no `line` (BRT, ports),
  matching the sim's `0 =>` arm. `nearEnough` loses `sa`, `sb` and its third clause. `buildComplexes` loses `seg`. Header comments updated.
- **`complexBuilder.ts`:** `Rec.seg` goes, in `make`, `fill` and `linked`; `ext` comes from `pts` alone.
- **`links.ts` `cutPairs`:** loses `seg`.

## Changes, docs
- **`docs/ui-map.md` "Station complexes":** drop the straight segment.
- **`docs/track-and-service.md`,** the sentence "links from older saves are passages, never charged": add that joins only the old
  straight rule made are such links too.
- **`DECISIONS.md`,** the T-1859 line: drop the straight segment, add "(Anita 12-20, T-7290: older saves keep those joins as passages)".

## Readers, from a search
| Thing | Readers | Owner after |
|---|---|---|
| `straightOffsets` | complexes.ts:46, :140; complexBuilder.ts:14, :382; links.ts:12, :212 | deleted |
| `platformOffsets` | complexes.ts:141; complexBuilder.ts:383; links.ts:212; buildings.ts:98, :173; StationInspector.tsx:463 | complexes.ts |
| `nearEnough` | complexes.ts:163; complexBuilder.ts:501; links.ts:217 | complexes.ts |
| `buildComplexes` | complexBuilder.ts:361, :506; checks/station-complexes.mjs; checks/incremental-complexes.mjs | complexes.ts |
| `Rec.seg` | complexBuilder.ts:53, :369, :382-384, :501 | deleted |
| `Shape.straight` | complexes.rs:55, :94, :107 | deleted |
| `complex_shape`, `near_shapes` | complexes.rs:113, :123, :155 | complexes.rs |
| `near_enough` | world/reroute.rs:272 (lets go of an `apart` pair moved out of range) | complexes.rs |
| `platform_line` | building.rs:336 (`Near::member`); complexes.rs:93 | building.rs |
| `building::members`, `member` | complexes.rs:178; net/costs.rs:604; wasm/buildings.rs:107, :131, :146; wasm/demand.rs:22; wasm/kept.rs:1181-1186 | building.rs |
| `Network::links` (converted pairs included) | complexes.rs:171; net/costs.rs:553; world/reroute.rs:470; wasm/links.rs:21, :53, :68; wasm/kept.rs:1142, :1172; wasm/copy.rs:53; save/blocks/early.rs:36 | net/store.rs `link` |

`platformOffsets` in map/network.ts, networkStations.ts and renderer*.ts is another thing with the same name (a texture). Leave it.

## Deletes
- app: `straightOffsets`, the `straight` argument of `platformOffsets`, `sa`/`sb` and the third clause of `nearEnough`, `seg` in
  `buildComplexes` and `cutPairs`, `Rec.seg`.
- sim: `Shape.straight`, its clause in `near_shapes`, and the straight stand-in for anchors in `platform_line`.
- What stays of the old rule is its frozen copy inside `legacy.rs` `keep_straight_joins`, run once for a save below the level. No fallback.

## What the player will see
Old saves keep their complexes. Where only the straight rule held one together, the stations now have a passage between them, listed in the
station panel and removable like any other. Nothing is charged for it. In new games, stations on curves join only where the platforms on
the map are within 50 m of each other. On a few saves a change between curved stations the map already showed as one complex also starts
to work for riders. No text in the game changes.
- **Changelog, one raw item** (`changelog.py add --area track --task T-7290`): "Stations on curves join into one complex only where their
  platforms, as drawn, are within 50 m of each other."

## Not asked for
A converted link is a real passage, the only kind of saved link there is. It pays a passage's upkeep and riders walk it at 2 m/s, faster than
an ordinary change. It is never charged to build. A free one would need a second kind of link, which I advise against.

| Save | Straight-only pairs | Passages stored | Upkeep a game day |
|---|---|---|---|
| Real NYC (T-007) | 76 | 5 | US$211k |
| boblovespi NYC day 511 | 9 | 2 | US$82k |
| ref-vienna | 3 | 2 | US$78k |
| ref-na383 | 1 | 0 | 0 |
| 10 others, asianita and Shanghai among them | 0 | 0 | 0 |

- **Question for her:** is that upkeep and faster walk fine for these few? (I'd say yes.) The build can go ahead; landing waits for her answer.

## Edit time
- No new whole-world scan, and nothing added to saving. The conversion runs only on load.
- **One cost to watch:** the old straight test was cheap and answered first. Now more pairs work out drawn lines, and an anchor's costs
  more than a straight one. Each is worked out at most once per pass (`Shape.line`), and only for stations near another.
- In its report the builder asks the orchestrator for one `edit_bench` NYC run on the tree and on master.

## Derived state
None. Complexes stay derived. Converted links are stored once in `Network::links`.

## Tests
- **`wasm/demand.rs` tests, beside `t3962_...`:**
  - **Old save keeps its join.** Fixture: two tracks end to end with dead ends 230 m apart, a 200 m node station on each dead end
    (`tests::station`), as old saves have. Loaded one level below `STRAIGHT_COMPLEX_LEVEL`: one complex and one link. Loaded at
    `LEVEL`: two complexes and no link. Saved and loaded again: still one link.
  - **A separated pair stays apart:** the same save with the pair in `apart` gets no link.
  - **Constructed stations on their own:** with a blueprint station bridging the two, the old save still gives one complex in
    `demand_rows`.
  - **An anchor follows its curve:** the ends of `platform_line` lie on the track, and a station near only the straight line's tip isn't joined.
- **`checks/station-complexes.mjs`:** add a dead-end station whose straight line would reach another and whose drawn line doesn't. They are
  apart. The existing cases keep their results.
- **`checks/incremental-complexes.mjs`:** unchanged. It compares the builder with `buildComplexes`.
- If another test fails because its stations were joined by the straight line, move the stations. Ask before changing an expected result.

## Done command
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (needed: the app's `SAVE_LEVEL` must equal the WASM's)
3. `npm run check --prefix trainworld/app`
4. `node trainworld/checks/station-complexes.mjs` and `node trainworld/checks/incremental-complexes.mjs 5`
5. `node trainworld/checks/held-saves.mjs`
6. `node trainworld/checks/gates.mjs --change delete`

**Plus one scratchpad script, not kept:** load each held save and the perfbench saves in master's WASM and the tree's, and compare complexes
from `demand_stations`. Report the links added per save beside the table above.

**Stop and report if:**
- a complex that is whole in master's WASM is split in the tree's, on any save;
- `held-saves.mjs` fails on a save that passes on master in the same run.

At landing the orchestrator runs the usual trip figures on real NYC, since passages are walked faster.

## Production files
- `app/src/game/complexes.ts#platformOffsets#straightOffsets#nearEnough#buildComplexes`
- `app/src/game/complexBuilder.ts#Rec#make#fill#linked`
- `app/src/game/links.ts#cutPairs`
- `sim/src/track/building.rs#platform_line`
- `sim/src/track/complexes.rs#Shape#complex_shape#near_shapes`
- `sim/src/track/legacy.rs#keep_straight_joins`
- `sim/src/track/world/load.rs#reload_with`
- `sim/src/track/net.rs#Network`, `sim/src/track/net/store.rs#new_in`
- `sim/src/track/save.rs#STRAIGHT_COMPLEX_LEVEL`, `sim/src/track/save/decode.rs#decode_read_at`, `sim/save-levels/T-7290.level`
- `sim/src/track/wasm/demand.rs#tests`, `checks/station-complexes.mjs`
- `docs/ui-map.md`, `docs/track-and-service.md`, `DECISIONS.md`, `changelog/next.json` (through `changelog.py`)

## Estimate
**80-90 min, Gemini Neon.** About 35 lines go and 130 come, half of them tests. T-7194, a load conversion of 86 lines, took 76 min from launch
to landing. If it runs over, split it: first `platform_line` for anchors with its test (about 35 min, a fix on its own), then the rest.

VERDICT: simplest
