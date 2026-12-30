# T-8468 plan: flat track is refused where the river drawn is over 100 m

Track lead, 2026-12-30, final before its check. From the planner's measured draft; two things changed (section "What changed from the draft"). One landing, about 60 to 80 minutes.
Written against master on 2026-12-30, from reading and two read-only measurements. No game, test or build was run.

Anita, 12-30: "i can now draw a train at level 0 across the harlem river. i think thats >100m so whtats oging on here? is it rounding error?" Yes: the river is about 130 m there, the game counts it about 15 m short, and up to 35 m short depending on where the line starts. Her 100 m (R120, 12-29) stays. This only makes the game count it properly.

## Measured

Scripts and output: `artifacts/trainworld/scratch/t8468/` (the planner's) and `artifacts/trainworld/scratch/track-lead/t8468/` (`cuts.py`, `cuts.txt`, `rules.txt`, mine). "Drawn" is the base map's own water (zoom 12); on the Harlem it matches the coastline the mask was made from within 2.5 m at 45 of 49 crossings. "Counted" is the nyc pack's mask, read as the game reads it.

| River | Crossings | Drawn, min / median / max | Drawn over 100 m | Flat allowed from some start | Of those, drawn over 100 m |
|---|---|---|---|---|---|
| Harlem River | 49 | 66 / 130 / 166 m | 43 | 19 | 14 (widest 136) |
| Newtown Creek | 23 | 51 / 78 / 228 m | 4 | 21 | 2 (widest 124) |
| Hackensack, upper | 57 | 47 / 174 / 310 m | 44 | 22 | 9 (widest 122) |
| Bronx River mouth | 15 | 40 / 86 / 310 m | 6 | 10 | 1 (104) |

Three causes:
- **The bank.** A point is water when the four cells around it add to 0.8. That puts each bank (0.8 - 0.5) cells inside the water: 7.5 m with 25 m cells, so 15 m for both. Measured median 15.5 m.
- **The samples.** One reading every 12.5 m makes the same crossing count 12 to 15 m more or less, depending on where the line starts.
- **Edits are looser still.** `check_edge` allows 25 m more, to make up for the samples. A dragged flat line could cross the Harlem where it is 156 m wide.

**409 of the 4,953 packs have 50 m cells** (big, thinly settled regions: Omaha, Green Bay, Portland in Maine). There the bank costs 30 m, not 15.

## The rule

**A stretch of water runs from bank to bank wherever the samples fall, and it is as wide as it is drawn: what the mask reads, plus what its reading takes off at the two banks.**

1. `water_spans` samples a line at its two ends and every `WATER_STEP` between, and finds each bank between a dry sample and a wet one.
2. The mask says how far its reading sets a bank back. The 100 m is compared with the read width plus twice that.
3. An edit gets 2 m of allowance, 1 m for each bank, the exactness the banks are found to. Nothing else needs any.

Effect over the four rivers, straight across (142 crossings, 96 of them drawn over 100 m, 46 not):

| | Drawn: flat though over 100 m | Edits: flat though over 100 m | Small water wrongly refused |
|---|---|---|---|
| today | 20.3 | 45.6 (33.6 over 115) | 0 |
| only a lower number, 90 | 8.8 | 35.2 (23.2 over 115) | 0.1 |
| the draft (edits 12.5 m) | 3 | 13 (4 over 115) | 2 |
| **this plan** | **3 (100.5, 101 and 126 m)** | **at most 6 (2 over 115)** | **2 (89 m and 98 m)** |

What is left is the 25 m cells: a width comes out right to about 15 m either way, so water drawn 85 to 115 m can fall on either side. The bad spot at 126 m (40.8170, -73.9331) is narrow in the mask itself. Finer water data would mean rebuilding every pack.

## What changed from the draft

**1. Why edits needed an allowance at all, and why 2 m is enough.** An edit checks the same line cut into pieces, and each piece is sampled from its own start. With the samples at the middles of the steps, as today, a piece whose joint lies just past a bank counts up to half a step of land as water, because a span wet at the last sample runs to the piece's end. Reading the piece's ends too removes that. Counted on 348 lines (straight over and slanted 25 degrees both ways), each cut at every 3.7 m from 20 m before the water to 20 m past it (`cuts.txt`):

| Samples | Longest a cut line reads beyond the shortest drawing, median / worst | Lines drawn flat that a cut could refuse, with 0 / 2 / 5 m allowed |
|---|---|---|
| at the middles, banks found | 5.7 / 7.3 m | 18 / 15 / 2 |
| **at the ends too, banks found** | **1.0 / 1.4 m** | **5 / 0 / 0** |

**2. The width added back comes from the mask, not from a constant.** A fixed 15 m would be wrong in the 409 packs with 50 m cells, and would refuse 85 m where nothing is lost (the world's coarse water outside the packs, and the tests' exact masks). Reading at 0.5 for the width gives the same answers and also works for any cell, but it needs a second scan of every wet piece and a second stored list beside `edge_water`, whose 0.8 spans keep shore track on land (T-3553) and set prices and platforms. One number from the mask does it without either. It also means no test band has to move: their masks lose nothing.

**Rule rows:** 0 added, 0 removed. R120's words stay true.
**Goals:** no new refusal. Track 4 already lists ground track over water. Saves 1 holds, see below.

## Changes

1. **`cost.rs#WaterMask`**: a method for how far, in metres, this mask's reading sets a bank back at a wet point, 0 by default. `RunMask`: `(WATER_READ - 0.5) * cell` where it reads between cells, else 0. `TransformedMask` and `GeoMask` pass on their raster's. `UnionMask` and `MaskSet` give that of the raster that says water there, tried in the order `is_water` tries them; the world's coarse water gives 0. Metres on the ground, as piece lengths are: no scaling.
2. **`cost.rs#water_spans`**: samples at `j * step` for j from 0 to n, both ends included (one more reading a piece). Where the reading changes between two neighbours, halve the gap until it is at most `WATER_BANK_M` (4 readings a bank) and end the span at the wet side. A span wet at 0 starts at exactly 0 and one wet at the line's end ends at exactly `len`: `bridge::water`, `bridge::over` and `ramped` compare with those.
3. **`params.rs`**: `WATER_BANK_M` = 1.0, how exactly a bank is found. `SMALL_WATER_M` stays 100, and the app's text and the wiki keep reading it. `WATER_READ`'s comment gets the loss per bank.
4. **`bridge.rs`**: one function gives the read width that stands for `SMALL_WATER_M` at a wet point: `SMALL_WATER_M` minus twice the mask's setback there. `water` asks it at each span's start. The joining of dry gaps up to one sample stays, on real lengths now: a land strip narrower than a sample can still be stepped over. Its comment says so.
5. **`net/validate.rs#check_edge`**: the limit is that same function's, asked at the wet span's start, plus `2.0 * WATER_BANK_M`. Work it out only after `low_wet` finds a place, as the walk is now.
6. **Docs and wiki**, below.

`wasm/bridges.rs`, the walk through joints, stations, street tram track and the 30 km limit get no code change. Stops and waypoints: neither is touched. `SHORE` stays as it is.

**Edit time:** one more reading a piece and 4 a bank, on pieces already being read. No new scan.
**Derived state:** none new. `edge_water` is derived as today, on load, on edits and when a mask arrives.

## Small water and old saves

- **Small water:** everything measured up to 85 m that is flat today stays flat. Of the 46 crossings drawn at 100 m or less, 2 become a bridge (89 and 98 m).
- **Flat track already laid over more than 100 m:** only in games played on 8800 since this morning, because T-8272 isn't published. It stays as laid and its lines run: loading derives the water but never validates (`load.rs#reload`), and an edit only refuses faults that weren't there before (`reroute.rs#new_faults`; `same_fault` follows a piece through a cut by the piece it came from). Nothing is converted. If the player redraws it, it becomes a bridge.
- **Prices:** water is priced on the found banks, so a crossing's price moves by up to a sample's length, up or down, with no steady shift. Trips don't change.
- **Bridges already built** keep their ramps.

## Readers (grep, master, under `sim/src/track/`)

| What | Where | After |
|---|---|---|
| `impl WaterMask` | `cost.rs`: `NoWater`, `TransformedMask`, `GeoMask`, `UnionMask`, `MaskSet`, `WorldWater`, closures, `RunMask`; a test's `Sea` | the four named in change 1 and `RunMask` answer; the rest take the default |
| `cost::water_spans` | `bridge.rs:31`; `net/derive.rs:51`; `net/edit.rs:916`; `world/ops.rs:1112`, `:1144` | same call, banks found |
| `edge_water` | `addtrack.rs:534`; `compile.rs:583`; `net/costs.rs:157`; `net/spread.rs:1914`; `wasm/rebuild.rs:1128`; `net/stations.rs:1140`; `net/validate.rs:321`, `:323`, `:418`, `:541` | unchanged |
| `bridge::water` | `wasm/bridges.rs:22`, `:43`, `:52`, `:114`, `:212`, `:339`; `wasm/flyover.rs:154`; `wasm/stroke.rs:286` | same call, new limit |
| `SMALL_WATER_M` | `bridge.rs:42`; `net/validate.rs:320` (both through the new function); `app_tables.rs:105` to `trackSpecs.ts:89` and `issues.ts:45`; `wiki/water.md:3`; `wasm/bridge_tests.rs:576` | 100 for everything a player reads |

`app/src/workers/lineProfile.ts` reads the mask itself every 20 m for the profile chart. It decides nothing and stays.

## What the player will see

Draw flat track across the Harlem River and the game raises it into a bridge, as over any wide river, wherever you click. Where there is no room for the ramps the track is refused, with today's message. Dragging flat track over a river that wide is refused too. A pond or creek up to about 85 m is still crossed flat. Between about 85 and 115 m it can go either way, since the game's water is made of 25 m squares; in the big thinly settled regions with 50 m squares that range is wider. Flat track you already laid across the river stays, and its trains keep running.

No string changes. No changelog item: the 100 m crossing it corrects isn't published yet.

**Not asked for:** none.

## Tests

In `wasm/bridge_tests.rs`, extending `t8272_small_water_is_crossed_flat` (R120), on a pack raster of 25 m cells (`RunMask::pack`):
- **Drawing:** a channel 5 cells wide (125 m) is never crossed flat, from five starts 2.3 m apart. Some of them are flat on master: run this row there first, and stop if none is. A channel 4 cells wide (100 m) is flat from all five. (Not 2.5 m apart: a sample exactly on a bank reads 85.0 against a limit of 85.0.)
- **A cut:** the flat piece over the 4-cell channel is cut by a branch 3 m outside a bank, then on another copy 3 m inside. Both are accepted and nothing is reported.
- **An edit:** a flat piece dragged over the 5-cell channel is refused with `GroundOverWater`, and over the 4-cell one accepted. Master accepts both.
- **Flat track from before:** flat track laid on land, then the 5-cell channel arrives (as the joint row does). The track stays flat, a branch cut into it is accepted, and a planned piece can still be constructed. Expected from reading `new_faults`: if one is refused, stop and report.

In `cost.rs`:
- `water_spans_sampled`: the banks come out within 1 m, from several starts, and a line that starts or ends in water gives exactly 0 or `len`.
- `reading_between_cells_keeps_the_bank_dry_and_the_channel_wet`: the setback is 7.5 m with 25 m cells, 15 with 50, 0 for a mask not read between cells, and a `MaskSet` gives the pack's inside the pack and 0 outside.

No test band moves and no expected result changes. Two comments go stale: "nine cells of 12.5 m" in `water_is_not_crossed_flat_on_the_way_down` and the one about 110.8 m in `an_end_on_track_over_water`. A ramp's place in another test may move by less than one sample, because the bank is exact now: list each with old and new. Anything else that changes: stop and report.

Done: `agent_cargo.py test --full`, `node trainworld/checks/track-rules.mjs`, the typecheck, and one game run in New York: flat track at 40.8428, -73.9300 (drawn 120 m, flat from every start today) becomes a bridge, and at 40.7319, -73.9398 on Newtown Creek (65 m) stays flat. One picture each. Then `edit-work.mjs` typical and big, as `CLAUDE.md` asks of edits: no more work than master beyond the extra readings. No timed run.

## Production files

- `trainworld/sim/src/track/cost.rs#WaterMask#TransformedMask#GeoMask#UnionMask#MaskSet#RunMask#water_spans`
- `trainworld/sim/src/track/params.rs#WATER_READ#WATER_BANK_M`
- `trainworld/sim/src/track/bridge.rs#water` and the new function beside it
- `trainworld/sim/src/track/net/validate.rs#check_edge`
- `trainworld/sim/src/track/wasm/bridge_tests.rs#t8272_small_water_is_crossed_flat`, and the two comments
- `trainworld/docs/track-and-service.md` ("Water, bridges and ramps", first bullet: how the width is counted, and the two samples of slack go)
- `trainworld/wiki/water.md` (the paragraph on the coarse water map: the trimmed metres are added back for the 100 m)

## Deletes

The two `WATER_STEP`s of slack in `check_edge` with their comment, and the docs' "two samples of slack (125 m in all)". No old model is left.

## Builder

60 to 80 minutes, guessed from T-8272's plan. Astra, with an Opus review, which should look at `UnionMask` and `MaskSet` giving the right raster's setback. Stop and ask the track lead if flat track accepted by the drawing is refused by the edit that lays or cuts it: that would mean 2 m isn't enough, and the answer is not a bigger number.

VERDICT: simplest that covers drawing, edits and both cell sizes.
