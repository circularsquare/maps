# T-3838 plan: a place's landmass is where its main land's people live

Planned 2026-12-23 against master dc75bf738, read-only. Scripts and outputs: `artifacts/trainworld/scratch/plan-world-1223/`
(lands.py/.txt, vote.py, showvote.py, zones14.py, trips.py).

## Where this differs from the task
- **The cause is right.** `market_zones.zone_centres` takes `road` from `F.wf.locate` at the pack's box centre
  (registry `center`): one H3 cell of the world map. Reggio's box centre falls in a cell that is mostly Messina's.
- **The suggested fix (the pack's own land part) would break four zones.** The header's `parts.landmass` is also a one-point
  lookup, at the part's busiest cell (`routes.land_parts`). It disagrees with `road` for 17 zones: right for 13, wrong for 4:
  Ben Gardane in Tunisia (busiest cell on Djerba, so 499,000 mainland people would become islanders), Maheshkhali
  (Bangladesh), Go Cong Dong (Vietnam) and Punta Arenas (Chile, landmass 958: a 3,443-person islet).
- **Naval (Biliran) is already fixed.** The zone is gone from the registry since the Philippines rebuild. The town is in Ormoc's zone
  (`orm`), on its main land part, landmass 22 with Leyte. The task's "still so 12-21" is out of date for it. T-2216.md's
  list of 15 is too: `nva` is gone, `zoa` agrees now, and Virac, Siasi, Go Cong Dong and Ben Gardane are new.

## The simplest model
**Invariant: a place's `road` is the world-map landmass that most of the people on its main land part live on.** The main part is
the one with the most people, as the sim picks it (`intercity.rs part_lands`).

`zone_centres` already has everything needed: each 6 km zone's centre, its sites' people and their land parts. Look each zone up,
count its people, take the biggest landmass. It is stored once, in the zone file, and copied into the row as today. No
rebuild of any pack, no list of exceptions, no sim or app change.

Why nothing simpler: the centre point is today's bug, the header's value breaks four zones, and counting over the whole pack
picks the wrong island for Flores Timur and Muna, whose people are split over several.

## What changes (13 zones)
Checked on 1,570 zones, every one whose centre has two landmasses within 180 km. The other 3,355 have one landmass around them.
Trips are a day, from today's rows.

| Zone | Landmass now -> after | What a player there would notice |
|---|---|---|
| Reggio Calabria (`rgg`) | 19 Sicily -> 0 mainland | Cosenza, Taranto, Lecce get cars (16,500 longer trips, 3,200 commutes). Messina, Catania, Siracusa lose them (22,200 and 15,000): only the player's line or ferry crosses |
| Isle of Wight (`iso`) | 0 -> 163 its own | No car to the mainland: 9,800 longer trips (London 3,300) and 16,300 commutes (Portsmouth 14,300) wait for a line or ferry |
| Virac (`lay`, Philippines) | 85 Catanduanes -> 4 Luzon | Its main land, on Luzon, gets cars to Iriga, Naga, Legazpi (7,400 and 22,100) |
| Qeshm (`qes`, Iran) | 156 -> 0 | Its mainland part gets cars to Bandar Abbas (7,600 and 8,800) |
| Breves (`brs`, Brazil) | 71 Marajo -> 1 | Cars to Macapa and Abaetetuba (6,500 and 3,000) |
| Kota Baru (`ktr`, Indonesia) | 134 Pulau Laut -> 9 Borneo | Cars to Banjar, Balikpapan (5,900 and 3,300) |
| Lääne-Eesti (`lst`, Estonia) | 394 Saaremaa -> 0 | Cars to Tallinn's and Tartu's zones, Riga (4,400 and 1,600) |
| Kota Tarakan (`ktt`, Indonesia) | 88 -> 9 Borneo | Cars to Semporna and Kutai Timur (400 and 2,300) |
| Hawaii County (`hwa`) | 120 Maui -> 103 Big Island | No car between Maui and the Big Island inside the zone |
| Flores Timur (`flo`), Maluku Barat Daya (`mlb`), Halmahera Selatan (`hlm`), Siasi (`sjt`) | to the main island's own | The same inside the zone; no other zone shares their landmass |

The same inside-the-zone fault goes for the other split zones. Today the main part and the island that wrongly gave its number count
as one land, so Saaremaa drives to Estonia's coast inside `lst`, and Tarakan to Borneo inside `ktt`. After, that island is its own.

**None of the 13 becomes wrong, and no zone that is right today changes.** Two are judged on a thinner count, because map cells
span the water: Isle of Wight 65% (91,600 against 48,800), Siasi 59%. Both come out right.

## Readers of `road` (one owner: `market_zones.zone_centres`)
- `pipeline/market_zones.py:641` sets it, `:657-670` writes it to the zone file, `:940` prints it. `country_parts.py:30`
  calls `zone_centres` but never reads `road`.
- `sim/src/demand/intercity/build.rs:363, 409, 418, 902` and `intercity.rs:586`: zone file into the place and the row. `:409` refuses a file and row
  that disagree, so both must come from one market step (`market_zones.py <ids>` writes both).
- `sim/src/demand/intercity.rs:982` (a car goes), `intercity/market.rs:59, 68, 118, 273, 279` (zone and station lands, `apart`, outings).
- `pipeline/market_drives.py:665` `targets_of`: which pairs get a routed drive.
- `app/src/game/marketRule.ts:392, 417`: the page's copy of the rule, from the row.
- Not readers: `parts.landmass` in the zone file (`intercity.rs part_lands` compares the other parts with the main one; it stays as it is and agrees
  with the new `road` for all 13), `routes.py:461`, `border_fit.py:320` and `gtmdview_plan.py:170` (country only), `longhaul_fit.py` (field cells).

## Places that change
- `pipeline/market_zones.py`: a new small function `main_land` (field, zone centres, zone people, zone parts, parts table -> landmass), called by
  `zone_centres` for `road`. The country still comes from `locate` at the centre with the pack's own country over it (T-779): keep
  that line for the country alone. Where a pack has no parts table, every zone counts (one pack today, Al-Balyana, `all`, inland Egypt: no change).
- Pick the main part by **people**, the first on a tie, as `part_lands` does. Part 0 is sorted by people plus jobs and is another part
  for Muna (`mxx`), which must not change.
- `docs/regional.md` 5.1: the sentence "the pack's most populous part is its place's landmass" gains "the landmass most of that part's people
  live on". `docs/demand-worldwide.md` "Local trips between land parts" says it the same way: same words.

## Deletes
- The centre-point landmass (the second value of `locate` in `zone_centres`). Nothing else is replaced.

## Getting it into the game
- **What must run**: `market_zones.py iso hwa flo ktr mlb rgg lst lay sjt qes hlm brs ktt`, then the routed drives and the corridor file. No
  pack build and no commute solve.
- **It can't ride inside a queued job.** The three t5548 jobs give their market step only their own countries' zones, and none of the 13 is in those
  countries. It can go **just in front of one**: every t5548 job then routes the drives of all moved places, makes the
  corridor file and freezes. `t5548-casia` started at 23:10 on 12-23 while this was written, so aim for the last one still waiting: one small job
  added with `rebuildq.py add <file> --before t5548-rest`, 2 cores, `writes` packs and registry, default packs lock and backup, with
  the 13 ids. The orchestrator adds it after this lands (`pause` first if the queue would reach that job sooner).
- **Time**: zone files about 2 minutes (90 took 139 s on 12-21), its own settle and freeze about 5-10. If the demand code has changed since the last market step, every
  row is worked out again (all four runs on 12-23 did), perhaps 10-20 minutes more. Drives: about 4 minutes inside the t5548 job behind it (101 places
  took 3.5 on 12-21).
- **The small job's own freeze must not be published**: its new pairs have no routed drive until the job behind it ends.
- Like the t5548 jobs it syncs registry.json and market-rows.json to master, so it needs the same go-ahead from the main orchestrator.
- If the t5548 jobs have already run: a job of its own, with `world_run.py step market_drives build` and `step @corridors` after it, about 20-30 minutes in all.

## What the player will see
Trips between Reggio Calabria and the rest of mainland Italy can go by car, so a railway there competes with driving, and Reggio to Sicily
can't be driven. The Isle of Wight has no car to the mainland: its trips show as "Not traveling" until a line or ferry carries them. Ten
other coastal zones get the same correction (table above).

## Not asked for
Nothing new on screen. The other 11 zones are the same fault as her two, by the rule she approved (T-2216). For the orchestrator to tell her: Reggio -
Messina loses its car, as the Strait has no bridge and car ferries don't count.

## Edit time
None: offline data, no sim or app code.

## Derived state
None new. `road` is written by the market step into file and row together, as now.

## Production files
- `trainworld/pipeline/market_zones.py`
- `trainworld/pipeline/test_market_lands.py` (new)
- `trainworld/docs/regional.md`
- `trainworld/docs/demand-worldwide.md`

## Tests and done
`test_market_lands.py`, on a small made-up field (copy `tiny_field` in `test_country_parts.py`), shows:
1. the box centre on one landmass and the main part's people on another: the people's (Reggio);
2. the main part's biggest zone on a small island, more people in all on the mainland: the mainland (Ben Gardane);
3. another part with a different landmass doesn't vote, even when it holds the centre (Virac);
4. the main part is the one with most people when part 0 has more people plus jobs (Muna).

Done command, both allowed for workers:
`venv/Scripts/python.exe -m unittest trainworld/pipeline/test_market_lands.py trainworld/pipeline/test_country_parts.py trainworld/pipeline/test_market_tourism.py`
and `node trainworld/checks/gates.mjs --change fix`. On master today the two old files pass (7 tests).

**After the job** (the orchestrator, before calling it done): `road` differs from the last freeze for exactly the 13 ids, in the zone files and the rows
alike; the other columns of those rows are unchanged but for constants changed since (name any); drives log "0 unrouted". Then one look on 8800: the
trip explorer on Cosenza - Reggio offers a car, Isle of Wight - London has none.

## Goals
None made less true; it adds no refusal. No track rule rows.

## Estimate
20 minutes, one builder (Sonnet; tooling median is 6 minutes, app logic 13). The queue job needs no agent.

VERDICT: simplest
