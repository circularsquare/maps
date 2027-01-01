# T-8642 plan: four sights stand in the wrong place, and Goat Island needs nothing

Planner, 2027-01-01, read only. Scripts and answers: `artifacts/trainworld/scratch/t8642/` (`cands3.json` all candidates, `list85.txt` the islands, `requests.log`).

## Settled by world data, 01-01 (this section wins)
1. The finding holds: on the raster the game reads (`walk_row`, `walk_x`), Goat Island and Cave of the Winds stand on land with 5,721 of Buffalo's 5,734 cells, Belle Isle with 15,780 of Detroit's 15,912, Alcatraz on none (scratch `verify2.py`). Nothing for the sim.
2. `SPOTS` with the four points, as planned. Two come from a pack cell and one from memory, so the builder looks all four up first: the named place in an OpenStreetMap extract already on disk, else one small Overpass request each, 10 s apart, `UA` from netget.py, stopping at a refusal. A point that can't be confirmed is left out of `SPOTS` and named in the report.
3. Guaira Falls and Shiv Smarak go into `LEFT_OUT`, each once a source read by the builder says so (drowned in 1982; not built). Otherwise they stay and are named.
4. Shipwrecks (Q852190 with subclasses) over 600 m from every home and job (`aosm.nearest`) are left out: nobody visits them but divers, and landing 2 would make each an island waiting for a ferry. One with a visitor figure stays. Ships in a museum stand near people and stay. Counted on the captured data, with the names of all that leave; if a name is a place people do visit, stop and report.
5. Six sights with a probable road (3,811 visits a day) stay reached by transit. No follow-up.
6. Starts once T-8634 is on master, as both edit `attractions_json.py`.

7. From the plan check, all taken. (a) The shipwreck class and its subclasses come from one more named query in `fetch_gone` through `ask_kept`, so the saved Wikidata answer isn't fetched again; the builder asks it live once into its scratch. (b) The wreck rule sits in `build`, where closed places leave, with a unit test: a wreck over 600 m out leaves, one within 600 m stays, one with a visitor figure stays, a subclass counts as a wreck. (c) Lookups and the count on the captured data run from scripts in the builder's scratch folder; nothing is written to `trainworld/data`. (d) The report line for lakes reads `classes` and `kinds`, and famous nature's rows too, so Qiandao Lake can't slip past it.

8. World data, 01-01: the sim takes sights up to 3 km from the nearest homes or jobs (`ATTRACTION_REACH_M`, was 2 km; T-8614's second landing), and the list follows. `aosm.REACH_M` (3,000 m) says which sights are listed or stand too far out at sea, sandbars included; `aosm.AROUND_M` (2,000 m) counts the people and jobs around a place and weighs famous nature's hotel towns, which were fitted with it. The wreck rule keeps its 600 m.

## Say first
- **The task's premise is out of date. Goat Island and Belle Isle are not cut off once landing 2 of T-8614 gives each sight to one zone.** Their own zones, Buffalo and Detroit,
  have the bridges in the walking raster, and the land there holds cells of the main land part. They looked cut off only from the Canadian neighbors' packs (St. Catharines, Windsor), which were built without US roads.
  "Goat Island" is two rows in the list: Niagara Falls (6,881 visits a day) and Cave of the Winds (1,244). No sim change is needed for them.
- **What is left is mostly sights whose point is out in the water**, the largest being Jinji Lake (11,204) and Qiandao Lake (8,488). A bridge fact would not put them where visitors go. A corrected point does.
- **This differs from the task**: a hand table of four corrected points in world data, no fact per sight, no new column, nothing for the sim. Six small sights that probably do have a road stay as islands (below).
- **The lookup is not finished.** The Overpass server refused the 10th request (429, 02:43), so it was stopped as the brief says: 9 answers, 10 requests. One more sight was read from an India extract on disk.

## The rule
A sight's row holds the place its visitors go to. Exceptions: two rows that may be no sight at all (last point under "For the main orchestrator").
Nothing simpler works: leaving the points alone keeps 25,122 visits a day at spots in open water, or 22 km from the tomb they are for.

## What was counted
Today's list (50,378 sights) on the 12-31 freeze, with the script that follows landing 2's `islands.rs`, each sight in its own zone by boundary.

| The 119 sights with no land link | Sights | Visits a day |
|---|---|---|
| On the main land in their own zone (Niagara Falls, Belle Isle Park, Otsuka Museum, Cave of the Winds, Wilhelmstein and 9 more) | 14 | 19,091 |
| Land with homes or jobs of its own, off the main land part (Statue of Liberty, Kolaba Fort, Loch Leven Castle and 17 more): keeps that part, as now | 20 | 28,016 |
| Islands after landing 2 | 85 | 118,015 |

Of the 85, 41 are wrecks (36,868 a day). Most of the others are forts and islands reached by boat. By name:

| Sight | Road to homes or jobs? | How sure |
|---|---|---|
| Alcatraz | No. Its service ways end on the island | looked up |
| Elephanta | No | looked up |
| Goat Island (two rows) | Yes, main land in its own zone | read from Buffalo's pack |
| Belle Isle | Yes, main land in its own zone | read from Detroit's pack |
| Jinji Lake | The point is in the lake. Only a road tunnel passes under it, 550 m away | looked up |
| Statue of Liberty | No. Its own island's land part stays | looked up, and see below |
| Mont-Saint-Michel | The abbey is not in the list. Only the Fontaine Saint-Aubert is (391 a day), an island in the raster; the real causeway is there | not looked up |
| Qiandao Lake, Nagore Dargah, Heracleion, Guaira Falls, Bathu Temples | No road or land within 500 m of the point | looked up (Bathu: extract on disk) |

**Why not draw in every way a car may use.** For the Statue of Liberty that answers yes: the point is nearest Ellis Island, whose service bridge to New Jersey is private. For Jinji Lake it answers yes through a tunnel. Each yes needs a person to read it, so the method is a hand list with more steps.

**Probably have a road or causeway, from general knowledge, not looked up:** Al-Alam Kendari Mosque 1,295, Al Khor Islands 788, El Canuelo 541, Potouling site (Guangzhou) 482, Fontaine Saint-Aubert 391, Castello alfonsino 314: 3,811 visits a day in the whole world,
0.007% of all visits. They stay reached by the player's transit. A fact for them would have to pass through the page's lists, the worker messages and the sim's opening call, which is too much for six sights.

## The change
`SPOTS` in `attractions_json.py`, beside `LEFT_OUT`: Wikidata id to (longitude, latitude, reason), read in `places_of` where a place first gets its point, so that people nearby, merging with neighbors and famous nature all use the corrected one.

| Id | Sight | Visits a day | Point now | New point (lon, lat) | From |
|---|---|---|---|---|---|
| Q4921017 | Jinji Lake, Suzhou | 11,204 | middle of the lake, 969 m from anyone | 120.6850, 31.3061, its southwest shore | a pack cell |
| Q2470528 | Qiandao Lake | 8,488 | open water, 1,097 m from anyone | 119.0333, 29.6020, the lake town | a pack cell, main land, 104,912 people and jobs within 2 km |
| Q3595346 | Nagore Dargah | 3,940 | in the sea | 79.8492, 10.8199, the town's edge at the same latitude | a pack cell; the shrine may be some 100s of m west |
| Q12603151 | Suro Tomb | 1,490 | in the sea off Busan | 128.8783, 35.2353, in Gimhae | memory; 86 m from a cell, and the list's Gimhae Folk Museum is within 400 m |

The builder looks each up on a map page before writing it, and moves it to the real gate if that is clearer.
Order: after T-8634 lands (same file), before the list is remade. Qiandao Lake is also in famous nature, which then uses the corrected point if it keeps the visits at the lake.

**So that the table can't go stale unseen:** `report` gets one line naming lakes and reservoirs of 1,000 or more visits a day that stand over 600 m from every home and job (`aosm.nearest`, which looks about 2.2 km out) and are not in `SPOTS`. Today it would name Jinji, Qiandao and Jingpo Lake (fine, on land).
For every other kind, run `classify.py` once on the remade list (needs `t8614/count.py` first, about 2 minutes with 3 cores), and read the new islands over 1,000 a day. That is a one-off, not a check.

## For the main orchestrator
- **The sim reads nothing new.** `islands::parts` stays without a list, and the sentence in T-8614's plan that promises a fact per attraction can go.
- **Found on the way, two sights beside people's homes become islands in landing 2:** Moinat ghat (Dhaka, 84 m from a cell, 574 a day) and Vadhvana Wetlands (Vadodara, 111 m, 343). `same_place` in `islands.rs` keeps the cell's part within 600 m only when that cell is off the main land.
  Dropping that condition is simpler and changes only these two of today's 85 (the next nearest is 614 m). Reasoned from the script's figures, not run in the sim.
- If a fact per sight is ever wanted: a top-level `"driven": [ids]` beside `"rows"` in attractions.json breaks no reader, since `attractions.ts` and `pack.rs` read only `rows`. The sim would leave those sights out of `asked`, so they keep their nearest cell's part.
- Possibly for `LEFT_OUT`, from general knowledge, not looked up: Guaira Falls (4,071 a day, drowned by the Itaipu dam in 1982) and Shiv Smarak off Mumbai (3,145, a statue not built yet).

## Readers of what changes
`SPOTS` has one reader, `places_of`, which both lists go through (`build`, `nature_places`). The row format is unchanged, so `app/src/game/attractions.ts`, `sim/src/demand/pack.rs` `parse_attractions`, `pipeline/longtrip_fit.py` and `checks/lib.mjs` are untouched. `pop25.json` is keyed by position, so the four are counted again by themselves.

## What the player will see
After the next list: Jinji Lake's and Qiandao Lake's marks stand on the shore, Nagore Dargah's in its town and Suro Tomb's in Gimhae. People walk, drive and ride to them. Goat Island and Belle Isle have drivers from landing 2 on, Alcatraz none.
No new strings. Changelog: none of its own; the list's remake has its item.

Not asked for: none. Deletes: none, nothing is replaced. Edit time: nothing. Derived state: none. Track rule rows: none. Goals: none less true (Demand 3, attractions count as places people travel to, gets a little truer).

## Production files
- `trainworld/pipeline/attractions_json.py#SPOTS#LEFT_OUT#places_of#fetch_gone#build#report` (`SPOTS` new)
- `trainworld/pipeline/test_attractions.py`
- `trainworld/docs/data-register.md` ("Which places are attractions": one sentence)

## Done when
0. The wreck test of "Settled" point 7 passes, and the report names every sight that leaves on the captured data.
1. A test in `test_attractions.py` shows that a place in `SPOTS` gets the corrected point from `places_of` and another place keeps its own.
2. `venv/Scripts/python.exe trainworld/pipeline/test_attractions.py` passes; its result on master is to be taken by the builder first.
3. After the data run (T-7201 and T-8634, its own yes), the four rows stand within 600 m of a pack cell, and Alcatraz and Elephanta have not moved.

Estimate (a guess from the size, no finished task was timed): 20-30 minutes, builder Sonnet. It can also be folded into T-8634's data step.

VERDICT: simplest
