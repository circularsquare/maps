# T-8745 plan: a gap between zones goes to the zone whose land it is, whatever its size

Planned 2027-01-01 against today's master, working tree read only. Nothing was built. Scripts: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\gaps50\`.
`zone_borders_try.py` there is today's file with this plan's change (`patch.py` makes it, about 30 lines). People are GHSL 2020. Track rules, edit time, controls and saves: don't apply.

## Finding
- OSM's district lines and the plan's (geoBoundaries) disagree, so a strip is in no drawing. `reclaimed` gives a closed gap to the zone with the longest edge, up to 50 km2.
- **Raising the limit would be wrong.** Southwest Samarkand's gap (53.6 km2, 72,534 people) is 99% Pastdargom, a unit of `psd`, but its longest edge is another zone's. The same happens under 50 km2: a 15.3 km2 gap
  with 30,426 people is `kby`'s land and goes to `ckc` today, and 9.1 km2 with 17,719 people is `bdv`'s and goes to `bva`.
- **Isfahan and Formosa are the same fault** (shipped outlines). Isfahan: 140.3 km2, 137,204 people, closed, 95 km2 of it in units of `isf` and 45 of `ssn`, none of `bcs`. Formosa: 89.0 km2, 19,953 people, 52 `cmt` and 37 `foo`.

**Why 50 km2 exists:** T-3428 (11-16) set it for reclaimed coast, land no unit covers. T-6033 (12-29) reused it for holes, where it also keeps out districts the plan leaves unnamed. Lifted with no other rule, it swallows those:
451 km2 near Aligudarz in Iran (0 people) and 132 km2 of Kanimekh in Uzbekistan (385 people), both closed in by zones.

## Model and invariant
**A gap closed in by zones joins the zone whose plan units hold most of it, whatever its size. Land the plan gives to none of the zones touching it joins the longest edge, as today, up to 50 km2.**
- `reclaimed` measures how much of the gap lies in the plan units of each zone touching it. More than 50 km2 in none of them: it stays out. Otherwise the zone with the most takes it, unless the part in none is bigger: then the longest edge decides.
- The whole gap goes to one zone. No new line is drawn, so NUTS lines (Europe) decide but never ship.
- The plan's land comes from `osm_units.row_extents(..., raw=True)`, which `borders` already calls for planned rows: one call now gives both. Nothing is stored.
- `settle` looks as far as the row's plan land reaches, and `borders` reads the neighbors and planned rows that far too (each built row's `bbox`): today a gap running over 9 km past the zone's own box is skipped.
- Unchanged: the 90% closed edge, national borders (`own_side`), land left out on purpose, land of planned rows not in the game, 2.5 km reach on open coast, 500 m to islands, and the 50 km2 limit on detached pieces.
- **Lakes:** one over 50 km2 between zones now joins the zone whose units hold it, as water cells (T-6033 left it out). A lake inside one zone is filled at any size already.
- 59 zones have no plan units (41 in Japan, the hand-built cities). Around them the longest edge and 50 km2 still decide.
- Why nothing simpler: filling in `osm_units.build` (dropping its 10% or 200 km2) happens before the neighbours are known, so every strip where the two sources disagree would be taken from the zone OSM gives it to.

## Steps
1. Put the change in `zone_borders.py` (`reclaimed`, `settle`, `borders`) as in `zone_borders_try.py`.
2. Two tests in `test_zone_borders.py`, in `Settlement`, from `tests.py` in the scratch folder. A 123 km2 gap goes to the zone whose units hold it, to the one holding more of it when two do, and stays out when neither does.
   And a gap 22 km wide is filled when the zone across it is known only through the row's `bbox` (fails without that line).
3. `docs/zones.md` section 2, first sentence of "Land outside every zone": "Land outside every zone, with zones and sea around at least 90% of it, joins the zone whose plan units hold most of it, whatever its size. Land in the units of none
   of the zones around it joins the one along its longest edge, up to 50 km2."
4. **Proof on Samarkand, no world run** (20 s): copy `ro.py`, `prove.py` and the folder `uz-sam` from `scratch/gaps50/` to your scratch folder with `worker_copy.py`, then run `prove.py <the tree's zone_borders.py>`.
   It settles the three outlines batchready drew.
   Expected: `psd` takes 53.6 km2 at 66.853, 39.621 (72,534 people) and 7.6 km2 (23,172); `psd` 5,505 -> 5,560 km2; `sjk` and `urt` within 0.3; overlap 0. Today's code gives only the 7.6.
5. Write `notes/T-8745.md` with the proof's figures and Uzbekistan's count below. **The worldwide count is not the builder's**: it outlasts the session.

## The count: which finished countries need zones built again
- **Who and when:** the orchestrator starts it, detached, on one core. It reads only, and `zone_borders_try.py` has the rule, so it needn't wait for the landing:
  `venv\Scripts\python.exe artifacts\trainworld\scratch\gaps50\count.py C:\Users\anita\projects\maps\artifacts\trainworld\scratch\gaps50\zone_borders_try.py`
  Batch 5's countries (IN PK BD NP BT AF) change at its freeze: after it, delete their files in `scratch/gaps50/count/` and run the command again with those six named.
- For each country it settles the shipped outlines (`data/packs/*.boundary.geojson`) against the plan units on disk,
  40 zones at a time, and lists every closed gap with its people, owner and zone. No drawing, map file or world run.
- **Before** = people in closed gaps today. **After** = people in those the rule still leaves. It also gives the part over 50 km2.
- It prints after every 40 zones and at least every 50 seconds, keeps one file per country and goes on from there after a restart.
- **Time: 2 to 4 hours, a guess** from Uzbekistan (36 zones, 65 s). Tajikistan got past a minute of processor time without finishing in two tries, moving along normally; Sri Lanka took 2 s. Smallest countries first, China (716 zones) last.
- **The list goes in `notes/T-8745.md`** once it has run (`count.py table` prints it): country, people before, people after, zone ids with the people each gains (1,000 or more) and the day each was last built; then the gaps left out over 50 km2 with their place.
- Uzbekistan, done: **150,767 -> 385**. `psd` 95,935, `kby` 34,158, `bdv` 18,055, `gij` 1,589.
- It sees gaps in the borders as shipped. A zone drawn afresh can have others, so it is a list of where to look first.
- It also tests that every row's units are on disk: `row_extents` stops on a missing one. If a shipped row's are missing, stop and report.

## What changes, and when
- **Nothing at landing.** A zone changes only when it is next built in full from map files. Only the zone that takes the gap needs building: nobody loses land.
- **The India batch running now needs nothing.** Its outlines were settled before its first pack, and packs read those files. Only a restart settles again, and then just the zones not yet built. **Land this after batch 5's job ends**, so that can't happen.
- **Batch 6:** run `to_build` again over its zones after landing. By batch 5's lists `psd`, `kby` and `gij` are in it, waiting for the map file; **add `bdv`**. `sjk` isn't needed after all (it gains 0.1 km2).
- **Batch 7:** `isf`. **Batch 8:** `cmt`. Both are listed. Finished countries: the count's list, for world data to schedule.
- **A gap whose owner isn't in the batch waits for it**, where today a neighbor being built could take it. In the Samarkand proof that was 0.2 km2 of slivers.
- **Cost:** reading plan units, 8 to 15 s more for a few zones, and as much for a build outside a run. No download. **A batch of India's size: a few minutes more on about 26.** Batch 5 took 26 minutes to settle its 533 outlines (from its
  files' times). The units of 483 of its rows read in 45 s; the other countries and the neighbors' add to that. Settling itself is no slower: Tajikistan's 11 zones took 5.0 s with the rule and 5.2 s without.
- **Bangladesh's four parked zones (batch 5): neither helps nor hurts.** The rule only touches land in no zone. In `dha`, `cha` and `kis` the rule for detached pieces (Anita's, 12-29) moved whole towns on purpose: Gaffargaon to `gff`,
  Banshgari to `brh`, Rangunia to `rnm`; the gate still looks for them in the old zone. In `com`, India's `ktx`, last built 11-03 and not in the batch, still holds 27 km2 round Chauddagram.

## What the player will see
After the rebuilds, southwest Samarkand, Isfahan's north edge and the strip west of Formosa have people and jobs, in the zone they belong to. Empty districts the plan leaves out stay out. Changelog: none at landing; it goes with each rebuild.

## Production files
- `trainworld/pipeline/zone_borders.py` (`reclaimed`, `settle`, `borders`)
- `trainworld/pipeline/test_zone_borders.py` (two tests)
- `trainworld/docs/zones.md` (section 2, one sentence)
- `trainworld/notes/T-8745.md` (new: the proof; the count is added later)

## Readers
`reclaimed`: `settle` and the tests. `settle`: `borders` and the tests. `borders`: `prepare`, `outline`, `to_build` (so it names the new takers by itself) and `waiting`, which passes `loose=False` and is unchanged. Derived state: none. Deletes: none.

## Done
`venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_zone_borders.py"` passes: on master 28 tests pass, and with the change and the two new ones 30 (run in scratch, 01-01). The Samarkand proof gives step 4's figures.
Estimate: 30 minutes to build and land (Sonnet or Neon), the count apart.

VERDICT: simplest
