# T-8145 plan

**Where this differs from what was asked**
- **Branches, expresses and short runs stay lines of their own.** They share one name and one color. The shipped cities do it that way: London has 171 lines under 32 names, New York 111 under 61. Anita put line variants at P4 (T-5456). Only patterns that are the same service become one.
- **Bengaluru's Pink line stays.** The look note's doubt was from memory. `noritetsu/in_sources.md` (2026-12-18 refresh) says it opened on 2026-11-14.
- **One finding nobody asked about:** the "stops far apart" filter drops real airport links today (KLIA Ekspres, Leonardo Express, Arlanda). "Airport rail links stay" needs a rule for that, so it is in landing 1.
- **Two landings.** One would run over 90 minutes.

**How it was counted.** Read-only scripts ran the real `load_osm` and `build_lines` in memory. No builds, no game, no web.
- Trial: 39 cities. Shipped automatic: 35, Melbourne counted here.
- The totals below come from one run of all rules in an earlier form. The long-distance, no-track, airport and operator rules were then changed and counted one by one, so final totals will differ by a few lines.

| | lines before | after | on a palette color, before | after |
|---|---|---|---|---|
| Trial | 1,195 | 1,102 | 290 | 164 |
| Shipped | 1,637 | 1,498 | 488 | 402 |

## Invariant
A line in a real network is one service that runs. It has one name and one color per name, and it runs on the side its metro's tracks are mapped for.

Nothing simpler works:
- Comparing station keys fails, because opposite platforms often have different names. Of about 540 stops in twins whose keys differ, 496 have another name.
- A limit on length or station count would also take real short lines: Barcelona L11, Sydney T7, Rio JRI-PBI.

No track rule rows are added or removed. This is all pipeline.

## Landing 1: which lines, and their names

**1a. Two patterns of one route are one line when they are the same places.**
- Unused data: where the stops lie. `build_lines` already folds near-equal patterns, but by station key.
- Rule: both ends within 250 m, either way round, and shared stops at least 80% of all stops. The pattern with more stops stays and takes both patterns' trains.
- Better: 65 lines trial (Kyiv 13, Buc 8, Milan 7, San Francisco 7), 77 shipped (Saint Petersburg 33, Melbourne 15).
- It also mends the trains: each twin now runs at half the route's rate (Kyiv 14: 5.0 and 4.25 an hour).
- Worse: the dropped direction's stops are no longer stations, though each has its opposite stop within 250 m. Most of the 188 stations lost in the trial and 163 in the shipped cities are these.
- `build_lines` is shared, so 10 hand-made lines would fold at their next build (Toronto 5, New York 2, Paris 2, London 1).

**1b. Two routes are one when they have the same kind, name (or the name reversed) and ends, and each covers 80% of the other's stops.**
- Done in `cut`, before rates are shared out, so trains aren't doubled.
- Better: 17 trial (Ningbo 6, Rio's Santa Teresa trams, Rome FL6), 50 shipped (Moscow 22, Fukuoka 7). None wrong in the lists I read.

**1c. Names** (routes, trial / shipped)
- A train whose `ref` has a number of 4 or more digits is named by its ends, "A - B": 23 / 12. If an end stop has no name, take the nearest stop that has one (Taipei, 2).
- No ref and no name: `name:en` of the master or a member, else the ends: 3 / 2.
- Every arrow sign (→ ⇆ ↔ and so on) is treated as `=>` is now. A ref with an arrow in it doesn't count, and the name is used: 10 / 1.
- No name got worse. Other names stay as mapped (T-3836), so Rio's metro 1 and light rail 1 still share a name.

**1d. Lines that shouldn't be there**

| Rule | Trial | Shipped | Wrong hits |
|---|---|---|---|
| None of its track is in the extract | bue FCES, mum Metro 11, cic zoo railway | bei Qianmen tram, hij Skyrail, sin JRL, ist Üsküdar-Cevizli | none seen |
| Name says `u/c` or "under construction" | mum 4, whose route is named "Green Line (u/c)" | 0 | none |
| Train, at most 3 stops in the pack, over 120 km of track | mon Adirondack, mun 3 Nightjets, wdc Auto Train, kua ETS, bos Acela, jak Parahyangan | bei Z49 and Z50, osa Hinotori | none; the longest commuter route with so few stops is 84 km, the shortest hit 158 km |
| Light rail or monorail, every stop within 3.3 km of a scheduled airport | dua 2, jak Kalayang, kua Aerotrain, cic ATS, snf Red and Blue, wdc AeroTrain | sao, sha 2, cai, hon 3, mex, sin Skytrain | none; furthest hit 3.1 km, nearest real line 3.6 km (sto 31) |
| Operator or network says museum, zoo or national park | ams 20, bos Lowell trolley, cic Motor Safari | ber BKB | none |

- For the 120 km rule, count track missing from the extract at the average length of the known ways (Adirondack: 100 of 577 ways known).
- Kalayang, ATS, AirTrain and GRU's shuttle also reach the airport's rail station. They go because every stop is inside the airport.

**1e. Airport links stay.**
- Rule: "stops far apart" does not drop a route whose stops are all in the pack and that has an end within 3.3 km of a scheduled airport.
- Better: trial 3 (rom LEX, kua 6, sto 46); shipped 5 (bei Daxing, sha Maglev, ngo μSKY, osa Haruka, mos Aeroexpress). Next nearest is Boston at 4.0 km, still dropped.

**Left out, since they cost more than they give**
- Dropping narrow gauge: takes 7 real Barcelona lines for 3 Budapest forest railways.
- "Tourist" in the operator: takes Shaoxing's 125 km commuter line.
- Counting "mostly outside" over all listed stops: takes Hankyū's Kobe line for one stub.
- Splitting `service` on ";": the 120 km rule already covers it.
- Leaving out what noritetsu's own line list lacks: it misses hundreds of real lines.
- Color from another route with the same ref: 2 routes.
- `railway=construction`: `noritetsu/extract.py` drops that mark on tracks a route uses, so the tags can't tell.

## Landing 2: colors and sides (after landing 1 and T-8141)

**2a. A master without a color takes its members'.** Commonest wins, a tie goes to the longest pattern. Routes: trial 46 (Buc 23, Rome's 8 FL lines, Jakarta C and R, Mumbai H), shipped 13.

**2b. Pure blue is thrown away only in Japan.** `GUESS_BLUE` is why Stockholm 10 and 11, Mumbai 1 and Kuala Lumpur 1 look wrong. It hits 9 trial routes, plus Moscow 3 and Saint Petersburg 2. Kolkata's is itself named "Blue Line"; the repo has no source for the others.

**2c. A line still without a color gets one palette color per name, not per line.** Extra colors within one route: trial 74, shipped 39; none after.

**2d. The side is measured, not typed in.**
- Unused data: each direction is mapped on its own track, and `osm_<id>.json` keeps it in `shapes`. The opposite track lies 2 to 25 m to the left of travel (keeps right) or to the right (keeps left).
- Rule: the majority of the metro's lines; without a metro, light rail and tram, then train. No majority stops the build with "side unknown". `left` in `realauto.json` still wins, and the report shows any disagreement.
- Check: it agrees with every shipped automatic city except Cairo, which is mixed (2 lines right, 1 left; recorded left with no source I found). Cairo stays as it is.

| City | Metro lines measured | Side | Built as |
|---|---|---|---|
| rom | 3 left, 1 right | left | left |
| lis | 4 left | left | left |
| sto | 7 left | left | left |
| bru | 3 right, 1 left | **right** | left |
| mil | 5 right | **right** | left |
| jak | 1 right | right | right |
| man | no metro; trams 9 left | left | left |

One side per save, so Rome's, Lisbon's and Stockholm's trams run on the metro's side, as Madrid's do now.

## Places
- `pipeline/realauto.py`
  - `cut`: 1b, 1d, 1e, each with its own drop reason in the report.
  - `line_name`, `pick_ref`: 1c.
  - New `airports_near`, the one reader of the airport list here. File: `market_zones.OURAIRPORTS_CSV` (market_zones.py:117), in `data/raw`, so build on this machine, not in the cloud.
  - New `running_side`; `build_one` and `report` use it.
- `pipeline/realnet.py`: `build_lines` (both the keep test and the trip assignment).
- `pipeline/realcolour.py`: `osm_colours`, `line_colours`.
- `sim/src/bin/realsave.rs`: one helper for the palette, used at both places.

## Readers
- `line_name`: realauto.py:427, 439; realtracks.py:656 (takes the arrow change unharmed).
- `pick_ref`: realauto.py:427, 439, 465. Line 465 matches `realauto.json` `tph` by ref (only mel FKN and BEG), unaffected.
- `build_lines`: realnet.py:845. `load_osm`: test_realauto_rates.py:26.
- `osm_colours`: realcolour.py:195. `line_colours`: realnet.py:896, 1431. `GUESS_BLUE`: realcolour.py:213.
- `--left`: realauto.py:895, 1079; realsave.rs:87 (stays; hand-made cities use it).
- Palette fallback: realsave.rs:341, 462.
- Line names are also matched by `realauto_keep/{chg,mos,sai}.json` and `realnet_ends.json`. One Moscow keep row holds a train number, in its name, not its ref. 1b can leave a reversed name in a keep list without a line, so the builder prints those rows for Moscow and Saint Petersburg.

## Deletes
- The `--left` option of `realauto.py build`, its parsing and `cmd_build`'s `left` parameter.
- The palette pick by line index, in two places.
- `GUESS_BLUE` for every region but Japan.

## What the player will see
New cities list each service once, with the names and colors the map data has. Zoo railways, shuttles inside airports and unopened lines are gone, and airport expresses appear. Trains keep to their metro's side. Shipped cities change only when rebuilt.

**Not asked for:** 1e, and the measured side shown in the build report.

**Edit time and derived state:** none. Nothing runs in the game, and players' saves don't change.

## Production files
Landing 1 (T-8145):
- `trainworld/pipeline/realauto.py#cut#line_name#pick_ref#airports_near` (last one new)
- `trainworld/pipeline/realnet.py#build_lines`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/pipeline/test_realauto_places.py`
- `trainworld/docs/architecture.md`

Landing 2 is a task of its own; its files are named under "Places" and in its entry.

## Tests and done
- Extend `pipeline/test_realauto_rates.py`: twins with different keys become one line with both trains; a branch and an express stay.
- Extend `pipeline/test_realauto_places.py`: arrow, number and id names; members' color; blue in and out of Japan; the side from two short shapes.
- No track tests added.
- Done, from `trainworld/pipeline`: `python -m unittest test_realauto_places test_realauto_rates`. Then `realauto.py extract` on all 74 cities into a scratch folder, with the drop lists compared to the tables above. **Any dropped route not named here is read before landing.**
- After landing 2: build the 23 cities and look at rom, bru, sto, mum and kua in the game.

## Which cities can ship
- **Now, no change needed:** bus, kao, kun, tas, ham, bar.
- **After landing 1 and a rebuild:** nin, dua, riy, wdc, mon, cic, rio, bue, ben. Small flaws stay: one unnamed station each in riy and wdc, and bue's one light blue, which is the map's.
- **After landing 2 and a rebuild:** mum, kua, jak, sto, rom, lis, bru.
- **Not by this task:** syd. Metro M1 needs a newer Australian extract (ours is from 2 October).
- New cities pass the ship gate, having no older save. Rebuilt shipped cities will be refused by `lost_service`, because routes and stop names go. Each needs its list read, then `--force`.

## For the builder to look up
- Jakarta MRT's side (only one line measured) and Cairo's.
- Whether blue is right for Moscow 3, Saint Petersburg 2, Warsaw M1, Tashkent 2 and Rio 1.
- That Singapore's JRL, Istanbul's Üsküdar-Cevizli tram and Hiroshima's Skyrail don't run. They are in shipped cities, and my evidence is only that the map has no track for them.

## Estimate
- Landing 1: about 85 minutes, Opus (T-8073, same file: 80).
- Landing 2: about 55 minutes, Sonnet (T-8094: 54).
- The rebuild of 23 cities is on top, roughly 25 minutes at T-8135's rate (16 cities in 17).

VERDICT: simplest. If less is wanted, landing 1 alone gets 15 of the 23 cities out.
