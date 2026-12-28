# T-8145 plan

**Checked 12-28 (notes/T-8145-check2.md, simplest, pass with fixes), all accepted and part of the plan:**
- 1b, two routes that both have no route_master: make one with an id that can't collide, name, ref and colour tags copied onto it, and put both routes' `shapes` under
  its `m<id>` key. Two masters: the dropped one goes out of `el`. The kept name is the form the three turned keep-list rows expect.
- `UNOPENED` keeps "out of service|disused|abandoned" beside `u/c`; `line_name` keeps its two-argument form for realtracks.py.
- **1e waits for Anita's yes** (ask a-2026-12-28-26). Without it by the time of the build, leave 1e out; it goes in later on its own.
- The counting scripts are in artifacts/trainworld/scratch/t8145/ (line1125.sh is the body, line1171.sh the final recount over it).

**Where this differs from what was asked**
- **Branches, expresses and short runs stay lines of their own**, with one name and one color. The shipped cities do it that way: London has 171 lines under 32 names, New York 111 under 61. Anita put line variants at P4 (T-5456). Only patterns that are the same service become one.
- **Bengaluru's Pink line stays.** `noritetsu/in_sources.md` says it opened on 2026-11-14.
- **1e is unasked and players will see it**, so it needs Anita's yes. Today's "stops far apart" filter drops real airport links (KLIA Ekspres, Leonardo Express, Arlanda). It can be left out without touching the rest.
- **Two landings.** One would run over 90 minutes. Landing 2 is T-8146.

**How it was counted.** Read-only scripts ran the real `load_osm` and a patched copy of `build_lines` in memory, on every city. No builds, no game, no web.
- Trial: 39 cities. Shipped automatic: 35, Melbourne counted here.
- Totals are for all rules below, 2a and 2b included. They are before the keep lists and before lines that can't turn back are left out.

| | lines before | after | on a palette color, before | after |
|---|---|---|---|---|
| Trial | 1,195 | 1,098 | 290 | 161 |
| Shipped | 1,637 | 1,494 | 488 | 405 |

**Script.** I can't write files, so it sits in this agent's transcript: `C:/Users/anita/.claude/projects/C--Users-anita-projects-maps/a0a286b0-606b-4b2c-9471-0eb71b02477d/subagents/agent-ac90955833c740749.jsonl`. The body is the command on line 1125. The later command described as "Final recount with today's trip assignment kept" loads it, makes the last changes and runs all 74 cities in about 4 minutes. It needs `venv/Scripts/python.exe` (for `unidecode`).

## Invariant
A line in a real network is one service that runs. It has one name and one color per name, and it runs on the side its metro's tracks are mapped for.

Nothing simpler works:
- Comparing station keys fails, because opposite platforms often have different names (496 of about 540 differing stops).
- A limit on length or station count would also take real short lines: Barcelona L11, Sydney T7, Rio JRI-PBI.

No track rule rows are added or removed. This is all pipeline.

## Landing 1: which lines, and their names

**1a. Two patterns of one route are one line when they are the same places.**
- **Near:** two stops match when they have the same key or lie within 250 m.
- **Fold:** today's test stays. A pattern also folds when both ends are near, either way round, and the shared stops are at least 80% of all stops. Shared = stops of one with a near stop in the other, the smaller of the two counts. All stops = both lengths minus shared.
- **Which stays:** the pattern with more stops takes the kept one's place; at equal length the kept one stays. The visiting order and `weight` don't change. (Counting near twins in `weight` gave Munich's S20 a second line.)
- **Trips:** `assign` keeps its form, but its share of common stops is counted by nearness too. No folded pattern loses its trips. Only Buenos Aires has lost trips, 55, against 66 today.
- **Better:** about 65 lines trial (Kyiv 12, Buc 8, Milan 7, San Francisco 7), about 79 shipped (Saint Petersburg 33, Melbourne 16). Each twin runs at about half the route's rate today (Kyiv 14: 5.0 and 4.25 an hour).
- **Worse:** the other direction's stops are no longer stations. With the dropped lines' own, 203 stations go in the trial cities and 169 in the shipped ones.

Folds in the ten cities asked for:

| City | Folded | A line of its own to a rider? |
|---|---|---|
| Osaka | Maizuru, Kinosaki, Eizan E, New Tram P | no |
| Moscow | trams 11, 12, 43 | no |
| Berlin | trams 1, 37, 60, 93, 98, M13; RE3, RE5 | no; RE3's directions differ by 4 of 19 stops |
| Kuala Lumpur | KLIA Transit (7), Aerotrain | no |
| Rome | trams 3, 5, 8, 14 | no |
| Mumbai | U to Nerul, U to Belapur | no |
| New York | NLR twice | hand-made, see below |
| Paris | A, V | hand-made |
| London | SWR (Waterloo - Woking), in the built network only | hand-made |
| Seoul | none (checked on the built network; its source file isn't here) | hand-made |

- **Ends:** the furthest apart in any fold were 233 m, the opposite stops of one terminus (Berlin 93; Prague 20 and 92 at 223 m). No branch, express or short run folded in the list I read. It has every fold in the six automatic cities above; elsewhere, those with an unmatched stop or ends over 150 m apart.
- **Circles:** two loops fold both directions into one line, Kyiv's city ring (E) and Shanghai's T2. The game runs a loop both ways, so that is right.

**Hand-made cities keep today's rule.** The distance is a new source setting that only `auto_city` gives; without it, only equal keys match.
- With no distance, New York, London, Paris and Sendai came out line for line as today. Toronto's, Seoul's and Tokyo's sources don't load here.
- The ten lines that would have folded: Toronto 501, 504, 506, 509, 512; New York NLR twice; Paris A and V; London SWR.
- Toronto 512 has a row in `realnet_ends.json` ending at "St. Clair", so a fold could make `end_lines` stop the build. The other nine have none.

**1b. Two routes are one when they have the same kind, the same name (or it reversed), near ends, and each covers 80% of the other's stops.**
- It is the last step of `cut`, on the finished elements. Names and stop order are then settled, and `SUBURBAN_INTERVAL` is already written into the tags, so a joined pair keeps it.
- The joined route needs one key everywhere: its master's members, and its `shapes`, which `cmd_geom` reads by route key. Both routes' shapes go under the kept key.
- **Better:** 17 trial (Ningbo 6, Rio's Santa Teresa trams, Rome FL6), 50 shipped (Moscow 22, Fukuoka 7). It also ends doubled trains: Kazanskiy vokzal - Bykovo goes from two lines at 6.75 an hour to one.
- **Keep lists:** three rows name the reversed form and would find no line. Turn them round: Moscow "Serpukhov - Tsaritsyno" and "Sharapova Okhota - Tsaritsyno", Saint Petersburg "Pupyshevo - Ladozhskiy vokzal".

**1c. Names** (routes, trial / shipped)
- A train whose `ref` has a number of 4 or more digits is named by its ends, "A - B": 23 / 12. An end without a name takes the nearest named stop.
- No ref and no name: `name:en` of the master or a member, else the ends: 3 / 2.
- Every arrow sign is treated as `=>` is now. A ref with an arrow doesn't count, and the name is used: 10 / 1.
- Other names stay as mapped (T-3836), so Rio's metro 1 and light rail 1 still share a name.

**1d. Lines that shouldn't be there** (judged per route, over all its relations)

| Rule | Trial | Shipped | Wrong hits |
|---|---|---|---|
| It lists track, and none of it is in the extract | bue FCES, mum Metro 11, cic zoo railway | hij Skyrail, sin JRL, ist Üsküdar-Cevizli | none seen |
| Its name matches `UNOPENED`, with `\bu/c\b` added | mum 4 ("Green Line (u/c)") | 0 | none |
| Train, at most 3 stops in the pack, and over 150 km of track or under half its track in the extract | mon Adirondack, mun 3 Nightjets, wdc Auto Train, kua ETS, bos Acela, jak Parahyangan | bei Z49 and Z50, osa Hinotori | none; longest one kept 136 km (Milan RE13), shortest dropped by length 168 km |
| Light rail or monorail, every stop within 3.3 km of an airport | dua (both movers), jak Kalayang, kua Aerotrain, cic ATS, snf Red and Blue, wdc AeroTrain | sao, sha 2, cai, hon 3, mex, sin Skytrain | none; see below |
| Operator or network says museum, zoo or national park | ams 20, bos Lowell trolley, cic Motor Safari | ber BKB | none |

- **Routes with no track members stay.** The check was right: Xi'an's metro 3, 4, 6, 10 and 14 are mapped that way.
- **Track is counted once per way**, so out-and-back relations don't count double. Missing track is no longer estimated.
- **Beijing's Qianmen tram** also has no track in the extract. One count hit it and the final one didn't, so the builder looks.
- **Airport** means large or medium, scheduled service and an IATA code, as in market_zones.py:137. The furthest hit is 3.1 km (Hong Kong's SkyPier). The nearest kept are Stockholm 31 at 3.6 (Bromma), Oakland's connector and Singapore's Sengkang line at 4.2. The margin is thin; the drop list in the report is the guard for new cities.

**1e. Airport links stay** (waits for Anita's yes).
- "Stops far apart" doesn't drop a route whose stops are all in the pack and that has an end within 3.3 km of an airport.
- **Better:** trial 3 (rom LEX, kua 6, sto 46); shipped 5 (bei Daxing, sha Maglev, ngo μSKY, osa Haruka, mos Aeroexpress).
- **In-town airports:** Jakarta's Whoosh (2.5 km from Halim) and Fukuoka's Sonic (2.9 km) stay out, as they have stops outside the pack. Boston's trains end 4.0 km or more away.

**Left out, since they cost more than they give**
- Dropping narrow gauge: takes 7 real Barcelona lines for 3 Budapest forest railways.
- "Tourist" in the operator: takes Shaoxing's 125 km commuter line.
- "Mostly outside" over all listed stops: takes Hankyū's Kobe line for one stub.
- Leaving out what noritetsu's list lacks: it misses many real lines.
- `railway=construction`: `noritetsu/extract.py` drops that mark on track a route uses.

## Landing 2 (T-8146): colors and sides, after landing 1 and T-8141

**2a. A master without a color takes its members'.** Commonest wins, a tie goes to the longest pattern. Routes: trial 46 (Buc 23, Rome's 8 FL lines, Jakarta C and R, Mumbai H), shipped 13.

**2b. Pure blue is thrown away only where the region is Japan.** Read `cfg.get("region", "jp")` before the adapters branch, not inside `osm`. Hand-made cities have no region, so they keep today's rule. Changes 9 trial routes (Stockholm 10 and 11, Mumbai 1, Kuala Lumpur 1 among them), Moscow 3 and Saint Petersburg 2.

**2c. A line still without a color gets one palette color per name, not per line.** Extra colors under one name today: trial 80, shipped 71; none after.

**2d. The side is measured, not typed in.**
- Each direction is mapped on its own track, and `osm_<id>.json` keeps it in `shapes`. The opposite track lies 2 to 25 m to the left of travel (keeps right) or to the right (keeps left).
- **Turn each shape to its stop order first.** `chain` doesn't do that; my measurement did. Only 34 of 4,844 shapes were backwards, so that isn't why some lines disagree.
- **Rule:** the majority of the metro's lines; without a metro, light rail and tram, then train. No majority stops the build with "side unknown". `left` in `realauto.json` still wins, and the report shows any disagreement.
- **Single or centerline track gives no vote.** That never decided a city: all 74 had a clear majority. Melbourne and Manchester have no metro; their trams vote 23 to 0 and 9 to 0.
- It agrees with every shipped automatic city except Cairo (2 right, 1 left; recorded left with no source I found), which stays as it is.

| City | Metro lines measured | Side | Built as |
|---|---|---|---|
| rom | 3 left, 1 right (C) | left | left |
| lis | 4 left | left | left |
| sto | 7 left | left | left |
| bru | 3 right, 1 left (6) | **right** | left |
| mil | 5 right | **right** | left |
| jak | 1 right, no left votes | right | right |

The check says Jakarta's MRT keeps left, without a source. The map says right; look it up.

## Places
- `pipeline/realauto.py`: `cut` (1b, 1d, 1e, each with its own drop reason); `line_name`, `pick_ref` (1c); `UNOPENED` (one regex); new `airports_near`, reading `market_zones.OURAIRPORTS_CSV` in `data/raw`, so this machine only. Landing 2: new `running_side`, `build_one`, `cmd_build`, `report`.
- `pipeline/realnet.py`: `build_lines`, `auto_city`.
- `pipeline/realcolour.py`: `osm_colours`, `line_colours`.
- `sim/src/bin/realsave.rs`: one helper for the palette, used at both places.

## Readers
- `line_name`: realauto.py:427, 439; realtracks.py:656. `pick_ref`: realauto.py:427, 439, 465.
- `UNOPENED`: realauto.py:668 (stop names; `u/c` is right there too).
- `build_lines`: realnet.py:845. `load_osm`: test_realauto_rates.py:26. `shapes`: realnet.py:1142.
- `osm_colours`: realcolour.py:195. `line_colours`: realnet.py:896, 1431. `GUESS_BLUE`: realcolour.py:213.
- `--left`: realauto.py:895, 1079; realsave.rs:87 (stays; hand-made cities use it). Palette: realsave.rs:341, 462.
- Line names: `realauto_keep/{chg,mos,sai}.json`, `realnet_ends.json`.

## Deletes
- Landing 2: the `--left` option of `realauto.py build`, its parsing and `cmd_build`'s `left` parameter. A trial city that needs a side by hand gets a `realauto.json` entry without `ship`.
- Landing 2: the palette pick by line index, in two places; `GUESS_BLUE` for every region but Japan.

## What the player will see
New cities list each service once, with the names and colors the map data has. Zoo railways, shuttles inside airports and unopened lines are gone. Trains keep to their metro's side. Shipped cities change only when rebuilt.

**Not asked for:** 1e (airport expresses appear), and the measured side in the build report.

**Edit time and derived state:** none. Nothing runs in the game, and players' saves don't change.

## Production files
- `trainworld/pipeline/realauto.py#cut`
- `trainworld/pipeline/realauto.py#line_name`
- `trainworld/pipeline/realauto.py#pick_ref`
- `trainworld/pipeline/realauto.py#airports_near`
- `trainworld/pipeline/realnet.py#build_lines`
- `trainworld/pipeline/realnet.py#auto_city`
- `trainworld/pipeline/realauto_keep/mos.json#*`
- `trainworld/pipeline/realauto_keep/sai.json#*`
- `trainworld/pipeline/test_realauto_rates.py#*`
- `trainworld/pipeline/test_realauto_places.py#*`
- `trainworld/docs/architecture.md#*`


## Tests and done
- `test_realauto_rates.py`: twins with different keys become one line with both trains, and the longer stays; a branch and an express stay; without the distance nothing changes; a joined suburban pair runs every half hour.
- `test_realauto_places.py`: arrow, number and id names; a route without track members stays. Landing 2 adds members' color, blue in and out of Japan, and the side from two short shapes, one of them backwards.
- No track tests added.
- Worker, from the repo root: `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_realauto_*.py"`.
- Orchestrator, since workers may not run it: `realauto.py extract` on all 74 cities with `REALNET_OUT` set to a scratch folder, and the drop lists compared to the tables above. **Any dropped route not named here is read before landing.**
- After landing 2: build the 23 cities and look at rom, bru, sto, mum and kua in the game.

## Which cities can ship
- **Now, no change needed:** bus, kao, kun, tas, ham, bar.
- **After landing 1 and a rebuild:** nin, dua, riy, wdc, mon, cic, rio, bue, ben. Small flaws stay: one unnamed station each in riy and wdc, and bue's one light blue, which is the map's.
- **After landing 2 and a rebuild:** mum, kua, jak, sto, rom, lis, bru.
- **Not by this task:** syd. Metro M1 needs a newer Australian extract (ours is from 2 October).
- New cities pass the ship gate, having no older save. Rebuilt shipped cities that lose routes or stop names are refused by `lost_service`; each needs its list read, then `--force`.

## For the builder to look up
- Jakarta MRT's side, and Cairo's.
- Whether blue is right for Moscow 3, Saint Petersburg 2, Warsaw M1, Tashkent 2 and Rio 1.
- That Singapore's JRL, Istanbul's Üsküdar-Cevizli tram and Hiroshima's Skyrail don't run. They are in shipped extracts, and my evidence is only that the map has no track for them.

## Estimate
- Landing 1: about 85 minutes, Opus (T-8073, same file: 80).
- Landing 2: about 55 minutes, Sonnet (T-8094: 54).
- The rebuild of 23 cities is on top, roughly 25 minutes at T-8135's rate (16 cities in 17).

VERDICT: simplest. If less is wanted, landing 1 alone gets 15 of the 23 cities out.

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/pipeline/realauto.py
- C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py
- C:/Users/anita/projects/maps/trainworld/pipeline/realcolour.py
- C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs
- C:/Users/anita/projects/maps/trainworld/pipeline/test_realauto_rates.py
