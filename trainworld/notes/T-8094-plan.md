# T-8094 plan: one station per place when OSM names each platform

Written 12-27, read only, against tree t8073. Goes to trainworld/notes/T-8094-plan.md. Builder: Sonnet. Evidence: artifacts/trainworld/scratch/t8073/
(names.py -> names.txt, every ending in 74 cities; rule.py -> rule.txt, first rule; rule2.py -> rule2.txt, the rule below). No network was built.

## What is wrong
- `load_osm` (realnet.py:523-547) joins stops into a station when their names are **exactly** equal within 400 m. "Central, Platform 9" and
  "Central, Platform 16" are two names, so two stations. `tidy_stops` and `cut` (realauto.py) compare names the same way.
- The two directions of a route then end at different stations, so `build_lines` can't see that one is the other reversed: two lines.

## Who has it (every shipped and trial city's stop names scanned)
| | Stations by name, now -> with the rule |
|---|---|
| Sydney | 395 -> 279 |
| Melbourne | 1,490 -> 1,195 |
| Warsaw (trial, not built yet) | 805 -> 466 |
| Madrid (shipped) | 447 -> 369 |
| Osaka (shipped) | 1,077 -> 1,071 |
| Munich (trial) | 406 -> 406, one name tidied |
| The other 36 trial cities, the other 32 shipped OSM cities | no change |

**So only Warsaw of the 37 cities left has to wait for this.** London and Paris have such names in OSM too, but are built from timetables.

## The rule
**A stop's name is its place's name. A platform ending is taken off once, where the stops are read, and everything after works on places.**
1. **Worded ending, always a platform:** platform(s) (also OSM's "platfrom"), voie, vía, Gleis, peron, 番線, 番のりば, with a number (two digits at most,
   perhaps a letter: "1B", "D", "4･5", "27-36"), after a space, comma, dash or bracket. " Station" left at the end by it goes too ("Epping
   Station, Platform 1"). Only words seen in the scan: add one when a city shows it.
2. **Bare number ("Craigieburn 1", "Plac Wilsona 10"), only on evidence:** a route numbers its platforms when at least 2 of its places have two different
   bare numbers within 400 m of each other. Every bare number on that route's stops is then a platform, and so is one on any stop of a place
   found that way.
3. **Never on a bare number alone.** Left as they are by the scan: Terminal 1-8 (JFK, O'Hare, San Francisco), Noida Sector 51 and 52, Getafe Sector 3, Pier 39,
   Route 59, Moscow's and Saint Petersburg's house numbers, and Tekhnologicheskiy institut 1 and 2, Piata Unirii 1 and 2 (two real stations each).
   No route outside Sydney, Melbourne and Warsaw has more than **1** such place, so 2 is the whole margin.
- "(Line 1)" endings (Esplanade, Marol Naka, Tacubaya) are lines, not platforms: any bare name with a bracket is left.
- **Distance: 400 m, unchanged.** The widest place in the scan is 391 m (Warszawa Zachodnia), Melbourne's Footscray 352, Sydney's Epping 291.
- Known leftovers: Gadigal stays two stations (Sydney, 1 too many) and Concord West keeps its 2; about 7 single-platform stops in Melbourne keep a "1"
  (Stony Point 1). A lower bar would take Getafe Sector 3 and the airport terminals.

## Places that change
- **realauto.py, new `place_names(stops, routes)`:** returns the stops whose name changes, with `name`, `name:en`, `int_name` and `name:latin` each cut. `cut`
  calls it once the pack's routes are known (`keep`) and uses the result in place of `stops`, so `tidy_stops`, `track_stops`, `gave`, realtracks
  and the written nodes all see places. No second comparison is changed.
- `cut` writes `"platform_names": {"worded": n, "bare": n, "left": [names still ending in a number]}` into the extract's `realauto` part, which `report` already copies. That
  list is how a new word or a wrong take gets seen.
- **realauto.py `lost_service`:** takes the worded ending off both saves' names before comparing, else shipping Madrid is refused for "losing" Atocha - Vía 1.
- `load_osm`, `build_lines`, `pick_name`, corridors, realsave: **unchanged.**
- Docs: realauto.py's docstring ("A station is the stops of one name..."), docs/architecture.md "Real networks" ("stations by name within 400 m").

## Readers of the names, and what happens
| Reader | Effect |
|---|---|
| `load_osm` clusters (realnet.py:525-548) | one key per place; its first stop's key, so `line_key`s of the changed cities change (used only inside one build) |
| `build_lines` | the two directions fold into one line, short runs into the long one, by its existing rules. Upper guess from the first builds: Sydney 37 -> 26, Melbourne 171 -> 116 to 148 |
| Trains an hour | a folded line gets both directions' trains, so a route's total stays. Melbourne has 1 route whose relations then list the same places twice, untagged, so nothing adds up twice |
| `tidy_stops` | a line passing one place at two platforms lists it once; a line out and back to one terminal is now seen as a loop (Melbourne's city loop). **Look at these in the build** |
| keep lists (chg, mos, sai) | no name in them changes |
| `realnet_ends.json` (`end_lines`, realnet.py:750) | **Madrid's one row breaks** and would stop its next build: C-5 from "Móstoles-El Soto - Vía 2" by "Móstoles Central - Vía 2" to "... - Vía 1". This landing rewrites it in place names, `["C-5", "Móstoles-El Soto", "Móstoles Central", "Móstoles-El Soto"]` (an end with its own name is a form `end_lines` has). Whether C-5 still needs a row is seen at Madrid's rebuild. Osaka's two rows have no platform names |

## Shipped cities must not get worse: how that is checked
- Their saves don't change until someone rebuilds and ships them. This landing ships nothing.
- **Extract check, no builds:** `realauto.py extract` for the 34 listed cities with master's and the tree's pipeline into two scratch folders. 32 files must be the same but for the new
  `platform_names` count. Madrid and Osaka may differ only in node names and in stops `tidy_stops` adds or drops: list each. Then `realnet.py net mad` and
  `net osa` in the scratch folder, which stop if a `realnet_ends.json` row doesn't fit; every route name in the shipped save must still be there.
- **Stop rule:** any other city differs, or a taken bare name anywhere outside Sydney, Melbourne, Warsaw: stop and report.
- Madrid gets better on its next rebuild (80 of its 415 station names carry a "Vía" today). Rebuild it with the round for the new heights, not for this.

## Test
`pipeline/test_realauto_places.py`, made-up stops with real names: Central, Epping Station; Craigieburn 1 and 2 with a neighbour pair and a single Upfield 1; Atocha - Vía 1 beside
Getafe Sector 3 on one route; Terminal 1-3; Noida Sector 51 and 52; Paris Gare du Nord – Voie 41; 出町柳駅1番線. Kept because the next city's names can break it unseen.

## Done
- Worker: the test, `unittest discover -s trainworld/pipeline`, ruff, `gates.mjs`.
- Orchestrator (builds are its to run): the extract check, then Sydney, Melbourne and Warsaw built again. Done when `compare.py syd mel` finds at most 5 places doubled in each,
  Melbourne's trains are within 5 of 227 and Sydney Trains within 12 of 170 (161 joined; the rest is a gap in OSM or the pack, not this).
- Count the lines left out for no way back again. **Not promised here:** Chicago loses 3 with no platform names, so if T1 or Craigieburn is still missing it goes to T-7549.

## Trains an hour: a task of its own
Not a few lines, since the tag means different things. On Frankston 10 patterns each say 10 minutes, probably the whole line's; on Madrid's C-5 and Berlin's trams
4 to 8 relations carry one value too, and there it may be each pattern's own. Sharing always would change Berlin's 16 to 19 routes, Madrid's 4 and
Osaka's 3 on their next rebuild, perhaps halving right figures. Proposed text:
- **[P2] {L:real-networks} A route's tagged interval isn't run once per pattern.** Context: defaults are shared between a route's patterns, OSM's interval tags are not
  (`load_osm`, `share`), and the peak is then doubled for commuter trains; Melbourne's Frankston gets 52 trains an hour, 37 after lines were left out, and its track is full.
  First look up 5 real timetables (Frankston, Belgrave, Madrid C-5, Berlin M2, Mumbai Western) to see what an equal tag means. My guess at the rule: one equal value on every tagged pattern is the
  route's, shared; different values are each pattern's own. Goal: those five routes run within a third of their real peak trains.

## Production files

- `trainworld/pipeline/realauto.py#*`
- `trainworld/pipeline/realnet.py#*`
- `trainworld/pipeline/realnet_ends.json`
- `trainworld/pipeline/test_realauto_places.py`
- `trainworld/docs/architecture.md`

## Size
About +45 lines in realauto.py, a 60-line test. Worker about 15 minutes; the extracts and three builds are the orchestrator's (Melbourne's took about 18 minutes).

VERDICT: simplest. Naming in one place replaces a looser comparison in four.
