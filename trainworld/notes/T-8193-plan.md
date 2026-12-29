# T-8193 and T-8194 plan: real networks' station names and stop order

**Call made mid-build, 12-28 21:28 (orchestrator, answering t8193b's question 1):** Option 1: keep without_bracket as staged. It came from the Berlin run after the plan was written, is in notes/T-8193-landing2.md, and was reviewed. Name it in the report as intentional, so the close check's reader sees why. Then finish: check, the two tests, gates, Fate: done. Question: "Close check (Astra) flagged without_bracket as unplanned removal of trailing parenthetical qualifiers from joined station names because T-8193-plan.md does not mention it, though without_bracket was already in the staged Landing 2 code (notes/T-8193-landing2.md says brackets came off after the orchestrator ran Berlin) and our Decision said nothing they do changes. Options: (1) keep without_bracket as staged and note in the report that it was intentional from the Berlin run, or (2) remove without_bracket to match T-8193-plan.md. I would pick (1) because it was already in the staged Landing 2 co"

All of the check's points are folded in (2026-12-28, `T-8193-plan-check.md`).

**Order of work**
1. **Landing 2** (`sim/src/bin/realsave.rs`, joined names) is built and lands now, during tonight's world run: that hold covers `pipeline/` and the commute solver, not this file.
2. **Landing 1** (the extract) is built meanwhile in its tree, with its unit tests, and lands after world data writes "synced". Then the orchestrator's 74-city extract and `compare.py`.
3. **Landing 3** (T-8191) after landing 1: same file, and also under the hold.
4. **One rebuild of every city below**, after all three. No city is rebuilt before that. Saves players already have don't change; only new games get the fixes.

**Players see these now**, in shipped cities. The missing stations and the bus stops were looked up in the shipped saves; order and track come from today's extract.

| City | Fault |
|---|---|
| Nagoya | 43 stations missing. Kintetsu Nagoya Line locals stop at 17 to 19 of 44, without Nagoya itself; Yamada Line at 4 or 5 of 14; nine stations of the Akechi Line have no name |
| Shanghai | 38 missing: Songjiang trams T1 and T2 stop at 4 or 5 of 23 and 37 |
| Suzhou | 26 missing: tram lines 1 and 2 aren't there at all |
| Nanjing | 18 missing: Hexi tram stops at 5 of 13, Qilin tram at 3 of 13 |
| Osaka | 11 missing: the subway north of Esaka to Minoh-Kayano (6 stations, a line of its own in OSM), four on the coast trains, Hankai trams. Yamatoji Line stops short of Nara and Kamo one way |
| Delhi, Taipei, Chengdu, Beijing | 8 missing on the Ring Railway; 6 (Danhai tram's coast branch, Hsinchu); 6 on metro 30; 5 on metro 18 |
| Berlin, Melbourne, and 1 each in Hong Kong, Moscow, Sapporo, Zhengzhou | 4 (Rostock, Güstrow); 4 (Bendigo, Echuca, Swan Hill, Wyndham Vale) |
| Xi'an | Metro 3, 4, 6, 10 and 14 have no track in our extract and are laid straight from station to station |
| Beijing, Shenzhen, Nanjing, Osaka | Metro 6 and 16, 5 and 11, 3, and Kyoto's Tozai Line call at a bus stop |
| Guangzhou, Nagoya, Fukuoka, Hiroshima, Melbourne, Wuhan | Lines that zigzag: Zhaoqing to Huadu runs 300 to 400 km for 198, the Tokaido Main Line, Chikuhi, Hitahikosan, Kure, Kabe, Bendigo |
| Berlin, Moscow, Melbourne and 10 more | 54 joined stations go by a tram stop's or smaller station's name (Landing 2) |

**Where this differs from what was asked**
- Names have two faults. The wrong names come from the game's joining rule and are fixed in the save writer. The blank names come from the extract.
- Order and missing stops have one cause: `realauto.py` trusts how OSM lists a route (role words, order of ways, order of stops) where it should read the track and the
  station itself. Bangkok's Silom Line stops at 3 of its 14 stations for that reason.
- T-8191 and T-8195 (Montreal's downtown terminus) go in too. T-8195 needs no newer extract: OSM lists Lucien-L'Allier as an entry platform, which 1a now reads.

**How it was counted.** `notes/T-8193/trial.py` ran today's `cut` and the same `cut` with landing 1's rules patched in, over all 74 OSM cities (the 40, and the 34 others shipped), on noritetsu's local
tables. No downloads, no builds. All 74 had tables. Added stops, blank roles and single ones are in it, and dead or unopened stations are out.
- **5,145 lines and directions; 265 change their stops** (154 of them in shipped cities), 42 of those in a truly different order. 8 are newly admitted, 1 goes (Xi'an's sightseeing tram). 22 cities don't change.
- 29 loops: 22 closed ones stay as listed, 17 of them with their closing stop, 4 with a gap stay as listed, and 3 are put in order (1b).
- **Every changed line, old and new, is in `notes/T-8193/changes74.txt`.** I read them for the track's own order and length, not against timetables. They are right except the five under "Still wrong".

## Invariant
1. A joined station goes by the name of its most important trains: train, then metro, then light rail and monorail, then tram.
2. No station in a built network is blank.
3. A line calls at every station OSM lists for it, once per time its track passes there, in the order they lie along that track, and at none its track doesn't reach.

## Landing 1: the extract (T-8194, T-8195, and T-8193's blank names)

**The pattern is `notes/T-8193/trial.py`**: `roles` (1a), `names` (1e), `route_line` with `Walk` and `improve` (1b, 1c), `add_ends` (1d). The `sub(...)` lines show where each goes in `cut`. The rules below are settled.
The trial patches `cut` with globals and `exec`; write plain functions in `realauto.py` instead.

**1a. Roles are read once, at the top of `cut`, and written out as `stop`, so every later reader (`cut`, `finish_routes`, `realnet.load_osm`) sees the same thing.**
- **A listed station counts once, whatever its role.** Blank and `station` roles count when the node's `railway` is stop, station, halt or tram_stop. A platform counts when the route lists stops
  too but none of them is that station (the same name within `PLACE_M`, accents and case ignored, or any stop within 60 m), **and it is a rail one**: its node has a rail `railway` tag or a yes for a kind of
  train, or a rail station of the same name and kind lies within `PLACE_M`. A bus platform near the track fails both, unless it carries the name of the rail station there, which is then the station meant.
- Left out: no name, or tagged disused, proposed, construction or abandoned, or `UNOPENED`.
- **A route with fewer than two stops by role**, which today never gets in, comes in when it has 3 or more stations, at least one that no other route serves (none stops there by name, and none of its own kind
  within 200 m), and its name, ref and service don't match `SKIPS_STOPS`. For the name use `name:en` first: company names in Japanese match by accident. New: Bangkok's Light Red Line, Osaka's subway to Minoh-Kayano, Suzhou trams 1 and 2, Taipei's Danhai coast branch. Kept out: airport people movers, Kolkata 12 and 17, and repeats of lines already there.
- **A way counts as track whatever its role**, except platforms and roles naming a depot, yard or siding, or `inactive` (`NOT_TRACK`). Xi'an's metro ways have the role `route`, so five lines have no track and run straight between stations.
  This also lets the heritage rule see Melbourne's Puffing Billy and Xi'an's sightseeing tram: the first stays out, the second goes.
- `route_drop`'s airport shuttle rule covers every kind but tram (today light rail and monorail). No line in the 74 is lost by it.

**1b. One function gives a route its track and its stop order** (`route_line`), in place of the sort in `tidy_stops`. **`chain` stays exactly as it is**: `route_line` calls it for the joined line of a whole route, for the first guess at a gapped one, and as the answer when no graph can
be made. In this order:
1. **Ways joining end to end:** `retrace_half` first (only if every stop is on the half), so an out-and-back isn't taken for a ring. If the stops already run forward along the line, 300 m of slack, nothing changes.
2. **A closed ring** keeps its list, closing stop included. If its stops don't run round it in order, they are sorted by place around it, starting at the first. That happens to three: Bucharest
   trams 1 and 10 (their blank-role stops are listed last) and Hiroshima's outer loop (Matoba-cho).
3. **Joined up, all ways in our tables, stops out of order:** sorted by place along the line, if that saves over 600 m.
4. **A gap or a missing way:** a graph of the ways, each stop on its nearest way within 300 m. Distance is along the track, but 1.3 times the straight line where the track is over 2.5 times the straight
   line and over 2 km, or doesn't connect (parallel tracks that meet far away scrambled the Tokaido Main Line). Shortest order by reversing runs and moving runs of 1 to 3 stops. Used if it saves over
   600 m and over 8%: Montreal's 12 was put wrong for 6%, and the smallest right one saves 10%. The line drawn is the walk between those stops, so geometry and the measured side stop being scrambled.
   Between two stops the ways don't join, the walk goes over the ways with their loose ends linked (a link costs 3 times its length), not straight: one gap of 1.7 km drew 13 km straight on Rome's Viterbo line (the 74-city proof).
5. **A ring with a gap** keeps its list: the found order's ends are nearer than half its length by track, or 0.28 of it in a straight line. Kept: Kyiv's urban ring, Delhi Ring Railway, Sapporo's outer
   loop, Riyadh's campus line (0.24). The next is Taipei's Pingxi line at 0.32, which isn't a ring.
- Direction is the one the relation lists more often. Chengdu tram T2 comes out reversed; both ways run, so nobody sees it.
- **A line that passes a station twice calls twice**: Bangkok Blue at Tha Phra, Hamburg U3 at Barmbek, Brussels S10 at Jette, Delhi Pink at Maujpur. Today's sort removed the second call. The game already runs such lines.

**1c. A stop off the line's track goes**, only when every way is in our tables: over 300 m if at most a tenth of its stops are, over 1 km if under a third are. A terminus just past the track's end, up to
1.5 km, stays. Otherwise all stay (Bengaluru Yellow, one Caltrain relation: half-mapped track).
**On a line with gaps only the 1 km step holds, and no terminus is spared.** A stop 300 m to 1 km off is there beside a missing piece of track: Yahata and Mojiko (Fukuoka JA), Zhongli (Taipei 1112, 1121)
and Orvieto are real calls. Every loose way end looks like the track's end there, so Boston's Foxboro trains, laid on the Fairmount Line, kept Back Bay 1.2 km away.

**1d. A train or metro line runs to the end of its track.** A named, open station within 400 m of the track's end, over 1 km from every listed stop and beyond the last one, is added. It must pass the
network and kind test `track_stops` uses. The farthest wins (Southern Cross, not North Melbourne), and a walked line is drawn on to it.
- **Not for an express**, unless the relation's own name, `from` or `to` names that station (São Paulo's Expresso Linha 10 ends at Tamanduateí). An express is a line that matches `SKIPS_STOPS` (μSKY, Suzhou's
  11 fast train), or, when its name says nothing, one whose listed stops are over 10 km apart on average and whose `service` isn't commuter or regional (Hida 13.5 km, Kinosaki 14 to 16).
- **Not caught:** an express with no telling name and stops closer than 10 km, or one tagged regional. None of the ends added in the 74 is such a line.

**1e. An unnamed stop** takes the nearest name of its own kind within 250 m (100 m for tram and light rail); train and metro then take any kind within 250 m. With no name it goes, and the build report
lists it with its place. If the line already calls at the station found, it goes too. After this none of the 74 has a blank (today 164 calls, 108 in shipped cities). Gone without a name: Melbourne trams 9,
Nanjing metro 6 one, Nagoya's Mikawa Line one. Those are the lie: a player sees a longer gap there.

**1f. The pass that adds stops from the track takes rail stops only.** Today `track_stops` accepts any `stop_position`, so Beijing metro 6 and 16, Shenzhen 5 and 11, Nanjing 3, Milan M3, Tashkent 3 and Kyoto's Tozai Line call at bus stops. A stop without a `railway` tag now needs a yes for
the route's own kind (`train=yes`). Barcelona, Boston, Vienna and Bangkok keep theirs.

**Lines that still double back** (a stop whose neighbours are nearer each other than to it), after the rule, over all 74: Milan RE2, Berlin RB22 at Golm, Madrid C-10 at Méndez Álvaro, Nagoya's Yoro Line at
Ogaki and Moscow's four Povarovo-2 trains at Manikhino I. OSM lists each that way on its track, so they stay. Kolkata 4 and 11 and Boston CR-Franklin were real faults and are gone.

**Still wrong, left so**
- Melbourne V300 and V304: OSM puts two branches, Eaglehawk and Epsom, in one relation, so the train doubles back near Bendigo. V300 passes Sunbury and Footscray, listed only as areas.
- Nanjing metro 6 skips one real station that has no name in our copy.
- Riyadh's campus line is three branches in one relation; no order is right.
- One direction of Washington's Orange Line, half listed in OSM, runs past six stations the other direction serves.
- Bucharest tram 46 loses its second call at Piața Victoriei.

## Landing 2: joined names (T-8193), in the save writer

**Why Flinders Street is "Stop 11: Collins Street".** Its own name is in our network file. The game joins stations within 100 m, or with platforms within 50 m, and names the whole by
its oldest typed name, else its oldest station. A tram stop was laid first.

**Rule.** Right after `w.merge_old_stations()` (and its `reload`), when station numbers are final, `realsave` asks the game's own `complexes` which stations are joined. A station's trains come from the
lines that stop there (`line_ids` pairs each network line with its number in the game): `lines[li]["kind"]` is `commuter`, `metro`, `light_rail`, `monorail` or `tram`, in that order of importance, light rail and monorail equal. In each group with more than one kind of train, the station to name it by
is the one with the most important trains, then the most lines, then the oldest; blank names never win. That station is saved with `named: true`, which the game already puts first.
- The app and the game's rule stay as they are, so players' own networks keep their names. No change to the save format. A player can still rename it (`renameComplex`).
- Groups with one kind of train keep today's rule.

**Count, all 74:** of 289 joined stations with mixed trains, 150 in 35 cities go by the smaller stop's name today, by the 100 m rule alone (the real figure is somewhat higher). Most: Berlin 25, Milan 19,
Bucharest 12, Budapest 11, Moscow 8, Vienna 8. Shipped ones: Berlin, Moscow, Melbourne 7, Madrid 2, Osaka 2, St Petersburg 2, Shanghai 2, and one each in Changsha, Guangzhou, Hiroshima, Nanjing, Shenzhen, Wuhan.

## Landing 3: T-8191, a line end moves farther out
- `build_one` (`realauto.py`) already reads "turnbacks refused: ... NoRoomForCrossovers ... X to Y" from the log (`not_running`). A line refused for that alone goes into `auto_<city>_farther.json`
  ({line: which end}) the first time, **not** into `auto_<city>_drop.json`. If it is refused again, it is dropped as today.
- `build_one` clears that file at its start, where it clears the drop list.
- **Reader:** `realcorridors.py` `build(city, out_dir, avoid)` opens it from `out_dir` and passes it to `realshared.track_model`, which places line ends and adds 30 m at those ends only (`TURN_CLEAR`, `moved_ends`).
- One more pass for a city with refused ends; `BUILD_PASSES` is 4. Boston Green-E, Bucharest 23 and one Milan 14 pattern need it. Other cities' ends don't move.

## Places
- Hand-made cities and Japan's own adapters don't pass through `cut`, so landing 1 doesn't touch them. Landing 2 covers every city `realsave` writes, by both its paths.
- `chain` keeps one caller, now `route_line`; `test_realauto_places.py` calls `oriented`.

## Readers
- Roles: `cut`, `finish_routes`, `realnet.py` `load_osm`. The last two ignore a blank or `station` role, hence 1a writes `stop`.
- `shapes`: `realnet.py geom` and `running_side`. No city changes the side it runs on.
- `named`: the joined name; the lead station on a click; the load-time tidying of capitals, which skips such names (`realsave` has tidied them already); `app/src/workers/stateRows.ts` `apart`, used
  only when loading saves of level 26 or older, so never for these; and `app/src/diagram/view.ts`, where a typed name outranks the number of lines when labels compete, which is what we want.
- The refused-ends file: `realcorridors.py` `build` only.

## Deletes
In `tidy_stops` the 4-stop, 90% and `ORDER_RATIO` limits, its loop test, its removal of a second call and the ends-only nameless rule. `notes/T-8193/` once landing 1 is in.

## What the player will see
Stations named for their trains, no blank stations, whole lines where stops were missing, no metro calling at a bus stop, and no zigzags. No new in-game strings. One changelog item for the shipped cities.

**Edit time and derived state:** none. Nothing here runs in the game.

## Production files
- `trainworld/pipeline/realauto.py#cut`
- `trainworld/pipeline/realauto.py#tidy_stops`
- `trainworld/pipeline/realauto.py#oriented`
- `trainworld/pipeline/realauto.py#track_ways`
- `trainworld/pipeline/realauto.py#track_stops`
- `trainworld/pipeline/realauto.py#route_drop`
- `trainworld/pipeline/realauto.py#build_one`
- `trainworld/pipeline/realcorridors.py#build`
- `trainworld/pipeline/realshared.py#*`
- `trainworld/sim/src/bin/realsave.rs#*`
- `trainworld/pipeline/test_realauto_places.py#*`
- `trainworld/docs/architecture.md#*`

## Tests and done
- `test_realauto_places.py`, small made-up routes, one per rule: ways out of order; an out-and-back; a ring with its closing stop; a ring with a stop listed last; a ring with a gap; a small saving that
  must not reorder; a stop off a whole track goes and off a half-mapped one stays; a blank-role stop, a lone platform and a disused station; a second call kept; the track's end adds its station and a break
  mid-line doesn't; an unnamed stop is named, merged or dropped; a bus stop on the track is refused; a bus platform near the track is refused; an express doesn't gain an end station; a depot way isn't track.
- **The extract check is the orchestrator's**: workers may only run `realauto.py report` (`tools/worker_allowlist.py`). Extract all 74 into a scratch folder with the landed code, then
  `venv/Scripts/python.exe trainworld/notes/T-8193/compare.py <folder>`. It prints every line that differs from the trial, which should be none; read any it prints before building.
- The build report gains the unnamed stops that went.
- In the game after the rebuild: Melbourne (Flinders Street, Bendigo), Bangkok (Silom, Blue), Boston (Franklin), Nagoya (Kintetsu), Xi'an (line 3's track), Shanghai (Songjiang trams).

## Which cities need building again

| | Of the 40 | Shipped |
|---|---|---|
| **Extract and build** | 26: ban ben bos bru buc bud dal ham kol kyi lis man mel mil mon mum mun pra rio riy rom snf sto tas vie wdc | 25 more: bei ber chg fuk gua hij hon ist mex mos nan ned ngo osa sai san sao sha shz spk suz tai wuh xia zhe |
| **Save step only** (joined names) | 8: ams ath bar bue cic kua syd war | 2: chs mad |
| **Nothing** | 6: bus dua jak kao kun nin | 7: cai cho hag qin shy sin tia |

- Melbourne is in both groups and counted in the first. Osaka, Hong Kong and Moscow are already queued in T-8135: build them once, after landing 1.
- **The ship gate will refuse the shipped cities that lose a stop** (the bus stops, blank stations, Xi'an's sightseeing tram). Read its list against `changes74.txt`, then `--force`.
- **Before any `--force`: served stations against the shipped save, counted by name** (`save_service`, what the gate already prints). A city that loses more than 3% of them, or a whole line that `changes74.txt` doesn't name, is looked at
  before it ships. Not by save node: Moscow's shipped save has several nodes on one tram stop, so its nodes fell from 1,668 to 1,138 while its names went from 793 to 787.
- **Moscow doesn't ship without tram 43.** The build of 12-28, 06:51 left the line out (`NoWayBack`, a curve too tight at the turn), and six stops only it serves went with it: Bolshaya Andronevskaya ulitsa,
  Malyy Rogozhskiy pereulok, Yuzhnoportovaya ulitsa, Gorodskoy sbornyy punkt, Ugreshskiy pereezd, MTsK Ugreshskaya. That build is older than T-8132 and T-8135, made for such ends; 43 hasn't been tried with them, so the rebuild must start from a fresh network, not from that one with 43 taken out. The other two names the gate lists are no loss: Semyonovskaya ploshchad is joined
  with the metro station 50 m away, and 3-ya ulitsa Sokolinoy Gory is now written Tretya.

## Estimate
- **Landing 1: Sonnet**, about 70 minutes. The rules are settled, `trial.py` is working code to copy, and the compare script says exactly what is off. It becomes an Opus job only if the compare differs and the
  builder can't say why. Landing 2: Sonnet, about 35 minutes. Landing 3: Sonnet, about 30 minutes, after landing 1 (same file).
- Extracting 74 cities: about 15 minutes on 2 cores. Building 51: about an hour at T-8135's rate (16 cities in 17 minutes). Looking at six cities: about 45 minutes.

VERDICT: simplest. If less is wanted, landings 1 and 2 without T-8191; Boston, Bucharest and one Milan pattern then still fail.

## Built and shipped, 2026-12-29 (world data orch 11)

- All 61 pass (scratch/t8193/out). Milan runs 58 of 59: tram 14 from P.le Cimitero Maggiore finds no way back, also with its end 30 m farther out. San Francisco's L, Boston, Bucharest, Montreal and Moscow's tram 43 run.
- Shipped with `--force` after reading every loss: the 25 rebuilt ones plus Melbourne, Madrid and the third name-only city, chs. Undo copy: data/work/pre-T8193/real. Not looked at in the game yet.
- Over 3% of station names gone, all explained: Istanbul (the unopened Üsküdar to Cevizli tram), Xi'an (the sightseeing tram; the others are one station under another name), St Petersburg and Melbourne (one direction's
  stop names go since T-8145 lists a service once, and Melbourne's renamed stops).
- Fukuoka's NK row in realnet_ends.json matched no line end any more and was taken out.
- **Left out for good: Milan's tram 14, P.le Cimitero Maggiore to Via Cusani** (orchestrator 11, 12-29): one line of 59, both ways of making room were tried, no more code for it.
- **Berlin, Moscow, Hong Kong and Hiroshima went back to their old files** (12-29, before any freeze): the new ones send 15 tram hops 1.4 to 8 km round between stops 230-830 m apart (T-8240). So 24 are shipped, not 28.
  The other 24 gained no such hop; Osaka and St Petersburg lost some (`scratch/t8193/look/cmpall.py`, track length between stops against the straight line, excess over 600 m and 2.5 times).
- Looked at in the game: Bangkok, Boston, Nagoya, Xi'an and Shanghai are right. Melbourne's Bendigo line ends at Kyneton, since Bendigo is outside the zone. San Francisco's L ends 33 m short of its real stop, Milan's tram 3 27 m short,
  Boston's Green-E 49 m from its stop.
