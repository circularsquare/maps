# T-8193 and T-8194 plan: real networks' station names and stop order

**Where this differs from what was asked**
- Names have two separate faults. The wrong names come from the game's joining rule, fixed in the save writer. The blank names come from the extract.
- Order has four causes, all in our reading of OSM (`realauto.py`). The worst affected city wasn't one of the eight opened: **Bangkok's Silom Line stops at
  3 of its 14 stations** (National Stadium, Siam, Bang Wa), because its other stops are listed without a role and we skip those.
- T-8191 goes in the same rebuild. T-8195 doesn't: its train station isn't in our copy of OSM.

**How it was counted.** Offline, on the 40 extracts and networks in `artifacts/trainworld/scratch/cities40/realnet/` and noritetsu's local OSM tables. A trial of
the order rule ran on the relations with 3 or more stops: 2,276 with the rule as planned; the 173 that hold stops our extract added only had an earlier version
of the order test. Nothing was built. Scripts are in `artifacts/trainworld/scratch/t8193/`: `rule3.py` (order, line ends, blank roles; it loads `rule.py`;
results `r3.json`, read with `show2.py`), `names.py`, `un2.py` (unnamed stops), `blank.py`.

## Invariant
1. A joined station goes by the name of its most important trains: train, then metro, then light rail and monorail, then tram.
2. No station in a built network is blank.
3. A line calls at its stops in the order they lie along its own track, and at none its track doesn't reach.

## Landing 1: the extract (T-8194, and T-8193's blank names)

**Why Bendigo zigzags.** Relation 1825957 lists its 301 ways out of order, with 67 breaks. `chain` joins them in list order, which gives a 1,414 km line for a
route of about 136 km. `tidy_stops` then sorts the stops along that, so our own tidying made the order. Its sisters 3007322 and 3007323 list Macedon,
Kyneton, Woodend that way in OSM, and with 4 and 5 stops they stay so. The city end is missing because Southern Cross is listed as a platform area, which our tables lack.

**1a. A node that is a railway stop counts as a stop when its role is blank or `station`.** Node tags decide: `railway` = stop, station, halt or tram_stop. Platform roles
keep today's rule. The same station listed twice (same name within `PLACE_M`, accents and case ignored) counts once.
- Gains stops: Bangkok Silom (11 of 14), Blue (9 of 39 members) and Yellow (3 of 23); Melbourne V302 and V304 (Clarkefield, Riddells Creek); Boston CR-Newburyport;
  Rome FL5 (Aurelia) and the Roma-Firenze train; Bucharest trams 1, 10 and 41, and one train.
- Relations with no stop role at all can now come in: Bangkok's Light Red Line and airport shuttle, Kolkata trams 12 and 17, two unnamed Kunming trains, and a few that
  today's drop rules should still refuse (`blank.txt`). **The builder lists each new line in the report.**

**1b. One function gives a route its track and its stop order**, in place of `chain` followed by the sort in `tidy_stops`.
- **Ways that join end to end as listed:** the joined line, as today. If the stops already run forward along it (300 m of slack), nothing changes.
- **Otherwise** (a break, a missing way, or stops that don't run forward): make a graph of the route's ways, with each stop put on its nearest way within 300 m. Distances run
  along the track, or 1.3 times the straight line where no track joins two stops. Take the shortest order through all stops, if it saves over 600 m. Direction is the one
  the relation lists more often. The route's line is then the walk between those stops, so `shapes` (geometry and the measured side) stops being scrambled too.
- **A ring keeps its order.** It is a ring when the found order's two ends are nearer than half its length by track, or a fifth in a straight line. Kyiv's urban ring measures
  0.05 and Riyadh's campus monorail 0.19; the next is about 0.56. My trial used 0.15, so `r3.json` still lists Riyadh; it shouldn't change.
- This replaces three limits that hid faults: under 4 stops (Kolkata), 90% of stops near the track (Boston), and 1.1 times longer (Mumbai).

**1c. A stop over 1 km from the route's track goes**, when every way of the route is in our tables and under a third of its stops are that far. Otherwise it stays: Bengaluru's
Yellow Line and one Caltrain relation have most of their stops off a half-mapped track.

**1d. A train or metro line runs to the end of its track.** When the track goes on past the first or last stop, and a named station of the same kind lies within 400 m of its end and
over 1 km from every listed stop, that station is added. The end must lie beyond the last stop, seen from the other end; this refuses Vienna REX7 at St. Marx, a break mid-line.
Skip stations that belong to another kind of train (Budapest's HEV stop beside G43 and S36).

**1e. An unnamed stop's name**, first that answers:
1. the nearest named stop or station of the same kind of train, within 250 m for trains and metro, 100 m for trams and light rail;
2. train and metro only: the nearest named stop of any kind within 250 m;
3. none: a tram or light rail stop goes. A train or metro stop fails the build's check, which prints its place, so a blank can't ship.

If the line already calls at the station found, the nameless stop is a second point of it and goes. This takes over the ends-only rule at the bottom of `tidy_stops`. OSM's stop areas
("parent station") aren't in our tables; the nearest station node gives the same answer in every case here.

All 40 unnamed stops, by this rule:

| What happens | Stops |
|---|---|
| Named (22 train and metro) | Washington 8 (Minnesota Avenue, Deanwood, Cheverly twice, Landover, Capitol Heights, Addison Road, Morgan Boulevard), Hamburg 3 (Fresenburg, Altengörs, Fahrenkrug), Melbourne's Wyndham Vale twice, Rome's Frascati and Albano Laziale, Budapest's Nagyirtáspuszta and Feketevölgy, Stockholm's Arlanda central, Manchester Piccadilly, Mumbai's Matunga Road, Rio's Engenheiro Rubens Paiva, Riyadh's Al Yarmuk |
| Named (4 tram) | Kyiv 1, Melbourne 3 |
| Goes, the line already stops there | Montreal exo2 beside Montréal-Ouest, Melbourne trams 4 |
| Goes, no name near | Melbourne trams 9 (routes 30, 57 and 59) |

The 9 are the lie in this plan: some are real stops, such as route 57's between Stops 28 and 30, and our OSM tables hold no tags for them. A player sees one longer gap between tram stops.

**Every line the order rule changes** (28 of 2,276 relations, 18 lines):

| City | Lines |
|---|---|
| Boston | CR-Franklin (6 of its patterns: Foxboro trains lose Forge Park, Franklin, Norfolk and Back Bay, which their track doesn't reach; Islington moves into place); CR-NewBedford (loses Lakeville) |
| Bucharest | trams 14 and 55 (Mecet was last, 7 km back) |
| Dalian | trams 201 and 202 |
| Kolkata | trams 1, 4 and 11 (Belgachia is beyond Shyambazar) |
| Lisbon | tram 15E (Santo Amaro and Junqueira swap) |
| Melbourne | Northern Victoria: V300, V302, V304 |
| Mumbai | Harbour (Tilak Nagar before Chembur), Central (Khardi before Thansit) |
| Prague | tram 94 (Podkovářská before Kabešova) |
| Rome | tram 19 (both ways), FL1 (Fidene before Nuovo Salario), FL3 (Tuscolana), FL5 (Trastevere before Tuscolana and Termini) |

**Lines that gain an end station by 1d** (8): Melbourne Northern Victoria (Southern Cross), Boston CR-Franklin (Foxboro, Forge Park/495) and CR-Newburyport (Newburyport), Washington
Orange (Vienna, New Carrollton), Rome FL3 (Ostiense), Caltrain (Tamien), Bengaluru Yellow (Rashtreeya Vidyalaya Road), Budapest 318 (Márianosztra).

**The four that flagged**
- **Kolkata 4 and 11: real faults**, and tram 1 has it too.
- **Boston CR-Franklin: a real fault.** OSM lists stops the Foxboro trains never reach.
- **Milan RE2: right as it is.** Its track runs from Porta Garibaldi out to Villapizzone and round to Lambrate, unbroken, in both directions.
- The build's other trains that double back (Södertälje, Washington's Camden, Warsaw 26, Kyiv 15 and 18) have their stops in order. Dalian 202 was a real fault.

**Small things left:** V300 runs from Clarkefield to Southern Cross without Sunbury or Footscray, which OSM lists only as platform areas. One direction of Washington's Orange Line, half listed in OSM,
runs past six stations its other direction serves. Stops less than 600 m out of order stay (Melbourne tram 16, Kyiv tram 11).

## Landing 2: joined names (T-8193), in the save writer

**Why Flinders Street is "Stop 11: Collins Street".** Its own name is in our network file. The game joins stations within 100 m, or with platforms within 50 m, and names the whole by
its oldest typed name, else its oldest station. A tram stop was laid first.

**Rule.** After all lines are placed, `realsave` asks the game's own `complexes` which stations are joined. In each group with more than one kind of train, the station to name it by
is the one with the most important trains, then the most lines, then the oldest; blank names never win. That station is saved with `named: true`, which the game already
puts first.
- The app and the game's rule stay as they are, so players' own networks keep their names. No change to the save format.
- A player can still rename it: renaming a joined station already goes to the station that names it (`clockDemand.ts` `renameComplex`).
- Groups with one kind of train keep today's rule.

**Count:** of 194 joined stations with mixed trains, 103 in 23 cities go by the smaller stop's name today. This used only the 100 m rule, so the real figure is somewhat higher
(Flinders Street joins through its platforms). Most: Milan 19, Bucharest 12, Budapest 11, Vienna 8, Amsterdam 7, Melbourne 7 (State Library, Town Hall, Anzac, Glen Huntly among them).

## Landing 3: T-8191, a line end moves farther out
An end refused with `NoRoomForCrossovers` is set farther out in the second pass of `realauto.py` `build_one`: Boston's Green-E needs 5 m more, Bucharest 23 and one Milan 14 pattern 30 m.
`build_one` writes the refused ends to a file beside the drop list, and `realshared.py`, which places line ends (`TURN_CLEAR`), adds 30 m at those ends only. A line still refused
after that is dropped as today, so a city with refused ends takes one more pass. Boston and Bucharest are rebuilt anyway, and it is what keeps them from passing.

**T-8195 stays separate.** In 4 of the 6 Montreal relations concerned, the track still runs to Lucien-L'Allier and every way is there, but the only station node near is the metro's, so 1d refuses it. It
needs a newer extract, or that stop given by hand. Montreal waits for it.

## Places
- Stops and order: `cut`, `tidy_stops`, `chain`, `oriented`. `chain` has one caller.
- Hand-made cities and Japan's own adapters don't pass through `cut`, so landing 1 doesn't touch them. Landing 2 covers every city `realsave` writes, both its shared and per-line paths.

## Readers
- `shapes`: `realnet.py geom` (track geometry) and `running_side`. Both get better input for the 124 relations now walked.
- `named`: the joined name, the lead station on a click, and the load-time tidying of capitals, which skips such names (`realsave` has tidied them already).

## Deletes
`chain`'s joining across breaks, and in `tidy_stops` the 4-stop, 90% and `ORDER_RATIO` limits, its loop test and the ends-only nameless rule.

## What the player will see
Stations named for their trains, no blank stations, Bangkok's Silom Line with all its stops, and Melbourne's Bendigo trains running straight to Southern Cross. No new in-game strings.

**Edit time and derived state:** none. Nothing here runs in the game.

## Production files
- `trainworld/pipeline/realauto.py#cut`
- `trainworld/pipeline/realauto.py#tidy_stops`
- `trainworld/pipeline/realauto.py#chain`
- `trainworld/pipeline/realauto.py#oriented`
- `trainworld/pipeline/realauto.py#build_one`
- `trainworld/pipeline/realshared.py#*`
- `trainworld/sim/src/bin/realsave.rs#*`
- `trainworld/pipeline/test_realauto_places.py#*`
- `trainworld/docs/architecture.md#*`

## Tests and done
- `test_realauto_places.py`, small made-up routes: ways out of order give the right order and line; a ring keeps its order; a stop off a whole track goes and stays off a half-mapped one; a
  stop without a role counts; the track's end adds its station and a break mid-line doesn't; an unnamed stop is named, merged or dropped.
- The build report gains two lists: blank stations (must be empty), and stops whose neighbors are nearer each other than to it (both legs over 1 km, under 0.6 of the longer). Today 7 lines flag;
  after this only Milan RE2 should.
- Extract all 40 again into a scratch folder and compare with the tables above. **Any changed line not named here is read before landing.**
- In the game after the rebuild: Melbourne (Flinders Street, Bendigo), Bangkok (Silom, Blue), Boston (Franklin), Rome (FL5), Bucharest.

## Which cities need building again
- **Extract and build** (21): ban, ben, bos, buc, bud, dal, kol, lis, mel, mum, pra, rom, snf, wdc for stops and order; ham, kyi, man, mon, rio, riy, sto for blank names.
- **Save step only** (11), joined names: ams, ath, bar, bru, bue, cic, kua, mil, syd, vie, war. If Milan's 14 is wanted, mil is built in full.
- **Nothing found** (8): bus, dua, jak, kao, kun, mun, nin, tas. Extract them anyway: walked track can change a shape, and Kunming and Kaohsiung may gain lines by 1a. Build any whose extract differs.
- Of the five judged right in the game, Manchester, Barcelona, Milan and Chicago change names only, and Busan nothing. All good cities then go out together, as decided.
- Shipped cities get all this when next rebuilt; I didn't count them. The ship gate will list their renamed and dropped stops.

## For the builder to look up
- Whether Bucharest trams 1 and 10 stay right once their blank-role stops join a ring's list: a ring keeps its listed order, and those may be listed last. If so, place each at the nearest point of the ring.
- Whether the new relations of 1a are lines a city should have (Kolkata 12 and 17 have two stops each).

## Estimate
- Landing 1: about 85 minutes, Opus (T-8145's landing 1, same file, was put at 85).
- Landing 2: about 35 minutes, Sonnet. Landing 3: about 30 minutes, Sonnet, after landing 1 (same file).
- Extracting 40 cities: a few minutes. Rebuilding: about 25 minutes for the 21 at T-8135's rate (16 cities in 17 minutes), and less for the 11. Looking at five cities: about 40 minutes.

VERDICT: simplest. If less is wanted, landings 1 and 2 without T-8191; Boston and Bucharest then still fail.
