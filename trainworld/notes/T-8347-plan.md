# Great Britain as one real network, with intercity trains: a test

Written 2026-12-29 by the session that made the busiest-stations ranking (12-28), for world data to file. Anita's yes, 12-29:
"ok sure. can pass to world data i think", to writing this plan for a Great Britain test and passing it on to be filed as a low-priority
task. **Nothing ships from it.** Shipping a British network would be a separate question for her.

## Why

Anita wants to know how busy the world's big intercity stations are (Penn, King's Cross, Howrah), modelled the same way everywhere, then
compared with published counts where they exist. Our real networks leave out long-distance trains, so today's ranking can't answer that.
Britain is the test because it has an open timetable for the whole country and an official count for nearly every National Rail station.

**Question it answers:** with real timetabled trains, does the game put intercity stations at about the right size and in the right order?

## How it fits T-8215

T-8215 owns whole-country networks and picking zones, with Taiwan first. This is the same thing for a second country, and should reuse
its country entry, its high speed lines and its joined zones. Don't build a second way to do any of these. Start after Taiwan's builder
changes (its landing A) are in.

The difference is the source of trains. Taiwan's come from OSM routes with default frequencies and made-up locals. Britain's would come
from the timetable, so stops and frequencies are real. That is the new part, and other countries with a timetable feed could use it.

## What is on disk (checked 12-29)

| | |
|---|---|
| Station counts | `data/raw/t509/gb/orr_table1410.csv`: ORR table 1410, April 2024 to March 2025, 2,589 rows. Entries and exits together, interchanges in their own column, three-letter station code |
| Timetable | `data/raw/t509/gb/nr_lse/` is **not enough**: 12 operators around London, no stop north of 53.1 degrees, no LNER, Avanti, CrossCountry, TransPennine, Northern or ScotRail |
| Full timetable | not on disk. `https://beta.aubin.app/gtfs/great_britain_gtfs.zip`, about 1 GB with every bus (the URL `calib_lon.py` used). Terms: noritetsu/gtfs_sources.md |
| Reader | `realnet.py`'s `gtfs` adapter; `calib_lon.py` cuts the feed to an operator list (`NR_TOCS`) and groups stops by station code |
| Track | `data/packs/realgraph/gb.rgr` |
| Zones | 62 with country GB in the registry (this includes Northern Ireland, whose railway is separate and not in ORR's table) |

## Steps

1. **Count first, no build.** Cut the full feed to every National Rail operator plus the Underground, trams and light rail. Report lines,
   stopping patterns, stations and trains a day. Stop here if it comes out much bigger than Japan (857 lines, 8,391 stations in T-8215).
2. **Turn trains into lines.** The hard part. British operators run many stopping patterns, some a few times a day. The rule has to group
   near-identical patterns, keep the trains a day at each station, and keep fast trains fast (London - York nonstop must not become a
   stopping train). Check it by trains a day per station, timetable against network: aim for within 10% at the 100 busiest.
   `min_share` and `min_trips` in the current London entry drop rare patterns; at country size that could drop whole intercity services.
3. **Build** the network through T-8215's country steps.
4. **Solve and count** boardings and changes per station on a weekday. A small program for this exists:
   `../artifacts/trainworld/station-ranking/tools/` (`stationcount.rs`, `pack.mjs`, `run.py`). It has only been run on city networks, so
   watch memory. Japan's October network took 14 minutes on 2 workers in the game.
5. **Compare** with ORR.

## Comparing fairly

- **No station count goes into the model**, including through train lengths or frequencies. The all-Japan network's services were sized from
  real counts, so its good Shinkansen figure (0.89 of real) is weaker evidence than it looks.
- ORR's figure is a year of entries plus exits. Halve it, then turn it into a weekday with one factor for all stations, stated.
- ORR covers National Rail only. King's Cross (27.7M) and St Pancras (38.8M) are two rows, and the Underground is in neither. Compare
  with the model's National Rail boardings, without changes from train to train; compare changes with the interchanges column.
- ORR marks many big city stations as adjusted estimates. Keep that flag beside any station that looks wrong.
- Give both the raw result and one scaled to the national total. Report rank match, share within 1.5x, and the top 20 side by side,
  for all stations and for the 30 biggest intercity ones alone. Compare with the city test: rank match 0.79-0.87, 58-66% within 1.5x.

## Done when

There is a table and a plot of modelled against real for Britain's stations, a plain answer on whether intercity stations come out right,
and the cost of doing the next country. If they come out wrong, name the likely cause (trains, fares, or the game's long trips)
without tuning demand to fit.

## After it, if it works

- **India**, for Howrah. The national timetable (NTES, in noritetsu/in_sources.md) has about 10,600 train routes, and noritetsu's
  notes say Kolkata's suburban trains are in it (Mumbai's aren't). Our OSM-built Kolkata network lacks them, which is why Howrah came out
  under 45k boardings in the 12-28 ranking.
- Hard ones: China and Russia had no open timetable in the October survey (noritetsu/gtfs_sources.md); Japan and Korea were partial.
