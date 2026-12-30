# Plan: 0.6, the next big update

Kept by the trainworld orchestrator, rewritten in place. **No date.** Smaller updates may go out before it when Anita calls one.
0.5.2.1 is live since 2026-12-27 17:36 (notes/plan-0.5.2.1.md). State below: 2026-12-30 14:45.

## The aim

The new modes and the new long trips, together (Anita, 12-25: "the new long trips / demand changes should ideally go in 0.6, alongside
new modes ... itll be a big update"). Anita, 12-30: "its still far away and we dont have to think about exact dates or exact tasks in or
out but at a high level start thinking". What misses it is decided when release prep starts.

## On master

- The new long trips (code b9808a32b, rows 1996bff4d) and the new train numbers.
- The new modes: cable cars with straight cables, maglev, the Modes window, running costs, old lines offered Metro on first load. The
  switch that hid them is gone (T-7795).
- Track: waypoints work like stops, ramps clear of crossings, flat track over small water, planned lines and stations on moved track.
- Terminals, landings 1 to 6 with T-8370 and T-8188 (T-7911). Exact stops as one list (T-8202).
- Exact timetables: stop times, changes that work or say why (T-8314, T-8454, T-8458).
- Achievements, the hat shop, mods, name settings, Taiwan as one real network, 61 real cities rebuilt with right names and stop order.
- Friends: game and server parts written, off (T-3850).

## Being finished now

| Task | For players | State |
|---|---|---|
| T-8466 | A held Korea save opens again | being mended, blocks the release |
| T-8461 | Exact: a train count for each way | to land |
| T-7193 | Where both stop, the slower line takes the passing track | closing checks, then lands |
| T-8418 | Making a long line's track one way is quick; the over an hour rule | review points being mended |
| T-8460 | A waypoint on a stopped line comes within seconds | being built |
| T-8417 | A stop click keeps the track you moved | last game run and review |
| T-6660 | No refusal near the end of a track piece | being built |
| T-4248 | Track across the 180th meridian, the map | to land |
| T-8371 | Turn back signs and arrows together | after T-8418 |
| T-8468 | Flat track rarely crosses rivers wider than 100 m | simple version, being built |
| T-8472, T-8473 | Real networks picked on a map, any mix of regions (hers, 12-30) | window ready, waits for the China run; mixing left- and right-hand cities being built, three more steps to plan |
| T-8470 | Real networks use each line's own mode (hers, 12-30) | code ready, then a rebuild of the cities |
| T-8476 | Trains turn back beside a station on the other two tracks (hers, 12-30) | being built |
| T-8469 | No tick for settings, achievement sound at 60% (hers, 12-30) | in |
| T-8478 | Modes window narrower, new colors (hers, 12-30) | in |
| T-8482 | Travel times follow the mouse, longer color scale, no long first wait (hers, 12-30) | first of three steps built |
| T-8483 | The map says when a city is deactivated (hers, 12-30) | planned, after T-8482 |
| T-8484 | Red number at the track's limit, clock button that sets a cut line back, weekend headways fixed (hers, 12-30) | first of four steps being built |
| T-8481 | Station buildings up to 200 points (hers, 12-30) | built |
| T-8479 | Clicking for a quad's other two tracks joins the station there | built |
| (no task yet) | Real networks lost 28% of their trains since 12-29 | being diagnosed, must be settled before 0.6 |

## What decides when it is ready

1. **Anita has played it.** Terminals, the modes and their prices, long trips, Exact.
2. **Every held save opens and keeps its lines** (43; last whole run 12-29 03:31, before the Korea crash).
3. **Old companies survive the new rules**: upkeep is up, and 8 of 2,167 rail lines have a train or more fewer.
4. **Speed and memory** no worse than 0.5.2.1 on the typical and big saves. Not measured for 0.6 as a whole (first demand_mem --next has
   to use the game's riders a car, end of notes/T-8014.md).
5. **Texts**: about three weeks of new strings for Anita, then 15 languages.

## Before publishing

- The server deploy, one yes for all of it: 6 MB saves (T-8270), Friends, modded scores hidden (T-8264).
- A new freeze, its rows and packs together (T-7995's lesson: code, rows and freeze from one base), the trials of `docs/orchestrator/publish.md`.
- Changelog: over 260 lines waiting, to be cut to what a player reads; c014, c015, c042 looked at again; lines that shipped in 0.5.2.1 stay
  hidden. Owed: T-7781's line (area track), "pointing at a waypoint draws the route the line would take without it".
- Anita OKs the new texts (`artifacts/trainworld/new-text-2026-12-27.txt`, still to be completed from notes/orch11-left-2026-12-30.md) and
  the start-menu line.

## Can go either way

All of Japan as one network (T-8425, her look at the counts first), driving in the hills (T-7723) and border trips (T-7559) with world
data's next pack run, trams and main trains on their own side in real networks (T-8405).

## After it

Shared maps, taking turns (T-5138); the bus update (T-8317 to T-8320); the itch.io download (T-3988); T-3453, T-2511, T-3413.
