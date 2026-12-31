# Plan: 0.6, the next big update

Kept by the trainworld orchestrator, rewritten in place. **No date.** Smaller updates may go out before it when Anita calls one.
0.5.2.1 is live since 2026-12-27 17:36 (notes/plan-0.5.2.1.md). State below: 2026-12-31 04:30.

## The aim

The new modes and the new long trips, together (Anita, 12-25: "the new long trips / demand changes should ideally go in 0.6, alongside
new modes ... itll be a big update"). Anita, 12-30: "its still far away and we dont have to think about exact dates or exact tasks in or
out but at a high level start thinking". What misses it is decided when release prep starts.

## On master

- The new long trips (code b9808a32b, rows 1996bff4d) and the new train numbers.
- The new modes: cable cars with straight cables, maglev, the Modes window, running costs, old lines offered Metro on first load. The
  switch that hid them is gone (T-7795).
- Track: waypoints work like stops, ramps clear of crossings, flat track over small water, planned lines and stations on moved track.
- Terminals (T-7911 and what followed), Exact stops as one list (T-8202), passing tracks: the slower line takes them where both stop
  (T-7193). Trains turn back beside a station on its other tracks (T-8476). No refusal near a piece's end (T-6660). Lines under about
  1 km get both platforms (T-8530).
- Speed of edits: one way for a long line in seconds (T-8418), waypoints on stopped lines (T-8460), a stop click keeps moved track (T-8417).
- Track across the 180th meridian (T-4248). Flat track keeps off rivers wider than 100 m where it can (T-8468).
- Exact timetables: stop times, a train count each way, changes that work or say why (T-8314, T-8454, T-8458, T-8461).
- Real networks picked on a map in the New game window (T-8472), one network at a time so far.
- Her list of 12-30: travel time map that follows the mouse, Modes window, no ticks, buildings up to 200 points, deactivated cities say so,
  x on banners, quiet achievements, speed limit discount, help window with the Demand window, stripes and dots on rubber-tired lines and
  monorails, community cards with the game version.
- Achievements, the hat shop, mods, name settings, Taiwan as one real network, 61 real cities rebuilt with right names and stop order.
- Friends: game and server parts written, off (T-3850).

## Being finished now

| Task | For players | State |
|---|---|---|
| T-8399, T-8278 | Planning doesn't move running trains; platform picks look both ways | landing |
| T-8473 | Any mix of real cities and regions in one game (hers) | joining networks is landing; cutting at region edges and the window's part are planned |
| T-8498 | Exact stops: a stop past the last one extends the line, the circle you press is the one that lights (hers) | being mended, then lands |
| T-8371 | Turn back signs and arrows together | after T-8498; its second half waits for her answer on one arrow or two |
| T-8484 | Red number at the track's limit, clock button to set a cut line back (hers) | red number in; the button after T-8399 |
| T-8494 | Rebuild only some tracks of a bundle, and as rubber tire, maglev or monorail (hers) | picking them is in; two parts left |
| T-8511 | Demand window with a map of trips between countries (hers) | in; the map's data comes with the next freeze |
| T-8203, T-8438 | Each line stores its own mode; planned crossovers go with their track | written, to bring onto master |
| T-8492, T-8527 | Both platforms at a mended line's ends; the station panel lists only lines that stop there | being built |
| T-8503, T-8508, T-8405, T-8533, T-8518 | Real networks: Shanghai Line 4, two lines at half service, trams and trains on their own side | wait for the end of the Europe data run |
| T-8515 | A rebuilt real network that lost many trains is refused | after those; then all 63 networks are rebuilt once |
| T-8524 | Shared games update themselves once a day (her idea) | waits for her answer on the default |

## What decides when it is ready

1. **Anita has played it.** Terminals, the modes and their prices, long trips, Exact.
2. **Every held save opens and keeps its lines** (43; every sim landing runs a sample, the last whole run was 12-29 03:31).
3. **Old companies survive the new rules**: upkeep is up, and 8 of 2,167 rail lines have a train or more fewer.
4. **Speed and memory** no worse than 0.5.2.1 on the typical and big saves. Not measured for 0.6 as a whole (first demand_mem --next has
   to use the game's riders a car, end of notes/T-8014.md).
5. **Texts**: about three weeks of new strings for Anita, then 15 languages.

## Before publishing

- **The phone**: check the controls and show Anita screenshots (T-8526, she asked to be reminded).
- A game in every language opened once: `sideSwitch.ask` and the other new strings are English only so far.
- The server deploy, one yes for all of it: 6 MB saves (T-8270), Friends, modded scores hidden (T-8264).
- A new freeze, its rows and packs together (T-7995's lesson: code, rows and freeze from one base), the trials of `docs/orchestrator/publish.md`.
- Changelog: over 260 lines waiting, to be cut to what a player reads; c014, c015, c042 looked at again; lines that shipped in 0.5.2.1 stay
  hidden. Owed: T-7781's line (area track), "pointing at a waypoint draws the route the line would take without it".
- Anita OKs the new texts (`artifacts/trainworld/new-text-2026-12-27.txt`, still to be completed from notes/orch11-left-2026-12-30.md) and
  the start-menu line.

## Can go either way

All of Japan as one network (T-8425, her look at the counts first), driving in the hills (T-7723) and border trips (T-7559) with world
data's next pack run, trams and main trains on their own side in real networks (T-8405) if the rebuild shows trouble.

## After it

Shared maps, taking turns (T-5138); the bus update (T-8317 to T-8320); the itch.io download (T-3988); T-3453, T-2511, T-3413.
