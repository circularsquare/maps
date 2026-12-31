# Plan: 0.6, the next big update

Kept by the trainworld orchestrator, rewritten in place. **Aim: the evening of January 1 or January 2** (Anita, 12-31: "we should probably aim to get 0.6 out like maybe tomorrow evening or the day after. i feel like theres not much remaining for us to do. i mostly just need to playtest tmr i think to make sure terminals aren't wrong in some weird way").
0.5.2.1 is live since 2026-12-27 17:36 (notes/plan-0.5.2.1.md). State below: 2026-12-31 09:40.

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

What isn't on master when the release is cut (January 1, about midday) goes in the update after; that is decided then, not before.

| Task | For players | State 12-31 09:40 |
|---|---|---|
| T-8548, T-8528 | Last stops show their platform with Exact off; exact lines survive a side switch | landing now |
| T-8484 | Clock button to set a cut line back | long checks |
| T-8494 | Rebuild only some tracks of a piece | under the hood on master, buttons being built |
| T-8371 | Turn back sign and one arrow together | after T-8548 |
| T-8438 | Planned crossovers go with their line | merged and reviewed, one finding, then checks |
| T-8203 1b | Each line stores its own mode | coming onto master; takes a save level, so after part 1 of the 63 |
| T-8473 | Regions cut out of a real network, the picker | Taipei doesn't cut yet; then the picker |
| T-8518, T-8533, T-8515, T-8552 | Real networks: Terminals, sides, comparison, Stockholm | checked, wait for world data's run |
| T-8551, T-8553 | Real ring lines run round; Paris 7 | being built, part 2 of the rebuild |
| T-8554, T-8558, T-8555, T-8556, T-8560, T-8524, T-8559 | Region colors and stars, failed city tag, thinner black middle, world demand curves, daily community updates, effective time panel | being built or planned |

### The order

1. **Today:** the landings above; the 63 in two parts; 8800 rebuilt this evening with everything on master.
2. **Tonight:** release review by area, all 43 held saves, riders on the big save (T-7193), full Rust run, the changelog cut to what a player reads, the list of new texts, phone screenshots (T-8526).
3. **January 1, morning:** one publishable freeze (code, rows, packs, real networks); Anita plays terminals; her look at the phone pictures, new texts and changelog. Cut at about midday on a release branch.
4. **Afternoon:** 15 languages, smoke, memory and speed against 0.5.2.1, zones that moved, playtest list.
5. **Her yeses, together:** the server deploy (6 MB saves, Friends, modded scores hidden, Newest by first share), the publish, the website push (with the sources list).

## What decides when it is ready

1. **Anita has played it.** Terminals, the modes and their prices, long trips, Exact.
2. **Every held save opens and keeps its lines** (43; every sim landing runs a sample, the last whole run was 12-29 03:31).
3. **Old companies survive the new rules**: upkeep is up, and 8 of 2,167 rail lines have a train or more fewer.
4. **Speed and memory** no worse than 0.5.2.1 on the typical and big saves. Not measured for 0.6 as a whole (first demand_mem --next has
   to use the game's riders a car, end of notes/T-8014.md).
5. **Texts**: about three weeks of new strings for Anita, then 15 languages.

## Before publishing

- **The phone**: check the controls and show Anita screenshots (T-8526, she asked to be reminded).
- A game in every language opened once: `sideSwitch.ask` and the other new strings are English only so far. `sideSwitch.ask` comes first: its 15 old translations still expect a side, so they always ask about switching to the right (checks/i18n.mjs reports it).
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

Shared maps, taking turns (T-5138; started 12-31, switched off, her yes); the bus update (T-8317 to T-8320); the itch.io download (T-3988); T-3453, T-2511, T-3413.
