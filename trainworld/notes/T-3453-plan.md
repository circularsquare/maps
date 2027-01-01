# T-3453: not worth building, close it

Checked 2027-01-01 on master 6b00a16f1. No code changed.

**A city in a big rail-joined game is no longer squashed. It is drawn larger than it would be alone, and a finer grid makes it slightly smaller.** So there are no landings here.

## What was measured
The game's own schematic code, run in Node on rail only, without opening the game. "Alone" is the same city's stations within 35 km, cut out by my script (not by the game's "Choose cities" cut). Pitches are the schematic's unit of line spacing.

| Save | City | Pitches per km, whole network | Alone | Typical gap to the nearest station, whole | Alone |
|---|---|---|---|---|---|
| North America, day 883 (2,183 stations in its main region) | New York | 17.8 | 14.3 | 18.3 | 15.9 |
| | Mexico City | 9.8 | 5.0 | 12.5 | 6.9 |
| | Los Angeles | 6.2 | 4.1 | 9.8 | 7.4 |
| | Boston | 8.4 | 3.6 | 12.4 | 6.1 |
| | Chicago | 5.7 | 4.0 | 9.3 | 8.2 |
| | Washington | 7.5 | 4.7 | 11 | 6.9 |
| player-big (4,701 stations, one region) | Cairo | 15.6 | 8.5 | 12 | 7.1 |
| | Riyadh | 9.5 | 6.5 | 9.3 | 6.5 |
| | Amman | 14.1 | 6.0 | 11 | 5 |
| | Jeddah | 11.0 | 6.6 | 10.3 | 6.6 |
| | Jerusalem | 25.5 | 7.6 | 13.4 | 4.7 |
| | Dammam | 10.2 | 6.7 | 9 | 6 |
| Real New York joined by rail to Los Angeles (made up, to copy the complaint of 2026-11-16) | New York | 21.3 | 14.8 | 12.1 | 8.7 |

- Every city is turned less than 5 degrees. In the New York to Los Angeles case New York is turned 1 degree; on 2026-11-16 it lay along a diagonal.
- The error in each hop's direction is about the same as alone (median 11-20 degrees either way).
- New York's harbour, rivers and Sound are readable on the continent map, with no station off its land.

**What is still worse than alone:** some cities are enlarged unevenly, centre more than outskirts (Jerusalem and Amman most; New York and Jeddah not at all). Narrow rivers are not drawn on a map over 600 km across.

Pictures, whole network on the left and the same city alone on the right:
- `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\schemplan\na-nyc.png`
- `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\schemplan\big-jeru.png`

**Why it changed:** probably the later work that gives busy centres more room (T-3345, T-2609, T-2625, T-2246) and holds water gaps (T-3839). I didn't test which one did it.

## Options weighed

| Option | Drawing time | Code | What it buys |
|---|---|---|---|
| **Close it** | none | one clause in a doc | |
| Twice as fine a grid everywhere on big maps | the sheet step on player-big 3.8 s to 11.1 s (measured); the later line step would have about 4 times the grid points (not timed) | one or two numbers | Nothing wanted: Cairo 13.1 pitches per km instead of 15.6, hop directions no better, 2 folds in the sheet. Jerusalem's shape slightly truer. |
| Finer grid only near dense cities | not measured | a second cell size in every step that reads the sheet's dense grid, and in the WASM solver | At best what the row above buys |
| Each city on its own sheet, joined to the big one | not measured | a redesign, a day or more: lines and coasts have to meet across sheets | Cities exactly as alone |

A player who wants a city exactly as it is alone already has "Choose cities" (T-3409).

## To close it
- TASKS.md (orchestrator): close T-3453 with the first bold line above.
- `trainworld/docs/ui-diagram.md`, "Regions": "on one sheet with the coarse grid as before (T-3453 is a finer grid near dense cities)" becomes "on one sheet with the coarse grid; its cities still get at least the room they get alone (T-3453, measured 2027-01-01)". It can go with the next landing that touches that file.
- `notes/player-bugs-2026-12-23.md` files "Schematic strays from the map" (two players) under T-3453. That is about the schematic's shape against the real map, which a finer grid doesn't change, so it needs another home or its own entry. I couldn't find the players' own words.

## Limits of this check
Rail only, two saves and one made-up network. No game was opened. The scripts are in `artifacts/trainworld/scratch/schemplan/` (`run.mjs`, `join.mjs`, `water.mjs`).

VERDICT: simplest (build nothing)
