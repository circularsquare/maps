# T-8248 plan: real networks open without capacity alerts or repeated line names

VERDICT: simplest. Two steps at the end of the real-network build, in one new file. No list of cities, no change to the game, no save format change.
Measured 2026-12-29 on the 42 files in `data/packs/real` with a scratch probe (`artifacts/trainworld/scratch/t8248`). No browser.

## Rules
1. **A city opens with no place in the Issues list.** After its trains are set, the build takes trains off, one at a time, until nothing a line waits at is over 90% full.
2. **Lines that share a name in a city are told apart by their two end stations.** The code stays on the bullet.

## What an alert means
- `app/src/ui/TroubleList.tsx` `itemsOf`: a row is a place over 100% or holding a whole train (red), or from 90% with a wait of 2 s or more (orange). One row per kind and nearest station.
- The places come from `TrackApi.markers(level)` (`sim/src/track/wasm/service.rs`), so `markers` plus those two tests lists the rows without a browser.
- The settle (`world/settle.rs`, `capacity/fill.rs`) already cuts a line's trains an hour until its fullest place is exactly full. The trains stay, and wait. That is why places stand at 100% with waits of 2 to 10 minutes.
- `held_high` and `derive_s` in `realauto.py` are only read from the log for the report. Nothing acts on them.

## Counts at the opening hour (07:00, high demand)
133 rows in 18 of 42 cities: mos 26, sai 19, ber 15, lon 14, osa 10, mel 9, sha 9, hij 6, cho hon nyc par tyo 4 or fewer, chs 3, gua hag ist ngo 1. At medium demand 6 cities, at low none. Only 2 rows are red (London: Aldgate, Vauxhall).

| Rows | Cause | Example |
|---|---|---|
| 99 | Merges: lines sharing a track are given, together, all the trains it can carry. Trains an hour come from the map's `interval` or a default by kind of line. `trim_lines` (`realcorridors.py:1268`) already trims to 90%, but on an estimate that misses merges, turning and one-track stretches. | Moscow, Lobnya 26.7 an hour |
| 23 | Turning: one platform turns 15 trains an hour. `realsave.rs` gives a terminal only to dead ends, so a line ending mid-network turns on one. The rest are two-platform ends at about 28 an hour. | Hiroden-honsha-mae; Schoeneweide |
| 11 | One-track stretch at an end: the crossover is over 450 m from the platform (`throat.rs` `THROAT_MAX_M`), so the stretch between counts as single track, about 11 trains an hour each way. | Centrair |

**Against the counts seen on 8800:** Moscow 26 and Hiroshima 6 agree. Hong Kong 16 against 4: in the picture its trips are nearly worked out, so the other 12 are most likely crowded-line rows, which come from riders and not from the build. Not checked. This plan does not remove those. Berlin 13 against 15: not explained. Its file copied from 8800 also gives 15. Two pairs of rows are "S X" beside "X" (Greifswalder Strasse, Landsberger Allee), which may be one row each in the game.

## Fix 1: trains that fit
New `sim/src/real_finish.rs`, beside `joined_names.rs`; called in `realsave.rs` after `w.allocate_unallocated()`, before `save::encode`.
- For each demand level, take the places that limit a line, are over 90% and make trains wait 2 s or more, fullest first. Take one train from the capped line with the most trains an hour there (two from a ring run both ways, never the last), until the place's load is 90%. Apply all as one batch of `Op::TrainCounts`. Repeat until none is left.
- Tried on all 42 files: 133 rows to 0, in 1 to 8 rounds, under 25 s a city (London 67 s with loading). Stop with an error after 40 rounds.
- **Cost over the 18 cities:** trains 13,928 to 13,427 (-3.6%), train-km an hour -0.7%. It is small because the removed trains were mostly waiting. All lines still run. Riders not measured.
- **Worst cases:** 186 lines lose trains. Melbourne's City Circle loses 71% of its trains an hour, one London Southeastern pattern 55%, Osaka's S 51%. Taking from the line that keeps the largest share instead spreads this but costs more train-km (Melbourne -4.0% against -1.0%).
- **Not chosen:** a terminal at every line end. Hiroshima still has 4 rows, Nagoya its 1, and it adds $402M and $885M of building.
- The build prints the rows left at each level, and `realauto.py` `report` puts them in `auto_<city>.json`. `pass` needs 0. This is the standing list of alerts per city.

## Fix 2: names
309 names are shared by 935 of 1,840 lines, in 39 of 42 cities.
- 206 are patterns of one line: 115 with a short run inside another, 80 branches, 11 with the same stops.
- 103 (26 cities) hold lines with no stretch in common: another operator's same code, or separate parts of one line.
- 59 of the names have lines in different colours. Nothing else in the Lines tab tells them apart (`LinesTab.tsx:415` shows bullet and name).

Rule, for a name two or more lines share: name = code, first station - last station (each up to any " / "); `symbol` = the code, so the bullet is unchanged. A name that already holds " - " stays. Where names are still equal, those with fewer stops than the longest get " express".

| Now | Then |
|---|---|
| JC, JC (Nagoya) | JC Nakatsugawa - Nagoya; JC Tadachi - Nagoya |
| E, E (Nagoya) | E Kintetsu-Nagoya - Ise-Nakagawa; E Kanayama - Nagoyako |
| L, L (Hiroshima) | L Hiroden-honsha-mae - Miyuki-bashi; L Inari-machi - Kanayama-cho |
| EAL, EAL (Hong Kong) | EAL Lok Ma Chau - Admiralty; EAL Lo Wu - Admiralty |
| 6, 6 (Berlin) | 6 Hauptbahnhof - Hohenstuecken Nord; the same with " express" |

- Left: 59 lines in 29 sets keep an equal name (true doubles such as Chengdu 19, or three patterns between the same ends). Leave them.
- Half the new names are over 33 characters, one in ten over 53, so the Lines tab cuts them. The start shows, and the bullet has the code.
- Set `symbol` only where the bullet would show the old name whole (`lineLetter.ts`: up to 5 capitals or digits). Other names keep their first letter.

## Readers of what changes
- Names: `line_colour` and `palette_names` (`realsave.rs`) must see the code, so rename after colours are picked. `save_service` (`realauto.py:1787`) compares names with the shipped file and would call every renamed route lost: read the symbol where there is one. `readsave.py` already gives it. `routes_lost` and `line_key` read the net file, unchanged. `detours` prints the new name.
- Train counts: `_real_track.json`, `<city>_holds.json` and the "slow" figures are written after this step, so they follow. `real_start_tests.rs` counts running lines, not trains.

## Tests
- Rust, in `real_finish.rs`: a small network given too many trains ends with no row at any level and every line with a train; the name rule on the five examples and one equal-ends set.
- Python: `save_service` treats "JC Nakatsugawa - Nagoya" with symbol JC as route JC.
- After the rebuild: old against new per city for lines running, trains, train-km and rows.

## What the player sees
A new game with a real network has no capacity rows on opening. Some busy lines have fewer trains, and trains don't queue. Lines with one code show where they run. Games already started don't change.

## Rebuild and shared files
- All cities with build inputs, once, with T-8256 and T-8257. 14 files have no inputs in `t8193/out`: cai cho hag lon nyc par qin sdj seo shy sin tia tor tyo. Rows in 6 of them (cho hag lon nyc par tyo). Both steps work on a finished file, as the probe did, so `realsave --resave` can call them behind a flag. Its check that trains and names stay the same then compares after the step.
- Shared with T-8256 and T-8257: `realsave.rs` (T-8256 before the turnback loop, T-8257 right after it, this after trains are given out), `pipeline/realauto.py`, `docs/architecture.md` "Real networks".
- None of T-8252's files (`save.rs`, `runs.rs`, `wasm/saves.rs`, `wasm/lines.rs`).
