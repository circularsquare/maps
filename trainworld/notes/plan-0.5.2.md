# Plan: 0.5.2, the next update (name not settled)

Kept by the trainworld orchestrator, rewritten in place. No date: Anita hasn't named one. Live: 0.5.1.1 (freeze 20261223-183010, website 7baf519).

## The aim

What 0.5.1 broke or left rough for players, and stop edits that don't stop a line. The new modes stay hidden until 0.6 (T-7581).

## In already (34 changelog items for players)

Cities can be made inactive (T-7505), curves near stations (T-7617), stops added by quick clicks (T-7575), Expand all names the stations with no room
(T-7675), the Vehicles list (T-7679), passing tracks next to a crossover or branch (T-7631), ferries around land (T-7622, T-5909), timetable fixes
(T-7544, T-7586), long backups removed after 30 days (T-7596), reports that say what the map showed (T-7665), first click after Make line (T-7680).

## Still wanted in it

| Task | For players | State 12-24 17:00 |
|---|---|---|
| T-7618, T-7639 | Editing stops doesn't stop a line | landed 12-24; one line of the big save hovers slower (T-7724) |
| T-7654 | Lines at a junction keep their own headway | landed 12-24 |
| T-7671 | A clearer alert where a line ends on bare track | landed 12-24 |
| T-7677 | No false "figures stopped" notice | landed 12-24 |
| T-6368 | Advanced track settings on an upright phone | landed 12-24 |
| T-7681 | A long detour is named, with help | planned and checked |
| T-7650 (P1) | Lines vanish from the map while clicking | landed 12-24; not proven on an affected computer, the reports of this release say if it happened |
| T-7716 (P1) | Saving the schematic picture crashes | landed 12-24 (picture made in strips); the crash itself was never reproduced |
| T-7640 (P1) | Bus lines that suddenly lose money | needs a player's answer, or T-7693's finding |
| T-7200, T-7725 | How long trains wait at the ends; shorter hover for reversing trains | landed 12-24 |
| T-7726 | A stop you add always goes in | landed 12-24 |
| T-7727 | Waypoints act like stops; crossover price shown in Edit stops | three landings planned; A next, B after T-7447's leftover |
| T-7661 | A line made into a loop keeps its stops | review fixes, then the full suite |
| T-7699 | Removing a port takes that stop off its lines | in work |
| T-7672 | Gaps in drawn lines at sharp corners | in work; Anita judges the pictures |
| T-7729, T-7733 | "Money stands still." out again; lasting intercity note on phones | not started; both before this release |
| T-7628 | Lost map graphics | count on 12-25 UTC says whether more is needed |

## Before publishing

- The privacy page: the wording for reports (T-7649, Anita's OK of 12-24) and the two checks in release-findings.md.
- New translations for every string since 0.5.1.1; Anita's OK on new player text.
- World data since the live freeze: newest 20261224-142150. 126 zones moved more than 20% (moved.md in the freeze folder); Afghanistan's trips to
  other zones are up 20-30%. Say so in the notes to players if the final freeze still shows it.
- The server deploy (T-7293, T-7296, T-5868, T-7596's server part) waits for her word.
- `release-findings.md`, the loading benchmark against 0.5.1.1, held saves in full.
- Held saves in full: `trainsworld-game-day-324.save` lines 16, 32, 33, 36, 55, 125 load on other routes since T-7618. Accepted 12-24 (L16 runs its saved 50 km where the old search limit gave 105; the others change by 10 s or less; notes/T-7618.md): approve with `--pin "trainsworld-game-day-324.save:16,32,33,36,55,125"`.
