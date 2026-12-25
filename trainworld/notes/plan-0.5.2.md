# Plan: 0.5.2, the next update (name not settled)

Kept by the trainworld orchestrator, rewritten in place. No date: Anita hasn't named one. Live: 0.5.1.1 (freeze 20261223-183010, website 7baf519).

## The aim

What 0.5.1 broke or left rough for players, and stop edits that don't stop a line. The new modes stay hidden until 0.6 (T-7581).

## In already (59 changelog items)

Cities can be made inactive (T-7505), curves near stations (T-7617), stops added by quick clicks (T-7575), Expand all names the stations with no room
(T-7675), the Vehicles list (T-7679), passing tracks next to a crossover or branch (T-7631), ferries around land (T-7622, T-5909), timetable fixes
(T-7544, T-7586), long backups removed after 30 days (T-7596), reports that say what the map showed (T-7665), first click after Make line (T-7680).

## Still wanted in it

| Task | For players | State 12-24 19:40 |
|---|---|---|
| T-7618, T-7639 | Editing stops doesn't stop a line | landed 12-24; one line of the big save hovers slower (T-7724) |
| T-7654 | Lines at a junction keep their own headway | landed 12-24 |
| T-7671 | A clearer alert where a line ends on bare track | landed 12-24 |
| T-7677 | No false "figures stopped" notice | landed 12-24 |
| T-6368 | Advanced track settings on an upright phone | landed 12-24 |
| T-7681 | A long detour is named in the line view, with a button that shortens it | her yes 12-24 19:48, wanted in this update; plan being finished, then its check and her OK on the texts |
| T-7650 (P1) | Lines vanish from the map while clicking | landed 12-24; not proven on an affected computer, the reports of this release say if it happened |
| T-7716 (P1) | Saving the schematic picture crashes | landed 12-24 (picture made in strips); the crash itself was never reproduced |
| T-7640 (P1) | Bus lines that suddenly lose money | needs a player's answer, or T-7693's finding |
| T-7200, T-7725 | How long trains wait at the ends; shorter hover for reversing trains | landed 12-24 |
| T-7726 | A stop you add always goes in | landed 12-24 |
| T-7727, T-7447 | Waypoints act like stops; crossover price shown in Edit stops | A landed; T-7447 in its tests; B next, C may wait |
| T-7661 | A line made into a loop keeps its stops | landed 12-24 |
| T-7699 | Removing a port takes that stop off its lines | landed 12-24 |
| T-7672 | Gaps in drawn lines at sharp corners | landed 12-24, she saw the pictures |
| T-7729, T-7733 | "Money stands still." out again; lasting intercity note on phones | landed 12-24 |
| T-7628, T-7759 (P1) | Lost map graphics: a computer opens lighter next time | plan in two landings (T-7759 lower quality drawing, T-7765 fewer cores then no trips), second check running; texts asked 12-24 |
| T-7724, T-7744 | No long waits when pointing at a stop or waypoint | T-7724 being built, T-7744 planned; both before T-7727 B |
| T-7739 | Lines get their trains back when track is freed | her yes; after T-7661 |
| T-7740 | Deactivating cities saves a viewed network first | landed 12-24 |
| T-7762 | Delete takes the stretch that was clicked | being checked |
| T-7667 | Passing tracks aren't laid where they can't join the line | being built |
| T-7774, T-7772 | Mettmann (near Dusseldorf) and Erding (near Munich airport, 135,000 people) are in a region again | world data rebuilds both tonight; 8800 waits for that second freeze, not 20261224-212851 (Nepal, Bhutan, Finland, Russia) |

## Before publishing

- The privacy page: the wording for reports (T-7649, Anita's OK of 12-24) and the two checks in release-findings.md.
- New translations for every string since 0.5.1.1; Anita's OK on new player text.
- World data since the live freeze: newest 20261224-142150. 126 zones moved more than 20% (moved.md in the freeze folder); Afghanistan's trips to
  other zones are up 20-30%. Say so in the notes to players if the final freeze still shows it.
- The server deploy (T-7293, T-7296, T-5868, T-7596's server part) waits for her word. With it: the country, region and continent tables (53 ids added 12-24, uncommitted in shonei-server): 33 Canadian regions and Anse a Galets are missing live, so their points probably miss those boards.
- `release-findings.md`, the loading benchmark against 0.5.1.1, held saves in full.
- Held saves in full: `trainsworld-game-day-324.save` lines 16, 32, 33, 36, 55, 125 load on other routes since T-7618. Accepted 12-24 (L16 runs its saved 50 km where the old search limit gave 105; the others change by 10 s or less; notes/T-7618.md): approve with `--pin "trainsworld-game-day-324.save:16,32,33,36,55,125"`.

**Before the update is built:** one `edit-work.mjs master --saves big` run against the last release's figures, since builders no longer run the big save (12-24, until T-7775). Allow 10 to 30 minutes.
