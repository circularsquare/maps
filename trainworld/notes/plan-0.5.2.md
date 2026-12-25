# Plan: 0.5.2, the next update

Kept by the trainworld orchestrator, rewritten in place. Aim told to Anita 12-25: out 12-28 to 12-30; what hasn't landed by the evening of 12-27 goes in the update after. Live: 0.5.1.1 (freeze 20261223-183010, website 7baf519).

## The aim

What 0.5.1 broke or left rough for players, and stop edits that don't stop a line. The new modes stay hidden until 0.6 (T-7581).
Anita, 12-25: "the stuff we're working on now can go in as like 0.5.2 or something... and then the new long trips / demand changes should ideally go in 0.6, alongside new modes. so like, a bit longer term. itll be a big update".

## In already (56 changelog items shown, 12-25)

Editing stops doesn't stop a line (T-7618), stops added by quick clicks (T-7575) and always going in (T-7726), a loop keeps its stops (T-7661), a removed port
leaves its lines (T-7699), quicker stop and waypoint hovers (T-7724, T-7735, T-7777 landing 1), waypoints near a dead end (T-7447), why an end uses one platform (T-7766),
delete takes the clicked stretch (T-7762), passing tracks near a branch (T-7631, T-7667), no freeze when terrain loads around blueprints (T-7737), curves near
stations (T-7617), lines at a junction keep their headway (T-7654), waits at the ends listed (T-7200), timetable fixes (T-7544, T-7586), cities made inactive
(T-7505, T-7740), date kept after Calculate trips (T-7743), a game that stops opens lighter (T-7759, T-7765), lines vanishing from the map (T-7650, not proven),
schematic picture crash (T-7716, never reproduced), corner gaps (T-7672), the Vehicles list (T-7679), advanced track settings on phones (T-6368), long
backups removed after 30 days (T-7596), ferries around land (T-7622, T-5909). World: Nepal and Bhutan, Finnish and Russian commutes, Mettmann and Erding.

## Still wanted in it

| Task | For players | State 12-25 12:55 |
|---|---|---|
| T-7681 | A long detour is named in the line view, with a button that shortens it | landing 1 misses some detours, being fixed; landing 2 (button) after T-7727 C, may wait |
| T-7739 | Lines get their trains back when track is freed | review fixes, then full checks |
| T-7815, T-7816 | Active cities in the theme color, short Cities list, a box to deactivate cities | texts and screenshots |
| T-7823 | Terrain colors stronger in dark mode while building | with T-7815 |
| T-7822 | Double click an attraction to open its Wikipedia page | built, lands next |
| T-6172 | Construct button for a whole selection | planned; starts when t7681 frees its files |
| T-7817 | Smoother map in big saves | landing 1 in; landing 2 (bubbles) after T-7788 |
| T-7801 | Double track joins two branches when zoomed out | landing 2 in closing checks |
| T-7818 | A longer platform grows to the free side | after T-7802 |
| T-7738 | Small edits on huge games answer sooner | landing 1 in; 2 and 3 to come, may wait |
| T-7727 B | Waypoints build the crossovers they need, like stops | C first; may wait |
| T-7785 | A waypoint survives saving while its line is broken | being built |
| T-7764 | Trains skip a stop with no platform on their side | being built |
| T-7640 (P1) | Bus lines that suddenly lose money | needs the player's answer; doesn't hold the update |

Not in it: new modes and the long trips switch (trips at home, abroad, holiday places, then Europe's border commutes): 0.6.

## Before publishing

- The privacy page: the wording for reports (T-7649, Anita's OK of 12-24) and the two checks in release-findings.md.
- New translations for every string since 0.5.1.1; Anita's OK on new player text.
- World data since the live freeze: newest 20261224-142150. 126 zones moved more than 20% (moved.md in the freeze folder); Afghanistan's trips to
  other zones are up 20-30%. Say so in the notes to players if the final freeze still shows it.
- The server deploy (T-7293, T-7296, T-5868, T-7596's server part) waits for her word. With it: the country, region and continent tables (53 ids added 12-24, uncommitted in shonei-server): 33 Canadian regions and Anse a Galets are missing live, so their points probably miss those boards.
- `release-findings.md`, the loading benchmark against 0.5.1.1, held saves in full.
- Held saves in full: `trainsworld-game-day-324.save` lines 16, 32, 33, 36, 55, 125 load on other routes since T-7618. Accepted 12-24 (L16 runs its saved 50 km where the old search limit gave 105; the others change by 10 s or less; notes/T-7618.md): approve with `--pin "trainsworld-game-day-324.save:16,32,33,36,55,125"`.

**Before the update is built:** one `edit-work.mjs master --saves big` run against the last release's figures, since builders no longer run the big save (12-24, until T-7775). Allow 10 to 30 minutes.
