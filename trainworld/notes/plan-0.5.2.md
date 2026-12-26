# Plan: 0.5.2, the next update

Kept by the trainworld orchestrator, rewritten in place. **No date** (Anita, 12-25: "please dont worry much about release timing"): it goes out when the tasks below are on master, the release checks are green, she has tried it and says yes. Don't bring up dates with her unless she asks. What isn't on master when release prep starts goes in the update after; nothing is taken out before that (Anita, 12-25 evening). Live: 0.5.1.1 (freeze 20261223-183010, website 7baf519).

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

| Task | For players | State 12-25 21:45 |
|---|---|---|
| T-7841 | Long trips can be picked in the purpose dropdown | on master, on 8800 |
| T-7818 | A longer platform grows to the free side | on master 580f6f136, full run green |
| T-7831 | One notice with both costs when a construction buys trains | on master 4f9a08c82 |
| T-7828 | Track drawn beside a curve follows it smoothly | on master f0c704bcf, full run green |
| T-7851 | The grey detour text gives the way trains really go (60 of 99 were false) | on master f11f651ee, full run green |
| T-7852 | Trains no longer come back by themselves: T-7739 comes out, as in live | on master 95df2d375, full run green |
| T-7853 | A full track hover names the right kind of track | on master c6170ce81 |
| T-7856 | Pages that can't get graphics at the start are counted | on master 401c96a43 |
| T-7847 | Opening a 0.4 save never makes a line's way longer; a save from 0.5 loses the detours it stored | on master |
| T-7844 | Crossing tracks that don't connect say so | on master af9cf1bb1, full run green |
| T-7845 | A broken line says what's wrong and what to build | on master 0cb2a6cce |
| T-7387 | A minus beside each plus on selected track | on master a6ce08990 |
| T-7830, T-7832 | Paler blue blueprint arrows and station circles | on master |
| T-7836 | Test tour of the detour work, for Anita | done: she tried the gap tour ("all seem fine") and Poland ("seems fine"); the rest is optional |
| T-7738 | Small edits on huge games answer sooner | on master, landing 1 |
| T-7727 | The same edit builds the same crossovers everywhere: stops, waypoints, turned ends, panel, Edit stops | on master, landing 1; landing 2 is for the update after |
| T-7764 | Clicking a one-way station adds only that station; trains the other way go past | on master |
| T-7848 | Any city with track can be deactivated, and a line whose trains run through it goes inactive | on master 60c3d9d58 |
| T-7806 | One straight piece of built track can change its level | on master |
| T-7751 | A broken line runs again once its missing track is drawn | landing 1 on master 6e1aa9084, full run green; the rest stays open |
| T-7858 (P1) | An intercity line keeps its intercity riders when it is changed, or deleted and undone (Anita's playtest) | on master 1294b4771 |
| T-7859 (P1) | A stop taken off and put back costs a line no trains (13 lines on 3 saves lose some, live loses none) | done: rule R113 (Anita 12-26: "ok fine") |
| T-7857 | Hovers and panels say calculating trips until the intercity riders are in (Anita, 12-25) | on master 3e783b10e |
| T-7862 | The one-way hint: "Try: change track direction in Direction view" (Anita, 12-25) | on master 60c3d9d58 |
| T-7860 | No "takes another way" question about a line the change repairs | on master |
| T-7863 | Exact stops on a loop take waypoints and add no stop nobody clicked (Anita's Krakow Line 1) | on master |
| T-7864 | An exact line's ends are where its trains turn; a click changes one stop (javer, Anita) | on master |
| T-7892 | An edit never leaves a crossover no line uses | on master eaa177649 |
| T-7894 | A narrow platform is drawn as narrow as it is | in review; 0.5.2 doesn't wait for it |
| T-7893 | A running train keeps its riders over midnight | in review |
| T-7899 | A crossover's shown price is the price paid | 0.5.2 no longer waits for it (12-26): pricing beside a station needs kept::PriceReader, being built in tree t7899; goes in only if ready before the last of the others |
| T-7902 (P1) | Switching a line to exact stops, or back, keeps its trains running (Anita 12-26) | cause found, being built since 12-26 (Opus, tree t7902); 0.5.2 waits for it |
| T-7908 (P1) | Switching to exact stops leaves ends open to any platform, so no line loses trains | in tree t7902 after T-7902; goes in if its tests pass, old fault |
| T-7906 (P1) | Track made one way under a station across two single tracks keeps its lines (release review) | out of tree t7902: the review found two more cases, about 10 more lines; goes on in its own tree once T-7902 is merged. Not ready when the rest is in: Anita decides, wait or go without |
| T-7907 (P1) | A level rebuild takes only the chosen piece away from the equator (release review) | in tree t7894, lands with T-7894 |
| T-7556 | A platform circle trains can't reach warns on hover | reviewed clean, being merged |
| T-7546 | Track can be drawn onto a planned move | last tests; placing a station onto one stays refused (Anita 12-26) |
| T-7865 (P1) | Points stuck on calculating trips (a player's report) | on master e091e9b04 |
| T-7868 (P1) | Deleting one track of a double keeps the other joined (Lisbon save) | on master |
| T-7871 (P1) | Built track can always be clicked (live since 10-26) | on master 27c8d4608 |
| T-7872 | The curve diamond shows up in dark mode (Anita, from Discord) | on master 5307fbafa |
| T-7873 | Demand circles keep their last colors while calculating (Anita, 12-25) | on master 0415d81d2 |
| T-7875 | Ramp, keep placing and color by distance move into Advanced (Anita, 12-25: "can do whenever") | on master b0640e9c8 |
| T-7877 | Taking a stop off costs a line no trains | on master |
| T-7640 (P1) | Bus lines that suddenly lose money | needs the player's answer; doesn't hold the update |

**Must be answered first:** which of the 95 detours in the held player saves (T-7835) our own load makes; the track lead has it. One of ours holds the update.

In since 15:20: T-7681 L1, T-7829, T-7824, T-7387 L1, T-7821, T-7843, T-6172. In since 12:55: T-7739, T-7801, T-7806 L1, T-7802, T-7785, T-7788, T-7815, T-7816, T-7823, T-7822, T-7834, T-7825, T-7817.

Not in it: new modes and the long trips switch (trips at home, abroad, holiday places, then Europe's border commutes): 0.6.

## Before publishing

- **Time opening three old saves, live against the release build** (polska, game-day-324, Korea), one at a time with nothing else running. The track lead saw 35 > 51 s, 191 > 307 s and 310 > 505 s on 12-25, but with a development build and other work running, so it proves nothing yet. Slower on the release build too: find out why before asking Anita for the yes.
- **Live against new, 12-25, final** (`artifacts/trainworld/scratch/livevsnew/`; 41 held saves, 1,962 lines, by the distance trains really run). Longer: polska Tarnow - Kielce's way back (641.4 > 732.7 km) and game-day-324 line 125's way out (161.8 > 162.7 km). Shorter: game-day-324 line 16 (105.0 > 49.7 out, 138.3 > 50.6 back). None broken in one build and running in the other. **Again on the release build:** point real.mjs at it, delete the real-*-new.json files, run realq2.mjs, then longer.mjs.

- The privacy page: the wording for reports (T-7649, Anita's OK of 12-24) and the two checks in release-findings.md.
- New translations for every string since 0.5.1.1; Anita's OK on new player text.
- World data since the live freeze: newest 20261224-142150. 126 zones moved more than 20% (moved.md in the freeze folder); Afghanistan's trips to
  other zones are up 20-30%. Say so in the notes to players if the final freeze still shows it.
- The server deploy (T-7293, T-7296, T-5868, T-7596's server part) waits for her word. With it: the country, region and continent tables (53 ids added 12-24, uncommitted in shonei-server): 33 Canadian regions and Anse a Galets are missing live, so their points probably miss those boards.
- `release-findings.md`, the loading benchmark against 0.5.1.1, held saves in full.
- Held saves in full: `trainsworld-game-day-324.save` lines 16, 32, 33, 36, 55, 125 load on other routes since T-7618. Accepted 12-24 (L16 runs its saved 50 km where the old search limit gave 105; the others change by 10 s or less; notes/T-7618.md): approve with `--pin "trainsworld-game-day-324.save:16,32,33,36,55,125"`. Its 4,673 m of lost rail was 4,744 m before that (T-7618.md). Full run of 12-25 on master 23:22: those, and polska day 15922 lines 24, 25 and 54; 25 and 54 are the ones T-7847 shortens on purpose, **line 24 is still to be explained** before the release pins it.
- Polska line 24, explained 12-26 (artifacts/trainworld/scratch/line24): T-7661 (b43f4e9a3) stopped adding stops to loops on load, so it has the player's own 22 stops, as in 0.4; 0.5.1.1 added 19. Its 96 km way round (55 in 0.4) is older, live since 0.5: T-7886, not for 0.5.2. `--pin` refuses a changed stop count, and `--all` needs Anita's yes: ask her at release prep (asks: a-2026-12-26-3).

**Before the update is built:** one `edit-work.mjs master --saves big` run against the last release's figures, since builders no longer run the big save (12-24, until T-7775). Allow 10 to 30 minutes.
