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
| T-7906 (P1) | Track made one way under a station across two single tracks keeps its lines (release review) | next update, not 0.5.2 (Anita 12-26 to the track lead, "yea"); plan and test patch come with tree t7902 |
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

## Before publishing (live list, 12-26 13:15; tick here, read this before starting any check)

Release branch: tree `rel052`, branch `tw/rel052`, cut at 3d8afa804 (sim = c74054a17, --full green). Freeze 20261225-120044. Logs: artifacts/trainworld/scratch/orchestrator/rel052/.

**Done**
- Full Rust run on the release sim: 1,430 + 1,763, none failed.
- Release review of the last landings: half b "ship", half a one finding, T-7917 (drawing with a move open), next update.
- Edit work on the big save against 12-24's master (about 0.5.1.1): 52% fewer instructions over 69 steps, none worse.
- All in-game strings and changelog lines OK'd by Anita; start-menu line hers. Changelog is on the release branch. New zones picture and moved.md were told to her.
- Server deploy: went out 12-24 and 12-25. None needed.
- **Held saves: the ten differences are all explained and accepted, don't look into them again.** game-day-324 lines 16, 32, 33, 36, 55, 125 and its lost rail: T-7618, accepted 12-24. Polska (day 15922) 25 and 54: T-7847 shortens them on purpose. Polska 24: T-7661 gives it the player's own 22 stops, Anita 12-26 ("i think so?", a-2026-12-26-3); it stays listed as one failure, because only `--all` could pin a changed stop count. The other nine get pinned 12-26.
- Translations (T-7905 round 2): 15 languages, read by Neon, faults fixed, `--stale` and typecheck ok, committed on tw/rel052.
- riders_check, the live freeze against 20261225-120044 (artifacts/trainworld/review/riders-20261225-120044.md): rail trips on the real starts it ran move by at most 0.5% (Moscow, Saint Petersburg; Russian commutes changed), no line by 20%. 13 real starts not run, as the tool lists.
- Held saves after the pins (12-26 13:31, held-saves2.log): 41 saves, 1,849 lines, 1 failure, Polska 24, the accepted one.
- Real network starts (`realnet.py resave` on 20261225-120044): 41 starts, 1832 of 1838 lines run -> C:\Users\anita\projects\maps\artifacts\trainworld\publish\20261225-120044\starts
- T-7914 (demand bubbles while a save opens) and T-7915 (the smoke's time limit on them): master b6aec2b92 and 24c489a6c, on tw/rel052 as 1e10eba50 and debd6c850. New York save, first opening: gray after 7.2 s from the city's data (53-56 s before), reopening in color after 0.1 s (74-78 s). **Gray only; early colors are T-7919 (Anita 12-26: "ok, option 1").** A second save in the same tab stays blank until its figures, as live (T-7920).
- **Final build**: debd6c850 on 20261225-120044, artifacts/trainworld/publish/20261225-120044/dist (14:03). Smoke 35 of 35, 356 s (rel052/smoke-final.log). `--leaks`: five rounds the same. 8800 is on 24c489a6c, the same code on master.
- Short agent try of 8800 (12-26 14:14, artifacts/trainworld/scratch/try052): new game, stops off and on, bubbles, crossover, blueprint, undo, history charts, dark mode all work; no console errors. Exact stops not tried. `deploy.py --dry-run --version v0.5.2` ok (rel052/dryrun.log).
- Speed, `compare` with 0.5.1.1 on typical (rel052/compare-typical.log): processor time of the load 20% less, highest memory 8% less, everything else the same within the normal range.
- First edits on the big save, both builds side by side, 3 cores each (rel052/pair): train count final after 8.7 s (live 13.2), undo at 4x 9.5 s (12.7), a blueprint route asks for no calculation in either. The load itself 545 s (619).
- Memory, 0.5.2 against live, each measured once the same way (both stamped NOISY for time): big save 5,524 MB at most (5,685), settled 5,114 (5,216), 109 MB down (110); typical 1,711 (1,968), 60 MB down (62).
- Live 0.5.1.1 against the release sim, every line's real route (41 saves, 1,962 lines; scratch/livevsnew/rel052-longer.txt, 12-26 13:14): none broken in only one of them. Longer: only game-day-324 line 125 (161.8 > 162.7 km) and 33 (198.2 > 198.4). Much shorter: polska 24, 25, 54, game-day-324 16 and 76, New York day 1 line 2. Tarnow - Kielce is no longer longer.

**Published 12-26 15:24** on Anita's "i think we can go ahead": commit ef1135a2e, build my4usnvj (artifacts/trainworld/publish/20261225-120044-r2/dist, the same game as the tested build but for the build number and the privacy page's date), data folder v0.5.2 on R2 (every upload check passed), website 4ad6e8a, open source copy 76d525c.

**Left**
- Live since 15:35, `--verify --page` passed all 13 checks (rel052/verify.log). tw/rel052 is merged back (250fc89a4), the publish records are committed.
- [x] A minute's play on the live page (agent, 12-26 15:36): new game in Lyon, line with trains, save, reload, continue; no console errors, no failed requests.
- [ ] Held saves `--detours` review (doesn't block).
- Station tool without its trip count (Anita on 8800, 12-26): the count's code is as in 0.5.1.1; T-7922, the update after. Holds 0.5.2 only if she says the count stays away after trips are calculated and the map is still.
- Opening old saves, live against the release build (rel052/firstopen-*.log), until trips are calculated: polska 96.6 > 88.8 s, Korea 394.5 > 387.5 s, both "same". game-day-324 261 > 279 s, "same" (its first run 313 > 259 s). Settled memory, one run each: game-day-324 3,051 > 3,360 MB (+10%), polska +4%, Korea -1.8%, typical and big lower; highest memory the same on all.
- World data has "commit chosen" and "timings are through" (15:35). The freeze stays marked as kept until the next release's freeze is chosen, for a hotfix.
