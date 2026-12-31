# Plan: 0.6, the next big update

Kept by the trainworld orchestrator, rewritten in place. **Aim: the evening of January 1 or January 2** (Anita, 12-31: "we should probably aim to get 0.6 out like maybe tomorrow evening or the day after. i feel like theres not much remaining for us to do. i mostly just need to playtest tmr i think to make sure terminals aren't wrong in some weird way").
0.5.2.1 is live since 2026-12-27 17:36 (notes/plan-0.5.2.1.md). State below: 2026-12-31 16:50.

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

## Where it stands (12-31 16:50)

Everything meant for 0.6 is on master except T-8581 part 1 (the first visit's freeze, 15.8 to 6.6 s), landing now. Data: **freeze 20261231-152131**, kept, publishable. 8800 = 4f559c7d7 on it; one more build with T-8581.
Done today: the release review (notes/release-review-0.6.md) and its fixes (T-8578), all 42 held saves twice with 0 failures, full Rust on the final sim/, riders of six cities on the new rows, games saved by the live version
(notes/live-saves-0.6.md: 1 of 27,637 lines stops, companies still earn), the changelog's second pass, the phone pictures.
**Waits on Anita:** the arrow as it is (-40), the opening card naming stopped lines (-38, about 30 minutes to build), the new texts and phone wordings (-28, -25), maglev's cost (-22); the changelog and the start-menu line on the board; her playtest.
**After 0.6:** T-8583 and T-8580 (arrow and waypoint past a terminal), T-8579, T-8582, T-8438, T-8203 landing 2, T-8581 part 2, T-7697's split, T-8561.

### The order

1. **Tonight:** T-8581 lands, 8800 built. A trial release build of that commit (`freeze.py build`) and, overnight on a quiet computer, `perf_bench compare v0.5.2.1 <build>` (typical), the first-edit pair on the big save, edit_bench, memory on both saves, riders on the big save (T-7193). The playtest list is written.
2. **January 1, morning:** Anita plays terminals and goes over texts, changelog and pictures. Her answers built in (small ones only). Cut at about midday on a release branch, its game json set to the freeze.
3. **Afternoon:** 15 languages (new strings and the 20 whose English changed: scratch/newtext06/changed-english.md), smoke on the release build, memory and leaks, new zones image, zones that moved, real network starts, the privacy page's date.
4. **Her yeses, together:** the server deploy first (6 MB saves, Friends with SHONEI_FRIENDS=1, daily updates of shares, modded scores hidden, Newest by first share), then the publish, then the website push with the sources list. The server is never rolled back alone after that, and the page never goes back to 0.5.2.1: mend forward.

## What decides when it is ready

1. **Anita has played it.** Terminals, the modes and their prices, long trips, Exact.
2. **Every held save opens and keeps its lines** (42; the last whole run was 12-31 15:55 on the final sim/, 0 failures).
3. **Old companies survive the new rules**: checked 12-31, profit 11% lower in one and 42% in the thinnest found; none of 40 Normal saves loses money over a week. A young company with little cash wasn't tried.
4. **Speed and memory** no worse than 0.5.2.1 on the typical and big saves. Not measured for 0.6 as a whole (first demand_mem --next has
   to use the game's riders a car, end of notes/T-8014.md).
5. **Texts**: about three weeks of new strings for Anita, then 15 languages.

## Before publishing

- **The phone**: pictures sent to Anita 12-31; pinch, keyboard and the new train drawing (T-8581) need one look on a real phone.
- A game in every language opened once: `sideSwitch.ask` and the other new strings are English only so far. `sideSwitch.ask` comes first: its 15 old translations still expect a side, so they always ask about switching to the right (checks/i18n.mjs reports it).
- The server deploy, one yes for all of it: 6 MB saves (T-8270), Friends, modded scores hidden (T-8264).
- A new freeze, its rows and packs together (T-7995's lesson: code, rows and freeze from one base), the trials of `docs/orchestrator/publish.md`.
- Changelog: 141 lines, second pass done 12-31; the arrow and the faster first visit came after it.
- Anita OKs the new texts (`artifacts/trainworld/new-text-0.6.txt`) and
  the start-menu line.

## Can go either way

All of Japan as one network (T-8425, her look at the counts first), driving in the hills (T-7723) and border trips (T-7559) with world
data's next pack run, trams and main trains on their own side in real networks (T-8405) if the rebuild shows trouble.

## After it

Shared maps, taking turns (T-5138; started 12-31, switched off, her yes); the bus update (T-8317 to T-8320); the itch.io download (T-3988); T-3453, T-2511, T-3413.
