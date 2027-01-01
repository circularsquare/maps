# Plan: 0.6, the next big update

Kept by the trainworld orchestrator, rewritten in place. **Aim: the evening of January 1 or January 2** (Anita, 12-31: "we should probably aim to get 0.6 out like maybe tomorrow evening or the day after. i feel like theres not much remaining for us to do. i mostly just need to playtest tmr i think to make sure terminals aren't wrong in some weird way").
0.5.2.1 is live since 2026-12-27 17:36 (notes/plan-0.5.2.1.md). State below: 2026-12-31 20:57.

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

## Where it stands (12-31 20:57)

**No feature freeze** (Anita, 12-31 17:50: "dont hold back on putting things into 0.6, we did not feature freeze. if its an improvement (and not like a completely independent new feature) thheres no reason to not put it"; 17:40: "we still have like ~30 hrs til release"). What is finished and tested at the cut goes in.
On master (19:10): everything planned before today and the evening's ten landings: T-8581 (both parts), T-8558, T-8587, T-8585, T-8582 landing A, T-8579 landing A, T-8584, T-8586. Data: **freeze 20261231-152131**, kept, publishable. 8800 is 59553fa05 on it. Trial release build of d168fd135: artifacts/trainworld/publish/20261231-152131-trial (61 starts, 2,226 of 2,226 lines run; leaks pass).
**Speed against 0.5.2.1** (typical, 3 pairs, scratch/bench06/compare.txt): every wait and memory the same within the range; processor time while loading 12% more (range 7%).
The 12 terminal steps of the playtest list were played on 8800: one fault (T-8584).

Since 20:25 also on master, not on 8800: T-8583, T-8590, T-8594, T-8484 landing 4, T-8609. **T-8595 is out of 0.6** (hers 20:38: all bus changes at once, in the bus update; tree tbus kept).

| Task | For players | State (20:57) |
|---|---|---|
| T-8580 | A waypoint past a Terminal turns its sign off | both reviews passed; the landing agent runs the long tests; its builder does edit work and a game look. Tonight's 8800 is built from its commit |
| T-8606 | Running cost by the speed a line really reaches; the limit's steps stop where the saving ends | building (t8606, Opus), sim; plan checked |
| T-8599, T-8600, T-8601 | Shifting a marked train, the jumping panel, stop time at the ends | building (t8599, Opus), a little sim; plan checked; 8600 and 8601 can land alone |
| T-8603 | Isochrone colors past red | reviewed, with the landing agent |
| T-8602 | Title moves up on the start screen | built; last change: no move without saves |
| T-8604, T-8596 | Stripes, dots and towers on the schematic; table headings in other languages | building (t8604, t8596b), app only |
| T-8605 with T-8608 | Break-even hover names the country; maglev fare back to 1.5x | after t8596b (same files), app only |
| T-8610 | Greyed track type buttons say which types work | next free builder, app only, 15 minutes (T-8607's plan, section 1) |
| T-8591, then T-8589 | Waypoints on track a crossover cuts; the arrow after a sign on the far platform | plans checked; after T-8580; Opus with an Opus review |
| Last translation round | troubleList.below and every new text of tonight, and the changelog | T-8590 stays open for it |
| T-8607 | Some tracks of a bundle as any type | after 0.6, about two days; plan checked |

**Waits on Anita:** the changelog and start-menu line on the board; her terminal playtest on tonight's build.
Settled 12-31 19:57: texts, Issues rows yes, phone bottom panel stays empty (never ask again), arrow's hover "Trains reverse past the station", today's finger snap stays (only its credit changes, CC0 by banan_), no bus change in 0.6.

### The order

1. **Tonight:** the sim trees share one round of full Rust, held saves and riders; app trees land as they come; 8800 rebuilt once the round is in, before she plays.
2. **January 1:** she plays; what she finds and the last landings go in; cut in the late afternoon or evening on a release branch, its game json set to the freeze.
3. **After the cut:** 15 languages (new strings and the 20 whose English changed: scratch/newtext06/changed-english.md), release build, smoke, leaks, the speed comparison again if loading or the sim changed, new zones image, zones that moved, the privacy page's date.
4. **Her yeses, together:** the server deploy first (6 MB saves, Friends with SHONEI_FRIENDS=1, daily updates of shares, modded scores hidden, Newest by first share), then the publish, then the website push with the sources list. The list still lacks the trips between countries (data-register.md, M158-M164): Global Transnational Mobility Dataset 2.0 (European University Institute, doi 10.5281/zenodo.18496028, CC BY 4.0), Eurostat tour_dem_ttw 2019, Statistics Canada 24-10-0053-01, INEGI's 2019 travellers' survey, and national tourism counts for 35 pairs. The server is never rolled back alone after that, and the page never goes back to 0.5.2.1: mend forward.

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
