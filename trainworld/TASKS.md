# Tasks

Open agent work: a head line per task with short Need / Context / Goal / Other fields under it; detail in `notes/T-###.md`. Format and rules in `CLAUDE.md`. Each task's
`{L:<slug>}` tag names its line in `LINES.md`, Anita's view of the work by area.
P1 = now or blocking, P2 = this milestone, P3 = later. Finished or abandoned tasks move to `ARCHIVE.md`.
P4 tasks stay in their area, or sit under **Someday** at the end with one-sentence fields. P4 tasks anywhere don't
count as open (Anita 2026-11-16); work on one when nothing above can go
ahead; pull one back up when it becomes next. Notes of archived
tasks (except those an open task or the handoff cites) live in `notes/archive/` by task id, in the folders `t0001-0499/`,
`t0500-0999/`, `t1000-1499/`, `t1500-1999/` and `t2000-2499/` (older ARCHIVE.md and DECISIONS.md links say
`notes/T-###.md`: look there).

**Orchestrator handoff: start with `notes/handoff.md`** (live; older ones in notes/archive/).

## World and countries
Sources: docs/country-data.md, docs/data-register.md, notes/demand-checks.md. The unattended city pipeline: notes/T-535.md "Stages".
- T-5712 [P2] {L:world-tooling} Keep a zone registered until its rebuild passes
  - Context: From the T-5705 Fable review: a run takes its rows out of the registry when it starts, so a failed or slow rebuild leaves the zone missing everywhere. Building under other names and swapping on a passed gate would keep the old zone live until then, and could make carrying unneeded. Weigh against T-5705 S3 before building.
  - Goal: A zone being rebuilt stays playable until its rebuild ships
- T-5933 [P2] {L:world-tooling} Res-9 and joint files move out of data/work
  - Context: Closure: delete the unmoved-data/work guard in built_dirs.py and notes/T-5933/move.py once t5933-move has run; Russia's rows' solve_region set by a queue job under the plan lock.
  - Goal: A wipe of data/work can no longer lose res-9 copies or joint files; every reader finds them through one path helper.
  - Other: artifacts/trainworld/review/blast-radius-fable-2026-12-09.md section B and D2
- T-6436 [P2] {L:world-tooling} The OSM sweep frees downloads no build will read again
  - Context: 12-13 the 15 GB cap refused Oslo and Prague: osm_sweep kept 8.5 GB nothing would read, Japan's regional extracts (no plan row names them) and gated airport rows' extracts (a join reads no OSM). Freed by hand. Fix: a gated row whose next step is a join, and an extract no row uses, count as done. After the 12-14 freeze.
  - Goal: A round of gated rebuilds before one join fits under the 15 GB cap without hand deletes
- T-6852 [P2] {L:world-tooling} A counter for the demand rules page
  - Context: Landings 1 to 4 and the comments in the code are on master. Left: landing 5 of notes/T-6852-plan4.md, the counter for the demand rules page.
  - Goal: Every rule on the demand rules page is named by at least one test or piece of code, and a counter says which aren't.
  - Other: Plan: notes/T-6852-plan5.md (the comment pass)
- T-7201 [P3] {L:world-tooling} Attractions list misses landmarks and keeps closed places
  - Context: Missing: Tottori Sand Dunes, Amanohashidate (a player in Japan), Wat Pho; dunes, sandbars and gorges aren't counted. Wat Arun is in, but low. In though nobody can visit: Syonan Jinja 411,000 visits a year, Jurong Bird Park 684,000, The Istana 1.04M. OSM matches a third of the rows, so a place drops only on a positive sign.
  - Goal: Tottori Sand Dunes, Amanohashidate and Wat Arun draw visits like Senso-ji does, by class rules; places marked closed, demolished or private drop out.
- T-7723 [P3] {L:world-tooling} Driving in the hills inside a zone is too fast
  - Context: Measured 12-26. Local drives ignore slope, buses too. Peru shows slope is a real cause (flat 1.34 of published times, hills 0.68); Himalaya 0.3 to 0.4; Alps, Norway, Japan fine; China unproven. One factor by slope halves the gap and moves riders over 20% for 270M people. After the long trips switch, with a run that rewrites packs anyway.
  - Goal: A drive in hilly country takes about as long as it really does
  - Other: notes/T-7723.md (rule, files, data). Before building: a fresh look at hills between two flat ends (the rule gives them nothing). Sim half is the trainworld orchestrator's
- T-8259 [P2] {L:world-tooling} University and hospital updates work on every zone
  - Context: Landed; world data runs the refresh of 228 US and 114 Chinese and North Korean zones, then an airport pass for the five new rows.
  - Goal: The next data run does all 342 zones, and a zone a pass would skip stops it by name.
- T-8332 [P3] {L:world-tooling} Queued data jobs take their place in line
  - Context: rebuildq.py why_not starts a job only when no core claim waits, so on a busy day it never starts: on 12-29 the US run gave way for 45 minutes and more to every newer check. Its courtesy is right for big runs at night, wrong for a one-hour job.
  - Goal: A ready job files a waiting claim like everyone else and starts in its turn; jobs marked for the night still give way; a unit test covers both.
- T-3764 [P3] {L:new-countries} {goal:D1} Fill the country gaps, Libya and Senegal, Mauritania, Mali next
  - Context: Nepal and Bhutan are in. Next, after 4 January 2027 (the population tile server is down): Libya, Senegal, the Gambia, Cape Verde, Guinea-Bissau, Guinea, Mauritania, Mali and Sri Lanka (you, 12-24). Then the rest of Africa, Yemen, Papua New Guinea, the Pacific. GRID3 is a source to look at for the African batches and Nigeria, which isn't a priority.
  - Goal: Each batch built and joined, next the Sahel countries, Libya and Sri Lanka.
  - Other: Folds T-2070: the next batch also confirms read-ahead. notes/T-3764.md
- T-8241 [P3] {L:new-countries} Zones for Fiji, Chukotka and the Aleutians
  - Context: None is registered, so T-4248's lookups over 180 have nothing to find, and a station on Adak would charge Petropavlovsk's fares, the nearest zone's. Their boxes and outlines must run on past 180, which the pipeline doesn't write yet (T-4248's landing 2, notes/T-4248.md on claude/t-4248-l2). World data's.
  - Goal: Stations in Fiji, Chukotka and the Aleutians have a zone of their own country
- T-3659 [P3] {L:solve-speed} {waits:the open-source sync that carries the ports, then Anita's yes to the replies} Contributors' speed-up pull requests
  - Context: You, 2026-11-18: "PRs from caelum418 that have to do with speedups that we should look at". Both ported by hand with credit: 24 (layout about twice as fast), and 23's stations-only fares and once-a-zone logs (tree pr23, same figures to the bit, no saving visible on NYC). Its deferred walking times were left out.
  - Goal: Both replies posted after the sync that carries the ports; drafts in notes/T-3659.md.
  - Other: notes/T-3659.md
- T-8282 [P3] {L:solve-speed} {waits:one run of four steps: does the profit still differ after the second full refresh (notes/T-8282-diagnosis.md); before it, accepted} The same intercity network always shows the same profit
  - Context: Was T-6287 (player report 1796732708), merged 12-24 into T-6581, which checked riders and fares. Undo didn't restore profit. T-7858 may have fixed it: check that first on an intercity save.
  - Goal: Undoing an edit brings an intercity line's profit back to what it was
  - Other: notes/T-6581-check.md
- T-8295 [P3] {L:solve-speed} {waits:a player's save or diagnostics, or the error in crash counts} Figures vanish and panel error after a trip update
  - Context: Was T-7127, closed 12-27 as two single reports with no save. Missing figures may be fixed by T-7606; the 'panel cannot be shown' error (12-17) is unexplained.
  - Goal: Figures and panels keep showing after a trip update

## Demand

- T-4074 [P4] {L:loading} Spain blocks the game during football matches
  - Context: You, 11-23: "ok can leave as p4". From T-4071 (feedback 1795377906): Spanish ISPs block Cloudflare's shared addresses during LaLiga matches by court order. anita.garden and data.anita.garden both sit on them; the account server does not. A fallback would be a data mirror plus a page off Cloudflare, 4-6 h plus an upload at every publish.
  - Other: notes/T-4071.md group 3
- T-3215 [P3] {L:jobs-places} {waits:Canada's next rebuild (world data)} Canada's planned rows take census jobs
  - Context: The four Canadian metro rows (van mon cag edm) use the tier 0 jobs proxy. Census place of work by tract and home-end commuters would replace it, like England's BRES (T-3213 option B). Needs the Canada rebuild.
  - Goal: Campuses and job centres at their census jobs: UBC about 12,500 (6,360 now), SFU about 10,000 (3,400).
  - Other: UBC goes from 6,360 to about 12,500 jobs, SFU from 3,400 to about 10,000. Needs the Canada rebuild. notes/T-3213.md

## Performance
Ranked in notes/perf-survey.md and notes/T-1156.md (the all-China save) and notes/T-1200.md (slow CPUs).
- T-7229 [P3] {L:edit-speed} {waits:T-7911, then the track lead's plan for always cutting (her yes 12-28)} Automatic turnback crossovers wait as blueprint nodes
  - Context: No design does all of it and leaves the code simpler. The simplest cuts the track at every click and deletes planned junctions, at the price of slower clicks on busy track. First count that price: notes/T-7229-plan3.md, landing 1, checked. Then it goes to Anita with the numbers.
  - Goal: A stop click on a busy trunk laying a turnback no longer reworks trains until leaving Edit stops; passing loops and planned track leave trains alone until Construct.
  - Other: notes/T-7229-diagnosis3.md lists the places. Design: notes/T-7229-design2.md, option 2 (Anita 12-27, 'ok yes lets do neat': a planned crossover is a real junction from the start); a fresh plan first, stop if it leaves the code no simpler. Passing loops and planned track too (from T-7244, her yes 12-20: 'if it simplifies / makes things more consistent'). Old code: scratch/treesweep-2026-12-23/t7229 Plan: notes/T-7229-plan3.md
- T-7695 [P3] {L:edit-speed} {waits:one measurement on Arab Homeland once the computer is free (T-7695-design.md)} Quick numbers for an edit made during a long recalculation
  - Context: Anita 12-24, on deleting the version that no longer runs (T-7656): 'i would liek this sort of feature back in some form later ideally. i think people had it for a bit and liked it when they had it.' It took an Asia edit from an estimated 299 s to 19 s. Two designs, 12-28: notes/T-7695-design.md. First one measurement: how often the city's own first answer comes within 20 seconds of an edit.
  - Goal: On a big network, an edit made while trips are being calculated shows its own riders within about 20 seconds
  - Other: notes/T-7656-plan.md, T-4220 in ARCHIVE.md. After T-7656
- T-7973 [P2] {L:edit-speed} {waits:T-7911; then the track lead plans its fourth part} Pointing at a platform trains can reach is quick
  - Context: The slowest click, platform 5515 on the big save, still takes about 193 G, above the two seconds. Count it again once T-8115 and T-8121 are in, which cut the same search; then decide whether a fourth landing pays.
  - Goal: These answer in under about 2 seconds, with the same answer
  - Other: notes/T-7973-plan.md with notes/T-7973-L3-check.md (its fixes go in the brief); counts: notes/T-7778.md
- T-8021 [P3] {L:edit-speed} {waits:a free builder place; resume t8021 with scratch/orchestrator/t8021_note2.txt} Stored route price differs from its search
  - Context: Step 3 of the plan stopped it, 12-29: the difference (4.5 s, Warsaw line 5) comes from the switch a shunt is measured from. The search counts piece 658 inside the 220 m shunt, the stored route counts it separately. The wrong-way charge is not the cause. Evidence notes/T-8021.md; being planned anew.
  - Goal: The two prices agree, or the check allows a difference shown to be harmless
- T-8210 [P3] {L:edit-speed} {waits:T-8021 on master, same files (plan done)} Laying a crossover replans every overtake it touches
  - Context: Of the 50-58 G of a slow row click on the big save, 15-17 G is sweep_held in overtake.rs: the plans for fast trains passing slow ones, worked out again when a click lays a crossover (track lead, 12-28, while counting T-8125). First step: count which plans really changed.
  - Goal: A click that lays a crossover works out only the passing plans it changes, with the same result
- T-8217 [P3] {L:edit-speed} {waits:comparison on three lines of player-big, 1% each} Far waypoints on big networks take up to a minute
  - Context: Counted 12-29 (notes/T-8217.md): the search finds a good trip after 14 to 21 of 236 places and spends the rest shaving off about a minute of a 7 hour round trip. Plan, checked: notes/T-8217-plan-2.md, at most 15 more places once a trip is found (price_vias). About 45 minutes.
  - Goal: A far waypoint answers in about a quarter of the time, ordinary hovers no slower
- T-8287 [P3] {L:edit-speed} {waits:one trace of a long delete on asianita-day568 with today's code (notes/T-8287-diagnosis.md); after T-8311's run} Deleting a long track on a big save doesn't hang
  - Context: Was T-7184 (player report 1797675733-1040af0b), closed 12-27 for want of that save. Our big save took 1-6 s per long delete, workable without it. The reported hang itself needs the save.
  - Goal: A long delete on a big save answers quickly, and the reported hang is fixed or ruled out
  - Other: notes/T-7184-diagnosis.md
- T-8313 [P3] {L:edit-speed} {waits:after T-8310, which takes most of its frames} Traffic view and trip results don't stall the map
  - Context: T-8267, causes 5, 7 and the rest of 6: fresh riders bring a whole new network in the Traffic view (seen once), trip results are added up on the main thread in 40-117 ms bursts, and four readers each pick under the pointer (6 ms a move).
  - Goal: No frame over 50 ms from these on the North America save
- T-7640 [P1] {L:small-fixes} {waits:a player's answer} Bus lines that made money don't suddenly lose it
  - Context: A player on Discord (12-24, version not said): all their profitable bus lines have suddenly gone deep red. No cause found in the recent bus and cost changes.
  - Goal: The cause is known, and bus lines keep their profit when a game is updated
  - Other: notes/T-7640.md
- T-8168 [P3] {L:small-fixes} {waits:a save from Andy: the report has only text and pictures (notes/T-8168.md)} Edit stops and the station panel name the same platform
  - Context: Andy at Alabang (1798209216, 0.5.1): the platform he picked in Edit stops is not the one the station panel shows for that line. Not the cause of T-8153; stop storage has changed a lot since 0.5.1. First step: his save on master, to see if it still happens.
  - Goal: Both name one platform for a line's stop, or the report is known to be fixed
  - Other: notes/T-8153-plan.md
- T-8250 [P2] {L:small-fixes} Bus stops keep their names and get a naming setting
  - Context: Seen 12-29 testing T-8198, same on master: a street stop is named after the nearest place no earlier stop in the list has taken, remembered for the page only (app/src/ui/inspector/BusInspector.tsx:118-146, nameEnd and useEndNames). A stop added mid-line takes the next free name; after a load names are dealt again in list order, so Kau Pui Lung became Ma Tau Wai.
  - Goal: A stop's name stays the same after saving, loading and adding other stops
- T-4242 [P2] {L:timetables} {waits:Anita's word} Weekend riders follow weekend trains
  - Context: On hold: you, 12-22: "lets hold off on building weekend, willt hink about it later". Design ready (notes/T-4242-design.md). A player, 11-24: a short-turn copy with 0 weekday trains at midday and 2 on weekends runs, but almost nobody rides it. Weekend riders are scaled from the weekday solve (T-2335). You, 11-24: "p2 at least, its quite visible for some people."
  - Goal: A design for weekend riders that follow the weekend's own trains, with its cost in calculating time; to you before building.
  - Other: also from T-3346: weekend rows with their own hours, weekend-only lines and the board's weekday/weekend tabs (half built, notes/T-3346.md and artifacts/trainworld/tt2-unported-2026-11-19.patch), reusing GabrielMoraez's PR 13, credited
- T-3572 [P4] {L:accounts-server} Money and costs much higher on another device
  - Context: Player report (Japanese, via your pad 2026-11-17): "別の端末で自分のアカウントにログインした際に資金がとても多くなり、建設費もとても高くなってしまうバグが発生しています。" (signing in on another device, their money became very large and building costs very high). Reach guess: players who switch devices; a currency shown differently per device. You, 2026-11-17: "we can store currency in save i guess yeah. but like p4 can do whenever".
  - Goal: The chosen currency is stored in each save, so every device shows a game in the currency it was saved in; old saves keep the device's choice (about 1-1.5 h).

## Interface
- T-3729 [P4] {L:steam} Steam store page
  - Context: 2026-11-19: Steamworks account made, fee paid, tax form in (Valve's checks take up to about 45 days); you're taking screenshots into artifacts/trainworld/steam/screenshots, then agents make the store images. You, 2026-11-18: a free downloadable version on Steam, no paid DLC, a Ko-fi link if allowed; disclose AI code and translations. Valve bans description links. No standalone build yet.
  - Goal: A live Coming soon page, then the downloadable build at least 2 weeks later.
  - Other: research/steam-page.md
- T-3988 [P3] {L:steam} {after:v0.6} Downloadable build on itch.io, $5 suggested
  - Context: Her 12-15: Steam is unresponsive; itch.io after the 0.6 modes. You, 11-21: the standalone downloadable game with "a suggested donation of 5 dollars (but you can set it to 0)"; itch as the store ("$0 or donate", $5 suggested), and the anita.garden page linking to it. Steam stays free; no in-game donation link in the Steam build unless Valve's rules allow it.
  - Goal: An itch.io page with the downloadable build at $0 or donate ($5 suggested), linked from anita.garden.
  - Other: 11-25: no approval to wait for; her itch account exists (shonei); a first paid page may wait a few days for itch's Search and Browse review.
- T-3853 [P3] {L:steam} {waits:no rush (her 12-29): released once, with offline cities included, never first an online one} Offline version with chosen cities
  - Context: Your TODO.md, 11-20: "when we build standalone, allow offline version, choose which cities you wanna have downloaded i guess (say how much storage each one will take up)". Also from the suggestions: "make downloadable (doesnt have to be offline, but just not on web, i guess)", which T-3729's standalone build covers. Design for you first.
- T-3985 [P4] {L:real-networks} One station per real station in starts
  - Context: Your decision 26 (low priority): a stop where local and express tracks run side by side becomes one station with four platforms; separate lines under one name stay separate stations in one complex.
  - Goal: Every start loads settled; rides within 2%.
  - Other: 2-3 h. stage 12c. Before it, in order: 12a (was T-3983, 4-6 h, could start now, pipeline only): OSM platforms, stop areas, `railway:track_ref` and preferred direction from a trainworld-owned extract (or noritetsu's if it keeps them), one region first, its counts matching taginfo's. 12b (was T-3984, 4-6 h, also after stage 4f): island or side platforms and track order (AA/BB against side by side) for the sandbox starts and the 34 extract cities; the starts build, rides within 2%.
Localization (Anita 2026-11-06: Simplified and Traditional Chinese and Japanese first, Spanish and German second; no human reviewer, Claude translates and reviews for meaning; plan in research/localization.md):
- T-2714 [P3] {L:census-totals} {waits:the world data orchestrator} Census check for the countries still on GHSL
  - Context: Configs, units and plan_edit specs landed for PE, CL, SA, OM, EG (notes/T-2714.md); Korea done in T-6793. Left: rebuild-queue jobs applying the specs and rebuilding the rows, Egypt on its replan (T-2969), then pop_vs_plan on sa fas and om wik.
  - Goal: Each screened with notes/T-4647/ghsl_steps.py, a census config where a 50,000+ district is off 2x; Abu Dhabi and Al Ain separate zones.
  - Other: Polygons and several totals are in religiondots/data/geo/. notes/T-2695.md
- T-3514 [P3] {L:trams} {waits:world data's rebuild after T-8191} The rest of trams stage 3
  - Context: Stage 1 pipeline and realsave tram track support landed with 1503+1774 Rust tests and 3/3 pipeline tests, remaining: rebuild and ship real-network tram saves. Anita 12-24 dropped the junction helper and automatic stop spacing.
  - Goal: Real network saves build tram lines as tram track
  - Other: notes/T-2921.md (stage 3), notes/T-3069.md
- T-3857 [P4] {L:demand-ideas} Sandbox demand scaling control
  - Context: Your TODO.md, 11-20, from player suggestions: "sandbox demand scaling, sandbox border damping controls". Border multipliers are already set in a sandbox's country view (T-4617, 11-28); overall demand scaling is what's left. Design for you first.
- T-6818 [P3] {L:demand-ideas} {waits:after 0.6, planned with the domestic and trips abroad sessions} Far trips taken from real flights, spread over catchments
  - Context: Her 12-17: in the range where people mostly fly, use FR24 air pairs directly (Lahore-Riyadh and the like), spread over nearby zones with no airport. Tourist pull should be added visitors, never scaled by the town's people; real air arrivals would carry it. Thinking stage: a plan first, with T-6730.
  - Goal: Far trips between real places match what actually flies between them, resorts included.
  - Other: notes/T-6730.md (her 12-17 words)
- T-7965 [P3] {L:demand-ideas} {waits:after 0.6 (plan: notes/T-7965-plan.md, count first)} Nearby trips between islands count the sea
  - Context: Trips between nearby islands come out about 4 times real: Honolulu to Hawaii County 45.8 thousand a day against about 12.4 by air, Honolulu to Kauai 15.5 against 3.8 (live already 33.5 and 11.4). The nearby rule doesn't know there is sea between. Only Hawaii was looked at (domestic session, 12-26).
  - Goal: First a count of how many island pairs are this far off, then trips across water near the real counts
  - Other: notes/T-7600-list.md (its end); notes/demand-checks.md (islands no road reaches) (T-2214). Not before 0.6; after the switch's rows are settled.
- T-8075 [P3] {L:demand-ideas} {waits:set aside by Anita; plan: a survey comparison first (notes/T-8075-plan.md)} Fit walking to surveys and add bikes as a mode
  - Context: Anita 12-27, for later: more walks, fewer cars, bikes as a mostly cosmetic mode, train use about as now. On 41 real networks (no buses) trains are near or above real in most cities, but cars are far above (Paris 54% against 34%) and walks far below (22% against 40%). Bikes were T-634, closed 12-21.
  - Goal: Walking and car shares near published surveys, bikes shown apart from walks, train totals on the 41 real networks about as before
  - Other: notes/T-8075.md
- T-3077 [P2] {L:world-rebuild} {goal:D2} Inter-city trips on the world map hover
  - Context: Your 2026-11-10 note: "we should like precompute and save this so that it displays normally". The hover has no figure before a solve.
  - Goal: Each city's inter-city trips are precomputed into registry.json (interTrips) by pipeline/zones.py.
  - Other: Needs a registry rebuild and upload; fold into the next data batch with T-3033. notes/T-3074.md
Anita's notes 2026-11-05 evening (verbatim in notes/todo-2026-11-05c.md; briefs quote it word for word):
Anita's notes 2026-11-04 ~09:30 (verbatim in notes/todo-2026-11-04b.md; briefs quote it word for word):
Anita's notes 2026-11-04 evening (verbatim in notes/todo-2026-11-04i.md; briefs quote it word for word):
Anita's notes 2026-11-05 late morning (verbatim in notes/todo-2026-11-05b.md; briefs quote it word for word):
Anita's notes 2026-11-05 morning (verbatim in notes/todo-2026-11-05a.md; briefs quote it word for word):
Anita's notes 2026-11-04 late (verbatim in notes/todo-2026-11-04j.md):
Anita's chat 2026-11-04 ~17:10 (verbatim in notes/todo-2026-11-04h.md; briefs quote it word for word):
Anita's notes 2026-11-04 late afternoon (verbatim in notes/todo-2026-11-04g.md; briefs quote it word for word):
Anita's notes 2026-11-04 evening (verbatim in notes/todo-2026-11-04f.md; briefs quote it word for word):
- T-2422 [P3] {L:world-rebuild} Tunnels on Governors Island
  - Context: Tunnels should join land only at their two ends, not draw onto the water (T-2418 fix 2).
  - Goal: Tunnels fixed worldwide, with checks for Hong Kong Island, Haneda and Umihotaru.
  - Other: About 1h45 and 67 GB of re-read extracts. notes/T-2418.md
Anita's notes 2026-11-04 midday (verbatim in notes/todo-2026-11-04c.md; briefs quote it word for word):
Anita's playtest with a friend, filed 2026-11-03 evening (verbatim, grouped, in notes/todo-2026-11-03h.md; briefs quote it word for word):
Her notes from testing the 11-02 landings (verbatim in notes/todo-2026-11-02c.md):
Anita's playtest of 8800 (build 40593370), 2026-10-26 morning: the lighter map "feels nice", Traffic view "looks pretty good", related lines "looks great", adding local games to the account worked.
- T-1876 [P3] {L:jobs-places} Australian jobs from the 2016 census
  - Context: Compare jobs by 2016 census district with the game's. Anita's yes to both ABS files on 12-29; abs.gov.au is closed until 4 January 2027 9:00 Sydney time, and it refuses our downloads, so she fetches them in her browser after that. Plan: notes/T-1876-plan.md.
  - Goal: Commuters in Sydney, Melbourne and the other cities go to the job centres of the 2016 Working Population Profile (ABS, CC BY 4.0).
  - Other: notes/T-1857.md
- T-2511 [P3] {L:schematic-rivers} {after:v0.6} Diagram sea fallbacks
  - Context: Seen 2026-12-06: sea still ends in straight cuts at drawn grid edge (sheetMap rings along border). Jamaica Bay and Boso side not retried. Plan in notes/T-2511.md.
  - Other: notes/T-2497.md
Anita's notes on build 827, 2026-11-03 late morning (verbatim in notes/todo-2026-11-03d.md, her shots in artifacts/trainworld/anita-2026-11-03d/):
- T-4335 [P3] {L:other-modes} {after:v0.5.1} {waits:its stage tasks, which do the work} Monorail as a mode
  - Context: Left: stages M4 to M8 of notes/T-4334.md section 4: track and station tools (M4), mode lists, name, icon and color shown to you (M5), map drawing and snapping to real monorails (M6), docs, wiki, changelog and one game run (M7), real-network starts on monorail track (M8). M1 to M3 are T-4483 to T-4485. It crosses other track flat (your 12-20).
  - Goal: Players can build monorail: its own track from ground to +3, 80 km/h, curves down to 30 m, its own cars and stations
  - Other: notes/T-4334.md
- T-7581 [P2] {L:other-modes} A plan for new modes and how you pick one
  - Context: Anita 12-23: a planning session about monorail, cable car, and metro and commuter rail as slightly modified trains beside normal ones, with a table of stats for each mode, for us and for players, and a new way to select modes, 'since our current show everything wont scale'.
  - Goal: A design Anita agreed, checked and split into landings
  - Other: notes/T-7581.md; T-4335 and T-4336 follow its order; upkeep by use with Anita's numbers is landing 14 (from T-6101); trams turn tighter than 18 m (from T-6306; two players: Vienna, report 1796614894, and loops of about 14 m, request g263), Anita 12-24: "this will be in the modes update"
- T-8203 [P2] {L:other-modes} {waits:T-8129, T-8055 and T-8179 part 1 on master: it touches 35 files they change} Each line stores its own mode
  - Context: Anita 12-28: every mode check refers to an actual stored mode. A tram, monorail, maglev or cable car line's mode is worked out from the track under its stops, and changes when some of them go. A line with no stops left is a new line again, and its first stop decides (hers, 12-28). Place 1 and copies 5 and 7 in notes/mode-inferred-audit.md. Touches saves; needs a plan.
  - Goal: A line keeps its mode while it has a stop left, and everything reads that one stored mode
- T-8204 [P3] {L:other-modes} {waits:T-8203 on master, same files} Drawing and sound read each line's stored mode
  - Context: Trains drawn, held apart, heard and charted are told from buses, boats and cabins by a length number (under 1 is no train). A longer bus or shorter train would break it; none today. Also the tram speed hover, which calls raised street tram track ordinary tram track. Places 2 and 4 to 9, notes/mode-inferred-audit.md.
  - Goal: One stored mode per line reaches the map, sound and charts, and the length number means length only
- T-8205 [P3] {L:other-modes} {waits:T-8203 and T-8204 on master, same files} Riders' side reads stored modes for stops and lines
  - Context: A stop counts as bus only when its bus road has two points, a line as a bus when it carries bus roads; ferries are listed twice. No player case known. Places 3 and 10, copies 1 and 6 in notes/mode-inferred-audit.md. After world data's Europe run.
  - Goal: The game sends one stored mode per stop and line, and nothing works it out again
- T-8224 [P3] {L:other-modes} Interface sounds for clicks, trains and settings (taking, 2026-12-29, agent t8224)
  - Context: Arrival sounds are done (T-8330). Left, by Anita's rule of 12-29: click when the world changes, pop for trains and how things run, tick for settings, fares and selecting, and the track click 4 semitones lower for deleting. notes/T-8224-plan.md, where 'From the plan check' wins.
  - Goal: Most controls answer with a sound, by one rule a player can hear
- T-2241 [P4] {L:passing-tracks} Three-speed lines with passing tracks
  - Context: Overtake plans are pairwise, so a local's waits for several faster lines are added up.
  - Goal: Measured on a three-line test, then changed only if it matters.
  - Other: notes/T-2228.md section 8
- T-7193 [P2] {L:passing-tracks} Where both stop, the slower line takes the passing track (taking, 2026-12-29, agent t7193)
  - Context: Plan notes/T-7193-plan.md, checked 12-29. Anita said okay to R117's new text. An edit sorts the lines at the passing stations it touches, whichever was drawn first; saves are sorted once on load. In players' saves about half the shared stops have an express and a local on one platform. Astra, with an Opus review.
  - Goal: Where both lines stop at a passing station, the slower one stands on the passing track and the express passes it.
- T-8234 [P3] {L:passing-tracks} {waits:a real save that shows it; its plan failed the check} Trains wait too long before a shared dead end stub
  - Context: Three single branches meeting at J, two trains by the game's own timetable: one stood 1,109 s just before J on its way back, on the map only. Seen by t8170 in a made-up New York network. notes/T-8170.md, last lines. First see whether a real save shows it.
  - Goal: On single track a drawn train waits about as long as its timetable says
Anita's playtest of buses and the round, 2026-10-26 (evening). "buses are cool!"
Anita's answers on T-1411 and T-1412's ideas, 2026-10-26 (afternoon). Not wanted: riders before you pay ("people can just build it and find out"), growth near good stations (confusing), flights or freight you run.
Anita's TODO.md short term, filed 2026-10-27 (morning). Her priorities: memory per zone and worker high; rest of the world after the finer demand calibration.
Anita's TODO.md short term, filed 2026-10-28 (afternoon).
Anita's TODO.md short term, filed 2026-10-27 (night).
- T-1444 [P4] {L:real-networks} Real network as a rival game mode
  - Context: Design doc in notes/T-1444.md. Your 12-01 call: defer to P4 (long-term feature, like freight and player-built airports).
Anita's playtest of buses along roads, 2026-10-26 (night), Shenzhen, Bus 13.
Anita's TODO.md "short term", filed 2026-10-26 (afternoon).
- T-3413 [P3] {L:community} {waits:T-4332 (server part)} Save lineage, original author and copies
  - Context: Stage 1 client save lineage, header, snapshot stripping, and tooltips landed after Opus re-review. Stage 2 shonei-server lineage columns wait on T-4332.
  - Goal: Track save lineage discreetly in tooltips so a save traces back to its original.
- T-3850 [P3] {L:community} {waits:built; the switch waits for the release and Anita's yes} Friend requests and messages
  - Context: The game side and the server part are in, and stay hidden until the server switches friends on. Left: the server switch at release (Anita's yes), the translations, and private messages later.
- T-5138 [P3] {L:community} {after:T-3850} Shared-edit saves with friends
  - Context: Your 12-01 call alongside friends: non-live shared edit access where owner stays main owner, concurrent edits are rejected or owner wins with a kick prompt, and non-owners are warned.
  - Goal: Owner shares edit access to a save with friends under an owner-wins lock.
- T-8264 [P3] {L:community} {waits:the app half is on master; the server deploy with 0.6, her yes} The server keeps modded scores, marked and hidden
  - Context: The server's half (shonei-server a862be8) goes out with 0.6's server deploy, on Anita's word.
  - Goal: Modded games' scores are stored with their mark and shown nowhere
- T-3418 [P3] {L:map-look} {waits:reviews done, goes in after T-7911's sixth part} Isochrone map mode
  - Context: Landing 1 is on master: travel times toward a point in sim/src/demand/travel_time.rs. Landing 2: the map asks for and draws the picture (notes/T-3418-plan.md).
  - Goal: A map mode colouring everywhere by travel time from a picked point over your network, or to the nearest stop by mode tier; design to you first.
  - Other: Plan: notes/T-3418-plan.md
- T-7628 [P1] {L:map-look} {waits:two days after the update that carries the whole network draw fix} Count lost map graphics after the next release
  - Context: Counted 12-28 on 0.5.2 and 0.5.2.1 (notes/T-7628-after-0.5.2.md): 201 losses in play in 28,285 plays on computers, 7.1 per 1,000, as before; the lighter settings after a loss did not help. The jump at start is better counting. The next fix is the whole network draw after an edit. Count again two days after the update that carries it.
  - Goal: 12 or fewer losses in 3,000 plays, and no player stuck in a loop
  - Other: Plan: notes/T-7628-plan2.md; notes/T-7628.md, notes/player-bugs-2026-12-24.md
- T-8092 [P2] {L:map-look} {waits:the next player report with the track gone} A player's track is still invisible since 0.5.2
  - Context: Eight reports, three since 0.5.2, one on 0.5.2.1, two of those with an Iris Xe 0x9A49 chip. A report now says whether the graphics card still holds the track (', buffers right' or ', buffers differ in ...'; reading table in notes/T-7665.md). Waits for the next report with the track gone: right means the drawing program fails, differ means the card lost the track. T-7302 changes that program in the next update.
  - Goal: A computer that paints an empty picture still shows track
- T-8156 [P3] {L:map-look} {waits:OpenFreeMap's next tile build, a week or so; then check again} Anglesey is drawn as land
  - Context: Emily! on Discord, 12-27, with a picture: the whole island is painted as sea with its roads on top, while Holy Island and the mainland are right (1586931985064923289). Cause (12-28, notes/T-8156-cause.md, checked on the live tiles): OpenFreeMap's own tiles of 12-20 have it as sea from zoom 6 up; nothing of ours paints it. Their next build may fix it: run artifacts/trainworld/scratch/orchestrator/anglesey_tiles.py again when the date in their tile address changes. Still sea then: an issue at OpenFreeMap, with Anita's yes. Ferries read the same tiles, so they can cross the island.
  - Goal: Anglesey is land at every zoom, and a check names any other island lost the same way

## Track and trains
- T-4853 [P3] {L:real-networks} {waits:world data: tiles and realgraph rebuilt, after the 51 cities} Lines under construction and abandoned stations in the real network
  - Context: Pipeline extraction (real_extra.py, realgraph.py) and app layers, snap, and extra stations landed. Remaining: rebuild and upload extra tiles and realgraph for Japan and existing regions, update settingsTab.realAllTip, add changelog.
  - Goal: Lines under construction and abandoned stations shown in All, and track snaps to them.
  - Other: research/track-requests-2026-11-29.md row 50
- T-4248 [P3] {L:track-drawing} {waits:T-8368 on master first} Track across the 180th meridian
  - Context: Anita 12-29: 'lets have the gap be in a predictble spot and just leave it at 180 degrees.' The map's cut never moves. Of the built landings (trees t4248, stack90) keep 2 to 4 and the part of 1 they use, drop 5 to 8: top of notes/T-4248-plan-2.md. No rework until she answers a-2026-12-29-63.
  - Goal: Both sides of 180 are drawn and picked, ferries cross it, and distances and fares over it are right
  - Other: notes/T-4248.md
- T-7619 [P4] {L:track-drawing} Changing a station re-lays its joining track smoothly
  - Context: Set aside by Anita on 12-24. Widening or narrowing a station slides the track joining it sideways, which can leave a bend at about 1 station in 140. A smooth curve costs about 120 lines and could refuse deleting a station. Come back when the slide can go from loading too.
  - Goal: After any station edit the joining track is one smooth curve, with no sideways slide left in the code
  - Other: notes/T-7619-plan.md
- T-8265 [P3] {L:track-drawing} {waits:goes in with T-8368} Riders walk between stations on either side of 180
  - Context: Anita 12-29: the gap stays at 180 degrees, so the planned empty strip, its refusal and the goal line are off (track lead). Left: the market has no walk over 180. T-8368's distance helper takes the short way round and its grid looks over 180; close this with it.
  - Goal: Two stations within 300 m on either side of 180 are a walk apart, as anywhere else
- T-8266 [P3] {L:track-drawing} {waits:T-4248 and T-8368 on master first} Drawing track over 180 adds an end on each side
  - Context: Anita 12-29: ideally players just draw a track across and it builds this setup by itself. Always at 180, an end and a station on each side; none of T-4248-auto-gap.md's moving gap. The track lead counts it anew once T-4248 and T-8368 are in.
  - Goal: Track drawn over 180 in one piece gets a station on each side by itself
- T-3523 [P3] {L:open-source} {after:v0.6} Make the public repo the real one
  - Context: Anita 12-04: do after v0.5 and post-0.5/beta bug fixing. Keep on disk at maps\trainworld as its own repo with nested trainworld\private\ (private GitHub repo backup), continue existing public repo history, rename public main -> master. Opus estimate: ~19-30 h (3-5 days, medium risk).
  - Goal: The public repo is where trainworld is developed; pull requests merge there directly, and nothing private lands in it.
  - Other: notes/T-3523-plan.md; notes/T-2913.md
- T-3377 [P3] {L:open-source} Mod support beyond forks
  - Context: Level 1 (data open to any site) is done. Levels 2-4 are data-file mods, a JavaScript mod API, then city packs.
  - Goal: A design for you first: a small stable mod API, a modding how-to with example mods, loading a mod from a file or link; a loaded mod marks the save.
  - Other: Reference (you, 2026-11-18): peanutmow (Alice) runs an unofficial wiki, trainsworld.org, and hosts her mod there; look at how that mod is set up when designing this. The mark's entry point exists: `trainsworld.markModded("<name>")` (notes/T-3707.md); a page on another site such as trainsworld.org already marks its games.
  - Other: Plan: notes/T-3377-plan.md (the settings file, Anita's small version of 12-29)
- T-3836 [P3] {L:real-networks} Real network names in the player's language (taking, 2026-12-29, agent t3836d)
  - Context: World data writes the 42 names files again with the code of 12-29 evening, then our look at four cities.
  - Goal: A new game on a real network has station and line names in the game's language where the map has them; codes and later language changes leave names alone.
  - Other: Plan: notes/T-3836-plan.md
- T-3453 [P3] {L:schematic-layout} {after:v0.6} Finer schematic grid near dense cities
  - Context: Option B of T-3448, queued by you 2026-11-16 for later: make the sheet's grid finer wherever stations are dense, whatever the map's size; would also help cities squished too much. A redesign of the sheet's land and water grid, a day or more.
  - Goal: In a big rail-joined game (one region over 600 km, like your North America save), each city is drawn at the detail it gets alone, not squashed.
  - Other: notes/T-3448.md
- T-5456 [P4] {L:track-simplify} Line variants for branches and short trips
  - Context: Her 12-14 wish; 12-25: 'line variants is like a p4 some day thing to think about again'. Its 0.5 half, end loops both ways and terminals with several platforms, came without variants. Design and her words: notes/T-5456.md.
  - Goal: Branches and short trips of one line show and run as one line
- T-8169 [P2] {L:track-simplify} {waits:cloud builder A's T-8370; then it builds the map part} Show and pick each line's platforms without a switch
  - Context: Anita asked for it 12-28 with the Terminals change. Picking hides behind the Pick platforms button, and other lines' platforms show only with Exact stops. Design: notes/platforms-per-line-design.md, her yes 12-28 ('i love it').
  - Goal: In Edit stops each stop shows its platforms and the lines on them, and a click picks one
- T-8209 [P2] {L:track-simplify} {after:T-8169} {waits:T-8169 and T-8232 on master; the track lead checks row 4 of its plan first} A stop or waypoint goes exactly where it was clicked
  - Context: Anita 12-28: 'there should be no exceptions to like exact mode clicking a waypoint or stop, it should go exactly where u click.' Three clicks break it: Add a stop after beside the circles, the same on a circle without Exact stops, and a waypoint on a platform circle. notes/T-8209-plan.md, checked; R25's wording has her yes.
  - Goal: With Exact stops on, a click lands on the platform or track clicked, or is refused with its reason
- T-8239 [P3] {L:track-simplify} {waits:T-8232 and T-8065 part 2 on master, same code; then cloud builder B} A shortened loop's new end keeps its arriving platform
  - Context: The code is on master. The tests' click guard (only_clicked_changed, R48: every click changes just one stop) refuses this click, since the next station's stop on the way out goes too. An exception in R48's words needs Anita's yes.
  - Goal: One test makes the real click
- T-6195 [P3] {L:track-rework} {waits:T-7911, and the track goals to be done (her 12-16 rule)} Add passing tracks lays the crossovers locals need
  - Context: Her 12-11: 'i do want actual crossovers to be laid. but not high prio. people can do it themselves. the main thing is that we clean up these fake crossovers first.' After T-6150, a local on a quad's inner track reaches new outer passing tracks only through real crossovers at the station's ends (notes/T-6150-diagnosis.md, t4796).
  - Goal: Add passing tracks lays the crossovers a stopping line needs to reach the passing tracks
- T-6873 [P3] {L:track-rework} {waits:the track goals to be done (her 12-16 rule)} Platforms of different lengths on one piece of track
  - Context: Folds in T-6874: a station placed level with a built one joins it as one station (sketch: notes/T-6318-plan-L3.md; its price is open). On 4 tracks drawn as one piece, a 120 m local and a 200 m express station can't stand level (notes/T-6318-plan-L2.md). Held under her 12-16 rule until the track goals are done.
  - Goal: A station click lays platforms of the length the bar shows, and one level with a built station joins it
- T-6334 [P2] {L:track-rework} {goal:T8} {waits:T-7911, T-8174, T-8176 and T-8177; then count and close} Track rules at most 120, by handling more cases alike
  - Context: Goal Track 8 is 120 rules since 12-29 (hers: 'ok i think we can just set goal to 120'), counting each except and unless. 123 once T-8179's stack and T-8272 are in, 118 after T-7911, T-8174, T-8176 and T-8177, so nothing more to find.
  - Goal: docs/track-rules.md counts 120 or fewer, the goal's way, and still describes the whole track system
  - Other: notes/T-6609-plan.md
- T-6660 [P4] {L:track-rework} {goal:T9} No refusal near the end of a track piece
  - Context: Her 12-15: 'too close to end of piece of track: i dont understand why this is a thing. can we remove it? it's confusing.' Stations, junctions, branches and crossovers are refused within 5 m of a piece's end (SPLIT_ROOM, about 15 places in sim/src/track). A click that close could use the existing point instead. Needs an Opus plan.
  - Goal: Placing a station, branch or crossover near the end of a piece of track works, and no message mentions 5 m
- T-7549 [P2] {L:track-rework} {goal:S1} {waits:city rebuilds (world data)} Every line runs on the premade real networks
  - Context: Landing 1 is in (12-28). Eight cities built again: 779 of 783 lines run. Five ship (T-8128); Osaka's Kinosaki and L, Moscow 43 and Hong Kong Tramways are still left out, two causes, planned in T-8132 (its landing 2 is part of that). Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: All 1,838 lines on the 41 real networks run at start and on rebuild; Hong Kong 751, 751P and 761P go straight around Hang Mei Tsuen and Tin Shui Wai
  - Other: Found by T-6338; logs scratch/t6338/resave-all-1.log and -2.log; Berlin 43, 131 and 132 run with one track both ways near the end, the builder can do that itself (ends in notes/T-7497-plan.md). Hong Kong 751, 751P and 761P (from T-7682): for two of the three the track joins facing the wrong way, not a missing join (notes/T-7558-trace.md section 7)
- T-7911 [P1] {L:track-rework} Terminals work the way players expect
  - Context: Landings 3 to 5 are on master. Landing 6 is being built in the cloud; nothing of 3 to 5 is published without it.
  - Goal: A design for you first: which platforms trains use at a line's end, and what the Terminal upgrade is for
  - Other: notes/T-7911.md
- T-7961 [P3] {L:track-rework} {waits:T-7229} Crossovers where trains must turn away from a stop
  - Context: Some lines detour 30 to 300 km because the short way needs a train to pass a junction, turn on plain track and come back over a new crossover. The game never tries that; drawing it by hand works. 7 of 26 lines looked at (notes/T-7681-plan.md).
  - Goal: These lines get the crossover or an offer of it, or the message says where to draw one
  - Other: notes/T-7960.md; needs a change to rule R80, so its wording goes to Anita with the plan
- T-8174 [P3] {L:track-rework} {goal:T8} {waits:the track lead's plan; its rule text goes to Anita first} Single tracks keep the direction they were laid with
  - Context: A single track nobody set gets its direction worked out again after edits, by votes from its two ends; that flipped tracks elsewhere in T-7112, T-7128 and T-7253. Tracks in a double already store theirs.
  - Goal: Drawing or joining track never changes the direction of a single somewhere else, and rule R55 has nothing left to say
  - Other: notes/T-6334-candidates.md, section C
- T-8176 [P3] {L:track-rework} {goal:T8} {waits:the track lead's plan; its rule text goes to Anita first} End loop lines get their stops in the quickest order
  - Context: Other open lines reorder newly clicked stops for speed; a line with an end loop doesn't, so stops clicked out of order make it zigzag.
  - Goal: Stops clicked out of order on a line with an end loop come out as on any other line, and R77 has no except
  - Other: notes/T-6334-candidates.md, section D
- T-8177 [P3] {L:track-rework} {goal:T8} {waits:the track lead's plan; its rule text goes to Anita first} Switching off a move switches off track joined to it
  - Context: Track joined to a switched-off move still shows as on, but Construct all leaves it out.
  - Goal: Construct all builds exactly what shows as switched on, and R81 has no except
  - Other: notes/T-6334-candidates.md, section E
- T-8183 [P3] {L:track-rework} {goal:T8} {waits:behind T-7911 and T-8272 (the track lead's order); part 2: plan notes/T-8183-plan-L2.md, checked} Planned moves of track draw lines and stations there too
  - Context: Drag built track without constructing: planned track joined to it is drawn at its new place, but a planned line over it stays at the old one (T-8179's review, read, not run). T-8179 gives planned stations one rule; moves still have their own way of drawing. Anita, 12-28: 'make this right the neat way'.
  - Goal: Whatever waits for Construct, moves included, is drawn from one layout by one rule
  - Other: notes/T-8179-plan2.md; track lead plans it after T-8179
- T-8202 [P2] {L:track-rework} {waits:T-8201 and T-7911's change to the stop list; the track lead plans it then, from section T-8202 of notes/T-8200-plan.md} Exact stops look like the normal stop list
  - Context: Anita 12-28, players on Discord ask for it: with Exact stops on, the list is a plain numbered strip, each station once per direction, without times, other lines' bullets or loops. After the two loop tasks: same rows.
  - Goal: One stop list for every line; Exact stops adds only the stop numbers and the editing of each direction.
- T-8272 [P2] {L:track-rework} {waits:reviews done, goes in after T-7911's sixth part} Flat track crosses small water without a bridge
  - Context: Anita 12-29: tiny lakes shouldn't need ramps; thin rivers may go the same way, still at water's price. Any mapped water refuses ground track today. Up to 100 m of unbroken water, rail and off-street tram; stations stay off water. Her yes to design and rule: 'ok soudns good. lets do it'.
  - Goal: Flat track crosses up to 100 m of water without ramps, at water's price; wider water still gets a bridge.
  - Other: Plan: notes/T-8272-plan.md
- T-8273 [P3] {L:track-rework} {waits:adds a new note after an edit, so its wording goes to Anita first, with only the cases where she didn't take the stop off herself; plan in notes/T-8273-plan.md, not checked yet} An Exact line names a stop lost one way
  - Context: From T-8252's review (Opus, 12-29): an edit can take a station's call away in one direction of an Exact line while the other keeps it, and nothing is said unless the route changes too (world/impact.rs, runs.rs stops_moved).
  - Goal: The note after an edit names a stop lost in one direction
- T-8277 [P4] {L:track-rework} Older games' lines that turn past their last station
  - Context: 27 of 869 lines counted 12-28, in 7 games, half of them in one; usually 65-105 s, 3-4% of a round trip. Any stop edit cures a line. New games don't get it. notes/T-8277-plan.md has a small version: the line panel says so, with a button that looks for a crossover. After T-7911.
  - Goal: A player whose trains turn past the last station is told, and can look for a crossover there
  - Other: notes/T-7751-count-l3-result.md
- T-8275 [P3] {L:timetables} Next stops count the wait of a held train
  - Context: Was T-6352; Anita saw it. A train held 6 minutes behind another shows every time in its panel's list 6 minutes short, and later under a minute while it stands. Plan notes/T-8275-plan.md. The timetable stays the day's plan: holds exist only in the drawing, near the view. Close with that reason.
  - Goal: The train panel's times to the next stops are right for a train that is waiting
  - Other: notes/flicker-2026-12-12.md
- T-8296 [P3] {L:timetables} {waits:a player's save} Trains vanish when a timetable is set
  - Context: Was T-7171 (report 1797626721-14486a66, 12-18), closed 12-27 as not reproducible. Timetable code changed in 0.5.1 and 0.5.2, which may cover it.
  - Goal: Setting a timetable never removes a train, and no train stops longer than its timetable says
- T-8314 [P2] {L:timetables} {waits:after T-7791 and T-8203's stored mode are on master; the plan is settled} Set how long trains stand at each stop, in Exact
  - Context: Anita's yes 12-29 (passing tracks session): 'ok lets build it like this.' Players ask to set stop times or force a pass (g159, near g158, report 1798337522). Simple stays automatic (T-4858). Design: notes/T-8314-design.md; after T-7791, same schedule window.
  - Goal: On an Exact line a longer stop time can be set per stop and direction, a minimum never below the train type's dwell, with passing waits on top
- T-8073 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run covers these cities} Offer the 23 trial cities as real networks
  - Context: Anita 12-28: 'yes new cities', for 0.6, after a look at each on the map. The 23 with every line running stand in notes/T-8073.md. First each is opened in the game and looked at; the good ones ship through world data. Then menu entry, running side, names in all languages.
  - Goal: Each of the 23 can be picked as a real world network, and looks right on the map
- T-8128 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run covers these cities} The rebuilt city networks are checked and shipped
  - Context: Fukuoka, Madrid, Melbourne, Berlin and Saint Petersburg ship through world data (12-28). Osaka, Hong Kong and Moscow wait for T-8132. Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: Each rebuilt network that loses nothing is in the game, and the lines still left out have a named cause
- T-8135 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run covers these cities} Real networks' line ends run on by all that's missing
  - Context: Line ends now run on by all that is missing. Left: Osaka, Hong Kong and Moscow built again with every line running; the 40 trial cities are being built.
  - Goal: Osaka, Hong Kong, Moscow and the trial cities build with every line running
- T-8215 [P3] {L:real-networks} All of Taiwan as one real network to start from
  - Context: Anita said yes to the whole country as one start (12-29). Landing A, the build, is on master. Left: landing B, Taiwan in the new game window (notes/T-8215-plan.md, 'Settled after the check' wins), then landing C, world data builds, judges and ships it. Japan later.
  - Goal: A player can pick Taiwan in the Real world network list and start with all its rail lines, high speed trains included
- T-8248 [P3] {L:real-networks} Real networks open without capacity alerts or repeated line names
  - Context: World data rebuilds the 42 cities with it, once, and ships them.
  - Goal: A fresh real network opens without track alerts the real one wouldn't have, and lines sharing a letter can be told apart in the list
- T-8256 [P3] {L:real-networks} Real networks store their track joins when built
  - Context: The cities in the game are still the old builds; they are rebuilt once, together with T-8257 and T-8248.
  - Goal: No joint in a shipped real network has an end without an id, and rebuilt cities run the same lines and stops.
- T-8347 [P3] {L:real-networks} Try a British real network with intercity trains
  - Context: Anita wants to know how busy big intercity stations are (Penn, King's Cross, Howrah); our real networks leave out long-distance trains. Her yes to the plan 12-29 ("ok sure. can pass to world data i think"). Britain has a national timetable and published station counts. Waits for T-8215's landing A. Ships nothing.
  - Goal: A table and plot of modelled against real riders for Britain's stations, and a plain answer on whether the intercity ones come out right.

## Held features
- T-8317 [P3] {L:buses} {waits:0.6 released, then the bus update with her} A clearer rule for how fast buses run
  - Context: Anita 12-29, for a bus update after 0.6: 'look at making a better / more transparent system for bus speed'. Today: 85% of a car's speed on that road, never under 25 km/h, 28 s a stop, local streets near stops and line ends (wiki/buses.md, sim/src/track/streets.rs).
  - Goal: A player can see why a bus line is as fast as it is and what would make it faster
- T-8318 [P3] {L:buses} {waits:0.6 released, then the bus update with her} Double decker buses
  - Context: Anita 12-29, for a bus update after 0.6: 'also add double decker (longer dwell time?)'. More riders per bus, longer at each stop. Stop time is one figure for every bus today (28 s). Prices, sizes and where they pay are hers to see first.
  - Goal: A bus line can run double deckers, better on busy lines with few stops
- T-8319 [P3] {L:buses} {waits:0.6 released, then the bus update with her} Coaches for long bus lines
  - Context: Anita 12-29, for a bus update after 0.6: 'coach buses (longer dwell time, faster?)'. Earlier: T-2894 closed 2026-11-16, motorway speed put off by her; buses already route on motorways. Needs the bus speed rule first.
  - Goal: A long line with few stops is faster with coaches than with city buses
- T-8320 [P3] {L:buses} {waits:0.6 released, then the bus update with her} Laying bus stops and routes feels natural
  - Context: Anita 12-29, for a bus update after 0.6: 'maybe improve ui for laying stops and stuff cuz its a bit weird.' First list what is odd, step by step, in the game; then a design for her. On 12-28 she couldn't tell how to place a stop across a wide road.
  - Goal: Drawing a bus line with stops on both sides of a road works the way a player tries it first
- T-8329 [P3] {L:track-drawing} {waits:cloud builder A builds it} A one-way single starts from the rail its ring marks
  - Context: Older fault, found again 12-29: a single track with a direction set, started from a double, can begin on the other rail than the one its ring marks.
  - Goal: The new track starts on the rail the ring shows, in both directions
- T-8372 [P3] {L:track-drawing} Planned crossover markers vanish when tracks show apart
  - Context: Anita, 12-29: they should go at the zoom where drawn lines stop being bundled (lanes.t in rendererDraw.ts, now pairXoFade), and have the normal blueprint color and style (BP_MID_RGB, BP_RAIL_RGB), not the darker markBlueprint
  - Goal: Markers show only zoomed out, in blueprint color
- T-8333 [P2] {L:edit-speed} Small changes no longer go through the whole network
  - Context: Anita 12-29: 'could we maybe systematically find every check that like looks through all line piece or looks through all drawings in general or something?' Nine Neons read app and sim: about 200 rows in artifacts/trainworld/review/scans.
  - Goal: Pointer, map moves, clock states and edits on a big save do only the changed or visible part, each checked place fixed or named with a reason
- T-8334 [P2] {L:edit-speed} {waits:Anita's next recording on 8800, behind:question blueprintQuote} The blueprint's price never holds up the next click
  - Context: On master. Left: the orchestrator's count on Anita's recorded clicks, whether about half of the edit waiting is gone.
  - Goal: No edit waits for a price question; work counted on her clicks shows about half the edit waiting gone
- T-8336 [P2] {L:edit-speed} {waits:cloud builder B builds it, claude/t-8336} Handles and snapping look only near the pointer
  - Context: T-8333 package B, 12-29: with a build tool out, pointer moves go through every station and track piece (stationEnds, NodeDrag.hit, snap's lists).
  - Goal: A pointer move's work stays the same with 2,000 more pieces far away; a unit test guards it
- T-8337 [P2] {L:edit-speed} A hover asks only what is near the pointer
  - Context: T-8333 package C, 12-29: what T-8310 leaves of the pointer's 20% of long frames; its first step measures. After T-8310 and T-8181.
  - Goal: Marks, trains and junctions under the pointer come from an index, none from a walk of all
- T-8339 [P2] {L:edit-speed} {after:T-3418} No freeze when the map stops with a build tool
  - Context: T-8267, 12-29: with a build tool out the hill shading is drawn again each time the map stops, 85-137 ms in replays, about 8% of the long frames in Anita's recording (inferred). notes/T-8267.md 'Her play, 12-29'.
  - Goal: Stopping the map redraws only shading that is new on the screen, in slices
- T-8342 [P3] {L:world-tooling} The play tool opens a save without lines
  - Context: T-8183, 12-29: play.mjs start and reload never finish on a .save file with no lines, since fileReady in checks/lib/reads.mjs waits for a line. The game itself loads it.
  - Goal: play.mjs start and reload finish on a save with no lines
- T-8345 [P2] {L:achievements} Thirteen new achievements
  - Context: notes/achievements-round-2.md, worked out with Anita 12-29 ('yup can send it'). Names, rules and points in its table. Check first: can ferry stops and cable car stations join a complex; how to tell trains use all 8 tracks. Thresholds not marked hers are tried on real saves.
  - Goal: The thirteen can be earned, none already held by every big save, no scan of the network per edit
- T-8346 [P3] {L:achievements} {waits:T-3377, T-8345 and T-8361 on master first} Pale medals for achievements from your other games
  - Context: notes/achievements-round-2.md, worked out with Anita 12-29 ('yup can send it'). Each save's entry in the saves list carries its achievements and goals. Copies, modded games and sandboxes don't count.
  - Goal: An achievement earned in another game shows a pale medal here, with that game's name on hover
- T-8348 [P2] {L:edit-speed} Trains stay on the map while a stop edit calculates
  - Context: Built, tree t8348. The new timetable's arrival can still empty a line whose new last stop needs a turnback: T-8373, on master too. Left: run 2 in notes/T-8348-plan.md, a middle stop removed from a line that keeps running.
  - Goal: A line that keeps running keeps its trains from the click until its new timetable is in, and after
- T-8349 [P2] {L:edit-speed} {waits:a recording made with T-8340 that shows one of these lists; the plan found they cost under 1% of her long frames} The page's lists after an edit follow only what changed
  - Context: T-8333 package D, 12-29: after each edit or state the page goes through every track piece again for zones, the Build panel's upkeep, the station tool's layout, the delete tool and track picking. Rows 12 to 16 in notes/T-8333-scans.md.
  - Goal: On a big save an edit updates only its own pieces in these lists, and ?patch=check agrees with lists made from nothing
- T-8350 [P2] {L:edit-speed} Edited cities out of view wait for the quiet calculation
  - Context: T-8327's look, 12-29, confirmed by step 1: once an edit's trips are final, an edited city out of view (Cairo) is opened at full detail and solved at once: 145 s more on player-big. Plan notes/T-8350-plan.md.
  - Goal: After an edit only a city in view or selected gets full detail at once, the others with the quiet calculation 2 minutes later
- T-8351 [P3] {L:small-fixes} Say when a dragged train needs one more train (taking, 2026-12-29, agent t8351)
  - Context: T-7791's look, 12-29: dragging a train in the timetable can put it a minute behind another of its own line, and 'trains needed' went from 5 to 6, with no word about either while dragging. After T-7791 lands.
  - Goal: While dragging, the hint says when the new time needs another train
- T-8352 [P3] {L:small-fixes} {waits:T-7911's last part on master: both change what Stop editing does. Anita said yes 12-29 (a-2026-12-29-62)} Undo survives a crossover built after stop editing
  - Context: Found 12-29, same before: remove a line's end stop, Stop editing: the game builds the crossover the new end needs ($40.1M in the look) and the whole undo list empties, as Construct does. The player only edited stops. The track lead decides how.
  - Goal: After Stop editing, Ctrl+Z still brings back the line as it was
- T-8355 [P3] {L:cleanup} {waits:T-8362 on master first} Rerouting and station data say each thing once
  - Context: Code health 12-29 (notes/code-health-2026-12-29-track.md), plan notes/T-8355-plan.md: undo and rollback become a plain apply, nine copies of apply, merge and add to the undo step become one function. The shared station struct is dropped. After T-8362.
  - Goal: Undo is a plain apply, and an edit's follow-ups go through one function
- T-8357 [P3] {L:cleanup} Stations are drawn by one loop, flags have names
  - Context: Code health 12-29, drawing 2, 4 and 6. Plan notes/T-8357-plan.md. Also deletes a station flag that every edit fills and nothing reads. After T-8356.
  - Goal: One copy of each, about 75 lines fewer
- T-8359 [P3] {L:cleanup} {waits:built on claude/t-8359, in review} A setting reaches the simulation through one message
  - Context: Code health 12-29 (notes/code-health-2026-12-29-game.md), plan notes/T-8359-plan.md: the four building settings go in one message; today any display setting posts two needless ones. One table for the saved settings is dropped.
  - Goal: A new building setting is sent in one place
- T-8360 [P3] {L:cleanup} {waits:built on claude/t-8359, in review} One function decides when an edit is answered
  - Context: Code health 12-29, game 3 (notes/code-health-2026-12-29-game.md): handleEdit steers by 7 flags. The split of saveFile.ts is dropped: it only moves code. Not beside T-8352.
  - Goal: handleEdit picks one of six answers from one function with its own tests
- T-8362 [P2] {L:edit-speed} Asking a price no longer prices every station again
  - Context: From T-8333. Each price question adds up the whole network twice and prices every station anew: on the big save a station hover costs 3,297M instructions, a track hover 24M; blueprint prices took 89 s of the clock worker in Anita's recording. After T-8334.
  - Goal: Price questions use the station prices real edits charge from, equal to the bit
- T-8363 [P2] {L:edit-speed} Work after an edit comes in short steps
  - Context: From T-8333. After most edits the page prepares the undo in one go, 40 ms each, 97 times in Anita's recording; the first step of simplifying strokes adds 23 ms, 38 times.
  - Goal: Neither holds a frame, and an undo is still drawn at its click
- T-8364 [P3] {L:edit-speed} Dragging a selection box keeps its points
  - Context: From T-8333. Each frame of a box drag works out every track point again, 24 ms in replays of the big save.
  - Goal: A point's place is worked out once per network; box and picks stay the same
- T-8365 [P3] {L:track-rework} {waits:cloud builder A builds it} Opening check accepts old platforms that fill their piece
  - Context: Track lead 12-29 (notes/T-8365.md): the rails stay as they are. Two stations in one of 55 saves, and today's game refuses to lay such a station. A smooth curve would move built track on opening. Left: the red banner in our own checks on player-big, which players never see.
  - Goal: player-big opens without the I8 banner, and Boston's three places are still reported
- T-8366 [P4] {L:track-rework} Waypoints stay put when their track is reshaped
  - Context: From T-8251 (branch claude/t-8251): planned stations now keep their place when blueprint track is dragged, but a waypoint is stored by its distance along the piece, so it slides along the track, on planned and built track alike. Stops and waypoints work the same way.
  - Goal: A waypoint goes to the point of the new track nearest where it stood, as a planned station does
- T-8370 [P1] {L:track-rework} {after:T-7911} {waits:cloud builder A builds it, claude/t-8370} Trains backing out of a platform run over crossovers
  - Context: A train turning back may run against its track only to the nearest crossover, so each new one takes a turn away from other platforms. Anita's Terminal lost its route on Stop editing. notes/T-8370-plan.md, notes/T-7911-terminal-diagnosis.md
  - Goal: No crossover ever costs a line its way back
- T-8371 [P2] {L:track-rework} {after:T-7911 and T-8370} Turn back signs and arrows show together
  - Context: Anita, 12-29: 'i often see one when i want to click the other. shouldnt both show?' The signs follow what the line does now. Second piece of notes/platforms-per-line-design.md; needs a plan by the track lead
  - Goal: A click on the turn back sign always turns trains there
- T-8367 [P3] {L:small-fixes} {waits:judged, goes in with looks3} Hair fits under the shop's hats
  - Context: From T-8361's sheet (artifacts/trainworld/scratch/t8361/hats.png; Anita: 'achievements looks fine'). Under the conductor's hat and the frog hat the hair is cut off flat, so square corners stick out at the sides; with cat and bunny ears a dark tuft of the long hair shows between the ears, on riders on the map too. In map/faces.ts, after T-8361 and T-8315.
  - Goal: No corner or tuft shows at four times the size, on any of the eight hats
- T-8368 [P2] {L:route-choice} Walks between stations are measured on the ground everywhere (taking, 2026-12-29, agent t8368)
  - Context: Found while planning T-8265, 12-29: walks between zones are measured at the latitude of the first open zone in the registry's order. With New York open, 300 m east-west is about 247 m in London, 198 m at 60 N and 396 m on the equator. Plan notes/T-8368-plan.md; world data sees the figures before it lands.
  - Goal: A 300 m walk between two stations counts the same at every latitude and in every direction
- T-8373 [P2] {L:track-rework} {waits:cloud builder B, after T-8272 and T-8381} Trains stay when an edit moves the last stop
  - Context: T-8348's look, 12-29 on player-big: a stop edit that lays a new turnback empties the line, also on master since T-5049; after Stop editing its trains come back one by one over 20 game minutes. Second step in notes/T-8348-plan.md, run 1 first. Trains would appear mid-line, against Anita's T-206 rule: ask her.
  - Goal: After Stop editing, the line has the trains its new timetable has under way at that minute, also while paused
- T-8379 [P2] {L:track-rework} {after:T-8370} Compare laid terminal crossovers with the best possible set
  - Context: Anita, 12-29: 'maybe we need a dedicated solver or something?' On the layout sweep, try every set of 1, then 2, then 3 crossovers per throat and compare with what the game lays: how many, and seconds. Count only; the track lead decides on a solver from it
  - Goal: Terminals get the fewest crossovers that serve the picked platforms
- T-8386 [P2] {L:track-rework} Held saves check also counts trains an hour
  - Context: Landing 6 of T-7911 cut five lines of the typical save from 25 to 15 trains an hour on opening, and the check only looks at ways and rail. A Neon can build it. notes/T-8386-plan.md
  - Goal: A landing that costs old saves trains is refused
- T-8380 [P2] {L:edit-speed} Progress bars add up trips less often
  - Context: Package J of T-8333. While trips are calculated, the page adds up every worker's every piece ten times a second, 3 to 8 ms a time: about a tenth of its busy time while placing track. Plan notes/T-8380-plan.md.
  - Goal: While trips calculate on a big save, the page adds up the pieces at most twice a second and the bar still moves smoothly
- T-8381 [P2] {L:edit-speed} {waits:its Opus review} No freeze when ground heights arrive after an edit
  - Context: Package K of T-8333. When fetched ground changes a price, the clock worker builds the whole state in one block, then again: 21 of 164 edits in Anita's 12-29 recording, median 275 ms, longest 478. Plan notes/T-8381-plan.md.
  - Goal: Previews are answered while ground heights land, and the state is built once
- T-8382 [P2] {L:map-look} {waits:T-3418's map on master} Travel time map shows more detail near stations
  - Context: Anita, 12-29, on T-3418's pictures: 'itd be nice if we had higher granularity at a local level. maybe even having lower granularity at a further level if thathelps, idk. especially far from stations.' After T-3418 is on master.
  - Goal: Zoomed in, the colors follow the walk from each station, without a slower map on a big save
- T-8383 [P4] {L:edit-speed} Station tool past a loose end checks only nearby track
  - Context: T-8336's review, 12-29: stationTool.ts boxParts filters every edge on each pointer move when the pointer is just past a loose track end, and with several candidates every line segment too. Never measured: count first.
  - Goal: A pointer move past a loose end on the big save goes through only the track near it
- T-8384 [P4] {L:edit-speed} Removing stops prices Sao Paulo's line 17 right first time
  - Context: T-8021, 12-29: on Sao Paulo day 925 ten stop removals on line 17 have a stored price 1.2 s off its search (1150.53 against 1151.74 s) and no other switch fits, so the cause is another one than T-8021's. Players see nothing; only our own check. notes/T-8021.md.
  - Goal: The two prices agree there without relaxing assert_price, or the difference is shown harmless
- T-8388 [P3] {L:track-rework} Removing all stops of a running line shows an error
  - Context: Seen on looks2 12-29 (not checked on master): Edit stops with Use exact stops, all stops of a running line removed: '[invariant] line.empty-run: running with 1 stops and 0 path entries'. The sim still calls a one stop line running.
  - Goal: A line with fewer than two stops isn't running, in either stops mode, and no error shows
- T-8390 [P2] {L:edit-speed} Placing a planned station doesn't recount the network's money (taking, 2026-12-29, agent t8390)
  - Context: Package L of T-8333. On a big save the page takes 129 ms to take in each placed station against 33 ms for track (22 of 22 in Anita's 12-29 recording): any new station makes it redo fares, region shares and profit colors. The builder counts the recounts first.
  - Goal: A planned station no line uses costs the page no more than a piece of track
- T-8391 [P3] {L:small-fixes} Undo cases of the one path check fail on master
  - Context: Landing agent 12-29: checks/t4170-one-path fails three cases on plain master, 'nothing drawn at its click': undo of a delete, of a copy and of a new line. Find out whether the check or the game is wrong.
  - Goal: The one path check passes on master
- T-8392 [P2] {L:map-look} {waits:T-8357 on master, same files} Smaller station size hides station dots sooner when zooming out
  - Context: Anita 12-29, with a picture of Guangzhou at 85%: 'if it would be below the floor, we dont show it at all, or something'. Dots are never narrower than the lines through them (ui-map.md, Dots), so zoomed out the slider does nothing. Plan: notes.
  - Goal: Zoomed out, a dot that would be smaller than its line isn't drawn, and the slider moves where that happens
- T-8393 [P2] {L:small-fixes} {waits:T-8169's panel part on master, same files} Station names cut to one letter in joined stations
  - Context: Look agent 12-29, player-big, RS Cairo North (6 stations): each row's name shows one letter, also where few lines stop, so rows can't be told apart. Master too. Now that each row has a picture that names the lines, the row may not need them. Picture artifacts/trainworld/scratch/looks1/big_cx.png.
  - Goal: Every row of a joined station shows a readable name, however many lines stop there

## Code health
- T-7596 [P1] {L:accounts-server} {waits:the first deleting pass, done about 12-30} The account's old backups are deleted on the server
  - Context: Deployed 12-25 18:16: the server counts automatic backups over 30 days old once a day and deletes nothing (TRAINWORLD_EXPIRE). Deadline: 23.1 GB on 12-25 (+767 MB/day), 32 GiB alert about Jan 6, players refused at 40 GiB about Jan 17. Her yes 12-28; deleting is on since 12-28 19:52 (setting before it: /root/shonei.env.before-expire). The count: 35,573 backups of 17,505 games, 2.65 GB, about three days of growth, so the bigger disk is needed too (T-3821-plan.md): bring Anita the exact price and steps before about January 5.
  - Goal: Automatic backups over 30 days old in a player's account are deleted, never a 0.4 original or a damaged save's last good copy.
  - Other: Backups indented under their copy, no trash button; delete questions count versions and backups; her words 12-23; backups over 30 days old are deleted (her yes 12-23), but never a 0.4 original or a damaged save's last good copy. notes/T-7596-plan.md, notes/T-3821-plan.md section 2 (if deleting frees too little, packing is designed there); the account's backups are a server landing of their own. After T-7593
- T-8270 [P1] {L:accounts-server} {waits:the app half is on master; the server deploy with 0.6, her yes} A long game's account save nears its size limit
  - Context: The game's half is on master. Left: the server deploy with the 6 MiB limit (before or with the update that carries this) and the live repair; another helper prepared that branch from 56ff0943c.
  - Goal: Long games keep saving to the account
- T-2375 [P4] {L:cleanup} Move debug probes out of main.ts
  - Context: The tsconfig part is done (T-3443). Left: about 125 lines of ?debug probes in main.ts, URL parameters read in 28 files, ten unused CSS classes.
  - Goal: The probes in their own module loaded only under ?debug, one module reads the URL parameters, the unused CSS gone.
  - Other: notes/T-2375.md, notes/T-2360.md stage 9.
- T-7697 [P3] {L:cleanup} The reference docs are a third shorter, easier to search
  - Context: In: demand-worldwide with row C, demand-runtime, ui-panels with the new ui-windows, ui-inspectors, architecture, ui-map, code-map, ui-building. Left from notes/T-7697-plan.md: track-and-service, which splits into seven files.
  - Goal: An agent finds the rules for its part of the game in one short file
  - Other: Cut plans in notes/docs-review/*.md. After T-7696
- T-7306 [P2] {L:checks} {waits:the laptop being free and a release build} First speed comparison on the laptop
  - Context: compare has not run with --on laptop yet, nor its core hold around each timed opening.
  - Goal: A release gets a verdict from the laptop too
- T-7903 [P2] {L:checks} Agents play the game with fewer hand-written probes
  - Context: {waits:2027-01-03, a week after landing 4} Landings 1 to 4 are on master (4 as T-8015, 288fb451d). On 2027-01-03 count again with the script notes/T-8015-plan.md names, then judge whether landing 5 (settled includes the lines' lanes) is still worth it.
  - Goal: A later week's count shows fewer failed calls and less hand-written page code
- T-7936 [P3] {L:landings} {waits:tree t5900 gone (its old checks still read the bridge)} Drop the bridge for old copies of cores.py
  - Context: T-7931 left three things for trees that still run the old cores.py: the in-use row, cores.py total, and pins in twpaths.ledgers. perf_compare.mjs also still handles an unfair mark nothing sets now. About 5 minutes, once every tree from before 12-26 17:15 has rebased or gone; cores.py lands by hand.
  - Goal: cores.py has one way of working
  - Other: notes/T-7931-plan.md

## Waits on a rebuild
- T-3270 [P3] {L:airports} {waits:world data: Eurostat file, size and use, then her yes to download} Eurostat airport passengers for Europe
  - Context: Eurostat avia_paoa gives passengers by airport per year, a published source beside Wikidata. Her 12-13: fold in players' reports that airports and tourist spots feel too low (1797028617, 1796768698, 1796828130).
  - Other: notes/T-2896.md
- T-5904 [P3] {L:airports} {waits:world data: the two airports' points, in its airport pass or the next} Changi and Fukuoka airport points
  - Context: Discord bug reports (triage 12-09): Changi has a second airport demand point on a runway; Fukuoka's two terminals are placed apart. Data fix. artifacts/trainworld/scratch/triage/triage-2026-12-09.md
  - Goal: Each airport's demand points sit at its real terminals
- T-8110 [P2] {L:airports} Eleven more airports get airport trips
  - Context: 14 airports have their trips, in freeze 20261229-054833. Two more rows found 12-29: Ulaanbaatar 2,180,000 (2024) and St Kitts 337,676 (estimate), in scratch/orchestrator/t8110/rows2.csv; they join the next data run. Avalon, Santa Cruz and Freeport wait for three small files (asked 12-29). Nothing usable published for Vientiane, Yangon, Kabul, Alexandria, Paro and St Vincent after two searches.
  - Goal: Every airport over 0.5 million passengers a year brings airport trips to its zone.
Tasks that land only when a pack or country is rebuilt, grouped by that rebuild, so whoever runs it knows what rides along (2026-10-26). The two replan groups are also in notes/T-1189.md "What rides along".

### Europe's next rebuild (T-1189's Europe replan ran without these, T-2302, 2026-11-05)
- T-771 [P4] {L:census-totals} Spain module from phone trip tables and INE grid
  - Context: Spain would use the ministry's phone trip tables and INE's grid.
  - Goal: Spain's trips fitted to the transport ministry's phone counts; Madrid, Barcelona, Valencia, Seville, Malaga and the 40 zones rebuilt.
  - Other: notes/someday.md
- T-853 [P4] {L:jobs-places} Tertiary share for Kosovo
  - Context: UNESCO has no tertiary share for places like Prizren, so its universities stand unscaled by OSM area: Prizren (piz) has 933 students for 0.9M people.
  - Goal: Prizren's students at a national statistics figure or a neighbour's share.
  - Other: notes/someday.md
- T-7559 [P2] {L:borders} {goal:D6} {waits:the next solve of Austria, Switzerland or China, world data picks when} Commute and everyday border multipliers for each border
  - Context: First step and its run are on master (12-28, notes/T-7559.md). Left: Austria to Switzerland has 24,200 against 16,600; China to Hong Kong is 48% over; Donegal moves 28% when Britain is solved alone; a multiplier is the same both ways, real commuting isn't; everyday trips were never fitted; the country view mixes long trips with commutes (Anita, 12-23: a lot of work before showing it).
  - Goal: Each border's multiplier names its source, crossings within 25% of published counts, a neighbour solved alone moves them under 5%, the country view shows commutes and long trips apart.
  - Other: First step, medium priority, after the long trips change (Anita, 12-25, to the trips abroad session: "yeah lets raise europe to 10% and also add those published counts", then "just like medium priority ig. like lower than this bigger long trips change"): Europe's open land borders 0.07 to 0.10, and published worker counts on Austria - Hungary, Austria - Slovakia, Denmark - Sweden, Czechia and Poland to Germany; figures at the end of notes/T-7559.md. Runs with Europe's next recalculation (about 6 h, overnight). Also notes/T-6174.md
- T-7722 [P3] {L:borders} Indian zones give back Nepali and Bhutanese land
  - Context: Zones in north India were drawn before Nepal and Bhutan were planned, so they hold about 208,000 people of Nepal and the Bhutanese town of Samdrup Jongkhar. Seven Indian zones, plus one needing a fix by hand.
  - Goal: Every town in Nepal and Bhutan belongs to its own country
  - Other: After T-7721; notes/T-3764-himalaya.md 'Land already inside shipped packs'
Also T-1344's Paris and London items if those metros are rebuilt.

### US replan (T-1189's US part)
T-1345's LODES lumps (T-043).

### China's next rebuild
- T-5059 [P2] {L:region-redraws} {waits:each country's next rebuild, through world data} Missing people and wrong zone borders, fixed at country rebuilds
  - Context: People in no zone, islands first (her 11-30): Lakshadweep, the Nicobars, San Andres, the Galapagos, Con Dao, Fernando de Noronha; also Solola, Bhamo, Carora, central Malaysia. Land in the wrong zone: Belarus, Egypt, Russia, Colombia, Abu Dhabi, Norway, Vietnam's four merges, players' four. By country: notes/zone-fixes-by-country.md, notes/T-5059.md. A redraw needs her look at a map first.
  - Goal: Every listed fix ships with its country's next rebuild.
  - Other: notes/T-5059.md
- T-5721 [P2] {L:region-redraws} {waits:world data's run synced: it changes pack_gate.py} Gate warns when a pack drives on the no-road fallback
  - Context: From T-5718's Neon review: a pack built with a wrong or empty road extract now passes the gate silently with flat 1.3x drive tables, where it used to crash. The gate should warn when a pack has drive tables but no road snap distance, so the fallback stays visible. About 20 minutes.
  - Goal: A pack on the no-road fallback shows a warning in its gate report.
- T-6033 [P3] {L:region-redraws} Small exclaves and missing coast fixed everywhere, Malaysia first
  - Context: The big data run builds the places with it (notes/big-data-run.md); no changelog item before that.
  - Goal: Every rebuild puts small cut-off pieces, coast and reclaimed land into the right zone; checks/split_zones.py --waiting then lists only rows with a known cause, anywhere in the world.
  - Other: Plan: notes/T-6033-plan.md
- T-1258 [P3] {L:jobs-places} {waits:world data: before the next full world run} Medical sites in China's countryside
  - Context: The rule is on master and changes 89 zones in rural China and 25 in North Korea at their next rebuild. Left: rebuild them with the next data run, then compare the same homes before and after.
  - Goal: After the rebuild most medical trips in those zones stay in their own county and fewer cross into other zones.
  - Other: notes/someday.md

### Korea's next rebuild, and Toronto's (tor was only re-solved in T-1239)
Also T-1344's Toronto (T-282, T-357) and Seoul (T-504) items, T-1345's Toronto airport (T-283).

### Russia's build (held)
- T-791 [P3] {L:jobs-places} {waits:world data: before the next full world run} Moscow's jobs are too even (taking, 2026-12-29, agent t791k)
  - Context: The big data run solves the places with it (notes/big-data-run.md); its changelog item comes with the first batch.
  - Goal: Moscow's jobs bunched in the centre and business districts as Mosstat's okrug figures are, by a proxy change for big cities.
  - Other: notes/someday.md

### The next data batch on every pack
- T-5848 [P2] {L:world-rebuild} Joint solve warm-starts from the previous solve
  - Context: maps-a4 12-08 12:50, her "why do we need to rerun the entire russia run for one region?": rebuilding one member of a big unit (Yekaterinburg in Russia's 174) solves the whole unit from scratch, about 2 h on 4 cores. Solved members could start from the previous solve's factors (like --init for fixed packs) and converge in a few iterations.
  - Goal: Rebuilding one region of a big country takes minutes of solving, not hours.
- T-6712 [P4] {L:world-rebuild} Far cities get about half their real long trips
  - Context: US trips past 500 km are about half of real on counted pairs, 300-500 km 1.2-1.4x, because nearby trips fall too slowly with distance (notes/T-7600-bands.md, T-6712-trial.md). Best trial: nearby steeper past 150 km, faraway x1.15; New York - Miami only 18 to 20 thousand. Needs all rows again. Anita 12-27: "yeah maybe later. its a known issue i guess."
  - Goal: Trips by distance band near real in the US and Japan with country totals kept, shown to Anita before any change; after 0.6.
  - Other: notes/T-5960-level-plan.md
- T-7075 [P4] {L:world-rebuild} Attraction visitors come from nearer
  - Context: Attraction trips use one 14.4 km decay, social outings 1 km (her 12-18). Visitors from far away already arrive at hotels (T-7840); their trip to the sight is left: Mount Rushmore draws 0.3M a year of 2.4M, also Jiuzhaigou, Chichen Itza. Locals' half: a shorter decay, by tourist share. Not urgent, her 12-25. Sim change plus one data column.
  - Goal: Tourists come from hotels near the sights, locals from across town, and remote sights like Mount Rushmore and Jiuzhaigou come near their real visitor numbers.
- T-8246 [P3] {L:world-rebuild} Drives with no road path come out 7% too long
  - Context: Opus, reading T-6852's docs: pipeline/routes.py:799,848-849,917 stores 1.3 for a pair with no road path, and drive_factor (sim/src/demand/kernel.rs:628) multiplies by 1.3 / 1.210 again, so about 1.40 of the straight line. Islands and far pairs without a road. Storing 1.210 for these pairs mends it with the next route build.
  - Goal: A pair without a road path is driven at 1.3 times the straight line.
Also T-1114's pipeline G (the nocar layer), in Code health.

### Any pack's next rebuild (lands pack by pack)
- T-315 [P3] {L:jobs-places} {waits:world data: a rebuild of the US zones; plan T-315-plan.md} Tier 0 universities sized by their own enrolment
  - Context: The US rule is on master. Left: rebuild the 228 US zones with the next data run and compare students per zone (the ten that move most), then look for official counts per institution in France and Germany.
  - Goal: Students on the right campuses: official counts in the US zones, and per institution in France and Germany.
  - Other: notes/T-315.md

## Someday
Short fields; the full context is in each task's notes file.
- T-6742 [P4] {L:world-rebuild} Fewer long trips from isolated places
  - Context: Her 12-16: someone in Yakutsk with no city nearby 'will probably just not go to other cities very often', yet income alone sets how many trips of 25-300 km people make: Yakutsk's make 2.3 times Russia's average. Long trips by purpose is dropped (Anita 12-27); holidays are a purpose of their own already. notes/T-6742.md, notes/T-6754.md
  - Goal: Isolated places make a believable number of long trips, by a design she agrees with before any fit or build.
  - Other: notes/T-6742.md
- T-8228 [P4] {L:world-rebuild} The water check ignores rivers a big zone can't keep
  - Context: The gate samples water polygons from 80 m across, but zones with a 50 m water mask keep nothing under 100 m wide. Kapit was parked for four 80 m river stretches (T-8162) and let through by hand. Sample only polygons wider than the mask's own min_width_m.
  - Goal: No zone is parked for water its mask can't hold.
- T-7248 [P4] {L:small-fixes} Street and real-route ghosts don't wait on trip calculating
  - Context: Her 12-20: not high priority, file for later. Street and real-route track ghosts can lag up to a quarter second while trips are calculating; the two seem like separate things.
  - Goal: Ghosts keep up with the pointer while trips are calculating
- T-8077 [P4] {L:small-fixes} Unused testing options leave the page address
  - Context: Anita 12-27: 'yeah lets do both'. About 24 names app/src reads that no check or tool uses. Each needs a look (docs, notes, unit tests, use by hand); one in doubt stays. The list is in the notes.
  - Goal: Every option the page reads is used by something
- T-8082 [P4] {L:small-fixes} Four more texts say train for buses and ferries
  - Context: Neon, reviewing T-8060: tripInspector.crowdingTip ('Once a train is 70% full'), marketTrip.averageTip, marketTrip.noTrain, and upgrades.waitingDoesAll (tram or train only). A player with a crowded bus or ferry route sees them.
  - Goal: Each names what the ride is, with the words T-8060 uses
- T-8300 [P4] {L:small-fixes} Undo's instant preview shows the track as it was
  - Context: Was T-7874, closed 12-25 as brief with a costly fix. Reproduced: undoing a removal, the restored piece stays missing until the new network arrives.
  - Goal: The preview an undo shows at once matches the network that follows
  - Other: notes/T-7874.md
- T-8307 [P4] {L:small-fixes} Points hold while an only line's end is moved
  - Context: Was T-8066, closed 12-28 as half a second, unreported. Moving the only running line's end can send the leaderboard a 0 until the next send. Avoid the wait that hid points (T-7865).
  - Goal: Points and the fare estimate never use a figure from before the edit
  - Other: artifacts/trainworld/review/fix-study-2026-12-27/finished-figures-plan.md
- T-7850 [P4] {L:track-rework} Lines find a shorter way by themselves
  - Context: Anita 12-25: 'find a shorter route button is a bit clunky and ideally we would jut automatically do it at some pt'. The button is dropped. Counted 12-26: 4 of the 10 held-save lines with a detour lose it once the game may lay its own crossover, and nothing says so until the line is edited. Existing track is T-7960.
  - Goal: A line with a long detour gets a shorter way without a click, where one exists
  - Other: notes/T-7681-plan.md, notes/T-7847.md
- T-8165 [P4] {L:track-rework} A loop's laps stop wherever their track has a platform
  - Context: Was T-7669, folded into T-8065 and taken out again 12-28, since it changes where trains stop. No player report. Section 5 of notes/T-8065-plan.md has what was tried, notes/T-7661-check.md point 6 the gaps. First put the lap right in edited_stops_in, where a loop against a one-sided platform comes out several laps long. Needs a plan by the track lead
  - Goal: One rule says where each lap of a loop stops, and no loop comes out longer than drawn
- T-8280 [P4] {L:track-rework} No room at one end keeps the other end's crossover
  - Context: Was T-7338, folded into T-7751 and left there as rare. With planned stations near both ends of a running line and no crossover room at one, the other end's isn't kept, so constructing that station stops the line.
  - Goal: Constructing a station keeps a running line running wherever the crossover at that end fits
  - Other: notes/T-7334-plan.md section 10
- T-8281 [P4] {L:track-rework} Construct doesn't charge for a crossover that stops the line
  - Context: Was T-7730, closed 12-24 as rare and only read in code: four tracks, automatic crossovers off, a hand-drawn crossover between same-way tracks. Construct charges, then the line can't run. Reproduce first.
  - Goal: Constructing a station never stops a line that was running
  - Other: notes/T-7487.md
- T-8283 [P4] {L:track-rework} Expand all leaves room for the next station
  - Context: Was T-7846, closed 12-26 as unreported. One station growing toward either side can take the room the next needs, so Expand all refuses it though both would fit.
  - Goal: Expand all lengthens every station on the line that has room when the others are counted
- T-8284 [P4] {L:track-rework} Passing tracks priced, then refused, at one station
  - Context: Was T-7771, closed 12-24 as one station in 4,708 and unreported. Al Fanniyah St on the big save: the button shows a price and the click is refused.
  - Goal: The price and the edit agree there
  - Other: notes/T-7667.md
- T-8285 [P4] {L:track-rework} {goal:S1} One old line still stops after converting
  - Context: Was T-7554, closed 12-26 as named on the update card and slowing every load. C06 L415 needs a longer route search. The other line's naming is done (T-7469).
  - Goal: C06 L415 runs after loading if that costs other saves nothing
  - Other: notes/T-7554-plan.md landing 2; check the save first
- T-8289 [P4] {L:track-rework} Deleting a line beside passing tracks settles the others immediately
  - Context: Was T-7594, closed 12-26 as rare and unreported. Read in code, not run: the remaining lines wait a few seconds too long at each such station until the save is reopened.
  - Goal: After such an edit the lines have the same times as when the save is reopened
  - Other: notes/T-7589.md
- T-8304 [P4] {L:track-rework} {goal:T4} Branch from a station whose platform splits over a fork
  - Context: Was T-7418, closed 12-26 as unreported; drawing from the arm works. Drawing a branch from the marker or trunk is refused. Anita kept a nearby refusal (a-2026-12-20-21); a new rule needs her OK.
  - Goal: The branch starts past the platform, on the arm it is drawn towards
  - Other: notes/T-7222.md
- T-8306 [P4] {L:track-rework} A copied line gets its headway back once trains fit
  - Context: Was T-7568, closed 12-24 as read in code only, needing an edit within the second a copy is worked out. A line copied onto full track can keep a lowered headway.
  - Goal: The copied line runs the headway it was copied with, wherever it fits
  - Other: notes/T-7568-plan.md
- T-8278 [P4] {L:passing-tracks} Platform picks count lines on their way back
  - Context: Was T-7420, closed 12-27 as unreported with another platform pickable. Picks count only lines on their way out, so a new line may take a platform a returning train uses.
  - Goal: Platform picks count every line at a station, whichever way it runs
  - Other: notes/T-7404-plan.md; if small: rail_lines_at also reads Network::back_over
- T-8288 [P4] {L:passing-tracks} New York's A uses the passing track at Fulton St
  - Context: Was T-7416, closed 12-27 as one line, old saves only, platform pickable by hand. On loading, the A stays off the passing track though its own track with the other platform would do.
  - Goal: A local moves to the passing track whenever its own track allows, without going another way
  - Other: notes/T-7416.md
- T-8290 [P4] {L:passing-tracks} Departure spacing ignores flat crossings
  - Context: Was T-1937, closed 12-24 as unreported. Lines that meet only at a flat crossing aren't spread apart, so two trains now and then reach it together.
  - Goal: Lines meeting at a flat crossing get their departures spaced for it
- T-8298 [P4] {L:passing-tracks} Passing tracks button also joins loose outer tracks
  - Context: Was T-7659, closed 12-24 as only 2 of 26 such stations have room to join. The button refuses, though no train can pass. Changing rule R82 needs Anita's OK first.
  - Goal: The button makes a station with loose outer tracks usable for passing
  - Other: notes/T-7631.md, T-7659-plan.md, docs/track-rules.md R82
- T-8302 [P4] {L:passing-tracks} Lines set by train count also wait at their ends
  - Context: Was T-7655, closed 12-24 as not worth about 4% of those lines' trains (24% at worst). 49 of 90 such lines need an end wait to let expresses pass and get none. Plan written.
  - Goal: The end waits Anita agreed to on 12-19 work on lines set by train count
  - Other: notes/T-7655-plan.md, T-7653.md
- T-8279 [P4] {L:track-simplify} Crossovers fit where the player can fit them
  - Context: Was T-7962, merged 12-27 into T-7751, which closed with it undone. Counted 12-28: three saved lines still get no crossover for want of a few metres on one piece, though hand drawing works.
  - Goal: The game finds room for a crossover wherever the player's own tool does
  - Other: notes/T-7751-count-l3-result.md part 3, T-7960.md
- T-8305 [P4] {L:track-simplify} Three station refusals say why
  - Context: Was T-6615, closed 12-26 as hardly reachable in play. Three refusals all say 'That cannot be placed here.', so a player can't tell what to change. Wording goes to Anita first.
  - Goal: Each of the three refusals gives its own reason in plain words
  - Other: notes/refusals-2026-12-14.md
- T-8292 [P4] {L:edit-speed} Old saves don't keep extra memory after opening
  - Context: Was T-7925, closed 12-26 as once per save. Cause known: longer route searches during conversion leave memory held (game-day-324: 249 to about 660 MB). A 20-line fix is written up.
  - Goal: Opening an old save leaves the clock worker about as small as before, with no line falsely stopped
  - Other: notes/T-7925.md
- T-8294 [P4] {L:edit-speed} Construct and New line show up at the click
  - Context: Was T-7236, closed 12-27 as only 0.2-0.4 s on the big save. Constructing on a busy line was never counted. Count that first.
  - Goal: Construct and New line show up at the click on big saves
  - Other: notes/T-6567-plan.md landing 12b
- T-8303 [P4] {L:edit-speed} One-way platform lines are rebuilt only by edits near them
  - Context: Was T-7792, closed 12-27 as unmeasured with whole edits at 0.1-0.3 s. By reading, every edit anywhere rebuilds each line stopping at a one-way platform. Measure on a save with many first.
  - Goal: An edit far from a one-way platform doesn't rebuild the lines stopping there
  - Other: artifacts/trainworld/scratch/orchestrator/old-reports-findings.md
- T-8297 [P4] {L:track-drawing} A line swells where its two tracks close in
  - Context: Was T-7855, closed 12-27 as one place, 7 px. Boston Blue Line east of Washington draws too thick near zoom 16.3. A fix changes how bundles are found and could move other lines.
  - Goal: The line keeps one width there at every zoom
  - Other: notes/T-7855-plan.md
- T-8299 [P4] {L:schematic-rivers} {after:v0.6} Diagram water time
  - Context: Was T-2498, closed 12-24 as speed of an experimental, off-by-default diagram. Water took 4.9 s for all Japan, redone after every rebuild that moves a station. Remeasure first.
  - Goal: Keep water per tile in mercator so an edit redoes only its tiles
  - Other: notes/T-2169.md

### Quick wins
Judged 2026-10-26: under about 2 hours of agent work each, self-contained, no data rebuild. Grouped by the files they touch, so one agent can take a batch. None found in the sim's track code.
#### Pipeline (between runs: the runner's files are in use while one runs)

### World and countries
- T-1344 [P4] {L:census-totals} Local data sources to take at a rebuild
  - Context: Paris, London, Toronto, Seoul and Mumbai each have a local source we haven't used. Brazil's hospitals could come from its health ministry's DATASUS at its next rebuild; its school half isn't needed.
  - Goal: Take one when it's cheap or its pack is rebuilt.
  - Other: notes/T-1344.md
- T-1027 [P4] {L:region-redraws} Coarse zone outlines overlap
  - Context: Outlines overlap after simplification.
  - Goal: Simplified outlines do not overlap.
  - Other: notes/someday.md
- T-462 [P4] {L:region-redraws} Japan zone tooling fixes
  - Context: Fixes to Japan zone tooling came out of T-420.
  - Goal: The fixes are made.
  - Other: notes/someday.md
- T-508 [P4] {L:jobs-places} Overture Places where OSM is thin
  - Context: OSM's completeness is under 0.3 in some places.
  - Goal: Overture Places fill those gaps.
  - Other: notes/T-508.md

### Demand
- T-263 [P4] {L:attractions} Stadium events
  - Context: Attractions' stage 3, your 2026-10-24 call. Stadiums and arenas are left out of attractions on purpose. A player asked 12-19 for team home grounds (Hanshin Koshien Stadium, Tokyo Dome, Es Con Field Hokkaido). Your 12-19: seasonal, so events; hold until events exist.
  - Goal: Stadium events as an attraction.
  - Other: notes/T-263.md
- T-461 [P4] {L:jobs-places} Japan's jobs total and public service
  - Context: Japan's jobs total and public service are off.
  - Goal: Both fixed.
  - Other: notes/someday.md
- T-5740 [P4] {L:demand-ideas} Pilgrimage and festival travel surges
  - Context: Your 12-07 idea: Hajj (Mecca, the Haramain high-speed line and the Mashair metro) as a demand event, maybe others: Kumbh Mela (Prayagraj), Chhath (Bihar), Rath Yatra (Puri), Durga Puja (Kolkata), Arbaeen (Karbala), Eid homecoming (Indonesia's mudik), Chinese New Year. A complicating factor for demand, so the design comes to you first.
  - Goal: Big yearly pilgrimages and festivals bring their real crowds to the places they happen.
- T-8096 [P4] {L:demand-ideas} Placeable attractions in a sandbox
  - Context: Anita 12-27: "custom addable POI demand", "just for destinations", "we can just do attraction right?". Spot, name, icon, visitors a year. Needs a limit by people nearby and visits at its own pin. Malls and offices are out. Not asked to be built yet. Near T-263, T-3857.
  - Goal: In a sandbox a player can place, edit and delete an attraction, sees its expected visitors first, and a station at its gate gets them
- T-8097 [P4] {L:demand-ideas} Free build mode with homes, offices and malls for money
  - Context: Anita 12-27: "be able to plop a house anywhere for money. separate game mode i guess", "we can pursue this maybe in the future". The network must not decide how much can be built. Someday; suggestions she hasn't approved: notes/T-8096.md.
  - Goal: A design for her to approve, when she picks it up
- T-8276 [P4] {L:demand-ideas} Panels show the average day riders really make
  - Context: Was T-7967, closed 12-29 as a big fix for a small gain. City pair panels run 7-12% under what riders on lines make. The smaller plan stores four new sums; pairs could then exceed city totals.
  - Goal: A panel's trips between two places match what riders make, with its rail share still right
  - Other: notes/T-7967-plan-2.md, T-7600-pairs.md
- T-8291 [P4] {L:demand-ideas} Superholiday rush on networks past 8,000 stations
  - Context: Was T-1503, closed 12-24 as very large networks only and unreported. Past 8,192 stations, holiday rush days don't lean the longer trips. The old table is gone, so lifting the limit only costs time.
  - Goal: Holiday rush days behave the same however big the network is
  - Other: notes/T-264.md
- T-8308 [P4] {L:demand-ideas} Train empties fully mid-line
  - Context: Was T-873, closed 12-24 as seen once in October and not measured again. The boarding account lets a train empty completely partway along a line. Check it still happens first.
  - Goal: The boarding account no longer empties trains mid-line
  - Other: notes/someday.md

### Performance

### Interface
- T-750 [P4] {L:real-networks} Add a real network to a running sandbox
  - Context: You want it, not urgent.
  - Goal: A city's real network can be added to a running game.
  - Other: notes/someday.md
- T-803 [P4] {L:map-look} More station faces by time of day
  - Context: Your idea.
  - Goal: More faces by time of day.
  - Other: notes/someday.md
- T-5764 [P3] {L:achievements} {waits:T-8346 on master first} A map of all regions by highest goal reached
  - Context: notes/achievements-round-2.md, worked out with Anita 12-29. Replaces the 13 colors by peak share of 12-07: saves keep goals and no peak. Six colors, all 4,950 regions, small ones as dots, a box for other games (needs the pale medals task).
  - Goal: The achievements view opens a map of the world colored by each region's best goal, right on old saves too
- T-5987 [P4] {L:map-look} Buses on a rail line's street drawn beside it
  - Context: After T-5647 (12-09) a bus on the same street as a rail line is drawn along it in the schematic, mostly hidden under it. Her 12-09: 'we can file buses drawing beside rail line as p4, i do want it but its not high prio'.
  - Goal: In the schematic, a bus that shares a street with a rail line is drawn beside the rail line, visible.
- T-8301 [P4] {L:map-look} Trains move smoothly on trips that run for days
  - Context: Was T-6538, closed 12-24 as about 1.4 px at closest zoom and unreported. After about 3 days a trip's elapsed time is too coarse, so trains move in small steps.
  - Goal: Drawn and worked out positions agree within 0.05 m however long a trip has run
  - Other: artifacts/trainworld/claude-reviews/t6201-diag.md

### Track and trains
