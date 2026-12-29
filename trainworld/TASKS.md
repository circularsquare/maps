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
- T-6852 [P2] {L:world-tooling} Mode choice, long trips and borders in the demand rules (taking, 2026-12-29, agent t6852c)
  - Context: Landings 3a and 3b are on master. Left: the comments in Rust and in six pipeline files that still name the old docs (list in notes/T-6852.md), after world data's rebuild; landing 4, long trips, borders and visitors; landing 5, the checker that counts rules.
  - Goal: Each demand rule is written once, and a session finds it in one read.
  - Other: Plan: notes/T-6852-plan4.md (landing 4)
- T-7201 [P3] {L:world-tooling} Attractions list misses landmarks and keeps closed places
  - Context: Missing: Tottori Sand Dunes, Amanohashidate (a player in Japan), Wat Pho; dunes, sandbars and gorges aren't counted. Wat Arun is in, but low. In though nobody can visit: Syonan Jinja 411,000 visits a year, Jurong Bird Park 684,000, The Istana 1.04M. OSM matches a third of the rows, so a place drops only on a positive sign.
  - Goal: Tottori Sand Dunes, Amanohashidate and Wat Arun draw visits like Senso-ji does, by class rules; places marked closed, demolished or private drop out.
- T-7723 [P3] {L:world-tooling} Driving in the hills inside a zone is too fast
  - Context: Measured 12-26. Local drives ignore slope, buses too. Peru shows slope is a real cause (flat 1.34 of published times, hills 0.68); Himalaya 0.3 to 0.4; Alps, Norway, Japan fine; China unproven. One factor by slope halves the gap and moves riders over 20% for 270M people. After the long trips switch, with a run that rewrites packs anyway.
  - Goal: A drive in hilly country takes about as long as it really does
  - Other: notes/T-7723.md (rule, files, data). Before building: a fresh look at hills between two flat ends (the rule gives them nothing). Sim half is the trainworld orchestrator's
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

## Demand

- T-4074 [P4] {L:loading} Spain blocks the game during football matches
  - Context: You, 11-23: "ok can leave as p4". From T-4071 (feedback 1795377906): Spanish ISPs block Cloudflare's shared addresses during LaLiga matches by court order. anita.garden and data.anita.garden both sit on them; the account server does not. A fallback would be a data mirror plus a page off Cloudflare, 4-6 h plus an upload at every publish.
  - Other: notes/T-4071.md group 3
- T-7720 [P3] {L:loading} One worker layout in the code (taking, 2026-12-29, agent t7720)
  - Context: The test switches ?split=0 and ?split=all keep two older worker layouts alive. T-6260 may still compare with them; after it closes nothing needs them. Players see nothing. Left by T-7656.
  - Goal: Both switches and the layouts behind them are gone
  - Other: After T-6260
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
- T-8021 [P3] {L:edit-speed} {waits:T-8125, T-8055 and T-8179 part 1 on master, same files} Stored route price differs from its search
  - Context: A stored route costs 1 to 5 s more than its search says (Sao Paulo day 925 line 17, Warsaw line 5). Read 12-28, notes/T-8021.md: only the stored price charges slow wrong-way running inside a shunt. One probe confirms it, then one function prices a piece for all. Needs a plan; same files as T-8125.
  - Goal: The two prices agree, or the check allows a difference shown to be harmless
- T-8210 [P3] {L:edit-speed} {waits:T-8021 on master, same files (plan done)} Laying a crossover replans every overtake it touches
  - Context: Of the 50-58 G of a slow row click on the big save, 15-17 G is sweep_held in overtake.rs: the plans for fast trains passing slow ones, worked out again when a click lays a crossover (track lead, 12-28, while counting T-8125). First step: count which plans really changed.
  - Goal: A click that lays a crossover works out only the passing plans it changes, with the same result
- T-8217 [P3] {L:edit-speed} {waits:T-8179 on master, same files; plan notes/T-8217-plan-2.md} Far waypoints on big networks take up to a minute
  - Context: Counted 12-29 (notes/T-8217.md): the search finds a good trip after 14 to 21 of 236 places and spends the rest shaving off about a minute of a 7 hour round trip. Plan, checked: notes/T-8217-plan-2.md, at most 15 more places once a trip is found (price_vias). About 45 minutes.
  - Goal: A far waypoint answers in about a quarter of the time, ordinary hovers no slower
- T-7640 [P1] {L:small-fixes} {waits:a player's answer} Bus lines that made money don't suddenly lose it
  - Context: A player on Discord (12-24, version not said): all their profitable bus lines have suddenly gone deep red. No cause found in the recent bus and cost changes.
  - Goal: The cause is known, and bus lines keep their profit when a game is updated
  - Other: notes/T-7640.md
- T-8154 [P3] {L:small-fixes} {waits:Anita's yes (the same link button in the complex's panel)} A complex's panel has the button for separate station names
  - Context: Three players want joined stations or bus stops to keep their own names (1798298409, 1798305532, 1798356285). A link button in each station's header does it since 0.5, but the panel of the whole complex, which one of them pictured, doesn't show it.
  - Goal: A player who opens a complex finds how to name its stations separately
- T-8168 [P3] {L:small-fixes} {waits:a save from Andy: the report has only text and pictures (notes/T-8168.md)} Edit stops and the station panel name the same platform
  - Context: Andy at Alabang (1798209216, 0.5.1): the platform he picked in Edit stops is not the one the station panel shows for that line. Not the cause of T-8153; stop storage has changed a lot since 0.5.1. First step: his save on master, to see if it still happens.
  - Goal: Both name one platform for a line's stop, or the report is known to be fixed
  - Other: notes/T-8153-plan.md
- T-8227 [P2] {L:small-fixes} {waits:its design (agent running), then Anita's pick} Settings for how new stations get their names
  - Context: Anita 12-28: 'think about how to offer more settings for automatic station naming since its something players spend a lot of time doing lol. so would be a substantial quality of life. idrk how people name stations, there seem to be a lot of systems.' Start with evidence from player saves and requests, then a design for her.
  - Goal: A player who names stations by a system gets most names right without typing them
- T-8250 [P3] {L:small-fixes} {waits:T-8227: bus stops get and keep a name the way stations do, one design} Bus stops keep their names after a save is loaded
  - Context: Seen 12-29 testing T-8198, same on master: a street stop is named after the nearest place no earlier stop in the list has taken, remembered for the page only (app/src/ui/inspector/BusInspector.tsx:118-146, nameEnd and useEndNames). A stop added mid-line takes the next free name; after a load names are dealt again in list order, so Kau Pui Lung became Ma Tau Wai.
  - Goal: A stop's name stays the same after saving, loading and adding other stops
- T-8253 [P3] {L:small-fixes} Ring lines have their symbol on the schematic (taking, 2026-12-29, agent t8253)
  - Context: The schematic puts a line's symbol at its terminals, and a closed loop has none, so circle lines go without (player report, 12-28). Cause: terminalBullets.ts skips closed loops.
  - Goal: A ring line has its symbol once on the schematic, beside the line where nothing else stands
- T-8254 [P3] {L:small-fixes} Six small things players reported, badges to saves (taking, 2026-12-29, agent t8254)
  - Context: From the 12-28 player reports, causes read by Neon: wrapped diamond badges turn round and split words, the drawing tag covers the track's direction, a boarding hover covers the numbers, -3 walking trips, an articulated bus's peak load without calculating, saves renamed only while playing. All in the plan.
  - Goal: Each of the six reads and behaves right for a player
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
- T-3853 [P3] {L:steam} {waits:her answer: downloadable first, offline later} Offline version with chosen cities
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
- T-3070 [P3] {L:demand-ideas} {waits:her answer on leaving it out} Trips between two destinations
  - Context: Your 2026-11-10: "do we have a framework for destination -> destination trips?" Airports already do this; everyday trips are home-based only. A demand change, design first.
  - Goal: A design for destination to destination trips, for you to approve.
  - Other: Notes: none yet
- T-3854 [P3] {L:demand-ideas} {waits:her answer; after 0.6} Only-intercity game mode
  - Context: Your TODO.md, 11-20: "add a "only intercity" mode where each city kinda already has feeder?" Design for you first, since it changes what the game is.
- T-3855 [P3] {L:demand-ideas} {waits:her answer: close it?} Better errand modelling
  - Context: Your TODO.md, 11-20: "better errand modelling, rather than assigning people to an errands nearby?" Design for you first, since it changes a demand rule.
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
- T-1876 [P3] {L:jobs-places} {waits:her yes to a 45 MB download} Australian jobs from the 2016 census
  - Context: Australia uses tier 0's job proxy; 2021's place of work was taken in lockdown.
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
- T-8181 [P2] {L:other-modes} {waits:built, reviewed twice, game look passed (tree t8181); goes in after T-8179} A cable runs straight between its towers and stations
  - Context: Anita, 12-28: 'i see the line bends a little befoe and after the like main towers. i'd prefer if they were perfectly straight until they reached a waypoint or station, as thatshow cables work. still rounded caps ofc.' Cable cars aren't published before this.
  - Goal: A cable has a corner at each tower or station and no curve, where it is laid and where it is drawn
- T-8198 [P2] {L:other-modes} {waits:built, game look passed (tree t8198); goes in after t8065, whose code it stands on} Shift click makes a bus stop serve one direction
  - Context: Anita 12-28: where a one-way loop uses a road both ways, shift click could add a stop for one direction, and again to flip it. Discord players also find one-way loops clunky, and can't give the way back another road. Her words, the design and the later part: notes/T-8198.md. Related: requests g030, g238.
  - Goal: A bus stop can serve either direction or both, by shift click. What else players find clunky is read and planned.
- T-8203 [P2] {L:other-modes} {waits:T-8129, T-8055 and T-8179 part 1 on master: it touches 35 files they change} Each line stores its own mode
  - Context: Anita 12-28: every mode check refers to an actual stored mode. A tram, monorail, maglev or cable car line's mode is worked out from the track under its stops, and changes when some of them go. A line with no stops left is a new line again, and its first stop decides (hers, 12-28). Place 1 and copies 5 and 7 in notes/mode-inferred-audit.md. Touches saves; needs a plan.
  - Goal: A line keeps its mode while it has a stop left, and everything reads that one stored mode
- T-8204 [P3] {L:other-modes} {waits:T-8203 on master, same files} Drawing and sound read each line's stored mode
  - Context: Trains drawn, held apart, heard and charted are told from buses, boats and cabins by a length number (under 1 is no train). A longer bus or shorter train would break it; none today. Also the tram speed hover, which calls raised street tram track ordinary tram track. Places 2 and 4 to 9, notes/mode-inferred-audit.md.
  - Goal: One stored mode per line reaches the map, sound and charts, and the length number means length only
- T-8205 [P3] {L:other-modes} {waits:T-8203 and T-8204 on master, same files} Riders' side reads stored modes for stops and lines
  - Context: A stop counts as bus only when its bus road has two points, a line as a bus when it carries bus roads; ferries are listed twice. No player case known. Places 3 and 10, copies 1 and 6 in notes/mode-inferred-audit.md. After world data's Europe run.
  - Goal: The game sends one stored mode per stop and line, and nothing works it out again
- T-8213 [P3] {L:other-modes} {waits:reviewed, pictures clean (claude/t-8213 23acadb7a); goes in with T-8181 after T-8179} Cable cars go round at the end station
  - Context: Anita 12-28, after building her first cable cars: a rounded station, and the wire goes round in a half circle past the station's middle with the cabins on it. Drawing only. notes/T-8213-plan.md.
  - Goal: At an end station the wire and the cabins go round a half circle
- T-8224 [P3] {L:other-modes} {waits:Anita picks the sounds herself, reminder 12-29} Arrival sounds per mode, and a sound for settings clicks
  - Context: Anita 12-28: trains keep their sound; ferries, trams, cable cars and buses get their own. Also a UI sound for settings like the track count: 'most ui things should have a sound response.' She finds or makes the sounds herself on 12-29; remind her then. map/stationSound.ts, public/sounds. T-8204 touches the same sound files.
  - Goal: Each of the four modes arrives with its own sound, and most controls answer a click with one
- T-2241 [P4] {L:passing-tracks} Three-speed lines with passing tracks
  - Context: Overtake plans are pairwise, so a local's waits for several faster lines are added up.
  - Goal: Measured on a three-line test, then changed only if it matters.
  - Other: notes/T-2228.md section 8
- T-7193 [P2] {L:passing-tracks} {waits:Anita's word} Where both stop, the slower line takes the passing track
  - Context: On hold (her 12-19 ~21:00: "okay we can hodl the assing track thing i guess", after her doubt "it seems hard"): no plan; look again after T-7185 lands, if players still report expresses stuck where both stop. Her 12-19 yes (a-2026-12-19-63): at a passing station where the express and the local both stop, the slower line takes the passing track and the express keeps the through platform, so it can pass. From notes/passing-tracks-sweep-2026-12-19.md and T-7119's plan 'Not asked for'.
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
- T-5520 [P3] {L:community} {waits:her yes to read one player's saves (asks.py)} Investigate repeated network too big to share errors
  - Context: Traced 6 share refusals (1 MiB drawing / 4 MiB save / 2M path caps) and options A-E in notes/T-5520.md; waits on Anita (a-2026-12-06-8).
  - Goal: Check current share size limit vs typical large player saves and identify cause/options without breaking server limits.
- T-3418 [P3] {L:map-look} {waits:her answer on the design (asks.py)} Isochrone map mode
  - Context: Your TODO 2026-11-15: a map mode showing travel time from a point to everywhere. Your pad, 11-25 (a player): also time to reach any stop, in tiers (train; train and tram; train, tram and bus), getting there by any other mode, walking or car.
  - Goal: A map mode colouring everywhere by travel time from a picked point over your network, or to the nearest stop by mode tier; design to you first.
- T-5266 [P3] {L:map-look} {waits:her answer: one hat or eight} Add expensive late-game cosmetic passenger emoji upgrades
  - Context: Anita 12-02 idea: add fun late-game money sinks letting players spend large amounts of in-game money to give passenger emoji bubbles cosmetics like cat ears or similar hats/accessories.
  - Goal: Players can buy costly in-game cosmetic upgrades that decorate passenger emoji bubbles (e.g. cat ears).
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
- T-8223 [P3] {L:map-look} Mode icons have matching line widths
  - Context: Anita 12-28, with a picture of the build bar: 'the mode icons are a bit weird lookin cuz theyre not all the same line width. would like to try to bring those mostly in line. the tire icon's tire can still be slightly thicker sinec it represents a black tire.' map/icons.tsx.
  - Goal: The mode icons look like one set at the size they are shown, the tire slightly thicker
- T-8225 [P2] {L:map-look} Lines stay on their tracks until 2x farther out
  - Context: Anita 12-28: 'we should move the zoom level at which we start bundling out by 2x. so like keep lines drawing on their track for 2x more zoomed out. might actually want 4x tbh but lets do 2 for now.' One zoom level; keep it one figure, so 4x is a one-number change.
  - Goal: Lines leave their tracks for the bundle one zoom level farther out than before, with no gap or jump on the way

## Track and trains
- T-4853 [P3] {L:real-networks} {waits:world data: tiles and realgraph rebuilt, after the 51 cities} Lines under construction and abandoned stations in the real network
  - Context: Pipeline extraction (real_extra.py, realgraph.py) and app layers, snap, and extra stations landed. Remaining: rebuild and upload extra tiles and realgraph for Japan and existing regions, update settingsTab.realAllTip, add changelog.
  - Goal: Lines under construction and abandoned stations shown in All, and track snaps to them.
  - Other: research/track-requests-2026-11-29.md row 50
- T-4248 [P3] {L:track-drawing} {waits:landings 1 to 3 built (claude/t-4248-l3), go in after T-8179 part 1; the rest on her answer} Track across the 180th meridian
  - Context: Stage 1 built and landed switched off (sim geometry across 180). Stages 2-5 were paused 11-29; Anita 12-28: "also maybe something we could work on". Two players asked (an Aleutian line, ferries US to Japan). Read again 12-28: 21-33 builder hours in five landings, ferries and buses 6-9 more (notes/T-4248-scope-2026-12-28.md). Landing 1's plan, not checked yet: notes/T-4248-L1-plan.md; it touches about 50 sim files, so it goes when little track work is in flight. Also the refusal within 5 degrees of a pole.
  - Goal: Track that crosses 180 and works like any other: sim drawing tools, then the app's lookups, map copies, picking and schematic (notes/T-4248.md).
  - Other: notes/T-4248.md
- T-7619 [P4] {L:track-drawing} Changing a station re-lays its joining track smoothly
  - Context: Set aside by Anita on 12-24. Widening or narrowing a station slides the track joining it sideways, which can leave a bend at about 1 station in 140. A smooth curve costs about 120 lines and could refuse deleting a station. Come back when the slide can go from loading too.
  - Goal: After any station edit the joining track is one smooth curve, with no sideways slide left in the code
  - Other: notes/T-7619-plan.md
- T-3523 [P3] {L:open-source} {after:v0.6} Make the public repo the real one
  - Context: Anita 12-04: do after v0.5 and post-0.5/beta bug fixing. Keep on disk at maps\trainworld as its own repo with nested trainworld\private\ (private GitHub repo backup), continue existing public repo history, rename public main -> master. Opus estimate: ~19-30 h (3-5 days, medium risk).
  - Goal: The public repo is where trainworld is developed; pull requests merge there directly, and nothing private lands in it.
  - Other: notes/T-3523-plan.md; notes/T-2913.md
- T-3377 [P3] {L:open-source} {waits:her answer on the design (asks.py)} Mod support beyond forks
  - Context: Level 1 (data open to any site) is done. Levels 2-4 are data-file mods, a JavaScript mod API, then city packs.
  - Goal: A design for you first: a small stable mod API, a modding how-to with example mods, loading a mod from a file or link; a loaded mod marks the save.
  - Other: Reference (you, 2026-11-18): peanutmow (Alice) runs an unofficial wiki, trainsworld.org, and hosts her mod there; look at how that mod is set up when designing this. The mark's entry point exists: `trainsworld.markModded("<name>")` (notes/T-3707.md); a page on another site such as trainsworld.org already marks its games.
- T-3836 [P3] {L:real-networks} {waits:her answer on the design, then a rebuild of the cities} Real network names in the player's language
  - Context: In-game feedback 11-20 (1795147183-e2778951, Japanese): on a real network, station and line names should follow the game's language. OSM often has name:ja and name:en. A design call for you: which languages, and what when a name has none. Reach: players on real networks in another language.
- T-3453 [P3] {L:schematic-layout} {after:v0.6} Finer schematic grid near dense cities
  - Context: Option B of T-3448, queued by you 2026-11-16 for later: make the sheet's grid finer wherever stations are dense, whatever the map's size; would also help cities squished too much. A redesign of the sheet's land and water grid, a day or more.
  - Goal: In a big rail-joined game (one region over 600 km, like your North America save), each city is drawn at the detail it gets alone, not squashed.
  - Other: notes/T-3448.md
- T-5456 [P4] {L:track-simplify} Line variants for branches and short trips
  - Context: Her 12-14 wish; 12-25: 'line variants is like a p4 some day thing to think about again'. Its 0.5 half, end loops both ways and terminals with several platforms, came without variants. Design and her words: notes/T-5456.md.
  - Goal: Branches and short trips of one line show and run as one line
- T-8065 [P3] {L:track-simplify} {waits:built, in the joint tree t8065 with T-7783 B, T-8147, T-8216, T-8232, T-8239} A line's way back keeps no second stop list
  - Context: {after:T-8055} {after:T-7783} Plans checked 12-28. Landing 1: notes/T-8065-plan.md, 75 min, Neon; the builder prints the 28 refusals first, and the track lead sees them unless all are a loop's second lap. Landing 2: notes/T-8065-plan-L2.md, 110 min, checked again after landing 1. Held saves at both. The loop part is T-8165. Also from T-8055: wasm/platforms.rs keeps a loop's first stop twice while an edit runs; edit the one stored lap instead.
  - Goal: Code that means one way reads that way's own stops, and none are stored twice
- T-8147 [P3] {L:track-simplify} {waits:cloud builder B has it (claude/t-8147, claude/t-8216, on top of claude/t-7783-b)} A stop added after a station goes right after it
  - Context: Question 2 of notes/T-7783-plan.md: rule D4 says a new stop goes right after the chosen row, but with a waypoint in that gap it may land behind the waypoint. For stops only; after T-7783 landing A.
  - Goal: The row's + always adds the stop next to its row, waypoint or not
- T-8169 [P2] {L:track-simplify} {waits:T-7911's landing 4 on master} Show and pick each line's platforms without a switch
  - Context: Anita asked for it 12-28 with the Terminals change. Picking hides behind the Pick platforms button, and other lines' platforms show only with Exact stops. Design: notes/platforms-per-line-design.md, her yes 12-28 ('i love it').
  - Goal: In Edit stops each stop shows its platforms and the lines on them, and a click picks one
- T-8209 [P2] {L:track-simplify} {after:T-8169} {waits:T-8169 and T-8232 on master; the track lead checks row 4 of its plan first} A stop or waypoint goes exactly where it was clicked
  - Context: Anita 12-28: 'there should be no exceptions to like exact mode clicking a waypoint or stop, it should go exactly where u click.' Three clicks break it: Add a stop after beside the circles, the same on a circle without Exact stops, and a waypoint on a platform circle. notes/T-8209-plan.md, checked; R25's wording has her yes.
  - Goal: With Exact stops on, a click lands on the platform or track clicked, or is refused with its reason
- T-8216 [P3] {L:track-simplify} {waits:cloud builder B has it (claude/t-8147, claude/t-8216, on top of claude/t-7783-b)} A circle's platform list has only where trains stop
  - Context: A circle's first stop lists the platform a starting train would leave from as well. With four tracks that hides the real one: another line's automatic platforms count the empty one as used and share a platform while one stands empty. Master too. Opus, artifacts/trainworld/review/t8055-cloud2-opus.md finding 1.
  - Goal: The list, the Edit stops hint and automatic platforms count only platforms trains stop at
- T-8232 [P3] {L:track-simplify} {waits:cloud builder B has it} An Exact loop's click keeps the way back's stop
  - Context: Built on claude/t-8232-stem and lands with T-8065 (tree t8065). Left: on an Exact A C A loop without a stop on the loop itself, a click on D between C and the loop stops both laps on the way out, since trains pass D twice within one hop. Older than this work. notes/T-8232-long-stem.md, end. Cloud builder B after T-8181.
  - Goal: D gets one stop on the way out and one on the way home
- T-8239 [P3] {L:track-simplify} {waits:T-8232 and T-8065 part 2 on master, same code; then cloud builder B} A shortened loop's new end keeps its arriving platform
  - Context: Built on claude/t-8239 and lands with T-8232 and T-8065 (tree t8065). Left after that: the tests' click guard (only_clicked_changed, rule R48: every click changes just one stop) refuses this click, since the next station's stop on the way out goes too. An exception in R48's words needs Anita's yes; then one test makes the real click.
  - Goal: The new end's arriving stop keeps its own platform
- T-6195 [P3] {L:track-rework} {waits:T-7911, and the track goals to be done (her 12-16 rule)} Add passing tracks lays the crossovers locals need
  - Context: Her 12-11: 'i do want actual crossovers to be laid. but not high prio. people can do it themselves. the main thing is that we clean up these fake crossovers first.' After T-6150, a local on a quad's inner track reaches new outer passing tracks only through real crossovers at the station's ends (notes/T-6150-diagnosis.md, t4796).
  - Goal: Add passing tracks lays the crossovers a stopping line needs to reach the passing tracks
- T-6873 [P3] {L:track-rework} {waits:the track goals to be done (her 12-16 rule)} Platforms of different lengths on one piece of track
  - Context: Folds in T-6874: a station placed level with a built one joins it as one station (sketch: notes/T-6318-plan-L3.md; its price is open). On 4 tracks drawn as one piece, a 120 m local and a 200 m express station can't stand level (notes/T-6318-plan-L2.md). Held under her 12-16 rule until the track goals are done.
  - Goal: A station click lays platforms of the length the bar shows, and one level with a built station joins it
- T-6334 [P2] {L:track-rework} {goal:T8} {waits:T-7783, T-8174, T-8175, T-8176 and T-8177; the track lead then finds the last two} Track rules at most 110, by handling more cases alike
  - Context: Goal Track 8 is 110 rules since 12-28 (hers: 'sure, 110 track rules'), counting each except and unless. 121 today, 119 after T-7911, 112 with T-7783 (R52, R53 and E5 go), T-8174, T-8175 and the two filed beside them. The last two are still to find. Loops with one lap that fits stay broken (hers 12-28).
  - Goal: docs/track-rules.md counts 110 or fewer, the goal's way, and still describes the whole track system
  - Other: notes/T-6609-plan.md
- T-6660 [P4] {L:track-rework} {goal:T9} No refusal near the end of a track piece
  - Context: Her 12-15: 'too close to end of piece of track: i dont understand why this is a thing. can we remove it? it's confusing.' Stations, junctions, branches and crossovers are refused within 5 m of a piece's end (SPLIT_ROOM, about 15 places in sim/src/track). A click that close could use the existing point instead. Needs an Opus plan.
  - Goal: Placing a station, branch or crossover near the end of a piece of track works, and no message mentions 5 m
- T-7549 [P2] {L:track-rework} {goal:S1} {waits:city rebuilds (world data)} Every line runs on the premade real networks
  - Context: Landing 1 is in (12-28). Eight cities built again: 779 of 783 lines run. Five ship (T-8128); Osaka's Kinosaki and L, Moscow 43 and Hong Kong Tramways are still left out, two causes, planned in T-8132 (its landing 2 is part of that). Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: All 1,838 lines on the 41 real networks run at start and on rebuild; Hong Kong 751, 751P and 761P go straight around Hang Mei Tsuen and Tin Shui Wai
  - Other: Found by T-6338; logs scratch/t6338/resave-all-1.log and -2.log; Berlin 43, 131 and 132 run with one track both ways near the end, the builder can do that itself (ends in notes/T-7497-plan.md). Hong Kong 751, 751P and 761P (from T-7682): for two of the three the track joins facing the wrong way, not a missing join (notes/T-7558-trace.md section 7)
- T-7783 [P2] {L:track-rework} {waits:review of part A, then T-8055 and T-8129 on master; part B after T-8220} One message adds, drops or moves a stop or waypoint
  - Context: Part A is on master: the app sends one message to put, move or take a stop or a waypoint. Left: part B, which cloud builder B is building.
  - Goal: One message serves both, and the waypoint versions are gone
  - Other: notes/one-stop-model-plan.md landing 4; after T-7727 B
- T-7911 [P2] {L:track-rework} Terminals work the way players expect
  - Context: Landings 1 and 2 of notes/T-7911-plan.md are in: the app and the track code take any number of platforms at a line's end; nothing a player sees. Left, landings 3 to 6: lines use the platforms the player picks, new lines take free ones, and crossovers are laid once per throat. Never publish 3, 4 or 5 without 6.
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
- T-8179 [P2] {L:track-rework} {waits:both halves ready in t8179c; Anita's yes to two rule rows (a-2026-12-29-24)} Blueprint track pushed by a planned station shows once
  - Context: Anita saw 4 planned tracks where she drew 2 (12-28): a planned station pushes planned track, and the map draws the old place too. Construct lays it right. One rule for track, lines and station boxes, two landings, Opus, about 4 hours; the first isn't published without the second. Plan: notes/T-8179-plan2.md
  - Goal: Blueprint track is drawn only where Construct will lay it; built track shows both its place now and its new one
  - Other: notes/T-8179-plan.md
- T-8183 [P3] {L:track-rework} {goal:T8} {waits:part 1 is with cloud builder A (claude/t-8183, on T-8179 and T-8235); part 2's plan is the track lead's} Planned moves of track draw lines and stations there too
  - Context: Drag built track without constructing: planned track joined to it is drawn at its new place, but a planned line over it stays at the old one (T-8179's review, read, not run). T-8179 gives planned stations one rule; moves still have their own way of drawing. Anita, 12-28: 'make this right the neat way'.
  - Goal: Whatever waits for Construct, moves included, is drawn from one layout by one rule
  - Other: notes/T-8179-plan2.md; track lead plans it after T-8179
- T-8202 [P2] {L:track-rework} {waits:T-8201 and T-7911's change to the stop list; the track lead plans it then, from section T-8202 of notes/T-8200-plan.md} Exact stops look like the normal stop list
  - Context: Anita 12-28, players on Discord ask for it: with Exact stops on, the list is a plain numbered strip, each station once per direction, without times, other lines' bullets or loops. After the two loop tasks: same rows.
  - Goal: One stop list for every line; Exact stops adds only the stop numbers and the editing of each direction.
- T-8218 [P3] {L:track-rework} {waits:T-8179 part 1 on master, whose code it uses} Overlay shows the built neighbour's new curve
  - Context: A station planned near a built one: Construct lays the built station's curve again too (edit_neighbours, world/ops.rs), but the overlay solves only the planned group, so it draws the track curving in and out between them and Construct lays it straight. Master too. From T-8179 landing 1, notes/T-8179.md.
  - Goal: Built track near a planned station shows the place Construct will give it
- T-8229 [P3] {L:track-rework} {waits:Anita's yes (the map would jump to the fault)} A refused Construct says which piece is at fault
  - Context: Constructing many blueprints at once builds nothing when one has a fault, and the message names no place (T-8190's review, 12-29). The sim knows the piece or station. A player with 40 blueprint pieces in two cities has to search for it.
  - Goal: The refusal shows or names the piece or station at fault
- T-8235 [P2] {L:track-rework} {waits:reviewed, both saves pass (claude/t-8235 95c39f3cd); goes in after T-8179} Joined track beside a station meets after an edit
  - Context: Seven joins between doubles or wider stand 3 or 6 m apart, all beside a station, in two players' games: six in the New York save, one in a big Italian one. Plan T-8235-plan.md (track lead): mend at nodes where the edit changes a push; I8 compares partners after an edit; one run tells why 200 m is refused.
  - Goal: Joined track meets after its station is edited, and why 200 m is refused is known
- T-8251 [P2] {L:track-rework} {after:T-8179 and T-8181 and T-8235} A planned station stays put when its track is reshaped
  - Context: Dragging a corner of blueprint track slides the planned stations on it along the map; one at the track's end refuses the drag with 'The platform would run past the end of the track.' Built track does this right. Plan T-8251-plan.md (track lead), checked.
  - Goal: You drag a corner and the station stays where you put it; only the bend moves
- T-8252 [P2] {L:track-rework} A stop only one direction makes is marked as such
  - Context: Lines not on Exact stops keep no mark for a stop only one way makes, so an edit can drop it, make it both ways, or lose its list row (Helsinki Line 50, 16 lines in our saves). T-8065 keeps the row only. notes/T-8065-line50-review.md: mark it on load and when Exact goes off, then the list follows from the runs.
  - Goal: You add or edit any stop and trains keep calling at every other stop, in the direction they did before
- T-8255 [P3] {L:track-rework} The drawn gap check reads folded crossovers right (taking, 2026-12-29, agent t8255)
  - Context: Boston's banner (I5 drawn gap, 9.96 px, line 233 E) is a false alarm: at Atlantic City the line is drawn whole, and drawnJoins.ts compares stroke middles where a crossover is folded into a pair. The 3 places in Washington (line 219, edge steps of 3 to 4 px at zoom 16.3) stay named: first learn where they come from.
  - Goal: The check names only places where the drawing really steps or breaks
- T-7791 [P3] {L:timetables} {waits:her answer on the design (asks.py)} Timetables let trains pass each other on single track
  - Context: Anita 12-24: 'timetables: yes i think so'. Her own idea, split off the old timetable task: on single track with passing places, a timetable is arranged so trains in opposite directions meet at stations. Today the game counts a line's two directions as one stream and leaves out waits for a meeting (T-3526). Needs a design first.
  - Goal: A player can set a timetable on a single track line where trains meet at stations with room to pass, and trains run that way
  - Other: DECISIONS.md, T-3526; design to Anita before building
- T-8073 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run covers these cities} Offer the 23 trial cities as real networks
  - Context: Anita 12-28: 'yes new cities', for 0.6, after a look at each on the map. The 23 with every line running stand in notes/T-8073.md. First each is opened in the game and looked at; the good ones ship through world data. Then menu entry, running side, names in all languages.
  - Goal: Each of the 23 can be picked as a real world network, and looks right on the map
- T-8128 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run covers these cities} The rebuilt city networks are checked and shipped
  - Context: Fukuoka, Madrid, Melbourne, Berlin and Saint Petersburg ship through world data (12-28). Osaka, Hong Kong and Moscow wait for T-8132. Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: Each rebuilt network that loses nothing is in the game, and the lines still left out have a named cause
- T-8135 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run covers these cities} Real networks' line ends run on by all that's missing
  - Context: Line ends now run on by all that is missing. Left: Osaka, Hong Kong and Moscow built again with every line running; the 40 trial cities are being built.
  - Goal: Osaka, Hong Kong, Moscow and the trial cities build with every line running
- T-8215 [P3] {L:real-networks} {waits:Anita's answers to the two asks of 12-29} Real networks built by country, players pick the zones
  - Context: Counts and design are done 12-29 (notes/T-8215.md): Taiwan 28 lines and 341 stations, Japan 857 and 8,391, high speed and many local trains missing. Left: Anita's answers on building all of Taiwan as one start and on filling in local trains, then a build plan.
  - Goal: Counts and a short design for her: one network per country, cut to the zones a player picks
- T-8240 [P2] {L:real-networks} {waits:world data, who takes it itself} Rebuilt trams don't take kilometres of detour between neighbouring stops
  - Context: The builder no longer makes these detours. 18 cities have to be rebuilt; ship prints a city's detours and still ships it.
  - Goal: Hiroshima, Berlin, Moscow and Hong Kong ship with no new detour, and shipping a city prints any it has.
- T-8248 [P3] {L:real-networks} Real networks open without capacity alerts or repeated line names
  - Context: 12-29, Nagoya's rebuilt network on 8800: a new game opens with 'Track at 100% of capacity' near Centrair, each train waiting 4 min 19 s, and the list has two lines called JC and two called E. Not checked whether other cities do the same, or whether real trains run that close. Pictures: artifacts/trainworld/scratch/look8800-1229.
  - Goal: A fresh real network opens without track alerts the real one wouldn't have, and lines sharing a letter can be told apart in the list
- T-8256 [P3] {L:real-networks} Real networks store their track joins when built
  - Context: 12-29: realsave.rs lays raw pieces without storing join ids, so a trial edit beside such a joint raises the dev warning I6 'unstored track end id at joint' (Hiroshima 7, Moscow 6, Hong Kong 1). Trains run by the fallback rule. Fix: run store_joins_ops over all nodes before the turnback loop, as track/bench.rs does. Notes: T-8240 diagnosis.
  - Goal: No joint in a shipped real network has an end without an id, and rebuilt cities run the same lines and stops

## Held features

## Code health
- T-7596 [P1] {L:accounts-server} {waits:the first deleting pass, done about 12-30} The account's old backups are deleted on the server
  - Context: Deployed 12-25 18:16: the server counts automatic backups over 30 days old once a day and deletes nothing (TRAINWORLD_EXPIRE). Deadline: 23.1 GB on 12-25 (+767 MB/day), 32 GiB alert about Jan 6, players refused at 40 GiB about Jan 17. Her yes 12-28; deleting is on since 12-28 19:52 (setting before it: /root/shonei.env.before-expire). The count: 35,573 backups of 17,505 games, 2.65 GB, about three days of growth, so the bigger disk is needed too (T-3821-plan.md): bring Anita the exact price and steps before about January 5.
  - Goal: Automatic backups over 30 days old in a player's account are deleted, never a 0.4 original or a damaged save's last good copy.
  - Other: Backups indented under their copy, no trash button; delete questions count versions and backups; her words 12-23; backups over 30 days old are deleted (her yes 12-23), but never a 0.4 original or a damaged save's last good copy. notes/T-7596-plan.md, notes/T-3821-plan.md section 2 (if deleting frees too little, packing is designed there); the account's backups are a server landing of their own. After T-7593
- T-2375 [P4] {L:cleanup} Move debug probes out of main.ts
  - Context: The tsconfig part is done (T-3443). Left: about 125 lines of ?debug probes in main.ts, URL parameters read in 28 files, ten unused CSS classes.
  - Goal: The probes in their own module loaded only under ?debug, one module reads the URL parameters, the unused CSS gone.
  - Other: notes/T-2375.md, notes/T-2360.md stage 9.
- T-7697 [P3] {L:cleanup} The reference docs are a third shorter, easier to search
  - Context: In: demand-worldwide with row C, demand-runtime, ui-panels with the new ui-windows, ui-inspectors, architecture, ui-map, code-map, ui-building. Left from notes/T-7697-plan.md: track-and-service, which splits into seven files.
  - Goal: An agent finds the rules for its part of the game in one short file
  - Other: Cut plans in notes/docs-review/*.md. After T-7696
- T-8247 [P3] {L:cleanup} Four leftovers in tests and checks folded
  - Context: Astra's scan of 12-29 (artifacts/trainworld/review/simplify-scan-1229.md, findings 1, 2, 3 and 5): the old ledger check a .test.mjs copy replaced, five copies of a test network in intercity/tests.rs, and two sets of shared test helpers. About 300 lines; no game code.
  - Goal: Each of the four has one copy, and every assertion is still made.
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
  - Context: Done 12-29: 14 airports have their trips, in freeze 20261229-054833. Left: eleven airports without a row; UBN, AVV and VVI have a rough figure, the other eight none (notes/T-8110.md).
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
- T-6033 [P3] {L:region-redraws} Tiny exclaves join the zone around them everywhere
  - Context: Her 12-10 rule: tiny exclaves always move into the zone that surrounds them, everywhere, whenever convenient. T-3033's Dagestan build adds the rule for named rows only. About 270 pieces under 25 km2 in about 190 zones, most under 5 km2. Needs a way to never leave a piece in neither zone when its owner rebuilds before its host.
  - Goal: Every rebuild moves tiny enclosed pieces to the zone around them, with no land left in neither zone; then checks/split_zones.py lists only rows with a known cause.
  - Other: Plan: notes/T-3033-absorb-plan.md (Dagestan version); check notes/T-3033-absorb-check.md case (c)
- T-8039 [P3] {L:region-redraws} {waits:world data: a names table, any time outside a sync} Indian zones carry their main town's name (taking, 2026-12-29, agent t8039)
  - Context: Found planning T-8027: many Indian zones carry the name of one small block or tehsil that isn't their main town, such as Airayan (1.8 million people), Bibhutpur (2.8 million), Zikzak, and Chamaria, whose biggest town is Barpeta. The names are plain words, so T-8027's rule for official names doesn't touch them. notes/T-8027-names.md, last paragraph.
  - Goal: Each Indian zone shows the name of the town or district people there would say, and no two share one
- T-1258 [P3] {L:jobs-places} {waits:world data: before the next full world run} Medical sites in China's countryside
  - Context: The rule is on master and changes 89 zones in rural China and 25 in North Korea at their next rebuild. Left: rebuild them with the next data run, then compare the same homes before and after.
  - Goal: After the rebuild most medical trips in those zones stay in their own county and fewer cross into other zones.
  - Other: notes/someday.md

### Korea's next rebuild, and Toronto's (tor was only re-solved in T-1239)
Also T-1344's Toronto (T-282, T-357) and Seoul (T-504) items, T-1345's Toronto airport (T-283).

### Russia's build (held)
- T-791 [P3] {L:jobs-places} {waits:world data: before the next full world run} Moscow's jobs are too even
  - Context: You said it was "definitely noticeable". Russia is built (T-2295) on tier 0's job proxy (30% GHSL non-residential volume, 50% OSM job places, 20% people). Moscow is not among T-2297's 61 census rows, so it needs a rebuild of its own.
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
- T-7850 [P4] {L:track-rework} Lines find a shorter way by themselves
  - Context: Anita 12-25: 'find a shorter route button is a bit clunky and ideally we would jut automatically do it at some pt'. The button is dropped. Counted 12-26: 4 of the 10 held-save lines with a detour lose it once the game may lay its own crossover, and nothing says so until the line is edited. Existing track is T-7960.
  - Goal: A line with a long detour gets a shorter way without a click, where one exists
  - Other: notes/T-7681-plan.md, notes/T-7847.md
- T-8165 [P4] {L:track-rework} {after:T-8065} A loop's laps stop wherever their track has a platform
  - Context: Was T-7669, folded into T-8065 and taken out again 12-28, since it changes where trains stop. No player report. Section 5 of notes/T-8065-plan.md has what was tried, notes/T-7661-check.md point 6 the gaps. First put the lap right in edited_stops_in, where a loop against a one-sided platform comes out several laps long. Needs a plan by the track lead
  - Goal: One rule says where each lap of a loop stops, and no loop comes out longer than drawn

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

### Performance

### Interface
- T-750 [P4] {L:real-networks} Add a real network to a running sandbox
  - Context: You want it, not urgent.
  - Goal: A city's real network can be added to a running game.
  - Other: notes/someday.md
- T-8257 [P4] {L:real-networks} Two trams overshoot a stop and come back
  - Context: 12-29, both in players' files too: Melbourne tram 72 runs 600 m past Stop 57 High Street before Stop 58 Bell Street (1,524 m, map 291); St Petersburg T1 passes Vasileostrovskaya and returns (1,725 m, map 1,117). Not three-armed junctions, so T-8240 doesn't reach them. Munich N20, S3, S5, Prague 23, Budapest N19 have such hops too.
  - Goal: Those hops follow the map's track, and a rebuild of the cities lists no detour that isn't a real loop
- T-803 [P4] {L:map-look} More station faces by time of day
  - Context: Your idea.
  - Goal: More faces by time of day.
  - Other: notes/someday.md
- T-5764 [P4] {L:map-look} Achievements map with every zone colored by its best share
  - Context: Anita 12-07: a world map of all zones, each colored by your peak ridership there ever: white 0, red above 0, orange 5%, gold 10%, yellow 15%, yellow-green 20%, green 25%, blue-green 30%, blue 40%, indigo 45%, purple 50%, magenta 60%, pink 75%+. Percent read as share of the zone's trips on your system (check at planning).
  - Goal: Players see at a glance where in the world they have ever done well.
- T-5987 [P4] {L:map-look} Buses on a rail line's street drawn beside it
  - Context: After T-5647 (12-09) a bus on the same street as a rail line is drawn along it in the schematic, mostly hidden under it. Her 12-09: 'we can file buses drawing beside rail line as p4, i do want it but its not high prio'.
  - Goal: In the schematic, a bus that shares a street with a rail line is drawn beside the rail line, visible.

### Track and trains
