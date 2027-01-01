# Tasks

Open agent work: a head line per task with short Need / Context / Goal / Other fields under it; detail in `notes/T-###.md`. Format and rules in `CLAUDE.md`. Each task's
`{L:<slug>}` tag names its line in `LINES.md`, Anita's view of the work by area.
P1 = now or blocking, P2 = this milestone, P3 = later. Finished or abandoned tasks move to `ARCHIVE.md`.
P4 = someday. A priority only orders tasks (Anita 2026-12-31): a P4 is open, counted and offered like any other, and
only {waits:} or {after:} holds a task back. Notes of archived
tasks (except those an open task or the handoff cites) live in `notes/archive/` by task id, in the folders `t0001-0499/`,
`t0500-0999/`, `t1000-1499/`, `t1500-1999/` and `t2000-2499/` (older ARCHIVE.md and DECISIONS.md links say
`notes/T-###.md`: look there).

**Orchestrator handoff: start with `notes/handoff.md`** (live; older ones in notes/archive/).

## World and countries
Sources: docs/country-data.md, docs/data-register.md, notes/demand-checks.md. The unattended city pipeline: notes/T-535.md "Stages".
- T-5933 [P2] {L:world-tooling} {waits:0.6's release branch: an edit before Russia's data run} Russia's zones are solved by region
  - Context: The files moved 12-11 and nothing is left in data/work. The temporary guard and the move script go with T-6436. Left: Russia's 183 plan rows have no solve region, so its zones are solved as one block of about 2 hours. An edit of the plan file under its lock, before the data run that takes Russia.
  - Goal: Russia's zones are solved by region, as China's and India's are.
  - Other: artifacts/trainworld/review/blast-radius-fable-2026-12-09.md section B and D2
- T-7201 [P3] {L:world-tooling} Attractions list misses landmarks and keeps closed places
  - Context: The data run, after 0.6's release branch, together with T-8634's and T-8642's. Map files and page views are approved; the map reading tool is asked (a-2027-01-01-26). Then attractions.json, the doc counts and the changelog item.
  - Goal: Tottori Sand Dunes, Amanohashidate and Wat Arun draw visits like Senso-ji does, by class rules; places marked closed, demolished or private drop out.
- T-7723 [P3] {L:world-tooling} {waits:the bus update, with a softer figure than planned} Driving in the hills inside a zone is too fast
  - Context: Settled by Anita 01-01: main roads and highways take 1.5 times as long in high hills and 2.5 times in mountains, by the map's classes round both ends, buses too. Goes with the bus update after 0.6, its data as the last data pass. Plan checked: notes/T-7723-plan.md. Pipeline part world data's, sim halves the trainworld orchestrator's.
  - Goal: A drive in hilly country takes about as long as it really does
  - Other: notes/T-7723.md (rule, files, data). Before building: a fresh look at hills between two flat ends (the rule gives them nothing). Sim half is the trainworld orchestrator's
- T-8259 [P2] {L:world-tooling} {waits:0.6's release branch: the first data run after it} Onslow County gets its official student counts
  - Context: Done 12-29 and 12-30 and checked on disk: 227 of 228 US zones, all 114 in China and North Korea, and the five airports. Left: Onslow County in North Carolina, whose two small colleges stopped the step before T-8259's own rule let it through. One zone, a few minutes, with the first data run after 0.6.
  - Goal: Onslow County's students come from the official counts, as in the other 227 zones.
- T-8634 [P3] {L:world-tooling} Famous nature draws visitors where people really go
  - Context: The data run with T-7201's, after 0.6's release branch, then attractions.json, the wiki text and the changelog item.
  - Goal: Big natural sights draw about their real visitors, at the spots where people go to see them, by one rule for the whole world.
- T-3764 [P3] {L:new-countries} {goal:D1} {waits:the population tile server, down until January 4} Fill the country gaps, Libya and Senegal, Mauritania, Mali next
  - Context: Nepal and Bhutan are in. Next, after 4 January 2027 (the population tile server is down): Libya, Senegal, the Gambia, Cape Verde, Guinea-Bissau, Guinea, Mauritania, Mali and Sri Lanka (you, 12-24). Then the rest of Africa, Yemen, Papua New Guinea, the Pacific. GRID3 is a source to look at for the African batches and Nigeria, which isn't a priority.
  - Goal: Each batch built and joined, next the Sahel countries, Libya and Sri Lanka.
  - Other: Folds T-2070: the next batch also confirms read-ahead. notes/T-3764.md
- T-8241 [P3] {L:new-countries} Zones for Fiji, Chukotka and the Aleutians
  - Context: None is registered, so lookups over 180 have nothing to find; a station on Adak charges the nearest zone's fares. Boxes and outlines must run on past 180, which the pipeline doesn't write yet. World data's. Takes in about 20 files of zone, outline and pack lookups over 180 (table in notes/T-4248-plan-4.md).
  - Goal: Stations in Fiji, Chukotka and the Aleutians have a zone of their own country
- T-8295 [P3] {L:solve-speed} {waits:a player's save or diagnostics, or the error in crash counts} Figures vanish and panel error after a trip update
  - Context: Was T-7127, closed 12-27 as two single reports with no save. Missing figures may be fixed by T-7606; the 'panel cannot be shown' error (12-17) is unexplained.
  - Goal: Figures and panels keep showing after a trip update
- T-8531 [P2] {L:releases} {waits:her word on the website push} The credits name every source and its right licence
  - Context: NOTICE.md is right on master and the about page is corrected in the website folder, not committed: it goes out on her word (a-2026-12-31-3), with the CBS line copied again from cbs.gov.il first. Left in the game: the satellite credit in app/src/map/basemap.ts still has EOX's old address and wording (now EOxCloudless, https://cloudless.eox.at, CC BY-NC-SA 4.0).
  - Goal: Every credit row in that file marked missing or wrong is right on the about page and in NOTICE.md

## Demand

- T-4074 [P4] {L:loading} Spain blocks the game during football matches
  - Context: You, 11-23: "ok can leave as p4". From T-4071 (feedback 1795377906): Spanish ISPs block Cloudflare's shared addresses during LaLiga matches by court order. anita.garden and data.anita.garden both sit on them; the account server does not. A fallback would be a data mirror plus a page off Cloudflare, 4-6 h plus an upload at every publish.
  - Other: notes/T-4071.md group 3
- T-8581 [P1] {L:loading} {waits:0.6's release branch; then how it starts on an iPhone (Anita has an Android)} The first visit no longer freezes before the menu
  - Context: a look on a real phone, and the first start of a built game timed
  - Goal: A fresh browser reaches the menu within a few seconds, with nothing drawn wrong.
- T-3215 [P3] {L:jobs-places} {waits:Canada's next rebuild (world data)} Canada's planned rows take census jobs
  - Context: The four Canadian metro rows (van mon cag edm) use the tier 0 jobs proxy. Census place of work by tract and home-end commuters would replace it, like England's BRES (T-3213 option B). Needs the Canada rebuild.
  - Goal: Campuses and job centres at their census jobs: UBC about 12,500 (6,360 now), SFU about 10,000 (3,400).
  - Other: UBC goes from 6,360 to about 12,500 jobs, SFU from 3,400 to about 10,000. Needs the Canada rebuild. notes/T-3213.md

## Performance
Ranked in notes/perf-survey.md and notes/T-1156.md (the all-China save) and notes/T-1200.md (slow CPUs).
- T-7229 [P3] {L:edit-speed} {waits:the track lead's plan for always cutting (her yes 12-28)} Automatic turnback crossovers wait as blueprint nodes
  - Context: No design does all of it and leaves the code simpler. The simplest cuts the track at every click and deletes planned junctions, at the price of slower clicks on busy track. First count that price: notes/T-7229-plan3.md, landing 1, checked. Then it goes to Anita with the numbers.
  - Goal: A stop click on a busy trunk laying a turnback no longer reworks trains until leaving Edit stops; passing loops and planned track leave trains alone until Construct.
  - Other: notes/T-7229-diagnosis3.md lists the places. Design: notes/T-7229-design2.md, option 2 (Anita 12-27, 'ok yes lets do neat': a planned crossover is a real junction from the start); a fresh plan first, stop if it leaves the code no simpler. Passing loops and planned track too (from T-7244, her yes 12-20: 'if it simplifies / makes things more consistent'). Old code: scratch/treesweep-2026-12-23/t7229 Plan: notes/T-7229-plan3.md
- T-7695 [P3] {L:edit-speed} {waits:one measurement on Arab Homeland once the computer is free (T-7695-design.md)} Quick numbers for an edit made during a long recalculation
  - Context: Anita 12-24, on deleting the version that no longer runs (T-7656): 'i would liek this sort of feature back in some form later ideally. i think people had it for a bit and liked it when they had it.' It took an Asia edit from an estimated 299 s to 19 s. Two designs, 12-28: notes/T-7695-design.md. First one measurement: how often the city's own first answer comes within 20 seconds of an edit.
  - Goal: On a big network, an edit made while trips are being calculated shows its own riders within about 20 seconds
  - Other: notes/T-7656-plan.md, T-4220 in ARCHIVE.md. After T-7656
- T-7973 [P2] {L:edit-speed} {waits:T-8655 on master, same files} A platform click uses what its hover worked out
  - Context: Hovers of busy platforms take 130 to 455 billion instructions, in the background; the click repeats that work (93 to 460). Landing 2 of notes/T-8655-plan.md keeps what a hover worked out, clicks then take 9 to 22. After T-8655 and T-8438.
  - Goal: Clicking a platform that was pointed at takes under 2 s on the Boston save: line 60 at 5515, line 182 at 10293.
  - Other: notes/T-7973-plan.md with notes/T-7973-L3-check.md (its fixes go in the brief); counts: notes/T-7778.md
- T-7640 [P1] {L:small-fixes} {waits:a player's answer} Bus lines that made money don't suddenly lose it
  - Context: A player on Discord (12-24, version not said): all their profitable bus lines have suddenly gone deep red. No cause found in the recent bus and cost changes.
  - Goal: The cause is known, and bus lines keep their profit when a game is updated
  - Other: notes/T-7640.md
- T-8168 [P3] {L:small-fixes} {waits:a save from Andy: the report has only text and pictures (notes/T-8168.md)} Edit stops and the station panel name the same platform
  - Context: Andy at Alabang (1798209216, 0.5.1): the platform he picked in Edit stops is not the one the station panel shows for that line. Not the cause of T-8153; stop storage has changed a lot since 0.5.1. First step: his save on master, to see if it still happens.
  - Goal: Both name one platform for a line's stop, or the report is known to be fixed
  - Other: notes/T-8153-plan.md
- T-8592 [P3] {L:small-fixes} {waits:native players' word} Spanish and Portuguese name crossovers by the right word
  - Context: From T-8590: 'cruce de vías' and 'cruzamento de vias' read as tracks crossing. Looked up in artifacts/trainworld/scratch/t8590/terms.md: es 'escape' (Spain; Latin America unsure), pt 'travessão' (Brazil; Portugal 'diagonal'). 41 texts each need rewording. Ask native players for the word first.
  - Goal: Spanish and Portuguese players read a word that means a link between two tracks
- T-8664 [P2] {L:small-fixes} {waits:world data's place lists with island names from OpenStreetMap, in a data run after 0.6} Ports on islands take the island's name
  - Context: No code yet: the base map has no island label for Alcatraz or Liberty Island. The note lists three ways on.
  - Goal: A new port within 400 m of a named island takes its name, if that name is free.
- T-8667 [P3] {L:small-fixes} {waits:0.6's release branch (built, reviewed)} The map's drawing programs take a third less to prepare
  - Context: Plan notes/T-8667-plan.md: Windows' compiler pays for early returns and repeated calls in the vertex half of the lines and trains programs. Both changed: 4.9 to 3.2 s for all 20 programs; lines alone only 8 percent. Same pixels on the typical save, each frame cheaper. The big save is left for the builder's proof.
  - Goal: All programs are ready about a third sooner on Windows, with every pixel drawn as before.
- T-8673 [P4] {L:small-fixes} Checks that build a worker pack match the demand worker
  - Context: workerPack in checks/lib.mjs is behind the demand worker: a copy of the figure-net check failed with 'undefined is not iterable' until it got an empty attractions list and an open message (found in T-8662, 01-01). Whether the repo's own checks that use it fail is unchecked.
  - Goal: Every check that uses workerPack runs, or is deleted if nobody needs it.
- T-8675 [P3] {L:small-fixes} The phone's track tools fit the screen
  - Context: Phone pictures 01-01 (artifacts/trainworld/review/phone-0101-track-1, 2, 5, 6): the selection bar is wider than the screen, so Construct, Disable and Remove are off the right edge until you swipe; the plus and minus for tracks are about 21 x 17 px; tick, undo and cross cover part of the track bar or the map mode buttons.
  - Goal: Every button of a selection is seen without a swipe or clearly hinted, and nothing covers the bars.
- T-8681 [P1] {L:small-fixes} Longer trains start a new trip calculation at once
  - Context: T-8676, played on 8800's def061ce6, 01-01: on a Simple schedule every 20 min, changing a line's train length started no new trip calculation for over 40 s; the next headway edit brought it in. On Exact every 10 min it came at once. A player who lengthens full trains may see no gain.
  - Goal: A change of train length is counted in trips as soon as any other edit, or the cause is known and is right.
- T-8698 [P3] {L:small-fixes} A train's alighting figures follow the train picked
  - Context: From T-8691, by reading, not seen in a game: TrainInspector.tsx lineAlight asks by line, run and departure, but asks again only when the account changes, so the figures can stay another train's.
  - Goal: Picking another train shows its own figures for who gets off.
- T-8702 [P1] {L:small-fixes} The real network window is smaller, has Done, no Select all (taking, 2027-01-01, agent noselectall)
  - Context: Anita, 01-01: the real world network window shouldn't have a Select all button. Picking every region at once would likely crash a player's computer. Clear and the whole country button stay.
  - Goal: The window offers single regions, the rest of a country, and Clear.
- T-4242 [P2] {L:timetables} {waits:Anita's word} Weekend riders follow weekend trains
  - Context: On hold: you, 12-22: "lets hold off on building weekend, willt hink about it later". Design ready (notes/T-4242-design.md). A player, 11-24: a short-turn copy with 0 weekday trains at midday and 2 on weekends runs, but almost nobody rides it. Weekend riders are scaled from the weekday solve (T-2335). You, 11-24: "p2 at least, its quite visible for some people."
  - Goal: A design for weekend riders that follow the weekend's own trains, with its cost in calculating time; to you before building.
  - Other: also from T-3346: weekend rows with their own hours, weekend-only lines and the board's weekday/weekend tabs (half built, notes/T-3346.md and artifacts/trainworld/tt2-unported-2026-11-19.patch), reusing GabrielMoraez's PR 13, credited

## Interface
- T-3729 [P4] {L:steam} {waits:Anita: Steam} Steam store page
  - Context: 2026-11-19: Steamworks account made, fee paid, tax form in (Valve's checks take up to about 45 days); you're taking screenshots into artifacts/trainworld/steam/screenshots, then agents make the store images. You, 2026-11-18: a free downloadable version on Steam, no paid DLC, a Ko-fi link if allowed; disclose AI code and translations. Valve bans description links. No standalone build yet.
  - Goal: A live Coming soon page, then the downloadable build at least 2 weeks later.
  - Other: research/steam-page.md
- T-3988 [P3] {L:steam} {after:v0.6} Downloadable build on itch.io, $5 suggested
  - Context: Her 12-15: Steam is unresponsive; itch.io after the 0.6 modes. You, 11-21: the standalone downloadable game with "a suggested donation of 5 dollars (but you can set it to 0)"; itch as the store ("$0 or donate", $5 suggested), and the anita.garden page linking to it. Steam stays free; no in-game donation link in the Steam build unless Valve's rules allow it.
  - Goal: An itch.io page with the downloadable build at $0 or donate ($5 suggested), linked from anita.garden.
  - Other: 11-25: no approval to wait for; her itch account exists (shonei); a first paid page may wait a few days for itch's Search and Browse review.
- T-3853 [P3] {L:steam} {waits:no rush (her 12-29): released once, with offline cities included, never first an online one} Offline version with chosen cities
  - Context: Your TODO.md, 11-20: "when we build standalone, allow offline version, choose which cities you wanna have downloaded i guess (say how much storage each one will take up)". Also from the suggestions: "make downloadable (doesnt have to be offline, but just not on web, i guess)", which T-3729's standalone build covers. Design for you first.
- T-8532 [P3] {L:steam} {waits:world data's runs after 0.6, which rebuild the same files} Replace data a paid download may not ship
  - Context: Plan notes/T-8532-plan.md. Any download, free too: landings 3a, 3b, 4 and 5b (outline pieces in Nepal, Kyrgyzstan and Oman; Paris timetable), after the world run. Only once selling is decided: the EU regions table, satellite, New York bullets. The snap sound stays: its original is CC0 (plan, landing 1); only its credit lines change, with T-8531.
  - Goal: Nothing in a paid download has a licence that forbids it
Localization (Anita 2026-11-06: Simplified and Traditional Chinese and Japanese first, Spanish and German second; no human reviewer, Claude translates and reviews for meaning; plan in research/localization.md):
- T-2714 [P3] {L:census-totals} {waits:the world data orchestrator} Census check for the countries still on GHSL
  - Context: Configs, units and plan_edit specs landed for PE, CL, SA, OM, EG (notes/T-2714.md); Korea done in T-6793. Left: rebuild-queue jobs applying the specs and rebuilding the rows, Egypt on its replan (T-2969), then pop_vs_plan on sa fas and om wik.
  - Goal: Each screened with notes/T-4647/ghsl_steps.py, a census config where a 50,000+ district is off 2x; Abu Dhabi and Al Ain separate zones.
  - Other: Polygons and several totals are in religiondots/data/geo/. notes/T-2695.md
- T-3514 [P3] {L:trams} {waits:world data's rebuild and shipping of real network trams} The rest of trams stage 3
  - Context: Stage 1 pipeline and realsave tram track support landed with 1503+1774 Rust tests and 3/3 pipeline tests, remaining: rebuild and ship real-network tram saves. Anita 12-24 dropped the junction helper and automatic stop spacing.
  - Goal: Real network saves build tram lines as tram track
  - Other: notes/T-2921.md (stage 3), notes/T-3069.md
- T-3857 [P4] {L:demand-ideas} {waits:Anita: an idea, not asked for} Sandbox demand scaling control
  - Context: Your TODO.md, 11-20, from player suggestions: "sandbox demand scaling, sandbox border damping controls". Border multipliers are already set in a sandbox's country view (T-4617, 11-28); overall demand scaling is what's left. Design for you first.
- T-6818 [P3] {L:demand-ideas} {waits:after 0.6, planned with the domestic and trips abroad sessions} Far trips taken from real flights, spread over catchments
  - Context: Her 12-17: in the range where people mostly fly, use FR24 air pairs directly (Lahore-Riyadh and the like), spread over nearby zones with no airport. Tourist pull should be added visitors, never scaled by the town's people; real air arrivals would carry it. Thinking stage: a plan first, with T-6730.
  - Goal: Far trips between real places match what actually flies between them, resorts included.
  - Other: notes/T-6730.md (her 12-17 words)
- T-8075 [P3] {L:demand-ideas} {waits:set aside by Anita; plan: a survey comparison first (notes/T-8075-plan.md)} Fit walking to surveys and add bikes as a mode
  - Context: Anita 12-27, for later: more walks, fewer cars, bikes as a mostly cosmetic mode, train use about as now. On 41 real networks (no buses) trains are near or above real in most cities, but cars are far above (Paris 54% against 34%) and walks far below (22% against 40%). Bikes were T-634, closed 12-21.
  - Goal: Walking and car shares near published surveys, bikes shown apart from walks, train totals on the 41 real networks about as before
  - Other: notes/T-8075.md
- T-5740 [P4] {L:demand-ideas} {waits:Anita: design first} Pilgrimage and festival travel surges
  - Context: Your 12-07 idea: Hajj (Mecca, the Haramain high-speed line and the Mashair metro) as a demand event, maybe others: Kumbh Mela (Prayagraj), Chhath (Bihar), Rath Yatra (Puri), Durga Puja (Kolkata), Arbaeen (Karbala), Eid homecoming (Indonesia's mudik), Chinese New Year. A complicating factor for demand, so the design comes to you first.
  - Goal: Big yearly pilgrimages and festivals bring their real crowds to the places they happen.
- T-8096 [P4] {L:demand-ideas} {waits:Anita: her idea, not asked for yet} Placeable attractions in a sandbox
  - Context: Anita 12-27: "custom addable POI demand", "just for destinations", "we can just do attraction right?". Spot, name, icon, visitors a year. Needs a limit by people nearby and visits at its own pin. Malls and offices are out. Not asked to be built yet. Near T-263, T-3857.
  - Goal: In a sandbox a player can place, edit and delete an attraction, sees its expected visitors first, and a station at its gate gets them
- T-8097 [P4] {L:demand-ideas} {waits:Anita: her idea, maybe later} Free build mode with homes, offices and malls for money
  - Context: Anita 12-27: "be able to plop a house anywhere for money. separate game mode i guess", "we can pursue this maybe in the future". The network must not decide how much can be built. Someday; suggestions she hasn't approved: notes/T-8096.md.
  - Goal: A design for her to approve, when she picks it up
- T-8276 [P4] {L:demand-ideas} {waits:Anita: big fix for a small gain} Panels show the average day riders really make
  - Context: Was T-7967, closed 12-29 as a big fix for a small gain. City pair panels run 7-12% under what riders on lines make. The smaller plan stores four new sums; pairs could then exceed city totals.
  - Goal: A panel's trips between two places match what riders make, with its rail share still right
  - Other: notes/T-7967-plan-2.md, T-7600-pairs.md
- T-8672 [P4] {L:demand-ideas} {waits:T-3077 on master, same code} An opened city counts trips from unopened neighbors
  - Context: Opening a city lowers its trips to other places, 19 percent at the median city, until its neighbors are open, since outings that start there aren't counted. Anita 01-01: 'doesn't matter that much. ideally yeah but is it hard'. The stored everyday total already holds them (notes/T-3077-plan.md, line 46). Train share of opened cities falls slightly.
  - Goal: A city's trips to other places stay the same when it is opened.
- T-8687 [P2] {L:demand-ideas} Commuters who can't ride home don't count as rail trips
  - Context: T-8677, played 01-01: with a stop disembarking only both ways, 30,178 of the city's 159,628 rail trips were commutes whose way home doesn't exist. A commute counts as rail if the way to work does. Moves trip figures: say by how much on the typical save.
  - Goal: A commute counts as rail only if there is a way home.
- T-8700 [P3] {L:demand-ideas} Trips home in the evening look at trains going home
  - Context: From T-8687's plan, by reading: evening trips home are chosen on the evening's trains to work, so a line with only outbound evening trains (possible in Exact) carries nobody home, and one with only inbound ones carries them anyway.
  - Goal: An evening trip home uses the trains that run home at that hour.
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
- T-1876 [P3] {L:jobs-places} {waits:abs.gov.au opening again January 4, then two files from Anita} Australian jobs from the 2016 census
  - Context: Compare jobs by 2016 census district with the game's. Anita's yes to both ABS files on 12-29; abs.gov.au is closed until 4 January 2027 9:00 Sydney time, and it refuses our downloads, so she fetches them in her browser after that. Plan: notes/T-1876-plan.md.
  - Goal: Commuters in Sydney, Melbourne and the other cities go to the job centres of the 2016 Working Population Profile (ABS, CC BY 4.0).
  - Other: notes/T-1857.md
- T-2511 [P3] {L:schematic-rivers} {after:v0.6} Diagram sea fallbacks
  - Context: Seen 2026-12-06: sea still ends in straight cuts at drawn grid edge (sheetMap rings along border). Jamaica Bay and Boso side not retried. Plan in notes/T-2511.md.
  - Other: notes/T-2497.md
- T-8299 [P4] {L:schematic-rivers} {after:v0.6} Diagram water time
  - Context: Was T-2498, closed 12-24 as speed of an experimental, off-by-default diagram. Water took 4.9 s for all Japan, redone after every rebuild that moves a station. Remeasure first.
  - Goal: Keep water per tile in mercator so an edit redoes only its tiles
  - Other: notes/T-2169.md
Anita's notes on build 827, 2026-11-03 late morning (verbatim in notes/todo-2026-11-03d.md, her shots in artifacts/trainworld/anita-2026-11-03d/):
- T-4335 [P3] {L:other-modes} {after:v0.5.1} {waits:its stage tasks, which do the work} Monorail as a mode
  - Context: Left: stages M4 to M8 of notes/T-4334.md section 4: track and station tools (M4), mode lists, name, icon and color shown to you (M5), map drawing and snapping to real monorails (M6), docs, wiki, changelog and one game run (M7), real-network starts on monorail track (M8). M1 to M3 are T-4483 to T-4485. It crosses other track flat (your 12-20).
  - Goal: Players can build monorail: its own track from ground to +3, 80 km/h, curves down to 30 m, its own cars and stations
  - Other: notes/T-4334.md
- T-8203 [P2] {L:other-modes} {waits:0.6 cut; then T-8371 landing 2 on master} Each line stores its own mode
  - Context: Landing 2: notes/T-8203-2-plan.md, no change for players. The stored mode is in, save level 138.
  - Goal: A line keeps its mode while it has a stop left, and everything reads that one stored mode
- T-8205 [P3] {L:other-modes} {waits:T-8203 and T-8204 on master, same files} Riders' side reads stored modes for stops and lines
  - Context: A stop counts as bus only when its bus road has two points, a line as a bus when it carries bus roads; ferries are listed twice. No player case known. Places 3 and 10, copies 1 and 6 in notes/mode-inferred-audit.md. After world data's Europe run.
  - Goal: The game sends one stored mode per stop and line, and nothing works it out again
- T-8234 [P3] {L:passing-tracks} {waits:a real save that shows it; its plan failed the check} Trains wait too long before a shared dead end stub
  - Context: Three single branches meeting at J, two trains by the game's own timetable: one stood 1,109 s just before J on its way back, on the map only. Seen by t8170 in a made-up New York network. notes/T-8170.md, last lines. First see whether a real save shows it.
  - Goal: On single track a drawn train waits about as long as its timetable says
Anita's playtest of buses and the round, 2026-10-26 (evening). "buses are cool!"
Anita's answers on T-1411 and T-1412's ideas, 2026-10-26 (afternoon). Not wanted: riders before you pay ("people can just build it and find out"), growth near good stations (confusing), flights or freight you run.
Anita's TODO.md short term, filed 2026-10-27 (morning). Her priorities: memory per zone and worker high; rest of the world after the finer demand calibration.
Anita's TODO.md short term, filed 2026-10-28 (afternoon).
Anita's TODO.md short term, filed 2026-10-27 (night).
- T-1444 [P4] {L:real-networks} {waits:Anita: an idea, not asked for} Real network as a rival game mode
  - Context: Design doc in notes/T-1444.md. Your 12-01 call: defer to P4 (long-term feature, like freight and player-built airports).
Anita's playtest of buses along roads, 2026-10-26 (night), Shenzhen, Bus 13.
Anita's TODO.md "short term", filed 2026-10-26 (afternoon).
- T-3413 [P3] {L:community} {waits:a plan for the server part, after 0.6's deploy} Save lineage, original author and copies
  - Context: Stage 1 client save lineage, header, snapshot stripping, and tooltips landed after Opus re-review. Stage 2 shonei-server lineage columns wait on T-4332.
  - Goal: Track save lineage discreetly in tooltips so a save traces back to its original.
- T-3850 [P3] {L:community} {waits:built; the switch waits for the release and Anita's yes} Friend requests and messages
  - Context: The game side and the server part are in, and stay hidden until the server switches friends on. Left: the server switch at release (Anita's yes), the translations, and private messages later.
- T-5138 [P3] {L:community} Shared maps with friends, taking turns
  - Context: Anita 12-30: 'maybe work on collaborative maps with friends … one of the msot requested forms of multiplayer'; 'taking turns fine for first version'. Design notes/T-5138-design.md: 8 tasks, on top of Friends (switched off, goes out with 0.6). Waits for her on the leaderboard, what a friend may do, and when.
  - Goal: An owner shares a map with friends; one builds at a time, the others watch, and nobody loses work
- T-8264 [P3] {L:community} {waits:the app half is on master; the server deploy with 0.6, her yes} The server keeps modded scores, marked and hidden
  - Context: The server's half (shonei-server a862be8) goes out with 0.6's server deploy, on Anita's word.
  - Goal: Modded games' scores are stored with their mark and shown nowhere
- T-8575 [P3] {L:community} {waits:0.6's server deploy} Remove the daily update's delete of a mistaken share
  - Context: From T-8557: dailyShare.ts deletes a share the server made under another id (DailyDeps.remove, its line in lookDaily, its test). Since shonei-server 6c9e89f the server refuses such an update instead. After 0.6's server deploy. Players see no difference.
  - Goal: One rule for which share a daily update replaces, held by the server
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
- T-803 [P4] {L:map-look} {waits:Anita: an idea, not asked for} More station faces by time of day
  - Context: Your idea.
  - Goal: More faces by time of day.
  - Other: notes/someday.md
- T-8685 [P1] {L:map-look} The travel time map drives around water
  - Context: Anita, 01-01 (picture, pin at Toba, Irago across Ise Bay: '34min to the pin by car or plane'): 'seems to show cars driving over water ... in practice we actually have cars go around'. Within one city the map seems to add a straight drive (ui-demand-views.md: 'taken to be on one landmass'); trips use routed roads.
  - Goal: From Irago to Toba the map says about what the trip explorer's car takes, and no color jumps straight across a bay.
- T-8693 [P2] {L:map-look} Travel times use the far city's detours and islands
  - Context: Left from T-8685: with the pin in Shizuoka, Toba still counts as about 137 min across the bay, and islands of other cities count as mainland. The detours are in market-zones.bin, but which square is which is only in each city's market pack. Likely way: each city's square list with its land in that file (pipeline/market_drives.py, a data build).
  - Goal: Between two cities the travel time map agrees with the trips in both directions.
- T-8696 [P1] {L:map-look} Trains keep their shape when zoomed far out
  - Context: Anita, 01-01, pictures south of Katowice on her Poland save: trains are 'always aggressively curved even on pretty straight track', and 'oscillate back and forth curve direction each frame'. Fine zoomed in; it starts zoomed out, just before the zoom where trains no longer show.
  - Goal: At every zoom where trains show, a train lies along its track and doesn't change shape from frame to frame.
- T-8701 [P1] {L:map-look} Station dots of one kind disappear at the same zoom (taking, 2027-01-01, agent dotfade)
  - Context: Found on the Poland pictures, 01-01: since T-8392 (0.6 only) a station with one line loses its dot sooner than one with two when zooming out, so whole lines lose their dots while the track beside them keeps them (trains from zoom 9.0 to 9.2, trams 9.3 to 10).
  - Goal: Zooming out, all train dots go together and all tram dots go together, at any station size.
- T-8703 [P2] {L:map-look} Station dots hide by how crowded the stations are
  - Context: Anita, 01-01: dots were hidden sooner (T-8392) to thin out areas full of stations, but lone lines lose theirs too; maybe make it density sensitive. T-8701 first puts back train dots for 0.6.
  - Goal: Zooming out, dots go first where stations crowd together and stay on lines with room around them, without a patchy look along one line.
- T-8563 [P3] {L:help-tutorial} One country's regions by tourism and income (taking, 2027-01-01, agent regionsmap)
  - Context: Hers, 12-31, on artifacts/trainworld/review/country-japan.png: "yes we can do the domestic trip mult thing with dots. it looks nice." Dots for hotel towns, so Kyoto shows. To think about first: a multiplier of 9 on Okinawa reads as nine times the trips, "which isnt really correct"; it counts only visitors from the rest of the country. Maybe trips a day, or words, in its place.
  - Goal: A player sees which regions of a country draw visitors and why
- T-8590 [P1] {L:translations} {waits:0.6's cut, when the texts are final} 0.6's new texts in 15 languages
  - Context: The 0.6 changelog in 15 languages, once changelog.py publish has written it into en.json.
  - Goal: Every text of 0.6 is translated and reviewed in all 15 languages.
- T-8614 [P2] {L:attractions} {waits:T-8642's data run after 0.6} Visitors to an attraction near a zone border count once
  - Context: After 0.6: share a sight's visits between the zones near it. Every open zone within 3 km counts them in full, so sights near a zone border count twice; giving each to one zone took Jerusalem's visitors from the Western Wall. Plan: notes/T-8614-3-plan.md or scratch/t8614.
  - Goal: Two open neighbors together give a sight its stated visitors, and the riders tool agrees.
- T-263 [P4] {L:attractions} {waits:an event system} Stadium events
  - Context: Attractions' stage 3, your 2026-10-24 call. Stadiums and arenas are left out of attractions on purpose. A player asked 12-19 for team home grounds (Hanshin Koshien Stadium, Tokyo Dome, Es Con Field Hokkaido). Your 12-19: seasonal, so events; hold until events exist.
  - Goal: Stadium events as an attraction.
  - Other: notes/T-263.md
- T-8642 [P4] {L:attractions} Jinji Lake's point stands in the lake
  - Context: The code landed; left is the data run after 0.6.
  - Goal: Those sights stand on their shore and get drivers
- T-8612 [P4] {L:schematic} {waits:a server deploy, her yes} Community cards mark monorail, rubber-tired and cable car lines
  - Context: The shared drawing format holds only high speed and tram, so T-8604's marks don't show on cards. Needs a format field and a server deploy.
  - Goal: Cards draw those lines as the schematic does

## Track and trains
- T-4853 [P3] {L:real-networks} {waits:world data: tiles and realgraph rebuilt, after the 51 cities} Lines under construction and abandoned stations in the real network
  - Context: Pipeline extraction (real_extra.py, realgraph.py) and app layers, snap, and extra stations landed. Remaining: rebuild and upload extra tiles and realgraph for Japan and existing regions, update settingsTab.realAllTip, add changelog.
  - Goal: Lines under construction and abandoned stations shown in All, and track snaps to them.
  - Other: research/track-requests-2026-11-29.md row 50
- T-7619 [P4] {L:track-drawing} {waits:Anita: set aside 12-24; comes back when the slide can go from loading too} Changing a station re-lays its joining track smoothly
  - Context: Set aside by Anita on 12-24. Widening or narrowing a station slides the track joining it sideways, which can leave a bend at about 1 station in 140. A smooth curve costs about 120 lines and could refuse deleting a station. Come back when the slide can go from loading too.
  - Goal: After any station edit the joining track is one smooth curve, with no sideways slide left in the code
  - Other: notes/T-7619-plan.md
- T-8266 [P3] {L:track-drawing} {waits:T-4248 on master, then the track lead counts again} Drawing track over 180 adds an end on each side
  - Context: Anita 12-29: ideally players just draw a track across and it builds this setup by itself. Always at 180, an end and a station on each side; none of T-4248-auto-gap.md's moving gap. The track lead counts it anew once T-4248 and T-8368 are in.
  - Goal: Track drawn over 180 in one piece gets a station on each side by itself
- T-3523 [P3] {L:open-source} {after:v0.6} Make the public repo the real one
  - Context: Anita 12-04: do after v0.5 and post-0.5/beta bug fixing. Keep on disk at maps\trainworld as its own repo with nested trainworld\private\ (private GitHub repo backup), continue existing public repo history, rename public main -> master. Opus estimate: ~19-30 h (3-5 days, medium risk).
  - Goal: The public repo is where trainworld is developed; pull requests merge there directly, and nothing private lands in it.
  - Other: notes/T-3523-plan.md; notes/T-2913.md
- T-3377 [P3] {L:open-source} {waits:0.6's release branch, then its first step} Mod support beyond forks
  - Context: Level 1 (data open to any site) and level 2 (mods as a settings file) are on master. Levels 3 and 4 are open: a JavaScript mod API, then city packs.
  - Goal: A design for you first: a small stable mod API, a modding how-to with example mods, loading a mod from a file or link; a loaded mod marks the save.
  - Other: Reference (you, 2026-11-18): peanutmow (Alice) runs an unofficial wiki, trainsworld.org, and hosts her mod there; look at how that mod is set up when designing this. The mark's entry point exists: `trainsworld.markModded("<name>")` (notes/T-3707.md); a page on another site such as trainsworld.org already marks its games.
  - Other: Plan: notes/T-3377-plan.md (the settings file, Anita's small version of 12-29)
- T-3453 [P3] {L:schematic-layout} {after:v0.6} Finer schematic grid near dense cities
  - Context: Option B of T-3448, queued by you 2026-11-16 for later: make the sheet's grid finer wherever stations are dense, whatever the map's size; would also help cities squished too much. A redesign of the sheet's land and water grid, a day or more.
  - Goal: In a big rail-joined game (one region over 600 km, like your North America save), each city is drawn at the detail it gets alone, not squashed.
  - Other: notes/T-3448.md
- T-5456 [P4] {L:track-simplify} Line variants for branches and short trips
  - Context: Her 12-14 wish; 12-25: 'line variants is like a p4 some day thing to think about again'. Its 0.5 half, end loops both ways and terminals with several platforms, came without variants. Design and her words: notes/T-5456.md.
  - Goal: Branches and short trips of one line show and run as one line
- T-8239 [P3] {L:track-simplify} {waits:T-8232 and T-8065 part 2 on master, same code; then cloud builder B} A shortened loop's new end keeps its arriving platform
  - Context: The code is on master. The tests' click guard (only_clicked_changed, R48: every click changes just one stop) refuses this click, since the next station's stop on the way out goes too. An exception in R48's words needs Anita's yes.
  - Goal: One test makes the real click
- T-6195 [P3] {L:track-rework} {waits:the track goals to be done (her 12-16 rule)} Add passing tracks lays the crossovers locals need
  - Context: Her 12-11: 'i do want actual crossovers to be laid. but not high prio. people can do it themselves. the main thing is that we clean up these fake crossovers first.' After T-6150, a local on a quad's inner track reaches new outer passing tracks only through real crossovers at the station's ends (notes/T-6150-diagnosis.md, t4796).
  - Goal: Add passing tracks lays the crossovers a stopping line needs to reach the passing tracks
- T-6873 [P3] {L:track-rework} {waits:the track goals to be done (her 12-16 rule)} Platforms of different lengths on one piece of track
  - Context: Folds in T-6874: a station placed level with a built one joins it as one station (sketch: notes/T-6318-plan-L3.md; its price is open). On 4 tracks drawn as one piece, a 120 m local and a 200 m express station can't stand level (notes/T-6318-plan-L2.md). Held under her 12-16 rule until the track goals are done.
  - Goal: A station click lays platforms of the length the bar shows, and one level with a built station joins it
- T-6334 [P2] {L:track-rework} {goal:T8} {waits:T-8174, T-8176 and T-8177; then count and close} Track rules at most 120, by handling more cases alike
  - Context: Goal Track 8 is 120 rules since 12-29 (hers: 'ok i think we can just set goal to 120'), counting each except and unless. 123 once T-8179's stack and T-8272 are in, 118 after T-7911, T-8174, T-8176 and T-8177, so nothing more to find.
  - Goal: docs/track-rules.md counts 120 or fewer, the goal's way, and still describes the whole track system
  - Other: notes/T-6609-plan.md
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
- T-8273 [P3] {L:track-rework} {waits:adds a new note after an edit, so its wording goes to Anita first, with only the cases where she didn't take the stop off herself; plan in notes/T-8273-plan.md, not checked yet} An Exact line names a stop lost one way
  - Context: From T-8252's review (Opus, 12-29): an edit can take a station's call away in one direction of an Exact line while the other keeps it, and nothing is said unless the route changes too (world/impact.rs, runs.rs stops_moved).
  - Goal: The note after an edit names a stop lost in one direction
- T-8296 [P3] {L:timetables} {waits:a player's save} Trains vanish when a timetable is set
  - Context: Was T-7171 (report 1797626721-14486a66, 12-18), closed 12-27 as not reproducible. Timetable code changed in 0.5.1 and 0.5.2, which may cover it.
  - Goal: Setting a timetable never removes a train, and no train stops longer than its timetable says
- T-8347 [P3] {L:real-networks} {waits:T-8470 and T-8395 landing 1 on master; world data runs it, notes/T-8347-check.md} Try a British real network with intercity trains
  - Context: Anita wants to know how busy big intercity stations are (Penn, King's Cross, Howrah); our real networks leave out long-distance trains. Her yes to the plan 12-29 ("ok sure. can pass to world data i think"). Britain has a national timetable and published station counts. Waits for T-8215's landing A. Ships nothing.
  - Goal: A table and plot of modelled against real riders for Britain's stations, and a plain answer on whether the intercity ones come out right.

## Held features
- T-8317 [P3] {L:buses} {waits:0.6 released, then the bus update with her} A clearer rule for how fast buses run
  - Context: Anita 12-29, for a bus update after 0.6: 'look at making a better / more transparent system for bus speed'. Today: 85% of a car's speed on that road, never under 25 km/h, 28 s a stop, local streets near stops and line ends (wiki/buses.md, sim/src/track/streets.rs).
  - Goal: A player can see why a bus line is as fast as it is and what would make it faster
- T-8318 [P3] {L:buses} {waits:0.6 released, then the bus update with her} Double decker buses
  - Context: Anita 12-29, for a bus update after 0.6: 'also add double decker (longer dwell time?)'. More riders per bus, longer at each stop. Stop time is one figure for every bus today (28 s). Real figures, articulated too: research/bus-types.md; her reference is Mexico City. All bus types at one speed is fine (hers, 12-31). She sees prices and sizes first.
  - Goal: A bus line can run double deckers, better on busy lines with few stops
- T-8319 [P3] {L:buses} {waits:0.6 released, then the bus update with her} Coaches for long bus lines
  - Context: Anita 12-29, for a bus update after 0.6: 'coach buses (longer dwell time, faster?)'. Earlier: T-2894 closed 2026-11-16, motorway speed put off by her; buses already route on motorways. Needs the bus speed rule first.
  - Goal: A long line with few stops is faster with coaches than with city buses
- T-8320 [P3] {L:buses} {waits:0.6 released, then the bus update with her} Laying bus stops and routes feels natural
  - Context: Anita 12-29, for a bus update after 0.6: 'maybe improve ui for laying stops and stuff cuz its a bit weird.' First list what is odd, step by step, in the game; then a design for her. On 12-28 she couldn't tell how to place a stop across a wide road.
  - Goal: Drawing a bus line with stops on both sides of a road works the way a player tries it first
- T-8595 [P2] {L:buses} {waits:the bus update: Anita 12-31, all bus changes at once} Buses don't reach 94 km/h on ordinary streets
  - Context: Landing 1 of notes/T-8317-plan.md (model and tests there). Anita 12-31: 'a bus in a town can reach 94 km/h on a normal street if the stops are really far apart? that does seem a bit buggy. maybe we should do this change even earlier?' For 0.6.
  - Goal: A bus on a street drives at the street's speed, however far its stops are
- T-8333 [P2] {L:edit-speed} {waits:package F waits for T-8203 and T-8370 on master} Small changes no longer go through the whole network
  - Context: Package F: the sim's whole-list scans, after T-8203 and T-8370.
  - Goal: Pointer, map moves, clock states and edits on a big save do only the changed or visible part, each checked place fixed or named with a reason
- T-8334 [P2] {L:edit-speed} {waits:Anita's next recording on 8800, behind:question blueprintQuote} The blueprint's price never holds up the next click
  - Context: On master. Left: the orchestrator's count on Anita's recorded clicks, whether about half of the edit waiting is gone.
  - Goal: No edit waits for a price question; work counted on her clicks shows about half the edit waiting gone
- T-8349 [P2] {L:edit-speed} {waits:a recording that shows one of these lists; the plan found they cost under 1% of her long frames} The page's lists after an edit follow only what changed
  - Context: T-8333 package D, 12-29: after each edit or state the page goes through every track piece again for zones, the Build panel's upkeep, the station tool's layout, the delete tool and track picking. Rows 12 to 16 in notes/T-8333-scans.md.
  - Goal: On a big save an edit updates only its own pieces in these lists, and ?patch=check agrees with lists made from nothing
- T-8397 [P3] {L:passing-tracks} {waits:Anita has seen T-7193 on 8800; then one ask on R117's wording (T-8397-check-2.md)} Two locals keep sharing a passing track without their express
  - Context: From T-7193's third review, notes/T-7193-review-3.md section 3: after the express is deleted, both slower lines stay on the outer track and the inner one is empty; two lines alike never separate by themselves. Master spread such lines over the platforms. After T-7193.
  - Goal: When the express goes, the lines left use both tracks again
- T-8298 [P4] {L:passing-tracks} {waits:Anita: changing R82 needs her OK} Passing tracks button also joins loose outer tracks
  - Context: Was T-7659, closed 12-24 as only 2 of 26 such stations have room to join. The button refuses, though no train can pass. Changing rule R82 needs Anita's OK first.
  - Goal: The button makes a station with loose outer tracks usable for passing
  - Other: notes/T-7631.md, T-7659-plan.md, docs/track-rules.md R82
- T-8302 [P4] {L:passing-tracks} {waits:Anita's answer on its plan} Lines set by train count also wait at their ends
  - Context: Was T-7655, closed 12-24 as not worth about 4% of those lines' trains (24% at worst). 49 of 90 such lines need an end wait to let expresses pass and get none. Plan written.
  - Goal: The end waits Anita agreed to on 12-19 work on lines set by train count
  - Other: notes/T-7655-plan.md, T-7653.md
- T-8651 [P3] {L:passing-tracks} Waits behind one faster line are counted once per station
  - Context: From T-2241's counts (notes/T-2241.md): in 6 of 35 saves with two or more faster lines, one faster line's waits count 3 to 5 times at a station, where two is the most. Korea save, Line 1 express: 17.5 min of waits one way in the figures, about 4.4 on the trains. Likely overlapping stretches from capacity::stretches.
  - Goal: A slow line's figures count each wait behind a faster train once
- T-8652 [P3] {L:passing-tracks} {waits:tree t8651, built together with T-8651} Busy slow lines show longer waits than their trains make
  - Context: From T-2241's counts (notes/T-2241.md): with even one faster line the figures can be far above the trains. Korea save, Seoul Line 9: 195 min of waits a round trip in the figures, 83 on the trains, so riders see a slower line. Part is the 1 s gap of T-8089, which the figures don't use; the rest is unexplained.
  - Goal: A slow line's round trip in the figures is within a minute or two of what its trains do
- T-8665 [P3] {L:passing-tracks} {waits:T-8651 on master, same file (plan and check done)} The slowest of three speeds leaves before the middle one
  - Context: Opus review of T-8651, finding 4 (artifacts/trainworld/review/t8651-T-8651-final-20270101073826579866-opus.md). passing_waits in timing.rs times every line before installing any waits, so the slowest line sees the middle one on its average waits and can leave ahead of it. Time the lines fastest first, installing each before the next. After T-8652.
  - Goal: Where three speeds share a track, no train leaves a passing station ahead of a faster one it then holds up.
- T-8671 [P3] {L:passing-tracks} {waits:T-8651 and T-8652 on master, same code} A slow train's wait limit counts its earlier waits too
  - Context: The limit on letting an express past (headway minus platform time) looks at one station, never at waits added up along the trip. On the Korea save 7 pairs of trains of one line meet, 5 before T-8652. Worst is L18: waits of 432, 92 and 166 s in a row. Cases in notes/T-8652.md.
  - Goal: No train waits so long over its trip that the next train of its own line catches it.
- T-8683 [P1] {L:passing-tracks} Lines wait whole headways at their ends and run rarely (taking, 2027-01-01, agent endcap)
  - Context: T-8679, 01-01: opening 0.5 saves in 0.6, 35 lines in 12 of 53 games wait whole headways at their ends so faster trains can pass (T-7192's rule): round trip 22 percent longer at the median, 215 at worst. 8ng66bk6 line 126: 91 to 286 min, 2.0 to 0.6 trains an hour with 3 trains. 0.5.2.1 doesn't do it.
  - Goal: No line in the measured saves runs over 10 percent less often because it waits at its ends.
- T-8692 [P2] {L:passing-tracks} An express is placed where it meets fewest slow trains
  - Context: T-8676, played 01-01: local every 8 min, express every 12, one passing place. The game's placement gives the express 10.1 to 10.7 min one way, a shift of 3 min gives 8.2 (5.9 with nothing ahead), so every second express runs 4 to 8 min late. Perhaps a line keeps its place unless another is over 10 percent better (track-and-service.md:2507).
  - Goal: The game's own placement comes within 5 percent of the best shift for such a pair.
- T-8694 [P3] {L:passing-tracks} Trips count a changed train length from the sim
  - Context: Root of T-8681: sim/src/track/service/build.rs about line 991 lists the lines whose service changed for trips and never compares cars; T-8681 mends it in the app's edit table. Needs the Rust tests.
  - Goal: Any edit that changes a line's cars starts a trip calculation, and the app's own mark for it is gone.
- T-8699 [P2] {L:passing-tracks} {waits:the track lead's plan: the count for part 1 first, then part 1 and part 2} Passing is set per line, not per stop
  - Context: Anita, 01-01, after 0.6: 'local trains wait up to 4 minutes at any station to let expresses pass', or up to 10 at one station, or a line with highest priority, 'and have it automatically go rather than setting each stop manually'. Today it is automatic, without a setting and hardly shown. Design first, to her with a picture.
  - Goal: A player sees where a line waits for faster trains and sets how long it may wait, in one place.
- T-8414 [P3] {L:edit-speed} {waits:T-8438's result: its plan replaces this one; branch claude/t-8414 (60fbcd6af) stays until then} Construct all skips planned crossovers no line uses
  - Context: From T-8352's review: wasm/links.rs:399 construct_all_ops builds every planned piece. A planned crossover left unused after an undo shows until Edit stops next closes, and Construct all in that window builds and charges for it. Rare, on master too.
  - Goal: Construct all never charges for a crossover the game planned and no line uses
- T-8425 [P3] {L:real-networks} {waits:world data's big run; then its counts to Anita first} All of Japan as one real network to start from
  - Context: Taiwan shipped first (T-8215). Japan has about 857 lines. 660 of 8,980 listed stations have no mapped line within 500 m, likely mostly the builder's fault. Few lines have a mapped train frequency. Anita sees Japan's counts before it is built.
  - Goal: A player can pick Japan in the Real world network list and start with all its rail lines, Shinkansen included
- T-750 [P4] {L:real-networks} {waits:Anita: an idea, not asked for} Add a real network to a running sandbox
  - Context: You want it, not urgent.
  - Goal: A city's real network can be added to a running game.
  - Other: notes/someday.md
- T-8550 [P4] {L:real-networks} {waits:a player noticing} Moscow's ring in games already started
  - Context: T-8518: the shipped Moscow save stores line 14 from Likhobory and from Nizhegorodskaya as turning back, not as rings; loading keeps that. Trains wait 3 minutes there and turn. Service isn't short of what riders ask for. New games are right after the 63 are rebuilt.
  - Goal: Only if a player notices: both run round in games already started
- T-8638 [P3] {L:real-networks} {waits:T-8653 and T-8661 on master, same file} Suburban lines without a mapped frequency share their railway's trains
  - Context: From T-8573: each pattern gets about 7 trains an hour by default, so the 11 out of Saint Petersburg's Vitebsky station ask for 80 on one double track, and extra track is laid for them. It changes trains in many cities: Anita sees the counts first.
  - Goal: A railway without mapped frequencies asks for no more trains than its mapped tracks carry
- T-8653 [P4] {L:real-networks} {waits:0.6's release branch, as it changes sim/ (built, reviewed, ready)} Rings mapped one way run one way
  - Context: Split off T-8571 (its plan names the lines): Berlin S41 and S42, Hong Kong 705 and 706, Istanbul T3, Lisbon 12E, Melbourne City Circle. In the starting networks each runs both ways round, so Berlin's ring has twice its trains. Touches realsave.rs, so after T-8572. A game already has one-way rings.
  - Goal: In a rebuilt starting network these lines run the way the map says, each with its own trains
- T-8657 [P4] {L:real-networks} {waits:T-8653 and T-8661 on master; the newest plan is in tree t8572's notes} Real lines get the train that still fits
  - Context: Counted 01-01 (notes/T-8657.md): 227 lines in 28 cities could have more, 169 trains an hour, 0.9 percent of all; 186 lines lose theirs to rounding where lines share a place, 28 alone on their track aren't explained (Tokyo). Plan: notes/T-8657-plan.md, lines rounded one at a time, smallest loss first. About 90 minutes, in the next rebuild.
  - Goal: No line in the starting networks loses a train its track has room for
- T-8661 [P2] {L:real-networks} {waits:T-8573 and T-8653 on master, same file; plan and check are done} No two real lines run the same stops
  - Context: From T-8572's proof, artifacts/trainworld/scratch/t8572/proof/rom_compare.txt. Rome's plan has two FL6 with the same ten stops (the map's Cassino and Frosinone routes both end at Anagni in our data), and line 41 runs Tuscolana - Colleferro and back to Ciampino. Their track is 0.89 full; FL6 falls from 6.0 to 4.6 trains an hour. First count other cities with such pairs.
  - Goal: No two lines in a real network have the same stops, and Rome loses no trains to doubles.
- T-8670 [P2] {L:real-networks} {waits:T-8638, T-8657, T-8661, T-8678, then the rebuild} Osaka and Moscow judged again before the networks are rebuilt
  - Context: From T-8573's six builds (notes/T-8573-proof.md, scratch/t8573/build): Osaka - Takatsuki falls from 7.9 to 5.4 trains an hour, Kansai Airport - Tennoji takes 128 minutes (was 91), 18 of 92 Osaka lines lie off their planned track, and Moscow's Paveletsky lines get 53 trains an hour of 59. Too many trains asked may be the cause (T-8638).
  - Goal: Both networks ship with no line more than 20 percent below what players have, or with the reason written down.
- T-8678 [P2] {L:real-networks} {waits:T-8653 on master, same rule} The track planner counts a ring's one-way trains once
  - Context: From T-8653: a ring whose lines each run one way is still counted as running both ways (realcorridors.trim_lines and the track counts). Berlin: S41 gets 14.7 trains an hour and S42 16.0, the map asks 18.25; each way had 24.9 with both lines before. Player: the Ring has about 40 percent fewer trains than on the old build.
  - Goal: Berlin's ring gets the trains the map asks for, and rings get no track they don't need.
- T-8438 [P3] {L:track-rework} Planned crossovers disappear as soon as no line uses them
  - Context: Anita 12-30 on T-8414: 'ideally those disappear right when we know we no longer need them. so that it's clear what you're building.' T-8414 only leaves them out of the price and Construct all; they stay drawn until Edit stops next closes, for example after an undo. After T-8414 and T-8370.
  - Goal: A crossover the game planned is gone from the map in the same edit that leaves it unused, undo included
- T-8598 [P3] {L:track-rework} {waits:a player who meets it} A waypoint past a ring line's end goes past it
  - Context: Found in tests, no player has met it. By hand it works today: with a crossover drawn past the end, both clicks turn trains there. The plan (notes/T-8598-plan.md) fails its check: its steps could also add crossovers to ordinary lines and change R53 and R95. A next try must leave every plain line as it is.
  - Goal: Shift+click just past a ring line's end sends trains past that end and back
- T-8607 [P2] {L:track-rework} {waits:the split is after 0.6, about two days; the hover is its own task} Some tracks of a bundle can become any type
  - Context: Anita 12-31, diagnostics (77), (78) 20:14: 2 of 4 tracks selected, the rubber-tired button says 'Select all tracks to change this', stations or not. Today only regular and high speed mix in one piece. 'would be nice if it just split the stations'.
  - Goal: Two of four tracks can be rebuilt as rubber-tired metro, monorail or maglev
- T-8165 [P4] {L:track-rework} A loop's laps stop wherever their track has a platform (taking, 2027-01-01, agent ringclose)
  - Context: Was T-7669, folded into T-8065 and taken out again 12-28, since it changes where trains stop. No player report. Section 5 of notes/T-8065-plan.md has what was tried, notes/T-7661-check.md point 6 the gaps. First put the lap right in edited_stops_in, where a loop against a one-sided platform comes out several laps long. Needs a plan by the track lead
  - Goal: One rule says where each lap of a loop stops, and no loop comes out longer than drawn
- T-8304 [P4] {L:track-rework} {goal:T4} {waits:Anita: a new rule needs her OK} Branch from a station whose platform splits over a fork
  - Context: Was T-7418, closed 12-26 as unreported; drawing from the arm works. Drawing a branch from the marker or trunk is refused. Anita kept a nearby refusal (a-2026-12-20-21); a new rule needs her OK.
  - Goal: The branch starts past the platform, on the arm it is drawn towards
  - Other: notes/T-7222.md
- T-8633 [P4] {L:track-rework} {waits:a player who meets it} A waypoint's dot stays right while a track move waits
  - Context: Plan: notes/T-8633-plan.md, medium, needs a new save level. While a move of built track waits for Construct, a waiting line's waypoint dot stays on the old track, and a click on the line where it is drawn misses. Dot and click have to land together.
  - Goal: A waiting line's waypoint is shown and clicked where Construct puts it
- T-8682 [P3] {L:track-rework} {waits:0.6's release branch} A Rust test for cables run through lone stations
  - Context: T-8669 landed app only, so that 0.6 kept its recorded full Rust pass. Left: in t8668_a_run_goes_on_past_a_stations_far_end, a cable run through a lone station's own node, both ways, and one from a station 17 m along a 30 m cable.
  - Goal: A later sim change that breaks joining cable stations fails a test.
- T-8697 [P3] {L:track-rework} A cable from two stacked stations starts right
  - Context: T-8669's review, finding 1 (artifacts/trainworld/review/chainstation-T-8669-code-written-opus.md): in trackSnap.ts another station's loose end is measured against 20 m, and stacked on another level it is 20 m give or take rounding. Just over, its side is fixed too early and the next part can be refused or curl back. By reading, not seen in a game.
  - Goal: Two cable stations at one spot on two levels: a cable joined zoomed out leaves toward the next point, with a test row.
- T-8440 [P4] {L:timetables} {waits:a player who meets it} A Terminal platform fits in every click order
  - Context: Review of T-8420: at the six platform test layout, clicking platforms 1 and 6 first refuses the second for lack of room, though all six fit; clicking 2 and 5 and then it again works. turn_tries starts only from platforms that lack a way. A try on each refused click costs time.
  - Goal: A platform that fits in one click order fits in every order, or the message names what to click first
- T-8680 [P2] {L:timetables} {waits:0.6 is out (release branch made)} Riders who board don't pay a stop's extra time
  - Context: T-8676, played 01-01: a stop's whole length is added to the ride (app/src/workers/demandPack.ts:173), for people boarding there too, on top of half the gap, so they wait twice; a player reported 'Wait counted twice at timed transfers'. Express stop 31 s to 11:10: 63,250 transit trips to 58,057.
  - Goal: A longer stop costs the riders staying aboard, and those who board wait once.
- T-8684 [P2] {L:timetables} {waits:T-8680 on master} A well-timed change shortens riders' wait
  - Context: Anita, 01-01: 'we should try to aim for a well timed change really shortening riders wait if theres a way to do that without tanking performance. people do want it.' Today a change always waits half the gap (sim/src/demand/kernel/search.rs:222); T-4514 reads real gaps only on shared track. Measured in notes/T-8676.md; a sketch in notes/T-7838-plan.md. T-8680, the double count, comes first.
  - Goal: Two lines timed to meet lose riders less waiting than two that just miss, and trip calculation takes at most 5 percent longer on the big save.
- T-8686 [P3] {L:timetables} A stop nobody can use says so
  - Context: From T-8677: a last stop arriving as boarding only, a first stop leaving as disembarking only, or boarding with nowhere further on to get off runs with no message. Proposed: 'Nobody can board or disembark at {station}'. Notes/T-8677.md.
  - Goal: Setting such a stop shows one line that says what is wrong.
- T-8688 [P1] {L:timetables} One click on a platform in the panel removes it
  - Context: Anita, 01-01: 'lets just have one setting the lines. and maybe on tooltip of platform we can just say click to remove platform'. Today a click goes through boarding only and disembarking only first, so removing takes three. First part, for 0.6: the click and its hovers; a marked platform's first click clears the mark. Notes/T-8677.md.
  - Goal: One click removes a platform, its hover says so, and no click sets boarding only on a platform anymore.
- T-8689 [P2] {L:timetables} Boarding only is the line's alone, old platforms converted
  - Context: From T-8677: after the click is gone, a save's platform settings become line settings on loading (the game already works out the sum per line, stop and direction), then the stored bits, drawing and strings go. 6 of 29 saves have it; where line and platform disagree the line's stays. File list in notes/T-8677.md.
  - Goal: No platform has a setting of its own, and trips in those 6 saves stay the same.
- T-8690 [P2] {L:timetables} {waits:T-8689 on master} Platforms show when all their lines only board
  - Context: Anita, 01-01, looked for the arrows on the platform after setting a stop through the line. They only ever came from the platform's own setting. Feed them what all lines at that platform share, boarding or disembarking, nothing where they differ. About half a day, notes/T-8677.md.
  - Goal: A stop set through the line shows its arrows on the map's platform.
- T-8691 [P1] {L:timetables} A new line doesn't open in Exact
  - Context: Anita, 01-01 (picture, La Paz, new cable car Line 12): 'i made a new line and im confused why it assumes i want exact mode in schedule.' The window shows Exact, 122 trains each way, No departures; the panel has 0 cabins and no headway in every period. Perhaps a deleted line's timetable, or a copied line.
  - Goal: A new line is on Simple with its mode's default, and a deleted line's timetable never reaches another line.
- T-8695 [P2] {L:timetables} Move every train of one direction at once in Exact
  - Context: From T-8684's plan: a well-timed change is hard to set up. Offset moves both directions and every line timed with it, Exact moves one train at a time, about 100 moves for a line every 20 min. Goes in the same update as T-8684, or few players gain from it.
  - Goal: In Exact a player moves all trains of one direction by some minutes in one step, and undo takes it back in one.

## Code health
- T-7596 [P1] {L:accounts-server} {waits:the first deleting pass, done about 12-30} The account's old backups are deleted on the server
  - Context: Deployed 12-25 18:16: the server counts automatic backups over 30 days old once a day and deletes nothing (TRAINWORLD_EXPIRE). Deadline: 23.1 GB on 12-25 (+767 MB/day), 32 GiB alert about Jan 6, players refused at 40 GiB about Jan 17. Her yes 12-28; deleting is on since 12-28 19:52 (setting before it: /root/shonei.env.before-expire). The count: 35,573 backups of 17,505 games, 2.65 GB, about three days of growth, so the bigger disk is needed too (T-3821-plan.md): bring Anita the exact price and steps before about January 5.
  - Goal: Automatic backups over 30 days old in a player's account are deleted, never a 0.4 original or a damaged save's last good copy.
  - Other: Backups indented under their copy, no trash button; delete questions count versions and backups; her words 12-23; backups over 30 days old are deleted (her yes 12-23), but never a 0.4 original or a damaged save's last good copy. notes/T-7596-plan.md, notes/T-3821-plan.md section 2 (if deleting frees too little, packing is designed there); the account's backups are a server landing of their own. After T-7593
- T-8270 [P1] {L:accounts-server} {waits:the app half is on master; the server deploy with 0.6, her yes} A long game's account save nears its size limit
  - Context: The game's half is on master. Left: the server deploy with the 6 MiB limit (before or with the update that carries this) and the live repair; another helper prepared that branch from 56ff0943c.
  - Goal: Long games keep saving to the account
- T-8646 [P3] {L:accounts-server} A shared map refuses edits while someone else builds
  - Context: First of four landings of T-5138's taking turns, plan notes/T-5138-A5-plan.md (landing 1), checked: can be built as written. One gate in the clock worker, switched off; nothing changes for players yet.
  - Goal: With the switch on in a test, no edit, undo or automatic building changes a watched map, and the map and trains go on
- T-8650 [P3] {L:accounts-server} Share a saved game with friends from the saves panel
  - Context: T-5138's game side, first step, switched off. Plan notes/T-5138-A4-plan.md, final wording notes/T-5138-texts.txt. A window to pick up to 5 friends, a Shared with me list, leave and stop. Not released without the steps for taking turns (T-5138-A5).
  - Goal: With the switch on, a player shares a game and the friend sees it in their list; with it off nothing changes
- T-8659 [P3] {L:accounts-server} {waits:0.6's release branch; tree turnrule is done and reviewed} Who builds on a shared map, decided by one rule
  - Context: Second of four landings of T-5138's taking turns, notes/T-5138-A5-plan.md (landing 2), checked. The rule of its section 1 as one pure function, the shared record with its write id and own copy, and the four server calls. Switched off: nothing calls it yet.
  - Goal: Played against random orders of two players and lost answers, every edit ends in the newest version or in an own copy.
- T-7697 [P3] {L:cleanup} {waits:T-8438 and T-8651 on master, same docs} The reference docs are a third shorter, easier to search
  - Context: The split into seven files, after 0.6 is cut.
  - Goal: An agent finds the rules for its part of the game in one short file
  - Other: Cut plans in notes/docs-review/*.md. After T-7696
- T-7306 [P2] {L:checks} {waits:the laptop being free and a release build} First speed comparison on the laptop
  - Context: compare has not run with --on laptop yet, nor its core hold around each timed opening.
  - Goal: A release gets a verdict from the laptop too
- T-7903 [P2] {L:checks} {waits:2027-01-03, the week's count} Agents play the game with fewer hand-written probes
  - Context: {waits:2027-01-03, a week after landing 4} Landings 1 to 4 are on master (4 as T-8015, 288fb451d). On 2027-01-03 count again with the script notes/T-8015-plan.md names, then judge whether landing 5 (settled includes the lines' lanes) is still worth it.
  - Goal: A later week's count shows fewer failed calls and less hand-written page code
- T-7936 [P3] {L:landings} {waits:tree t5900 gone (its old checks still read the bridge)} Drop the bridge for old copies of cores.py
  - Context: T-7931 left three things for trees that still run the old cores.py: the in-use row, cores.py total, and pins in twpaths.ledgers. perf_compare.mjs also still handles an unfair mark nothing sets now. About 5 minutes, once every tree from before 12-26 17:15 has rebased or gone; cores.py lands by hand.
  - Goal: cores.py has one way of working
  - Other: notes/T-7931-plan.md
- T-8292 [P4] {L:edit-speed} Leaving through tracks searches only as far as useful
  - Context: Counted 01-01: move_stops in passing.rs searches without a limit, then refuses any trip that isn't the stored one's way. On game-day-324 that is 35.5 of 49.9 million labels, memory 469 to 1,109 MB. A probe limited to twice the stored trip's time peaked at 476, same saves. The plan's two bullets save nothing. Notes in tree loadmem2.
  - Goal: Converting game-day-324 stays under 608 MB, and every held save converts the same.
  - Other: notes/T-7925.md
- T-8655 [P4] {L:edit-speed} {waits:T-8438 on master, same files} Hovering a line with many stops counts less
  - Context: A hover on line 193 cost 48.3 G instructions before T-8463 and 15.4 after, line 15 237 G. Of the 48.3, 21.0 went to Network::anchors_by_record. Count what is left of it after T-8463, then see whether it can be kept between hovers of one drag.
  - Goal: A hover on line 15 of the big save takes under half of today's 237 G instructions
- T-8516 [P4] {L:code-health} {waits:v0.6 released} Old saves convert through a frozen 0.6 sim
  - Context: {after:v0.6} notes/code-health-2026-12-30-structure.md: 69 save changes in four weeks, 38 levels, 2,000 to 3,000 lines of repairs in the live code. A 2 hour trial first; stop if results differ. Bends the rule of no old model beside the new one, so ask Anita then.
  - Goal: Saves from before 0.6 open as now, and the repairs are gone from the live code

## Waits on a rebuild
- T-3270 [P3] {L:airports} {waits:world data: Eurostat file, size and use, then her yes to download} Eurostat airport passengers for Europe
  - Context: Eurostat avia_paoa gives passengers by airport per year, a published source beside Wikidata. Her 12-13: fold in players' reports that airports and tourist spots feel too low (1797028617, 1796768698, 1796828130).
  - Other: notes/T-2896.md
- T-5904 [P3] {L:airports} {waits:world data: the two airports' points, in its airport pass or the next} Changi and Fukuoka airport points
  - Context: Discord bug reports (triage 12-09): Changi has a second airport demand point on a runway; Fukuoka's two terminals are placed apart. Data fix. artifacts/trainworld/scratch/triage/triage-2026-12-09.md
  - Goal: Each airport's demand points sit at its real terminals
- T-8110 [P2] {L:airports} {waits:world data's next data run and three small files from Anita} Eleven more airports get airport trips
  - Context: 14 airports have their trips, in freeze 20261229-054833. Two more rows found 12-29: Ulaanbaatar 2,180,000 (2024) and St Kitts 337,676 (estimate), in scratch/orchestrator/t8110/rows2.csv; they join the next data run. Avalon, Santa Cruz and Freeport wait for three small files (asked 12-29). Nothing usable published for Vientiane, Yangon, Kabul, Alexandria, Paro and St Vincent after two searches.
  - Goal: Every airport over 0.5 million passengers a year brings airport trips to its zone.
Tasks that land only when a pack or country is rebuilt, grouped by that rebuild, so whoever runs it knows what rides along (2026-10-26). The two replan groups are also in notes/T-1189.md "What rides along".

### Europe's next rebuild (T-1189's Europe replan ran without these, T-2302, 2026-11-05)
- T-771 [P4] {L:census-totals} Spain module from phone trip tables and INE grid
  - Context: Spain would use the ministry's phone trip tables and INE's grid.
  - Goal: Spain's trips fitted to the transport ministry's phone counts; Madrid, Barcelona, Valencia, Seville, Malaga and the 40 zones rebuilt.
  - Other: notes/someday.md
- T-1344 [P4] {L:census-totals} {waits:a rebuild of those countries} Local data sources to take at a rebuild
  - Context: Paris, London, Toronto, Seoul and Mumbai each have a local source we haven't used. Brazil's hospitals could come from its health ministry's DATASUS at its next rebuild; its school half isn't needed.
  - Goal: Take one when it's cheap or its pack is rebuilt.
  - Other: notes/T-1344.md
- T-853 [P4] {L:jobs-places} Tertiary share for Kosovo
  - Context: UNESCO has no tertiary share for places like Prizren, so its universities stand unscaled by OSM area: Prizren (piz) has 933 students for 0.9M people.
  - Goal: Prizren's students at a national statistics figure or a neighbour's share.
  - Other: notes/someday.md
- T-7559 [P2] {L:borders} {goal:D6} {waits:the next solve of Austria, Switzerland or China, world data picks when} Commute and everyday border multipliers for each border
  - Context: First step and its run are on master (12-28, notes/T-7559.md). Left: Austria to Switzerland has 24,200 against 16,600; China to Hong Kong is 48% over; Donegal moves 28% when Britain is solved alone; a multiplier is the same both ways, real commuting isn't; everyday trips were never fitted; the country view mixes long trips with commutes (Anita, 12-23: a lot of work before showing it).
  - Goal: Each border's multiplier names its source, crossings within 25% of published counts, a neighbour solved alone moves them under 5%, the country view shows commutes and long trips apart.
  - Other: First step, medium priority, after the long trips change (Anita, 12-25, to the trips abroad session: "yeah lets raise europe to 10% and also add those published counts", then "just like medium priority ig. like lower than this bigger long trips change"): Europe's open land borders 0.07 to 0.10, and published worker counts on Austria - Hungary, Austria - Slovakia, Denmark - Sweden, Czechia and Poland to Germany; figures at the end of notes/T-7559.md. Runs with Europe's next recalculation (about 6 h, overnight). Also notes/T-6174.md
- T-7722 [P3] {L:borders} Indian zones give back Nepali and Bhutanese land (taking, 2027-01-01, agent t7722)
  - Context: Code built 01-01, lands after 0.6's release branch: two border line entries for India and Bhutan. Left, world data's, with India's run: one zone gets its missing unit, 45 more zones on the build list (31 of them would otherwise leave land in no zone), then the check. Steps: notes/T-7722-plan.md. Tibet's tnr waits.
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
- T-1027 [P4] {L:region-redraws} Coarse zone outlines overlap
  - Context: Outlines overlap after simplification.
  - Goal: Simplified outlines do not overlap.
  - Other: notes/someday.md
- T-462 [P4] {L:region-redraws} Japan zone tooling fixes
  - Context: Fixes to Japan zone tooling came out of T-420.
  - Goal: The fixes are made.
  - Other: notes/someday.md
- T-1258 [P3] {L:jobs-places} {waits:world data: before the next full world run} Medical sites in China's countryside
  - Context: The rule is on master and changes 89 zones in rural China and 25 in North Korea at their next rebuild. Left: rebuild them with the next data run, then compare the same homes before and after.
  - Goal: After the rebuild most medical trips in those zones stay in their own county and fewer cross into other zones.
  - Other: notes/someday.md

### Korea's next rebuild, and Toronto's (tor was only re-solved in T-1239)
Also T-1344's Toronto (T-282, T-357) and Seoul (T-504) items, T-1345's Toronto airport (T-283).

### Russia's build (held)
- T-791 [P3] {L:jobs-places} {waits:world data: before the next full world run} Moscow's jobs are too even
  - Context: The big data run solves the places with it (notes/big-data-run.md); its changelog item comes with the first batch.
  - Goal: Moscow's jobs bunched in the centre and business districts as Mosstat's okrug figures are, by a proxy change for big cities.
  - Other: notes/someday.md

### The next data batch on every pack
- T-5848 [P2] {L:world-rebuild} Joint solve warm-starts from the previous solve
  - Context: Planned 01-01 (notes/T-5848-plan.md): each zone starts from the factors its pack already holds, about 10 lines in joint_solve.rs. Saves about 5 of the 22 to 30 hours of batches 5 to 8 if it lands before batch 5. Waits for Anita's yes; the trainworld orchestrator builds it, world data checks Romania with the real program.
  - Goal: Recalculating a country after a small change takes about a third of the time, within the same half percent
- T-6712 [P4] {L:world-rebuild} Far cities get about half their real long trips
  - Context: US trips past 500 km are about half of real on counted pairs, 300-500 km 1.2-1.4x, because nearby trips fall too slowly with distance (notes/T-7600-bands.md, T-6712-trial.md). Best trial: nearby steeper past 150 km, faraway x1.15; New York - Miami only 18 to 20 thousand. Needs all rows again. Anita 12-27: "yeah maybe later. its a known issue i guess."
  - Goal: Trips by distance band near real in the US and Japan with country totals kept, shown to Anita before any change; after 0.6.
  - Other: notes/T-5960-level-plan.md
- T-7075 [P4] {L:world-rebuild} Attraction visitors come from nearer
  - Context: Attraction trips use one 14.4 km decay, social outings 1 km (her 12-18). Visitors from far away already arrive at hotels (T-7840); their trip to the sight is left: Mount Rushmore draws 0.3M a year of 2.4M, also Jiuzhaigou, Chichen Itza. Locals' half: a shorter decay, by tourist share. Not urgent, her 12-25. Sim change plus one data column.
  - Goal: Tourists come from hotels near the sights, locals from across town, and remote sights like Mount Rushmore and Jiuzhaigou come near their real visitor numbers.
- T-6742 [P4] {L:world-rebuild} {waits:Anita: design OK first} Fewer long trips from isolated places
  - Context: Her 12-16: someone in Yakutsk with no city nearby 'will probably just not go to other cities very often', yet income alone sets how many trips of 25-300 km people make: Yakutsk's make 2.3 times Russia's average. Long trips by purpose is dropped (Anita 12-27); holidays are a purpose of their own already. notes/T-6742.md, notes/T-6754.md
  - Goal: Isolated places make a believable number of long trips, by a design she agrees with before any fit or build.
  - Other: notes/T-6742.md
- T-8644 [P3] {L:world-rebuild} {waits:Anita} Opening a city doesn't lower its trips to other places
  - Need from Anita: Count everyday trips that start in a neighbour not opened yet, from the start? Lowers opened cities' train share slightly. Pick: yes.
  - Context: From T-3077: a click opens a city, and London's figure goes from 4.14M (stored) to 3.45M on the typical save, since outings from unopened neighbours aren't counted. With T-3077's stored figures, before their data run.
  - Goal: An opened city shows the same total as before, and its result gives only the train and walking parts
Also T-1114's pipeline G (the nocar layer), in Code health.

### Any pack's next rebuild (lands pack by pack)
- T-315 [P3] {L:jobs-places} Official student counts per institution in France and Germany
  - Context: The US is done: 227 zones use official counts since 12-29 (16.1 to 10.4 million students), on 8800. Left: official counts per institution in France and Germany, as the US has. A download needs Anita's yes first.
  - Goal: Students in French and German zones are on the right campuses, by official counts.
  - Other: notes/T-315.md
- T-508 [P4] {L:jobs-places} Overture Places where OSM is thin
  - Context: OSM's completeness is under 0.3 in some places.
  - Goal: Overture Places fill those gaps.
  - Other: notes/T-508.md
- T-461 [P4] {L:jobs-places} Japan's jobs total and public service
  - Context: Japan's jobs total and public service are off.
  - Goal: Both fixed.
  - Other: notes/someday.md
