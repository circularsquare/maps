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
  - Context: Every Russian row has its solve region since 01-01: nine federal districts, checked with the real program. Left: a builder adds Crimea's OpenStreetMap name to the table in country_rules.py, or Russia's next replan stops with an error. The data run doesn't need it. Exact text: scratch/batchprep/russia.md. Then the first run shows that each region settles.
  - Goal: Russia's zones are solved by region, as China's and India's are.
  - Other: artifacts/trainworld/review/blast-radius-fable-2026-12-09.md section B and D2
- T-7201 [P3] {L:world-tooling} Attractions list misses landmarks and keeps closed places
  - Context: The data run, after 0.6's release branch, together with T-8634's and T-8642's. Every download is approved and the map reading tool is installed. Then attractions.json, the doc counts and the changelog item.
  - Goal: Tottori Sand Dunes, Amanohashidate and Wat Arun draw visits like Senso-ji does, by class rules; places marked closed, demolished or private drop out.
- T-7723 [P3] {L:world-tooling} {waits:the bus planner's own plan for the first step, asked 01-01 22:10} Driving in the hills inside a zone is too fast
  - Context: Settled by Anita 01-01: main roads and highways take 1.5 times as long in high hills and 2.5 times in mountains, by the map's classes round both ends, buses too. Goes with the bus update after 0.6, its data as the last data pass. Plan checked: notes/T-7723-plan.md. Pipeline part world data's, sim halves the trainworld orchestrator's.
  - Goal: A drive in hilly country takes about as long as it really does
  - Other: notes/T-7723.md (rule, files, data). Before building: a fresh look at hills between two flat ends (the rule gives them nothing). Sim half is the trainworld orchestrator's
- T-8259 [P2] {L:world-tooling} {waits:0.6's release branch: the first data run after it} Onslow County gets its official student counts
  - Context: Done 12-29 and 12-30 and checked on disk: 227 of 228 US zones, all 114 in China and North Korea, and the five airports. Left: Onslow County in North Carolina, whose two small colleges stopped the step before T-8259's own rule let it through. One zone, a few minutes, with the first data run after 0.6.
  - Goal: Onslow County's students come from the official counts, as in the other 227 zones.
- T-8634 [P3] {L:world-tooling} Famous nature draws visitors where people really go
  - Context: The data run with T-7201's, after 0.6's release branch, then attractions.json, the wiki text and the changelog item.
  - Goal: Big natural sights draw about their real visitors, at the spots where people go to see them, by one rule for the whole world.
- T-8722 [P2] {L:world-tooling} Attractions list gets what its first run showed wrong
  - Context: Built 01-01 in tree t8722, 771 pipeline tests pass; in review, lands in the gap of India's run. Then the list is made once, with T-7201's, T-8634's and T-8642's data step, when Anita has downloaded the page view file.
  - Goal: Places that stand and can be visited are listed, and the biggest sights have their published counts
  - Other: notes/T-7201.md, notes/T-8634.md
- T-8749 [P2] {L:world-tooling} Zone builds ask QLever for Wikidata's figures
  - Context: 01-01: query.wikidata.org refuses our scripts (403), so zones with a university not asked about before fail. QLever's public copy, which attractions_json.py already asks, gave the same student counts for 399 of 400 universities. Plan: notes/T-8749-plan.md.
  - Goal: A zone build gets student and airport figures without asking Wikidata's own server, before batch 6
  - Other: tier0.py, enrich_airports.py, netget.py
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
- T-8732 [P2] {L:releases} {waits:T-8607 on master, same file clockClient.ts} Crash counts say why the track model stopped
  - Context: 01-01: 6 computers and 4 phones in 3 hours of 0.6, and nothing tells memory from panics. workers/clockClient.ts keeps the panic's first two lines, game/crashCount.ts sends the reason first (lines are cut at 120 characters, numbers stripped). Recovered panics count too.
  - Goal: Each stopped model on the server names its reason and the call that failed, within what the privacy page promises
- T-8743 [P3] {L:releases} Each release keeps what its error lines need
  - Context: Error lines from players name minified functions (Manila 12-19: RangeError in StartLogo), and the old build is gone. Keep each release's source maps here, never on the site, and count uncaught page errors like the other crash counts.
  - Goal: An error line from a live version leads to the line of code
- T-8758 [P1] {L:releases} {waits:Anita 01-01 19:50: a refresh clears it, so it waits for the next update (0.6.1); tree rel601fix stays ready} Repair 0.6.0.1 is ready to go out
  - Context: Tree rel601fix, branch tw/rel601fix, cut from 4728fa1f8 with the changelog entry (9845a2530). Not tree rel0601: a launch moved that one to master (T-8762). Next: T-8752's commit cherry-picked in, its game run there, real times in the entry, typecheck, build on freeze 20261231-152131, smoke, then Anita's yes.
  - Goal: Live players no longer get straight lines all over the map after editing

## Demand

- T-8581 [P1] {L:loading} {waits:how it starts on an iPhone: a player's word, Anita has an Android} The first visit no longer freezes before the menu
  - Context: The menu is clickable after 1.0 to 1.5 s on a first start instead of 6.4 to 7.2, landed. Left: how it starts on an iPhone (Anita has an Android).
  - Goal: A fresh browser reaches the menu within a few seconds, with nothing drawn wrong.
- T-3215 [P3] {L:jobs-places} {waits:Anita: two Canadian census files in Downloads (asked 01-01 18:25), then a builder} Canada's planned rows take census jobs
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
- T-7973 [P2] {L:edit-speed} {waits:T-8655, whose plan holds this as its second part} A platform click uses what its hover worked out
  - Context: Hovers of busy platforms take 130 to 455 billion instructions, in the background; the click repeats that work (93 to 460). Landing 2 of notes/T-8655-plan.md keeps what a hover worked out, clicks then take 9 to 22. After T-8655 and T-8438.
  - Goal: Clicking a platform that was pointed at takes under 2 s on the Boston save: line 60 at 5515, line 182 at 10293.
  - Other: Plan: notes/T-8655-plan.md, landing 2, rechecked before its builder starts (its first plan is on master); counts: notes/T-7778.md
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
- T-8713 [P2] {L:small-fixes} {waits:T-8165 on master, same file runs.rs} Picked Terminal platforms stay held after Exact stops off
  - Context: Release review 0.6, second half, can wait 1: wasm/lines.rs set_line_exact sets every stop back to Auto, so a picked platform stays lit but trains may turn past it later.
  - Goal: A platform the player picked at a terminal is held after Exact stops goes on and off, with a sim test.
- T-8775 [P2] {L:small-fixes} Show the lost graphics box above open windows (taking, 2027-01-01, agent lostbox)
  - Context: notes/T-7628-leaderboard.md point 4, certain from the code: with a window open (leaderboard, saves) the box sits behind it, Submit feedback can't be clicked and Esc is blocked. The box becomes a modal like every window, open windows stay under it with their text; the kept loss line names them. No player text. Plan: notes/T-8775-plan.md
  - Goal: When the box comes it is on top and its button and keys work; reports name the open window
- T-4242 [P2] {L:timetables} {waits:T-8763 and T-8764 on master} Weekend riders follow weekend trains
  - Context: Her yes 01-01 19:33. A setting, off by default, not on phones. Plan notes/T-4242-plan.md: landings 1 (T-8764) and 2 (T-8763) first; 3, weekend riders calculated on weekend trains (Opus, 280 min), and 4, the control in Settings, are this task.
  - Goal: With the setting on, weekend riders follow each line's weekend trains; off, every figure is today's
  - Other: also from T-3346: weekend rows with their own hours, weekend-only lines and the board's weekday/weekend tabs (half built, notes/T-3346.md and artifacts/trainworld/tt2-unported-2026-11-19.patch), reusing GabrielMoraez's PR 13, credited

## Interface
- T-3729 [P4] {L:steam} {waits:Anita: Steam} Steam store page
  - Context: 2026-11-19: Steamworks account made, fee paid, tax form in (Valve's checks take up to about 45 days); you're taking screenshots into artifacts/trainworld/steam/screenshots, then agents make the store images. You, 2026-11-18: a free downloadable version on Steam, no paid DLC, a Ko-fi link if allowed; disclose AI code and translations. Valve bans description links. No standalone build yet.
  - Goal: A live Coming soon page, then the downloadable build at least 2 weeks later.
  - Other: research/steam-page.md
- T-3988 [P3] {L:steam} {after:v0.6} {waits:Anita: how it is sold and what goes in it, planned with her} Downloadable build on itch.io, $5 suggested
  - Context: Her 12-15: Steam is unresponsive; itch.io after the 0.6 modes. You, 11-21: the standalone downloadable game with "a suggested donation of 5 dollars (but you can set it to 0)"; itch as the store ("$0 or donate", $5 suggested), and the anita.garden page linking to it. Steam stays free; no in-game donation link in the Steam build unless Valve's rules allow it.
  - Goal: An itch.io page with the downloadable build at $0 or donate ($5 suggested), linked from anita.garden.
  - Other: 11-25: no approval to wait for; her itch account exists (shonei); a first paid page may wait a few days for itch's Search and Browse review.
- T-3853 [P3] {L:steam} {waits:no rush (her 12-29): released once, with offline cities included, never first an online one} Offline version with chosen cities
  - Context: Your TODO.md, 11-20: "when we build standalone, allow offline version, choose which cities you wanna have downloaded i guess (say how much storage each one will take up)". Also from the suggestions: "make downloadable (doesnt have to be offline, but just not on web, i guess)", which T-3729's standalone build covers. Design for you first.
- T-8532 [P3] {L:steam} {waits:world data's runs after 0.6, which rebuild the same files} Replace data a paid download may not ship
  - Context: Plan notes/T-8532-plan.md. Any download, free too: landings 3a, 3b, 4 and 5b (outline pieces in Nepal, Kyrgyzstan and Oman; Paris timetable), after the world run. Only once selling is decided: the EU regions table, satellite, New York bullets. The snap sound stays: its original is CC0 (plan, landing 1); only its credit lines change, with T-8531.
  - Goal: Nothing in a paid download has a licence that forbids it
- T-8736 [P3] {L:steam} The downloadable game's own window opens the game
  - Context: Landings 2 and 5 of notes/T-3853-plan.md: the street map's address as a page setting, then the Electron app. Windows and Linux first, no Mac (Anita 01-01: 'um. okay'). Her 01-01: pack satellite, hill shading and real railways into each region's download too, ideally in the first release. Plan first: sizes per region and whether each licence allows it.
  - Goal: A Windows program opens the game, plays with internet, and keeps its saves after closing
- T-8739 [P3] {L:steam} One page setting for every file address the game uses
  - Context: From notes/T-8736-plan.md: satellite, hills, railways and the street map each have their own address in the code, so an app can't answer from disk. One setting in the page names them all. 35 to 50 minutes.
  - Goal: The downloadable game can serve every map layer itself; the website does as today
- T-8740 [P3] {L:steam} {waits:T-8739, which gives every layer one address} Hills and real railways packed per place for the download
  - Context: notes/T-8736-plan.md: hills at zoom 12 (1 MB Singapore, 28 MB New York), railways per country (up to 49 MB). Try the hill packer on Singapore and Toronto first; read the railway sources' terms that are unread. Anita 01-01 wants them in the first release.
  - Goal: A downloaded place has its hills and real railways without internet, within the licences
- T-8741 [P3] {L:steam} {waits:its agent checks the seams (01-01 evening)} Seams between squares of the free satellite pictures are checked
  - Context: Anita 01-01 ~21:50 on satellite-compare-2.png: 'yes this is fine. can have the 2 versions': today's pictures online, the free ones in the download. One world rule mends 12 of 13 weak cities (notes/T-8741.md). Left: two neighbouring squares may pick different years. Then the size and cost of a run, and a message to Earth Genome that Anita sends.
  - Goal: No visible line where two squares meet, or a rule that hides it
  - Other: Anita 01-01: "ok download." (120 MB of Earth Genome samples, 40 cities). Renting a machine needs its own yes.
- T-8753 [P3] {L:steam} {after:T-8736} {waits:T-8736 (Anita 01-01 19:10: start unsigned, both packing tools may be downloaded)} The downloadable game is packed into an installer for Windows
  - Context: After T-8736's window works in a trial. Windows first, Linux next, no Mac (Anita 01-01). The packing refuses any .map file (T-8743) and anything not in the licence list. The page put in desktop/dist/ must be without the lines deploy.py puts ahead of the doctype, or the app refuses it. Plan: notes/T-8753-plan.md
  - Goal: One file a player downloads, installs and plays with
- T-8772 [P3] {L:steam} {after:T-8740} Offline play window picks and downloads places
  - Context: Landing 7 of notes/T-3853-plan.md; pictures and strings in notes/T-8735-design.md, Anita's yes 01-01 ('yes offline play'). Satellite is one tick. Downloads carry on closed and by themselves after a lost connection; one Update for all. Needs a plan, and the land between zones for whole countries.
  - Goal: A player picks cities or a country, sees the size, downloads and plays them offline
- T-8773 [P3] {L:steam} Offline, Construct leaves out what isn't downloaded
  - Context: Landings in notes/T-8773-plan.md: 1 Construct never asks about water (for everyone, can start now), 2a and 2b leave pieces out by zone, 3 no waiting for missing water, 4 shade and messages. Anita 01-01: build the rest, leave out what has a part in a zone that isn't downloaded. Plan: notes/T-8773-plan.md
  - Goal: Blueprint past the edge stays until its place is downloaded, and then it can be constructed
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
- T-8700 [P3] {L:demand-ideas} {waits:T-8687 and T-8684 on master} Trips home in the evening look at trains going home
  - Context: From T-8687's plan, by reading: evening trips home are chosen on the evening's trains to work, so a line with only outbound evening trains (possible in Exact) carries nobody home, and one with only inbound ones carries them anyway.
  - Goal: An evening trip home uses the trains that run home at that hour.
- T-3077 [P2] {L:world-rebuild} {goal:D2} Inter-city trips on the world map hover
  - Context: The code is in and changes nothing until world data runs zones.py --inter and freezes. Left: that run, a look with the stored figures, and opened cities using the stored everyday total. Its changelog item waits in its note.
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
- T-2511 [P3] {L:schematic-rivers} {after:v0.6} {waits:Anita taking up rivers on the diagram again (paused by her)} Diagram sea fallbacks
  - Context: Seen 2026-12-06: sea still ends in straight cuts at drawn grid edge (sheetMap rings along border). Jamaica Bay and Boso side not retried. Plan in notes/T-2511.md.
  - Other: notes/T-2497.md
- T-8299 [P4] {L:schematic-rivers} {after:v0.6} {waits:Anita taking up rivers on the diagram again (paused by her)} Diagram water time
  - Context: Was T-2498, closed 12-24 as speed of an experimental, off-by-default diagram. Water took 4.9 s for all Japan, redone after every rebuild that moves a station. Remeasure first.
  - Goal: Keep water per tile in mercator so an edit redoes only its tiles
  - Other: notes/T-2169.md
Anita's notes on build 827, 2026-11-03 late morning (verbatim in notes/todo-2026-11-03d.md, her shots in artifacts/trainworld/anita-2026-11-03d/):
- T-4335 [P3] {L:other-modes} {after:v0.5.1} {waits:its stage tasks, which do the work} Monorail as a mode
  - Context: Left: stages M4 to M8 of notes/T-4334.md section 4: track and station tools (M4), mode lists, name, icon and color shown to you (M5), map drawing and snapping to real monorails (M6), docs, wiki, changelog and one game run (M7), real-network starts on monorail track (M8). M1 to M3 are T-4483 to T-4485. It crosses other track flat (your 12-20).
  - Goal: Players can build monorail: its own track from ground to +3, 80 km/h, curves down to 30 m, its own cars and stations
  - Other: notes/T-4334.md
- T-8203 [P2] {L:other-modes} {waits:T-8438, T-8694, T-8165 and T-8713 on master, same files (notes/T-8203-plan.md)} Each line stores its own mode
  - Context: Landing 2: notes/T-8203-plan.md (new 01-01, needs a short check), no change for players, 45 minutes. The stored mode is in, save level 138.
  - Goal: A line keeps its mode while it has a stop left, and everything reads that one stored mode
- T-8205 [P3] {L:other-modes} {waits:T-8687, T-8680 and T-8684 on master, same files} Riders' side reads stored modes for stops and lines
  - Context: A stop counts as bus only when its bus road has two points, a line as a bus when it carries bus roads; ferries are listed twice. No player case known. Places 3 and 10, copies 1 and 6 in notes/mode-inferred-audit.md. After world data's Europe run.
  - Goal: The game sends one stored mode per stop and line, and nothing works it out again
- T-8234 [P3] {L:passing-tracks} Trains trap each other on single track
  - Context: Two players: Qiufen at a switchback, Connor at Braintree with a save (Discord 1586381753667428384). Trains stand facing each other for good. Same landing: a late train turning back partway leaves at once, its turnaround cut to nothing. Anita 01-01: clear fixes first. Plan and check (pass, fixes in): notes/T-8234-plan.md
  - Goal: No two trains wait for each other on single track, and a late train turning back partway stands at least 60 s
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
- T-3850 [P3] {L:community} {waits:friends comes on with shared maps, T-8719} Friend requests and messages
  - Context: The game side and the server part are in, and stay hidden until the server switches friends on. Left: the server switch at release (Anita's yes), the translations, and private messages later.
- T-5138 [P3] {L:community} {waits:T-8720, then its landings A5 part 4, A6 and A7 (all planned and checked)} Shared maps with friends, taking turns
  - Context: Anita 12-30: 'maybe work on collaborative maps with friends … one of the msot requested forms of multiplayer'; 'taking turns fine for first version'. Design notes/T-5138-design.md: 8 tasks, on top of Friends (switched off, goes out with 0.6). Her 12-30: the score is the owner's only, and whoever has the turn may do everything. Next: A5 landings 3 and 4, then A6, A7.
  - Goal: An owner shares a map with friends; one builds at a time, the others watch, and nobody loses work
- T-8719 [P1] {L:community} {waits:T-5138: taking turns works end to end} Friends comes back together with shared maps
  - Context: Anita 01-01: hold friends back, turn it on once there is a useful feature with it (shared maps, T-5138, next update). Server has SHONEI_FRIENDS=0 since 13:19. Changelog item c120 is hidden; it goes in that update's list.
  - Goal: The update that has shared maps turns friends on, with its changelog line and the dots menu (T-8718).
- T-8721 [P3] {L:community} {waits:T-8719: one server change for both, when friends comes back} Take back a sent friend request
  - Context: From T-8718's builder: the server's DELETE (twFriendDrop, shonei-server trainworld_friends.go) refuses a person you asked, so a request sent by mistake stays 30 days. Goes with the next server deploy.
  - Goal: A Request sent row can be taken back.
- T-8769 [P2] {L:community} Taking turns covers other games, leaving and signing out
  - Context: Landing 4 of notes/T-5138-A5-plan.md, after T-8720 (landing 3). Start menu, leaving and closing, map gone, sharing stopped, sign-out, deleted account, second tab, rename and delete. Shared maps stay switched off. Plan: notes/T-8769-plan.md
  - Goal: However a shared game is left or taken away, every edit is in the newest version or in an own copy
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
- T-8693 [P3] {L:map-look} {waits:a player meeting it, or the next data run after 0.6 (second plan in report r-aca4235f, about 15 files)} Travel times use the far city's detours and islands
  - Context: Left from T-8685: with the pin in Shizuoka, Toba still counts as about 137 min across the bay, and islands of other cities count as mainland. The detours are in market-zones.bin, but which square is which is only in each city's market pack. Likely way: each city's square list with its land in that file (pipeline/market_drives.py, a data build).
  - Goal: Between two cities the travel time map agrees with the trips in both directions.
- T-8733 [P1] {L:map-look} {waits:T-8752 then T-8743 on master} The game notices stray lines and reports them
  - Context: The cause is found and repaired in T-8752. Left is landing 1 of notes/stray-lines-plan.md, cut down 01-01: a catch in setNetwork that frees both sets and draws once more, one count through T-8743's thrownLine, and a stray-line check when a player sends a report.
  - Goal: A failed map update draws itself again, is counted, and a player's report says if stray lines are on the map
- T-8742 [P3] {L:map-look} {after:T-8733} Track on Adreno phones without spikes, second try
  - Context: Landing 2 of notes/stray-lines-plan.md: spikes and broken track on Adreno 650 and 830 phones, the second on 0.5.2.1, after T-7408's first try. invariant gl_Position in the line shaders; unproven, can't be tested here.
  - Goal: No new report of spikes from an Adreno phone in the two weeks after the update
- T-8751 [P3] {L:map-look} {after:T-8729} Trip explorer and Random rider follow the passages
  - Context: Anita 01-01: 'yea sure'. Both draw a change between stations as a straight dashed line; T-8729 makes riders walk along passages and platforms, and its path is reused here.
  - Goal: The dashed line of a change stays inside the station, along the way riders walk
- T-8563 [P3] {L:help-tutorial} {waits:T-8614 on master, same file freeze.py (built and reviewed, tree regionsmap)} One country's regions by tourism and income
  - Context: Hers, 12-31, on artifacts/trainworld/review/country-japan.png: "yes we can do the domestic trip mult thing with dots. it looks nice." Dots for hotel towns, so Kyoto shows. To think about first: a multiplier of 9 on Okinawa reads as nine times the trips, "which isnt really correct"; it counts only visitors from the rest of the country. Maybe trips a day, or words, in its place.
  - Goal: A player sees which regions of a country draw visitors and why
- T-8614 [P2] {L:attractions} Visitors to an attraction near a zone border count once
  - Context: After 0.6: share a sight's visits between the zones near it. Every open zone within 3 km counts them in full, so sights near a zone border count twice; giving each to one zone took Jerusalem's visitors from the Western Wall. Plan: notes/T-8614-3-plan.md or scratch/t8614.
  - Goal: Two open neighbors together give a sight its stated visitors, and the riders tool agrees.
- T-263 [P4] {L:attractions} {waits:an event system} Stadium events
  - Context: Attractions' stage 3, your 2026-10-24 call. Stadiums and arenas are left out of attractions on purpose. A player asked 12-19 for team home grounds (Hanshin Koshien Stadium, Tokyo Dome, Es Con Field Hokkaido). Your 12-19: seasonal, so events; hold until events exist.
  - Goal: Stadium events as an attraction.
  - Other: notes/T-263.md
- T-8642 [P4] {L:attractions} {waits:world data's data run, the code is in} Jinji Lake's point stands in the lake
  - Context: The code landed; left is the data run after 0.6.
  - Goal: Those sights stand on their shore and get drivers
- T-8754 [P2] {L:attractions} {waits:world data plans it, after T-8722 is on master} Galapagos and San Andres get their real sights
  - Context: Anita 01-01: 'galapagos might be fun lets have those too. theyd be fun tourist spot'. Both become zones in batch 8. Counted: Tortuga Bay 140,224, Las Grietas 131,793, the tortoise center by the Darwin Station 148,499, Johnny Cay about 200,000. The script refuses islands and lacks these places: it needs a small table of hand-placed sights. Rows: scratch/attrrun/islands.md.
  - Goal: Tourists visit Santa Cruz's beaches and tortoises and San Andres' Johnny Cay, and Baltra airport has its 527,526 passengers
  - Other: attractions_json.py (after t8722), airport_passengers.csv
- T-8612 [P4] {L:schematic} {waits:a server deploy, her yes} Community cards mark monorail, rubber-tired and cable car lines
  - Context: The shared drawing format holds only high speed and tram, so T-8604's marks don't show on cards. Needs a format field and a server deploy.
  - Goal: Cards draw those lines as the schematic does
- T-8737 [P2] {L:schematic} Players can adjust their schematic map by hand
  - Context: Anita 01-01: many players love their schematic maps, export them and fix them in an image editor. She wants nudging lines, stations and maybe water in the game, easier than an image editor but still powerful. Design first, with pictures.
  - Goal: Anita has picked a design from pictures, and a plan says how the changes survive edits to the network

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
- T-3523 [P3] {L:open-source} {after:v0.6} {waits:Anita: which half day for the switch, nothing else changes then} Make the public repo the real one
  - Context: Anita 12-04: do after v0.5 and post-0.5/beta bug fixing. Keep on disk at maps\trainworld as its own repo with nested trainworld\private\ (private GitHub repo backup), continue existing public repo history, rename public main -> master. Opus estimate: ~19-30 h (3-5 days, medium risk).
  - Goal: The public repo is where trainworld is developed; pull requests merge there directly, and nothing private lands in it.
  - Other: notes/T-3523-plan.md; notes/T-2913.md
- T-3377 [P3] {L:open-source} Mod support beyond forks
  - Context: Level 1 (data open to any site) and level 2 (mods as a settings file) are on master. Levels 3 and 4 are open: a JavaScript mod API, then city packs.
  - Goal: A design for you first: a small stable mod API, a modding how-to with example mods, loading a mod from a file or link; a loaded mod marks the save.
  - Other: Reference (you, 2026-11-18): peanutmow (Alice) runs an unofficial wiki, trainsworld.org, and hosts her mod there; look at how that mod is set up when designing this. The mark's entry point exists: `trainsworld.markModded("<name>")` (notes/T-3707.md); a page on another site such as trainsworld.org already marks its games.
  - Other: Plan: notes/T-3377-mods-plan.md (landing 1, the locked box; mods as a settings file, notes/T-3377-plan.md, is on master)
- T-8724 [P3] {L:open-source} {waits:T-3377's locked box on master} Mods list in Settings, paste or open a mod
  - Context: Landing 2 of mods, plan notes/T-8724-plan.md. After T-3377's locked box.
  - Goal: A player pastes a mod an AI wrote, switches it on, and sees its panel; a broken one shows its error.
- T-8725 [P3] {L:open-source} {waits:T-8724 on master} Three example mods and a page for an AI
  - Context: Landing 3 of mods, plan notes/T-8725-plan.md. After landing 2.
  - Goal: The list starts with three examples, switched off, and a button copies the instructions an AI needs.
- T-5456 [P4] {L:track-simplify} {waits:Anita: a someday idea (her 12-25)} Line variants for branches and short trips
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
- T-8273 [P3] {L:track-rework} {waits:a player who meets it: rare, planner says not needed; small version in notes/T-8273-plan.md} An Exact line names a stop lost one way
  - Context: From T-8252's review (Opus, 12-29): an edit can take a station's call away in one direction of an Exact line while the other keeps it, and nothing is said unless the route changes too (world/impact.rs, runs.rs stops_moved).
  - Goal: The note after an edit names a stop lost in one direction
- T-8296 [P3] {L:timetables} {waits:a player's save} Trains vanish when a timetable is set
  - Context: Was T-7171 (report 1797626721-14486a66, 12-18), closed 12-27 as not reproducible. Timetable code changed in 0.5.1 and 0.5.2, which may cover it.
  - Goal: Setting a timetable never removes a train, and no train stops longer than its timetable says
- T-8347 [P3] {L:real-networks} {waits:T-8470 and T-8395 landing 1 on master; world data runs it, notes/T-8347-check.md} Try a British real network with intercity trains
  - Context: Anita wants to know how busy big intercity stations are (Penn, King's Cross, Howrah); our real networks leave out long-distance trains. Her yes to the plan 12-29 ("ok sure. can pass to world data i think"). Britain has a national timetable and published station counts. Waits for T-8215's landing A. Ships nothing.
  - Goal: A table and plot of modelled against real riders for Britain's stations, and a plain answer on whether the intercity ones come out right.

## Held features
- T-8317 [P3] {L:buses} {waits:T-8318 on master, its table of bus types} A clearer rule for how fast buses run
  - Context: Anita 12-29, for a bus update after 0.6: 'look at making a better / more transparent system for bus speed'. Today: 85% of a car's speed on that road, never under 25 km/h, 28 s a stop, local streets near stops and line ends (wiki/buses.md, sim/src/track/streets.rs).
  - Goal: A player can see why a bus line is as fast as it is and what would make it faster
- T-8318 [P3] {L:buses} Double decker buses (taking, 2027-01-01, agent doubledeck)
  - Context: Anita 12-29, for a bus update after 0.6: 'also add double decker (longer dwell time?)'. More riders per bus, longer at each stop. Stop time is one figure for every bus today (28 s). Real figures, articulated too: research/bus-types.md; her reference is Mexico City. All bus types at one speed is fine (hers, 12-31). She sees prices and sizes first.
  - Goal: A bus line can run double deckers, better on busy lines with few stops
- T-8319 [P3] {L:buses} {waits:T-8317, T-8779 and T-8769 on master} Coaches for long bus lines
  - Context: Anita 12-29, for a bus update after 0.6: 'coach buses (longer dwell time, faster?)'. Earlier: T-2894 closed 2026-11-16, motorway speed put off by her; buses already route on motorways. Needs the bus speed rule first.
  - Goal: A long line with few stops is faster with coaches than with city buses
- T-8320 [P3] {L:buses} {waits:T-8318 on master, same files} Laying bus stops and routes feels natural
  - Context: Anita 12-29, for a bus update after 0.6: 'maybe improve ui for laying stops and stuff cuz its a bit weird.' First list what is odd, step by step, in the game; then a design for her. On 12-28 she couldn't tell how to place a stop across a wide road.
  - Goal: Drawing a bus line with stops on both sides of a road works the way a player tries it first
  - Plan: notes/T-8320-plan.md
- T-8595 [P2] {L:buses} {waits:the bus update: Anita 12-31, all bus changes at once} Buses don't reach 94 km/h on ordinary streets
  - Context: Landing 1 of notes/T-8317-plan.md (model and tests there). Anita 12-31: 'a bus in a town can reach 94 km/h on a normal street if the stops are really far apart? that does seem a bit buggy. maybe we should do this change even earlier?' For 0.6.
  - Goal: A bus on a street drives at the street's speed, however far its stops are
- T-8727 [P3] {L:buses} {after:T-8320} Delete a bus line's stops except the ends
  - Context: Anita 01-01, with her yes to all of T-8320: a way to quickly delete all stops except the endpoints, since Manual will now keep the stops.
  - Goal: One action leaves a bus line with its two end stops, and undo brings the rest back
- T-8730 [P3] {L:buses} {waits:the bus stops task T-8320, which comes first} Bus depots make nearby buses a bit cheaper
  - Context: Anita 01-01, in her words file: draw a depot like a station box, its size is its capacity. Lines ending nearby keep buses there overnight by themselves and cost slightly less. While placing you see which lines could use it, then how full it is. The line isn't drawn to it. Part of the bus update.
  - Goal: A player places one depot, sees which lines use it and how full it is, and those buses cost less
  - Plan: notes/bus-depots-plan.md
- T-8776 [P2] {L:buses} One function gives a drive's minutes everywhere (taking, 2027-01-01, agent drivefn)
  - Context: First step of the bus update that can start before the double decker (notes/bus-update-plan.md landing 5, for T-7723's hills): a car's speed at each end of a trip comes from one place, no figure changes. Plan: notes/T-8776-plan.md
  - Goal: Hills can be added to driving in one place; every trip figure stays equal to the bit
- T-8777 [P2] {L:buses} {after:T-8317} Hills slow buses by the map's ground classes
  - Context: Landing 7 of notes/bus-update-plan.md, Anita's 1.5 and 2.5 from T-7723: inside the one bus speed function. Goes out in the same update as the speed rule and the cars. Plan: notes/T-8777-plan.md
  - Goal: A bus in high hills or mountains takes about as long as it really does
- T-8778 [P2] {L:buses} {after:T-8776} Hills slow cars by the map's ground classes
  - Context: Landing 8 of notes/bus-update-plan.md, Anita's 1.5 and 2.5 from T-7723: in the demand model, so transit gets more riders there. Goes out in the same update as the speed rule and the buses. Plan: notes/T-8778-plan.md
  - Goal: A drive in hilly country takes about as long as it really does
- T-8779 [P2] {L:buses} {after:T-8318 and T-8778} Each vehicle type has its own number of seats
  - Context: Landing 9a of notes/bus-update-plan.md: seats per vehicle in the table, the 100% load follows from it, the cable car's exception by name goes; the coach (T-8319) and the double decker's real seats need it. Plan: notes/T-8779-plan.md
  - Goal: A double decker has its 86 seats, and no other type's riders change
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
- T-8652 [P3] {L:passing-tracks} {waits:one plan with T-8704 and T-8699 by the track lead: as built, many lines run fewer trips} Busy slow lines show longer waits than their trains make
  - Context: From T-2241's counts (notes/T-2241.md): with even one faster line the figures can be far above the trains. Korea save, Seoul Line 9: 195 min of waits a round trip in the figures, 83 on the trains, so riders see a slower line. Part is the 1 s gap of T-8089, which the figures don't use; the rest is unexplained.
  - Goal: A slow line's round trip in the figures is within a minute or two of what its trains do
- T-8665 [P3] {L:passing-tracks} The slowest of three speeds leaves before the middle one
  - Context: Opus review of T-8651, finding 4 (artifacts/trainworld/review/t8651-T-8651-final-20270101073826579866-opus.md). passing_waits in timing.rs times every line before installing any waits, so the slowest line sees the middle one on its average waits and can leave ahead of it. Time the lines fastest first, installing each before the next. After T-8652.
  - Goal: Where three speeds share a track, no train leaves a passing station ahead of a faster one it then holds up.
- T-8671 [P3] {L:passing-tracks} {waits:T-8651 and T-8652 on master, same code} A slow train's wait limit counts its earlier waits too
  - Context: The limit on letting an express past (headway minus platform time) looks at one station, never at waits added up along the trip. On the Korea save 7 pairs of trains of one line meet, 5 before T-8652. Worst is L18: waits of 432, 92 and 166 s in a row. Cases in notes/T-8652.md.
  - Goal: No train waits so long over its trip that the next train of its own line catches it.
- T-8692 [P2] {L:passing-tracks} {waits:plan written; after T-8651 and the joint plan for T-8652} An express is placed where it meets fewest slow trains
  - Context: T-8676, played 01-01: local every 8 min, express every 12, one passing place. The game's placement gives the express 10.1 to 10.7 min one way, a shift of 3 min gives 8.2 (5.9 with nothing ahead), so every second express runs 4 to 8 min late. Perhaps a line keeps its place unless another is over 10 percent better (track-and-service.md:2507).
  - Goal: The game's own placement comes within 5 percent of the best shift for such a pair.
- T-8694 [P3] {L:passing-tracks} {waits:T-8607 on master, same file clock.worker.ts} Trips count a changed train length from the sim
  - Context: Root of T-8681: sim/src/track/service/build.rs about line 991 lists the lines whose service changed for trips and never compares cars; T-8681 mends it in the app's edit table. Needs the Rust tests.
  - Goal: Any edit that changes a line's cars starts a trip calculation, and the app's own mark for it is gone.
- T-8699 [P2] {L:passing-tracks} {waits:the track lead's plan: the count for part 1 first, then part 1 and part 2} Passing is set per line, not per stop
  - Context: Anita, 01-01, after 0.6: 'local trains wait up to 4 minutes at any station to let expresses pass', or up to 10 at one station, or a line with highest priority, 'and have it automatically go rather than setting each stop manually'. Today it is automatic, without a setting and hardly shown. Design first, to her with a picture.
  - Goal: A player sees where a line waits for faster trains and sets how long it may wait, in one place.
- T-8704 [P2] {L:passing-tracks} {waits:the track lead works in its check, and T-8665 on master (timing.rs)} Gaps at line ends lose the fewest trips
  - Context: From T-8683's review, findings 3 and 4: the cap of 1 in 10 lets a line of 20 trains run 18 where 19 ran 19, lines still miss up to 13% of departures, and a new search can jump from two gaps to none.
  - Goal: The game picks the number of empty gaps that loses the fewest trips, counting standing trains and missed departures, and adding a train never lowers the trips.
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
- T-8638 [P3] {L:real-networks} {waits:T-8653, T-8661 and T-8744 on master, same file} Suburban lines without a mapped frequency share their railway's trains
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
- T-8670 [P2] {L:real-networks} {waits:T-8638, T-8657, T-8661, T-8715, then the rebuild} Osaka and Moscow judged again before the networks are rebuilt
  - Context: From T-8573's six builds (notes/T-8573-proof.md, scratch/t8573/build): Osaka - Takatsuki falls from 7.9 to 5.4 trains an hour, Kansai Airport - Tennoji takes 128 minutes (was 91), 18 of 92 Osaka lines lie off their planned track, and Moscow's Paveletsky lines get 53 trains an hour of 59. Too many trains asked may be the cause (T-8638).
  - Goal: Both networks ship with no line more than 20 percent below what players have, or with the reason written down.
- T-8715 [P2] {L:real-networks} {waits:T-8653 (ringway) on master; plan written} Track planner counts a one-way ring's trains on one track
  - Context: From T-8653: the planner still counts the trains of a ring that runs one way per line on both tracks. Berlin's S41 runs 14.7 trains an hour and S42 16.0, the map asks 18.25.
  - Goal: Berlin's ring lines get within one train an hour of the map's figure, before the networks are rebuilt.
- T-8744 [P2] {L:real-networks} {waits:T-8653, T-8715 and T-8661 on master first, same file} Real networks miss stations outside the city's region
  - Context: Diagnosed 01-01 (notes/T-8744-plan.md, check passed): stations past 1 km of the region were left out by design, in 47 of 61 networks. Anita 01-01 said yes to lines running on. Also: lines that leave and come back miss about 35 stations, and Toronto's replacement buses became trams. Chicago's extra track belongs to T-8638.
  - Goal: A real line with half its stations inside runs to its real end, with every station it passes
- T-8774 [P3] {L:real-networks} {after:T-8770} Real monorail tunnels are laid underground
  - Context: From T-8770's plan: the ready-made real city networks lay every real monorail at +1. Once monorail may go below ground, tunnels in the source data get their real level, with the next time those networks are made again.
  - Goal: A real monorail tunnel, as in Tokyo or Chongqing, is underground in the real network start
- T-8598 [P3] {L:track-rework} {waits:a player who meets it} A waypoint past a ring line's end goes past it
  - Context: Found in tests, no player has met it. By hand it works today: with a crossover drawn past the end, both clicks turn trains there. The plan (notes/T-8598-plan.md) fails its check: its steps could also add crossovers to ordinary lines and change R53 and R95. A next try must leave every plain line as it is.
  - Goal: Shift+click just past a ring line's end sends trains past that end and back
- T-8607 [P2] {L:track-rework} Some tracks of a bundle can become any type
  - Context: Anita 12-31, diagnostics (77), (78) 20:14: 2 of 4 tracks selected, the rubber-tired button says 'Select all tracks to change this', stations or not. Today only regular and high speed mix in one piece. 'would be nice if it just split the stations'.
  - Goal: Two of four tracks can be rebuilt as rubber-tired metro, monorail or maglev
- T-8304 [P4] {L:track-rework} {goal:T4} {waits:Anita: a new rule needs her OK} Branch from a station whose platform splits over a fork
  - Context: Was T-7418, closed 12-26 as unreported; drawing from the arm works. Drawing a branch from the marker or trunk is refused. Anita kept a nearby refusal (a-2026-12-20-21); a new rule needs her OK.
  - Goal: The branch starts past the platform, on the arm it is drawn towards
  - Other: notes/T-7222.md
- T-8633 [P4] {L:track-rework} {waits:a player who meets it} A waypoint's dot stays right while a track move waits
  - Context: Plan: notes/T-8633-plan.md, medium, needs a new save level. While a move of built track waits for Construct, a waiting line's waypoint dot stays on the old track, and a click on the line where it is drawn misses. Dot and click have to land together.
  - Goal: A waiting line's waypoint is shown and clicked where Construct puts it
- T-8682 [P3] {L:track-rework} {waits:T-8607 on master, same test file edit_table_tests.rs} A Rust test for cables run through lone stations
  - Context: T-8669 landed app only, so that 0.6 kept its recorded full Rust pass. Left: in t8668_a_run_goes_on_past_a_stations_far_end, a cable run through a lone station's own node, both ways, and one from a station 17 m along a 30 m cable.
  - Goal: A later sim change that breaks joining cable stations fails a test.
- T-8728 [P4] {L:track-rework} {waits:T-8713 and T-8203 on master, same file runs.rs} Opening a loop keeps each lap's stops
  - Context: From T-8165 (its notes, Opening, left out): opening an exact ring with one-way stops repeats one and loses the other; on an automatic line a one-way stop can change to the other way. Stops vanish or the route gets longer.
  - Goal: Opening a loop gives each way the stops its lap made, as both laps are cut at a place on the path
- T-8729 [P3] {L:track-rework} People change stations along passages, inside the station
  - Context: Anita 01-01: in a station complex, people changing stations move as a grey bubble in a straight line. She wants them to go along the passageways and platforms and never leave the white station area.
  - Goal: Every change inside a complex is drawn along passages and platforms, with no frame rate loss on the big save
- T-8731 [P2] {L:track-rework} Copying track a planned branch starts from no longer crashes
  - Context: Found 01-01 by random edits on the shipped 0.6 model: ops_for in track/wasm/copy.rs keeps the branch point's old id, then edit.rs:75 is out of bounds. Four copies in a minute stop the track model for good. Repeat: scratch/died06/cliprep.mjs with clip-pre.twt.
  - Goal: Copying such a piece works, without the planned branch, and a test covers it
- T-8738 [P3] {L:track-rework} {waits:T-8607 on master, which changes the same files} platforms.rs is split in two so new rules fit
  - Context: sim/src/track/wasm/platforms.rs is at its 2,000 line limit since T-8716, so the next task that adds a line there is stopped by the gates. T-8655, T-8607 and T-8684 touch it next. Split along what it does, moving code only.
  - Goal: No file of the two is over about 1,300 lines and every test gives the same result
- T-8759 [P3] {L:track-rework} {waits:T-8757's browser run on that save; then close it, harmless (notes/T-8759-plan.md)} A New York save opens with the red I8 banner
  - Context: ttcm's save (artifacts/trainworld/scratch/stray-lines/saves/rateast.save) opens on 0.6's code with I8, 2 places, worst node 1112: a platform's pushed rail has a 3 m kink on piece 938. Dev builds show the banner, players only see the kink. Earlier case T-8365, an old platform that fills its piece.
  - Goal: The save opens without the banner, or the kink is straightened when it loads
- T-8760 [P1] {L:track-rework} {waits:T-8607 on master (issues and text files)} Tell players why track or stations can't go there
  - Context: Max Xiong, 01-01: maglev and monorail cannot snap to built track. Run on 0.6: both join their own type at ends and middles, so only the silent pass over another type is left. Anita's yes 19:33 for a tag, and the same for stations. Plan and two checks in notes/T-8760-plan.md.
  - Goal: Resting a tool on track it can't use says why, and never where a click would work
- T-8770 [P2] {L:track-rework} {waits:T-8607 on master, same lines of rebuild_tests.rs} Monorail can go underground
  - Context: Anita 01-01 ~22:00: 'we should probably let monorail go underground oops. turns out they do that a lot irl', then 'actually maybe same cost as normal trains would be fine'. A player asked too (Discord 21:16). Levels as trains, full train price and hill surcharge below ground. Plan: notes/T-8770-plan.md
  - Goal: Monorail track and stations can be built below ground at the price of normal train track there
- T-8771 [P2] {L:track-rework} {after:T-8607} A platform waiting on planned track is always charged
  - Context: T-8607's second review (artifacts/trainworld/review/sometracks-T-8607-final-20270101215159837824-opus.md, finding 1, with its fix): a built station's plain platform on a planned track is never charged once that track is taken out as another type. Also Tram's greyed-out hover says only regular and high speed can be set for some tracks; rubber-tired, monorail and maglev can now too.
  - Goal: Construct charges that platform once, and the hover names no wrong list
- T-8781 [P2] {L:track-rework} {after:T-8234} A train reversing partway stands fully on its platform
  - Context: Qiufen, Discord 01-01, picture 1: the train's front stops at the platform's middle and half the train stands outside. Line ends already draw this right. Plan and check: notes/T-8781-plan.md, after T-8234 (same guard function). Anita 01-01: clear fixes first
  - Goal: A train reversing partway stands centred on its platform, as far as built track goes on past the stop
- T-8782 [P3] {L:track-rework} {waits:a talk with Anita, later (hers 01-01)} Trains wait at a waypoint past their last station
  - Context: Demi and Qiufen, 01-01: trains turn on tail tracks but wait at the platform, one track only. Anita: 'so like a waypoint thats kinda like a station', then 'can be on multiple tracks seems like a new feature tbh that we can file and talk about later'. Options: notes/T-8782-plan.md
  - Goal: Anita has decided whether trains wait where they turn, and whether a waypoint can cover several tracks
- T-8440 [P4] {L:timetables} {waits:a player who meets it} A Terminal platform fits in every click order
  - Context: Review of T-8420: at the six platform test layout, clicking platforms 1 and 6 first refuses the second for lack of room, though all six fit; clicking 2 and 5 and then it again works. turn_tries starts only from platforms that lack a way. A try on each refused click costs time.
  - Goal: A platform that fits in one click order fits in every order, or the message names what to click first
- T-8680 [P2] {L:timetables} Riders who board don't pay a stop's extra time
  - Context: T-8676, played 01-01: a stop's whole length is added to the ride (app/src/workers/demandPack.ts:173), for people boarding there too, on top of half the gap, so they wait twice; a player reported 'Wait counted twice at timed transfers'. Express stop 31 s to 11:10: 63,250 transit trips to 58,057.
  - Goal: A longer stop costs the riders staying aboard, and those who board wait once.
- T-8684 [P2] {L:timetables} {waits:T-8680 on master} A well-timed change shortens riders' wait
  - Context: Anita, 01-01: 'we should try to aim for a well timed change really shortening riders wait if theres a way to do that without tanking performance. people do want it.' Today a change always waits half the gap (sim/src/demand/kernel/search.rs:222); T-4514 reads real gaps only on shared track. Measured in notes/T-8676.md; a sketch in notes/T-7838-plan.md. T-8680, the double count, comes first.
  - Goal: Two lines timed to meet lose riders less waiting than two that just miss, and trip calculation takes at most 5 percent longer on the big save.
- T-8695 [P2] {L:timetables} {waits:T-8684's steps 1 and 2 (plan done)} Move every train of one direction at once in Exact
  - Context: From T-8684's plan: a well-timed change is hard to set up. Offset moves both directions and every line timed with it, Exact moves one train at a time, about 100 moves for a line every 20 min. Goes in the same update as T-8684, or few players gain from it.
  - Goal: In Exact a player moves all trains of one direction by some minutes in one step, and undo takes it back in one.
- T-8748 [P3] {L:timetables} {after:T-8665} Lines without weekend times of their own get timed trains
  - Context: From T-8665, save 54wwcscq: weekend rates a hair off the weekdays' (9.0630 against 9.0613 trains an hour) seem to count as own weekends, and timing skips such lines. Line 33 gets stuck behind lines 63 and 64 418 times a weekday. First confirm the flag.
  - Goal: Those lines get timed trains, and the 418 fall
- T-8750 [P3] {L:timetables} {after:T-8665} Slower trains count their own later waits when giving way
  - Context: From T-8665 (notes/T-8665.md): train_waits uses the run time without the train's own later waits, so it thinks it can stay ahead. Explains about 83 of the 886 times a faster train still gets stuck in the test saves (Korea 55, 2zx44bbq 17).
  - Goal: The local lets the middle train by in the 15/15/10 test, and trips stay within 1%
- T-8763 [P2] {L:timetables} {waits:T-8680 and T-8607 on master (boardstop holds clockDemand.ts, sometracks holds wasm.rs)} Demand can be told each line's weekend trains
  - Context: Second of T-4242's four landings. The network sent to demand carries weekend trains and hours, also for lines whose way back has other stops. A parameter, off everywhere, decides whether they are read. Plan: notes/T-8763-plan.md.
  - Goal: Weekend trains an hour and hours of service reach the demand workers' message, and with the parameter off nothing sent changes
- T-8764 [P2] {L:timetables} City and outing populations solve on a second train set
  - Context: First of T-4242's four landings, Rust only, no figure moves. What an opened zone reads from its pack moves into one shared struct, so a second set costs 37 MB on the typical save, not 95. Plan: notes/T-8764-plan.md.
  - Goal: A second set of a zone's populations gives the same riders as a freshly opened one and leaves the first untouched

## Code health
- T-7596 [P1] {L:accounts-server} {waits:the first deleting pass, done about 12-30} The account's old backups are deleted on the server
  - Context: Deployed 12-25 18:16: the server counts automatic backups over 30 days old once a day and deletes nothing (TRAINWORLD_EXPIRE). Deadline: 23.1 GB on 12-25 (+767 MB/day), 32 GiB alert about Jan 6, players refused at 40 GiB about Jan 17. Her yes 12-28; deleting is on since 12-28 19:52 (setting before it: /root/shonei.env.before-expire). The count: 35,573 backups of 17,505 games, 2.65 GB, about three days of growth, so the bigger disk is needed too (T-3821-plan.md): bring Anita the exact price and steps before about January 5.
  - Goal: Automatic backups over 30 days old in a player's account are deleted, never a 0.4 original or a damaged save's last good copy.
  - Other: Backups indented under their copy, no trash button; delete questions count versions and backups; her words 12-23; backups over 30 days old are deleted (her yes 12-23), but never a 0.4 original or a damaged save's last good copy. notes/T-7596-plan.md, notes/T-3821-plan.md section 2 (if deleting frees too little, packing is designed there); the account's backups are a server landing of their own. After T-7593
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
- T-8780 [P4] {L:checks} Cleanup preview counts linked files once
  - Context: World data, 01-01: disk.py --prune --dry-run lists an undo copy at its full size though most files are hard links shared with freezes; four copies listed at 24 GB would free 3.2.
  - Goal: Each undo copy's line says what deleting it would really free
- T-7936 [P3] {L:landings} {waits:tree t5900 gone (its old checks still read the bridge)} Drop the bridge for old copies of cores.py
  - Context: T-7931 left three things for trees that still run the old cores.py: the in-use row, cores.py total, and pins in twpaths.ledgers. perf_compare.mjs also still handles an unfair mark nothing sets now. About 5 minutes, once every tree from before 12-26 17:15 has rebased or gone; cores.py lands by hand.
  - Goal: cores.py has one way of working
  - Other: notes/T-7931-plan.md
- T-8655 [P4] {L:edit-speed} Hovering a line with many stops counts less (taking, 2027-01-01, agent hoverkeep)
  - Context: A hover on line 193 cost 48.3 G instructions before T-8463 and 15.4 after, line 15 237 G. Of the 48.3, 21.0 went to Network::anchors_by_record. Count what is left of it after T-8463, then see whether it can be kept between hovers of one drag.
  - Goal: A hover on line 15 of the big save takes under half of today's 237 G instructions
- T-8757 [P3] {L:edit-speed} Line paths sent early match the full state after bursts
  - Context: Seen 01-01 on ttcm's save in a dev run (T-8733): after bursts of stop edits the T-4214 check logs that the patched rows differ from the state's, line N's paths, with and without the straight-line repair. Not looked into. Start from the code; earlier case T-5155.
  - Goal: The check stays silent after a burst of edits, so a line never draws on an old path until the next full state

## Waits on a rebuild
- T-3270 [P3] {L:airports} {waits:world data: Eurostat file, size and use, then her yes to download} Eurostat airport passengers for Europe
  - Context: Eurostat avia_paoa gives passengers by airport per year, a published source beside Wikidata. Her 12-13: fold in players' reports that airports and tourist spots feel too low (1797028617, 1796768698, 1796828130).
  - Other: notes/T-2896.md
- T-5904 [P3] {L:airports} {waits:world data: the two airports' points, in its airport pass or the next} Changi and Fukuoka airport points
  - Context: Discord bug reports (triage 12-09): Changi has a second airport demand point on a runway; Fukuoka's two terminals are placed apart. Data fix. artifacts/trainworld/scratch/triage/triage-2026-12-09.md
  - Goal: Each airport's demand points sit at its real terminals
- T-8110 [P2] {L:airports} {waits:world data's next data run, which takes the two new rows} Eleven more airports get airport trips
  - Context: 14 airports have their trips, in freeze 20261229-054833. Two more rows found 12-29: Ulaanbaatar 2,180,000 (2024) and St Kitts 337,676 (estimate), in scratch/orchestrator/t8110/rows2.csv; they join the next data run. Avalon, Santa Cruz and Freeport wait for three small files (asked 12-29). Nothing usable published for Vientiane, Yangon, Kabul, Alexandria, Paro and St Vincent after two searches.
  - Goal: Every airport over 0.5 million passengers a year brings airport trips to its zone.
Tasks that land only when a pack or country is rebuilt, grouped by that rebuild, so whoever runs it knows what rides along (2026-10-26). The two replan groups are also in notes/T-1189.md "What rides along".

### Europe's next rebuild (T-1189's Europe replan ran without these, T-2302, 2026-11-05)
- T-771 [P4] {L:census-totals} {waits:world data, after its rebuild runs} Spain module from phone trip tables and INE grid
  - Context: Spain would use the ministry's phone trip tables and INE's grid.
  - Goal: Spain's trips fitted to the transport ministry's phone counts; Madrid, Barcelona, Valencia, Seville, Malaga and the 40 zones rebuilt.
  - Other: notes/someday.md
- T-1344 [P4] {L:census-totals} {waits:a rebuild of those countries} Local data sources to take at a rebuild
  - Context: Paris, London, Toronto, Seoul and Mumbai each have a local source we haven't used. Brazil's hospitals could come from its health ministry's DATASUS at its next rebuild; its school half isn't needed.
  - Goal: Take one when it's cheap or its pack is rebuilt.
  - Other: notes/T-1344.md
- T-853 [P4] {L:jobs-places} {waits:world data, after its rebuild runs} Tertiary share for Kosovo
  - Context: UNESCO has no tertiary share for places like Prizren, so its universities stand unscaled by OSM area: Prizren (piz) has 933 students for 0.9M people.
  - Goal: Prizren's students at a national statistics figure or a neighbour's share.
  - Other: notes/someday.md
- T-7559 [P2] {L:borders} {goal:D6} {waits:the next solve of Austria, Switzerland or China, world data picks when} Commute and everyday border multipliers for each border
  - Context: First step and its run are on master (12-28, notes/T-7559.md). Left: Austria to Switzerland has 24,200 against 16,600; China to Hong Kong is 48% over; Donegal moves 28% when Britain is solved alone; a multiplier is the same both ways, real commuting isn't; everyday trips were never fitted; the country view mixes long trips with commutes (Anita, 12-23: a lot of work before showing it).
  - Goal: Each border's multiplier names its source, crossings within 25% of published counts, a neighbour solved alone moves them under 5%, the country view shows commutes and long trips apart.
  - Other: First step, medium priority, after the long trips change (Anita, 12-25, to the trips abroad session: "yeah lets raise europe to 10% and also add those published counts", then "just like medium priority ig. like lower than this bigger long trips change"): Europe's open land borders 0.07 to 0.10, and published worker counts on Austria - Hungary, Austria - Slovakia, Denmark - Sweden, Czechia and Poland to Germany; figures at the end of notes/T-7559.md. Runs with Europe's next recalculation (about 6 h, overnight). Also notes/T-6174.md
- T-7722 [P3] {L:borders} Indian zones give back Nepali and Bhutanese land
  - Context: The code is in and the line file is proven equal. Left, world data's: bfb's missing unit, the map file links, India's batch 5 run with the added zones, then check.py after (notes/T-7722.md).
  - Goal: Every town in Nepal and Bhutan belongs to its own country
  - Other: After T-7721; notes/T-3764-himalaya.md 'Land already inside shipped packs'
- T-8745 [P2] {L:borders} Land between zones over 50 km2 is in no zone
  - Context: Samarkand's southwest: 98,750 people in no zone (report 1797256029). Gaps between zones are filled only up to 50 km2 (PIECE_MAX_KM2 in zone_borders.py), and a unit's leftover is kept only from 10% or 200 km2. Isfahan's north edge (141 km2) and Formosa in Argentina look the same, untested. Table: scratch/batchready/ready.md.
  - Goal: People between two zones belong to one of them, before Uzbekistan's turn in batch 6
  - Other: zone_borders.py, osm_units.py
- T-8747 [P3] {L:borders} List populated districts no zone takes before each run
  - Context: 01-01: about 4.6M people in 60 places are in no zone though the planner's rules read wrong there (scratch/norow/report.md). Its density test counts empty desert, and its distance test starts from the district's middle, not its people. What it leaves out stands in world_plan.json. The clear ones join batches 6 to 8 by hand.
  - Goal: A run's start lists each district over 20,000 people in no zone whose people live close together or near enough, and each one a zone holds without naming it
  - Other: world_plan.py, notes/T-5059.md
- T-8755 [P2] {L:borders} The plan follows towns the border step moves
  - Context: 01-01: the detached-piece rule (T-6033) gave whole towns to the zone around them, but the plan rows kept them, so Dhaka, Chattogram and Kishoreganj failed the gate. Moved by hand that night (scratch/bgdparked/edit.py). China's batch had none: its pieces were parts of big districts.
  - Goal: When the border step gives 90 percent or more of a district to a neighbor, its plan row names it, before batch 6 builds
  - Other: zone_borders.py prepare, world_run.py, gate_record.py
- T-8756 [P3] {L:borders} Indian zones give back Bangladeshi land
  - Context: As T-7722 did for Nepal and Bhutan. People of Bangladesh in Indian zones outside batch 5: zik 119,000, dit 78,000, blu 44,000, gig 42,000, jlp 26,000, nka 18,000, dhu 14,000 (rough lines). clr would fail its gate if rebuilt. Table: scratch/bgdparked/.
  - Goal: Bangladesh's border towns are in Bangladesh's zones, with the small India update (Bhachau, the islands)
  - Other: country_rules.py LINES, notes/T-7722-plan.md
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
- T-6033 [P3] {L:region-redraws} {waits:world data's rebuild runs, which carry it place by place} Small exclaves and missing coast fixed everywhere, Malaysia first
  - Context: The big data run builds the places with it (notes/big-data-run.md); no changelog item before that.
  - Goal: Every rebuild puts small cut-off pieces, coast and reclaimed land into the right zone; checks/split_zones.py --waiting then lists only rows with a known cause, anywhere in the world.
  - Other: Plan: notes/T-6033-plan.md
- T-1027 [P4] {L:region-redraws} {waits:world data, after its rebuild runs} Coarse zone outlines overlap
  - Context: Outlines overlap after simplification.
  - Goal: Simplified outlines do not overlap.
  - Other: notes/someday.md
- T-462 [P4] {L:region-redraws} {waits:world data, after its rebuild runs} Japan zone tooling fixes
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
- T-5848 [P2] {L:world-rebuild} {waits:world data tries the correction inside the solve after 21:30, then one plan for T-8726 and T-5848} Joint solve warm-starts from the previous solve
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
- T-8644 [P3] {L:world-rebuild} {waits:world data's next data run, whose stored figures it builds on} Opening a city doesn't lower its trips to other places
  - Other: Anita 01-01: "doesn't matter that much. ideally yeah but is it hard to do this?" So yes if it is small.
  - Context: From T-3077: a click opens a city, and London's figure goes from 4.14M (stored) to 3.45M on the typical save, since outings from unopened neighbours aren't counted. With T-3077's stored figures, before their data run.
  - Goal: An opened city shows the same total as before, and its result gives only the train and walking parts
- T-8726 [P2] {L:world-rebuild} {waits:world data tries the correction inside the solve after 21:30, then one plan for T-8726 and T-5848} Country solves stop before commutes between zones have settled
  - Context: Romania, 01-01 (scratch/romania/result2.md): two solves that stop at 0.005 lie 3.8 to 6.5% apart, single pairs up to 44%. Cause: each member's overall factor is 1.2 to 2.3 times too high against its fixed neighbors. One correction per member brings that to 1.1 to 1.9% on paper. Same file as T-5848.
  - Goal: Solving a country twice gives nearly the same commuters, in no more time
  - Other: notes/T-5848-plan.md
Also T-1114's pipeline G (the nocar layer), in Code health.

### Any pack's next rebuild (lands pack by pack)
- T-315 [P3] {L:jobs-places} {waits:built and reviewed; goes in after world data's batch 8} Official student counts per institution in France and Germany
  - Context: The US is done: 227 zones use official counts since 12-29. Now France, by notes/T-315-plan.md: 3,059,745 students from the ministry's file, downloaded 01-01; Paris has 111,000 today and 405,000 officially. Germany is T-8734. Needs a run over 129 zones afterwards.
  - Goal: Students in French zones are on the right campuses, by official counts
  - Other: notes/T-315.md; sources found 01-01: artifacts/trainworld/scratch/studentsrc/sources.md
- T-508 [P4] {L:jobs-places} {waits:world data, after its rebuild runs} Overture Places where OSM is thin
  - Context: OSM's completeness is under 0.3 in some places.
  - Goal: Overture Places fill those gaps.
  - Other: notes/T-508.md
- T-461 [P4] {L:jobs-places} {waits:world data, after its rebuild runs} Japan's jobs total and public service
  - Context: Japan's jobs total and public service are off.
  - Goal: Both fixed.
  - Other: notes/someday.md
- T-8734 [P3] {L:jobs-places} {after:T-315} German students are where their universities are
  - Context: Landing B of notes/T-315-plan.md: Destatis counts per site (689 sites, 2,864,160 students, downloaded 01-01) have towns only in their names, so a hand-checked table of places is needed. Today Munich has 57,000 students, officially 111,000.
  - Goal: Every German site's students are in its town, and the national total is exact
- T-8746 [P3] {L:jobs-places} {after:T-8734} Run the official student counts into France and Germany's zones
  - Context: T-315's code (France) and T-8734's (Germany), then world data's run over up to 129 zones, recipe in notes/T-315-plan.md sections 6 to 8, about an hour at 4 cores. Read Paris's campus outlines again first: only 4 of 800 are known.
  - Goal: Students in French and German zones in the game match the official counts
