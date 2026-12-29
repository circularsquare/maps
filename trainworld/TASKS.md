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
Sources: docs/demand-worldwide.md, docs/data-register.md. The unattended city pipeline: notes/T-535.md "Stages".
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
- T-6852 [P2] {L:world-tooling} Mode choice, long trips and borders in the demand rules
  - Context: Who travels, where to and the calendar stand in docs/demand-rules.md with 54 rows (12-28). Left: mode choice and capacity, long trips and borders, then counting it like track's; six comments in sim/ still name the old docs. Plan: notes/T-6852-plan.md
  - Goal: Each demand rule lives in one place, and its size can be counted like track's.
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
- T-3659 [P3] {L:solve-speed} {waits:the open-source sync that carries the ports, then Anita's yes to the replies} Contributors' speed-up pull requests
  - Context: You, 2026-11-18: "PRs from caelum418 that have to do with speedups that we should look at". Both ported by hand with credit: 24 (layout about twice as fast), and 23's stations-only fares and once-a-zone logs (tree pr23, same figures to the bit, no saving visible on NYC). Its deferred walking times were left out.
  - Goal: Both replies posted after the sync that carries the ports; drafts in notes/T-3659.md.
  - Other: notes/T-3659.md

## Demand

- T-4074 [P4] {L:loading} Spain blocks the game during football matches
  - Context: You, 11-23: "ok can leave as p4". From T-4071 (feedback 1795377906): Spanish ISPs block Cloudflare's shared addresses during LaLiga matches by court order. anita.garden and data.anita.garden both sit on them; the account server does not. A fallback would be a data mirror plus a page off Cloudflare, 4-6 h plus an upload at every publish.
  - Other: notes/T-4071.md group 3
- T-7720 [P3] {L:loading} One worker layout in the code
  - Context: The test switches ?split=0 and ?split=all keep two older worker layouts alive. T-6260 may still compare with them; after it closes nothing needs them. Players see nothing. Left by T-7656.
  - Goal: Both switches and the layouts behind them are gone
  - Other: After T-6260
- T-8085 [P3] {L:loading} Keep less of the drawn network in memory
  - Context: On 12-21 the big save's drawn network held 219 MB in the page, plus the clock worker's copy; T-7302 shrank it since. Read 12-28 (notes/T-8085.md): measure with memory-breakdown big --snap, then two changes: keep only the zoom band in use, and drop three arrays nobody reads. Anita asked 12-27 not to lose this. T-7560 folded in (graphics memory).
  - Goal: Both copies are measured after T-7302, and what isn't needed is no longer kept
  - Other: notes/T-7397.md
- T-8196 [P3] {L:loading} Find why the big Korea save takes minutes to open
  - Context: Found by T-8185's save scan: a-realistic-united-korea day 1737 took about 450 s to open in Node, on a busy computer, with master's build and the tree's alike. Not timed in the browser yet: check that first, then what the time goes on.
  - Goal: The Korea save opens about as fast for its size as the other big saves, or the cause is named
- T-3215 [P3] {L:jobs-places} Canada's planned rows take census jobs
  - Context: The four Canadian metro rows (van mon cag edm) use the tier 0 jobs proxy. Census place of work by tract and home-end commuters would replace it, like England's BRES (T-3213 option B). Needs the Canada rebuild.
  - Goal: Campuses and job centres at their census jobs: UBC about 12,500 (6,360 now), SFU about 10,000 (3,400).
  - Other: UBC goes from 6,360 to about 12,500 jobs, SFU from 3,400 to about 10,000. Needs the Canada rebuild. notes/T-3213.md

## Performance
Ranked in notes/perf-survey.md and notes/T-1156.md (the all-China save) and notes/T-1200.md (slow CPUs).
- T-7229 [P3] {L:edit-speed} {waits:T-7911, then the track lead's plan for always cutting (her yes 12-28)} Automatic turnback crossovers wait as blueprint nodes
  - Context: No design does all of it and leaves the code simpler. The simplest cuts the track at every click and deletes planned junctions, at the price of slower clicks on busy track. First count that price: notes/T-7229-plan3.md, landing 1, checked. Then it goes to Anita with the numbers.
  - Goal: A stop click on a busy trunk laying a turnback no longer reworks trains until leaving Edit stops; passing loops and planned track leave trains alone until Construct.
  - Other: notes/T-7229-diagnosis3.md lists the places. Design: notes/T-7229-design2.md, option 2 (Anita 12-27, 'ok yes lets do neat': a planned crossover is a real junction from the start); a fresh plan first, stop if it leaves the code no simpler. Passing loops and planned track too (from T-7244, her yes 12-20: 'if it simplifies / makes things more consistent'). Old code: scratch/treesweep-2026-12-23/t7229 Plan: notes/T-7229-plan3.md
- T-7695 [P3] {L:edit-speed} Quick numbers for an edit made during a long recalculation
  - Context: Anita 12-24, on deleting the version that no longer runs (T-7656): 'i would liek this sort of feature back in some form later ideally. i think people had it for a bit and liked it when they had it.' It took an Asia edit from an estimated 299 s to 19 s. It needs a new design.
  - Goal: On a big network, an edit made while trips are being calculated shows its own riders within about 20 seconds
  - Other: notes/T-7656-plan.md, T-4220 in ARCHIVE.md. After T-7656
- T-7973 [P2] {L:edit-speed} {waits:T-7911; then the track lead plans its fourth part} Pointing at a platform trains can reach is quick
  - Context: The slowest click, platform 5515 on the big save, still takes about 193 G, above the two seconds. Count it again once T-8115 and T-8121 are in, which cut the same search; then decide whether a fourth landing pays.
  - Goal: These answer in under about 2 seconds, with the same answer
  - Other: notes/T-7973-plan.md with notes/T-7973-L3-check.md (its fixes go in the brief); counts: notes/T-7778.md
- T-8021 [P3] {L:edit-speed} {waits:T-8125, T-8055 and T-8179 part 1 on master, same files} Stored route price differs from its search
  - Context: A stored route costs 1 to 5 s more than its search says (Sao Paulo day 925 line 17, Warsaw line 5). Read 12-28, notes/T-8021.md: only the stored price charges slow wrong-way running inside a shunt. One probe confirms it, then one function prices a piece for all. Needs a plan; same files as T-8125.
  - Goal: The two prices agree, or the check allows a difference shown to be harmless
- T-8125 [P2] {L:edit-speed} The route estimate reverses a train only where it could
  - Context: Big save: pointing at joined track 5.7 km off line 227 takes about 80 s (piece 5248), a waypoint a row off its place 48-114 G, and one on a planned way round 556-594 G (built: 400-434 G), left by T-8142. The estimate that aims the search lets a train reverse anywhere, ruling nothing out. notes/T-8125-plan.md counts first.
  - Goal: All three take a few seconds at most on the big save, with the same answers
  - Other: notes/T-7805-plan.md, last part; notes/T-8115-plan.md, What stays slow; net/aims.rs SideTable. Plan by the track lead
- T-8210 [P3] {L:edit-speed} Laying a crossover replans every overtake it touches
  - Context: Of the 50-58 G of a slow row click on the big save, 15-17 G is overtake::Plan::sweep_held: the plans for fast trains passing slow ones, worked out again when a click lays a crossover (track lead, 12-28, while counting T-8125). First step: count which plans really changed.
  - Goal: A click that lays a crossover works out only the passing plans it changes, with the same result
- T-8217 [P3] {L:edit-speed} Far waypoints on big networks take up to a minute
  - Context: Big save, line 227: placing a waypoint far off the line on planned track still takes 415-452 G, about a minute; far ones on built track 10 to 40 G. The estimate says 19,000-23,000 s where the real trip is 26,500, so about 220 places are searched for nothing. Two designs missed their bars; patches and counts in notes/T-8125.md.
  - Goal: Those clicks take a few seconds at most, with ordinary waypoint hovers no slower
- T-7640 [P1] {L:small-fixes} {waits:a player's answer} Bus lines that made money don't suddenly lose it
  - Context: A player on Discord (12-24, version not said): all their profitable bus lines have suddenly gone deep red. No cause found in the recent bus and cost changes.
  - Goal: The cause is known, and bus lines keep their profit when a game is updated
  - Other: notes/T-7640.md
- T-8154 [P3] {L:small-fixes} A complex's panel has the button for separate station names
  - Context: Three players want joined stations or bus stops to keep their own names (1798298409, 1798305532, 1798356285). A link button in each station's header does it since 0.5, but the panel of the whole complex, which one of them pictured, doesn't show it.
  - Goal: A player who opens a complex finds how to name its stations separately
- T-8168 [P3] {L:small-fixes} {waits:a save from Andy: the report has only text and pictures (notes/T-8168.md)} Edit stops and the station panel name the same platform
  - Context: Andy at Alabang (1798209216, 0.5.1): the platform he picked in Edit stops is not the one the station panel shows for that line. Not the cause of T-8153; stop storage has changed a lot since 0.5.1. First step: his save on master, to see if it still happens.
  - Goal: Both name one platform for a line's stop, or the report is known to be fixed
  - Other: notes/T-8153-plan.md
- T-8170 [P3] {L:small-fixes} {waits:part 1 of T-7911 on master; then the track lead's plan} Sao Paulo's line 6 doesn't step sideways
  - Context: Found by T-8019, 12-28: trainsworld-sao-paulo-day-925 opens with 'I5 parted rails' (5 places, 2.00 m) and 'I5 drawn gap' (3) on line 6, pieces 364 to 443: the drawn pair jumps from the middle onto its rails, a square notch. App side. Picture: artifacts/trainworld/scratch/t8019/saopaulo-tree.png.
  - Goal: The line is drawn without a notch there, and the banner is gone
- T-4020 [P3] {L:airports} Ground trips at Heathrow, Pudong, Incheon and Hong Kong checked
  - Context: The airport sites are in every pack, London, Shanghai and Seoul included, and people across a border count toward a border airport. Neither was measured afterwards: the 80-150 km share of ground trips at Heathrow, Pudong and Incheon, and Hong Kong's ground trips, against published figures. notes/T-3502.md, notes/T-3485.md
  - Goal: Each is near its published share, or a task says what is off.
- T-4242 [P2] {L:timetables} {waits:Anita's word} Weekend riders follow weekend trains
  - Context: On hold: you, 12-22: "lets hold off on building weekend, willt hink about it later". Design ready (notes/T-4242-design.md). A player, 11-24: a short-turn copy with 0 weekday trains at midday and 2 on weekends runs, but almost nobody rides it. Weekend riders are scaled from the weekday solve (T-2335). You, 11-24: "p2 at least, its quite visible for some people."
  - Goal: A design for weekend riders that follow the weekend's own trains, with its cost in calculating time; to you before building.
  - Other: also from T-3346: weekend rows with their own hours, weekend-only lines and the board's weekday/weekend tabs (half built, notes/T-3346.md and artifacts/trainworld/tt2-unported-2026-11-19.patch), reusing GabrielMoraez's PR 13, credited
- T-3572 [P4] {L:accounts-server} Money and costs much higher on another device
  - Context: Player report (Japanese, via your pad 2026-11-17): "別の端末で自分のアカウントにログインした際に資金がとても多くなり、建設費もとても高くなってしまうバグが発生しています。" (signing in on another device, their money became very large and building costs very high). Reach guess: players who switch devices; a currency shown differently per device. You, 2026-11-17: "we can store currency in save i guess yeah. but like p4 can do whenever".
  - Goal: The chosen currency is stored in each save, so every device shows a game in the currency it was saved in; old saves keep the device's choice (about 1-1.5 h).

## Interface
- T-3744 [P3] {L:fares} Fare per stop made
  - Context: Anita signed off 12-01 on design in notes/T-3744.md (signed Fare per stop, step ~0.01, default 0, intermediate stops across modes/zones, base floor before transfers, under Transfer fare); held post-0.5.
  - Goal: Build signed Fare per stop in the advanced fares panel per notes/T-3744.md.
  - Other: notes/T-3739.md (section 2); research/fares-zones-2026-11-18.md; notes/T-3744.md
- T-3729 [P4] {L:steam} Steam store page
  - Context: 2026-11-19: Steamworks account made, fee paid, tax form in (Valve's checks take up to about 45 days); you're taking screenshots into artifacts/trainworld/steam/screenshots, then agents make the store images. You, 2026-11-18: a free downloadable version on Steam, no paid DLC, a Ko-fi link if allowed; disclose AI code and translations. Valve bans description links. No standalone build yet.
  - Goal: A live Coming soon page, then the downloadable build at least 2 weeks later.
  - Other: research/steam-page.md
- T-3988 [P3] {L:steam} {after:v0.6} Downloadable build on itch.io, $5 suggested
  - Context: Her 12-15: Steam is unresponsive; itch.io after the 0.6 modes. You, 11-21: the standalone downloadable game with "a suggested donation of 5 dollars (but you can set it to 0)"; itch as the store ("$0 or donate", $5 suggested), and the anita.garden page linking to it. Steam stays free; no in-game donation link in the Steam build unless Valve's rules allow it.
  - Goal: An itch.io page with the downloadable build at $0 or donate ($5 suggested), linked from anita.garden.
  - Other: 11-25: no approval to wait for; her itch account exists (shonei); a first paid page may wait a few days for itch's Search and Browse review.
- T-3853 [P3] {L:steam} Offline version with chosen cities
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
- T-3514 [P3] {L:trams} The rest of trams stage 3
  - Context: Stage 1 pipeline and realsave tram track support landed with 1503+1774 Rust tests and 3/3 pipeline tests, remaining: rebuild and ship real-network tram saves. Anita 12-24 dropped the junction helper and automatic stop spacing.
  - Goal: Real network saves build tram lines as tram track
  - Other: notes/T-2921.md (stage 3), notes/T-3069.md
- T-3070 [P3] {L:demand-ideas} Trips between two destinations
  - Context: Your 2026-11-10: "do we have a framework for destination -> destination trips?" Airports already do this; everyday trips are home-based only. A demand change, design first.
  - Goal: A design for destination to destination trips, for you to approve.
  - Other: Notes: none yet
- T-3854 [P3] {L:demand-ideas} Only-intercity game mode
  - Context: Your TODO.md, 11-20: "add a "only intercity" mode where each city kinda already has feeder?" Design for you first, since it changes what the game is.
- T-3855 [P3] {L:demand-ideas} Better errand modelling
  - Context: Your TODO.md, 11-20: "better errand modelling, rather than assigning people to an errands nearby?" Design for you first, since it changes a demand rule.
- T-3857 [P4] {L:demand-ideas} Sandbox demand scaling control
  - Context: Your TODO.md, 11-20, from player suggestions: "sandbox demand scaling, sandbox border damping controls". Border multipliers are already set in a sandbox's country view (T-4617, 11-28); overall demand scaling is what's left. Design for you first.
- T-6818 [P3] {L:demand-ideas} Far trips taken from real flights, spread over catchments
  - Context: Her 12-17: in the range where people mostly fly, use FR24 air pairs directly (Lahore-Riyadh and the like), spread over nearby zones with no airport. Tourist pull should be added visitors, never scaled by the town's people; real air arrivals would carry it. Thinking stage: a plan first, with T-6730.
  - Goal: Far trips between real places match what actually flies between them, resorts included.
  - Other: notes/T-6730.md (her 12-17 words)
- T-7965 [P3] {L:demand-ideas} Nearby trips between islands count the sea
  - Context: Trips between nearby islands come out about 4 times real: Honolulu to Hawaii County 45.8 thousand a day against about 12.4 by air, Honolulu to Kauai 15.5 against 3.8 (live already 33.5 and 11.4). The nearby rule doesn't know there is sea between. Only Hawaii was looked at (domestic session, 12-26).
  - Goal: First a count of how many island pairs are this far off, then trips across water near the real counts
  - Other: notes/T-7600-list.md (its end); docs/demand-worldwide.md 'Islands no road reaches' (T-2214). Not before 0.6; after the switch's rows are settled.
- T-7967 [P3] {L:demand-ideas} Panels show the average day riders really make
  - Context: Trips between places and city totals in the panels multiply the weekday by a flat 1.167, while riders on lines follow each pair's touristy weekends (Market::day_weight, lean_loads). On the ten long city pairs the panel is 7-12% under. Left on purpose in T-5958 as 'a few %'.
  - Goal: A panel's trips between two places match what riders make, with its rail share still right
  - Other: notes/T-7600-pairs.md (end). Not small: totals and rail riders both need a per-pair sum. Not for 0.6.
- T-7968 [P3] {L:demand-ideas} longtrip_fit.py takes touristiness by zone
  - Context: The script gives a whole city one touristiness, but visits sit in a few zones (Beijing 0.74 as a place, 0.24 over its people), so its average days come out 3-12% too high on eight of ten pairs. Its limits were set with the old factor.
  - Goal: The script's average day matches the game's riders, and its limits are set again on that
  - Other: notes/T-7600-pairs.md (end). Tooling only, no trips change.
- T-8075 [P3] {L:demand-ideas} Fit walking to surveys and add bikes as a mode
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
- T-7883 [P2] {L:other-modes} Cable cars, stages 2 to 6
  - Context: Stages 1 to 4 of 6 are in: the simulation, the towers, the drawing, and the button with its words and prices. Left: riders' trips (stage 5, T-8151), the wiki (stage 6, T-8152) and the words for cabins (T-8117). The changelog item comes with all new modes together; seven message keys wait for the release's translation pass.
  - Goal: Players can build a cable car line that runs at the designed times and survives a save. All six stages must land before it closes.
  - Other: Plan: notes/T-7883-draw-plan.md (stage 1's: T-7883-plan.md). Design: notes/T-7883-track-design.md
- T-8117 [P2] {L:other-modes} A cable car line's texts say cabins
  - Context: Texts about a cable car line say trains where it has cabins. 122 texts choose between four vehicle nouns in 16 languages, and most use boat for whatever is left over, so a fifth noun can't just be added. Needed before 0.6 is published; after the cable button (stage 4).
  - Goal: Every text about a cable car line says cabins, and every other kind keeps its word, in all languages
- T-8123 [P3] {L:other-modes} {waits:T-8117 on master, same language files} Exact schedules say trams on tram lines
  - Context: The Exact schedules panel, its train table and Use exact stops say train on tram lines too, while the rest of a tram line's texts say tram. Found planning T-8117.
  - Goal: A tram line's exact schedule says trams, in every language
- T-8137 [P2] {L:other-modes} Monorail cars hold 130 riders
  - Context: New modes' plan has 130 riders a car, 195 at crush; the game still gives a metro's 160 / 240, which the Modes window showed (12-28). One figure in params.rs, notes/T-8137-plan.md {after:T-8002}.
  - Goal: A monorail car holds 130 riders, 195 at crush, everywhere the game shows or uses it, before 0.6
- T-8181 [P2] {L:other-modes} {waits:T-7911 part 1, T-8175 and T-8182 on master, same files} A cable runs straight between its towers and stations
  - Context: Anita, 12-28: 'i see the line bends a little befoe and after the like main towers. i'd prefer if they were perfectly straight until they reached a waypoint or station, as thatshow cables work. still rounded caps ofc.' Cable cars aren't published before this.
  - Goal: A cable has a corner at each tower or station and no curve, where it is laid and where it is drawn
- T-8182 [P2] {L:other-modes} Trains cost 50 cents more per car-km to run
  - Context: Anita, 12-28, on raising running costs: 'ok we can try 50 cent per car km iguess.' Every train type but maglev: Train 2 to 2.50, Metro 2.50 to 3, High speed 3 to 3.50. About 4 to 9% off profit in six games. Shares params.rs with T-8181 and T-8137. Plan: notes/T-7581-running-costs.md
  - Goal: Every train type but maglev costs 0.50 dollars more per car-km, everywhere the game shows or uses it
- T-8198 [P3] {L:other-modes} {waits:T-8117, T-8055, T-8129 and T-8179 part 1 on master, same files} Shift click makes a bus stop serve one direction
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
- T-8212 [P2] {L:other-modes} {waits:T-8117 on master, same files; then one builder} Cable car fixes from Anita's first lines
  - Context: Anita built her first cable cars 12-28. A new line's default headways are kept per mode for only some modes, so her cable car default went onto a new train line. Also the cabin's load gauge, uneven riders, no hills row, first ring at 500 m, raspberry color. notes/T-8212-plan.md.
  - Goal: Every mode has its own default headways, and cable cars look the way she asked
- T-8213 [P3] {L:other-modes} {waits:T-8181 on master, same drawing code} Cable cars go round at the end station
  - Context: Anita 12-28, after building her first cable cars: a rounded station, and the wire goes round in a half circle past the station's middle with the cabins on it. Drawing only. notes/T-8213-plan.md.
  - Goal: At an end station the wire and the cabins go round a half circle
- T-8214 [P3] {L:other-modes} {waits:T-8212 on master} A cable car counts as crowded only when full
  - Context: The simulation rates a cabin at 6.7 of 10 riders, so the crowding dots, the Traffic view and Average load call a cable crowded from 7 a cabin, though everyone in a cabin sits. One figure in params.rs; a very busy cable's trips move a little. Also the trip crowding tooltip, left from T-8117: "Once a train is 70% full..." shows for a ride by cable only (tripInspector.crowdingTip, trip.ts:523, TripInspector.tsx:201). From New modes, 12-28.
  - Goal: Crowding dots, Traffic view and Average load on a cable agree with its cabins' gauge, and the crowding tooltip says what is true for a cable car
- T-8219 [P2] {L:other-modes} {waits:T-7748, T-8201, T-8129 and T-8055 on master, same files} A second cable shares an existing cable car station
  - Context: Anita ran into it on her first cable (12-28). A click on a middle cable station joins the old cable and is refused with 'A cable can't branch.' Hers on levels: 'they'd have to be at different levels, stations at a point. since they can't intersect.' App only; three things to check first are in the plan.
  - Goal: A new cable can start or end at a station that has one, at the same point on the nearest free level, with its own station and line
- T-2241 [P4] {L:passing-tracks} Three-speed lines with passing tracks
  - Context: Overtake plans are pairwise, so a local's waits for several faster lines are added up.
  - Goal: Measured on a three-line test, then changed only if it matters.
  - Other: notes/T-2228.md section 8
- T-7193 [P2] {L:passing-tracks} {waits:Anita's word} Where both stop, the slower line takes the passing track
  - Context: On hold (her 12-19 ~21:00: "okay we can hodl the assing track thing i guess", after her doubt "it seems hard"): no plan; look again after T-7185 lands, if players still report expresses stuck where both stop. Her 12-19 yes (a-2026-12-19-63): at a passing station where the express and the local both stop, the slower line takes the passing track and the express keeps the through platform, so it can pass. From notes/passing-tracks-sweep-2026-12-19.md and T-7119's plan 'Not asked for'.
  - Goal: Where both lines stop at a passing station, the slower one stands on the passing track and the express passes it.
- T-7718 [P3] {L:passing-tracks} Slow train waits aside at a 4-track stop
  - Context: A player's pictures show both lines on the outer tracks at a 4-track stop, so the express waits behind the slow train on the main track. T-7193 covers only two lines that both stop. Needs a repro.
  - Goal: The slow train waits on the side track and the express passes on the main one
  - Other: Report 1798127386, notes/player-bugs-2026-12-24.md
Anita's playtest of buses and the round, 2026-10-26 (evening). "buses are cool!"
Anita's answers on T-1411 and T-1412's ideas, 2026-10-26 (afternoon). Not wanted: riders before you pay ("people can just build it and find out"), growth near good stations (confusing), flights or freight you run.
Anita's TODO.md short term, filed 2026-10-27 (morning). Her priorities: memory per zone and worker high; rest of the world after the finer demand calibration.
Anita's TODO.md short term, filed 2026-10-28 (afternoon).
Anita's TODO.md short term, filed 2026-10-27 (night).
- T-1444 [P4] {L:real-networks} Real network as a rival game mode
  - Context: Design doc in notes/T-1444.md. Your 12-01 call: defer to P4 (long-term feature, like freight and player-built airports).
Anita's playtest of buses along roads, 2026-10-26 (night), Shenzhen, Bus 13.
Anita's TODO.md "short term", filed 2026-10-26 (afternoon).
- T-3413 [P3] {L:community} Save lineage, original author and copies
  - Context: Stage 1 client save lineage, header, snapshot stripping, and tooltips landed after Opus re-review. Stage 2 shonei-server lineage columns wait on T-4332.
  - Goal: Track save lineage discreetly in tooltips so a save traces back to its original.
- T-3850 [P3] {L:community} {waits:built; the switch waits for the release and Anita's yes} Friend requests and messages
  - Context: The game side and the server part are in, and stay hidden until the server switches friends on. Left: the server switch at release (Anita's yes), the translations, and private messages later.
- T-5138 [P3] {L:community} {after:T-3850} Shared-edit saves with friends
  - Context: Your 12-01 call alongside friends: non-live shared edit access where owner stays main owner, concurrent edits are rejected or owner wins with a kick prompt, and non-owners are warned.
  - Goal: Owner shares edit access to a save with friends under an owner-wins lock.
- T-5520 [P3] {L:community} Investigate repeated network too big to share errors
  - Context: Traced 6 share refusals (1 MiB drawing / 4 MiB save / 2M path caps) and options A-E in notes/T-5520.md; waits on Anita (a-2026-12-06-8).
  - Goal: Check current share size limit vs typical large player saves and identify cause/options without breaking server limits.
- T-3418 [P3] {L:map-look} Isochrone map mode
  - Context: Your TODO 2026-11-15: a map mode showing travel time from a point to everywhere. Your pad, 11-25 (a player): also time to reach any stop, in tiers (train; train and tram; train, tram and bus), getting there by any other mode, walking or car.
  - Goal: A map mode colouring everywhere by travel time from a picked point over your network, or to the nearest stop by mode tier; design to you first.
- T-5266 [P3] {L:map-look} Add expensive late-game cosmetic passenger emoji upgrades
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

## Track and trains
- T-4853 [P3] {L:real-networks} Lines under construction and abandoned stations in the real network
  - Context: Pipeline extraction (real_extra.py, realgraph.py) and app layers, snap, and extra stations landed. Remaining: rebuild and upload extra tiles and realgraph for Japan and existing regions, update settingsTab.realAllTip, add changelog.
  - Goal: Lines under construction and abandoned stations shown in All, and track snaps to them.
  - Other: research/track-requests-2026-11-29.md row 50
- T-7690 [P3] {L:fares} {waits:world data's word that its night run of 12-28 is synced and the 1.2 is frozen} No country counts as poorer than 0.02 of the US
  - Context: You, 12-24: "we should probably floor income (used in all purposes) to liek 0.02". Nine countries in the game are under it at market rates, Nigeria, Pakistan and Afghanistan among them. It raises their default fares; no trip counts change.
  - Goal: Every use of national income has the same floor, and the nine countries' fares, costs and rail share look sensible
  - Other: notes/T-7690.md
- T-4248 [P3] {L:track-drawing} Track across the 180th meridian
  - Context: Stage 1 built and landed switched off (sim geometry across 180). Stages 2-5 were paused 11-29; Anita 12-28: "also maybe something we could work on". Two players asked (an Aleutian line, ferries US to Japan). Read again 12-28: 21-33 builder hours in five landings, ferries and buses 6-9 more (notes/T-4248-scope-2026-12-28.md). Also the refusal within 5 degrees of a pole.
  - Goal: Track that crosses 180 and works like any other: sim drawing tools, then the app's lookups, map copies, picking and schematic (notes/T-4248.md).
  - Other: notes/T-4248.md
- T-6450 [P3] {L:track-drawing} Type platform count and track count when placing
  - Context: Her 12-13 request: 'we should be able to type platform count when placing stations, and track count when placing track. nwe feature request. not that important.'
  - Goal: Placing a station or track, the player can type its platform or track count
- T-7619 [P4] {L:track-drawing} Changing a station re-lays its joining track smoothly
  - Context: Set aside by Anita on 12-24. Widening or narrowing a station slides the track joining it sideways, which can leave a bend at about 1 station in 140. A smooth curve costs about 120 lines and could refuse deleting a station. Come back when the slide can go from loading too.
  - Goal: After any station edit the joining track is one smooth curve, with no sideways slide left in the code
  - Other: notes/T-7619-plan.md
- T-8189 [P3] {L:track-drawing} Lead-ins reach the radius they are asked for
  - Context: Drawing with corners or moving a piece's end, the first curve off a track is sized for the wrong turn and comes out about 6% too tight; at the smallest radius it is refused. Crossovers use the same sizing. From T-8144's review.
  - Goal: The first curve off a track has the design speed's radius, and the tightest one offered is accepted.
- T-3523 [P3] {L:open-source} {after:v0.6} Make the public repo the real one
  - Context: Anita 12-04: do after v0.5 and post-0.5/beta bug fixing. Keep on disk at maps\trainworld as its own repo with nested trainworld\private\ (private GitHub repo backup), continue existing public repo history, rename public main -> master. Opus estimate: ~19-30 h (3-5 days, medium risk).
  - Goal: The public repo is where trainworld is developed; pull requests merge there directly, and nothing private lands in it.
  - Other: notes/T-3523-plan.md; notes/T-2913.md
- T-3377 [P3] {L:open-source} Mod support beyond forks
  - Context: Level 1 (data open to any site) is done. Levels 2-4 are data-file mods, a JavaScript mod API, then city packs.
  - Goal: A design for you first: a small stable mod API, a modding how-to with example mods, loading a mod from a file or link; a loaded mod marks the save.
  - Other: Reference (you, 2026-11-18): peanutmow (Alice) runs an unofficial wiki, trainsworld.org, and hosts her mod there; look at how that mod is set up when designing this. The mark's entry point exists: `trainsworld.markModded("<name>")` (notes/T-3707.md); a page on another site such as trainsworld.org already marks its games.
- T-3836 [P3] {L:real-networks} Real network names in the player's language
  - Context: In-game feedback 11-20 (1795147183-e2778951, Japanese): on a real network, station and line names should follow the game's language. OSM often has name:ja and name:en. A design call for you: which languages, and what when a name has none. Reach: players on real networks in another language.
- T-3453 [P3] {L:schematic-layout} {after:v0.6} Finer schematic grid near dense cities
  - Context: Option B of T-3448, queued by you 2026-11-16 for later: make the sheet's grid finer wherever stations are dense, whatever the map's size; would also help cities squished too much. A redesign of the sheet's land and water grid, a day or more.
  - Goal: In a big rail-joined game (one region over 600 km, like your North America save), each city is drawn at the detail it gets alone, not squashed.
  - Other: notes/T-3448.md
- T-5456 [P4] {L:track-simplify} Line variants for branches and short trips
  - Context: Her 12-14 wish; 12-25: 'line variants is like a p4 some day thing to think about again'. Its 0.5 half, end loops both ways and terminals with several platforms, came without variants. Design and her words: notes/T-5456.md.
  - Goal: Branches and short trips of one line show and run as one line
- T-7748 [P3] {L:track-simplify} Bus stop hover asks the sim, like train stops
  - Context: The app (map/busStopPick.ts) and the sim (track/bus.rs, hand_stops) each decide where a bus stop may go; T-7208 and T-7215 came from that. The app measures the 50 m gap straight, the sim along the road, so on a route that doubles back the hover can refuse a stop the click would take. Look at what T-7866 leaves first.
  - Goal: The hover is the click's dry run and the app's own copy of the rule is gone
  - Other: notes/T-7746-drawing.md family 4
- T-8055 [P3] {L:track-simplify} {waits:its last review and the save checks (claude/t-8055)} A loop's first stop is stored once
  - Context: {after:T-8050} Landing C3 of notes/T-8050-plan.md, section 16, after C2: its first step (20 min) may close it as not worth doing. Opus.
  - Goal: Built, or closed with the reason
- T-8065 [P3] {L:track-simplify} {waits:T-8055 on master, which moves the same route code} A line's way back keeps no second stop list
  - Context: {after:T-8055} {after:T-7783} Plans checked 12-28. Landing 1: notes/T-8065-plan.md, 75 min, Neon; the builder prints the 28 refusals first, and the track lead sees them unless all are a loop's second lap. Landing 2: notes/T-8065-plan-L2.md, 110 min, checked again after landing 1. Held saves at both. The loop part is T-8165.
  - Goal: Code that means one way reads that way's own stops, and none are stored twice
- T-8129 [P3] {L:track-simplify} {waits:T-8211 on the same branch, claude/t-8129} Any number of waypoints between two stops
  - Context: {after:T-7805} Landing B of notes/T-8106-plan.md (section 5; accepted by the track lead): the limit of four, its slot and line issue, and the text "There can be at most 4 waypoints between two stops." go. 25 min. The report gives a click's work at 4 and at 8 waypoints.
  - Goal: A fifth waypoint between two stops goes in like any other
- T-8147 [P3] {L:track-simplify} {waits:T-8055 and T-7783 part A on master, same files} A stop added after a station goes right after it
  - Context: Question 2 of notes/T-7783-plan.md: rule D4 says a new stop goes right after the chosen row, but with a waypoint in that gap it may land behind the waypoint. For stops only; after T-7783 landing A.
  - Goal: The row's + always adds the stop next to its row, waypoint or not
- T-8169 [P2] {L:track-simplify} {waits:T-7911's landing 4 on master} Show and pick each line's platforms without a switch
  - Context: Anita asked for it 12-28 with the Terminals change. Picking hides behind the Pick platforms button, and other lines' platforms show only with Exact stops. Design: notes/platforms-per-line-design.md, her yes 12-28 ('i love it').
  - Goal: In Edit stops each stop shows its platforms and the lines on them, and a click picks one
- T-8209 [P2] {L:track-simplify} {after:T-8169} A stop or waypoint goes exactly where it was clicked
  - Context: Anita 12-28: 'there should be no exceptions to like exact mode clicking a waypoint or stop, it should go exactly where u click.' Three clicks break it: Add a stop after beside the circles, the same on a circle without Exact stops, and a waypoint on a platform circle. notes/T-8209-plan.md, checked; R25's wording has her yes.
  - Goal: With Exact stops on, a click lands on the platform or track clicked, or is refused with its reason
- T-8211 [P2] {L:track-simplify} {waits:cloud builder A, building on claude/t-8129} Waypoints on one piece keep the order trains pass them
  - Context: Two waypoints on one piece, clicked in the order trains pass them, are stored the other way round. The line runs, but after that piece is cut between them the next waypoint there breaks it. On master too; T-8129 makes it easier to meet: same update. notes/T-8129.md.
  - Goal: Two clicked in either order are stored alike, and the line still runs after the track is cut and another is added
- T-8216 [P3] {L:track-simplify} {waits:T-8055 and T-7783 part A on master, same files} A circle's platform list has only where trains stop
  - Context: A circle's first stop lists the platform a starting train would leave from as well. With four tracks that hides the real one: another line's automatic platforms count the empty one as used and share a platform while one stands empty. Master too. Opus, artifacts/trainworld/review/t8055-cloud2-opus.md finding 1.
  - Goal: The list, the Edit stops hint and automatic platforms count only platforms trains stop at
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
- T-7125 [P3] {L:track-rework} Switchback stops with trains leaving the same way
  - Context: 1 report with pictures, 12-15: at a Hakone-style switchback station one train never leaves, then vanishes. Reach: few. Get the save from the player if possible.
  - Goal: At a switchback station every train leaves the way it came in and none vanishes.
- T-7549 [P2] {L:track-rework} {goal:S1} Every line runs on the premade real networks
  - Context: Landing 1 is in (12-28). Eight cities built again: 779 of 783 lines run. Five ship (T-8128); Osaka's Kinosaki and L, Moscow 43 and Hong Kong Tramways are still left out, two causes, planned in T-8132 (its landing 2 is part of that). Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: All 1,838 lines on the 41 real networks run at start and on rebuild; Hong Kong 751, 751P and 761P go straight around Hang Mei Tsuen and Tin Shui Wai
  - Other: Found by T-6338; logs scratch/t6338/resave-all-1.log and -2.log; Berlin 43, 131 and 132 run with one track both ways near the end, the builder can do that itself (ends in notes/T-7497-plan.md). Hong Kong 751, 751P and 761P (from T-7682): for two of the three the track joins facing the wrong way, not a missing join (notes/T-7558-trace.md section 7)
- T-7783 [P2] {L:track-rework} {waits:review of part A, then T-8055 and T-8129 on master; part B after T-8220} One message adds, drops or moves a stop or waypoint
  - Context: The app sends different messages to the sim for the same act on a stop and on a waypoint, so undo, refusals and previews are handled twice. Last step of making them one thing. The stop removal guard, kept once in the line panel and once in the group view, folds in here too: a quick second click is queued in both (notes/T-8031-plan.md).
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
- T-8179 [P2] {L:track-rework} {waits:part 2 of T-7911 on master (polylines.rs); then its first part, Opus, tree t8179b} Blueprint track pushed by a planned station shows once (taking, 2026-12-28, agent t8179b)
  - Context: Anita saw 4 planned tracks where she drew 2 (12-28): a planned station pushes planned track, and the map draws the old place too. Construct lays it right. One rule for track, lines and station boxes, two landings, Opus, about 4 hours; the first isn't published without the second. Plan: notes/T-8179-plan2.md
  - Goal: Blueprint track is drawn only where Construct will lay it; built track shows both its place now and its new one
  - Other: notes/T-8179-plan.md
- T-8183 [P3] {L:track-rework} {goal:T8} {waits:T-8179; then the track lead's plan} Planned moves of track draw lines and stations there too
  - Context: Drag built track without constructing: planned track joined to it is drawn at its new place, but a planned line over it stays at the old one (T-8179's review, read, not run). T-8179 gives planned stations one rule; moves still have their own way of drawing. Anita, 12-28: 'make this right the neat way'.
  - Goal: Whatever waits for Construct, moves included, is drawn from one layout by one rule
  - Other: notes/T-8179-plan2.md; track lead plans it after T-8179
- T-8190 [P2] {L:track-rework} Exceptions to track refusals allow only their own case
  - Context: T-7617's exception for a junction's own crossing skipped the height check too, so track under a level apart went live. Look at every place that skips a track check whole. Anita 12-28: never stop refusing by overriding all refusals.
  - Goal: Each exception names the one case it allows; everything else is still refused.
- T-8192 [P2] {L:track-rework} {waits:cloud builder A, branch claude/t-8192} Ramps are laid clear of crossings wherever there is room
  - Context: T-8186 slides the ramps of drawn track off a crossing. Changing a built piece's level, longer ramps for a faster type, moving an end to another level and bridges over water still place ramps without looking, so they are refused beside a junction even with room.
  - Goal: They use T-8186's function. Lands before the update that carries T-8186 goes out.
- T-8201 [P2] {L:track-rework} A line with an end loop shows its real headway
  - Context: Anita 12-28: 'making the headway halved'. Run both ways, half the trains go around each way and share the rest of the line, evenly spaced; the panel shows the gap between trains going the same way around, twice the wait there. Riders already get the real wait.
  - Goal: The headway shown and typed is the one on the shared part of the line; trains and riders do not change.
- T-8202 [P2] {L:track-rework} {waits:T-8201 and T-7911's change to the stop list; the track lead plans it then, from section T-8202 of notes/T-8200-plan.md} Exact stops look like the normal stop list
  - Context: Anita 12-28, players on Discord ask for it: with Exact stops on, the list is a plain numbered strip, each station once per direction, without times, other lines' bullets or loops. After the two loop tasks: same rows.
  - Goal: One stop list for every line; Exact stops adds only the stop numbers and the editing of each direction.
- T-8208 [P2] {L:track-rework} {waits:cloud builder A builds it (claude/t-8208), then review and one game run here} Track whose ramp starts at a station can be deleted
  - Context: At Tong Mi the delete tool refuses the red piece with 'Can't place a junction on a ramp.': removal keeps 4 m of track past the platform, and that cut lands on the ramp. Anita has to redraw this piece after T-8186, so it matters in the same update. Found in T-8186's game run; not tried on the released version.
  - Goal: A piece whose ramp starts right at a platform can be deleted like any other
- T-8218 [P3] {L:track-rework} Overlay shows the built neighbour's new curve
  - Context: A station planned near a built one: Construct lays the built station's curve again too (edit_neighbours, world/ops.rs), but the overlay solves only the planned group, so it draws the track curving in and out between them and Construct lays it straight. Master too. From T-8179 landing 1, notes/T-8179.md.
  - Goal: Built track near a planned station shows the place Construct will give it
- T-8220 [P2] {L:track-rework} {waits:cloud builder B, branch claude/t-8220} A one-way ring with a waypoint survives losing a stop
  - Context: A one-way simple ring of 4 stations with a waypoint: taking one station off leaves the same list of stops working from the line panel and broken from the map. From T-7783's comparison (notes/T-7783-plan.md section 6). Has to be right before T-7783 part B. Read by cloud builder B.
  - Goal: Taking a stop off a ring gives a working line where one exists, the same from the panel, the map and the group view
- T-8221 [P2] {L:track-rework} {waits:T-8192 on master, whose search it uses} Automatic flyovers go toward the level the branch ends on
  - Context: Anita 12-28: a branch from 0 to -1 flies over (0, +1, -1); it should fly under and stay there. One going to +1 shouldn't go up, down and up again. Cause (flyover.rs, read only): ramp_leg never looks at the end level; lay_flyover only joins the legs on the main's level. Her words and an idea: notes/T-8221.md. After T-8192.
  - Goal: A crossing leg ramps once, toward the level the drawn route ends on, and stays there where it fits
- T-7791 [P3] {L:timetables} Timetables let trains pass each other on single track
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
- T-8141 [P2] {L:real-networks} A real network's end track keeps its bends
  - Context: A traced end track over 6 m off the real line is refused and the real points kept; San Francisco's L runs. Left: Milan's line 3 can't turn back, since its end bends at 13.5 m and the game's minimum is 15 m; the 40 city build shows what else is left. notes/T-8141.md
  - Goal: San Francisco's L and Milan's 3 run, with end track as long as the real one
- T-8191 [P3] {L:real-networks} A line end without room to turn moves farther out
  - Context: Building the 40 cities: Boston's Green-E at Heath Street needs 5 m more, Bucharest 23 at Faur Poarta 4 and one Milan 14 pattern 30 m more, so those lines are left out. An end refused for lack of room could move farther out in the build's second pass. notes/T-8073-build40.md.
  - Goal: Boston and Bucharest run all their lines, and no other city's ends move
- T-8193 [P2] {L:real-networks} Real networks' stations have their own right names
  - Context: Looking at 8 of 40 cities: Melbourne's Flinders Street station is called Stop 11: Collins Street, since tram stops near a station give it their name; Parliament, Caulfield and State Library too. Unnamed stops: Melbourne 15, Washington 8, Hamburg 3, Budapest and Rome 2, Stockholm's Arlanda, Kyiv, Mumbai, Rio, Riyadh 1. notes/T-8073-look40.md.
  - Goal: No station in a built network is blank or carries a tram stop's name where trains stop
- T-8194 [P2] {L:real-networks} {waits:T-8193, then the city rebuild after tonight's world run} Real networks' lines call at stops in the real order
  - Context: Melbourne's Bendigo line has its stops out of order in the extract: trains zigzag between Macedon, Kyneton and Woodend, one leg cuts across country, and the line never joins the city. Kolkata lines 4 and 11 may have it too; Boston CR-Franklin and Milan RE2 flag, perhaps rightly. Picture: scratch/cities40look/mel_bendigo.png.
  - Goal: Every built line passes its stops in the order real trains do, checked by a count over all cities
- T-8195 [P3] {L:real-networks} Montreal's commuter trains reach Lucien-L'Allier again
  - Context: Built from an extract of a 2024 closure: exo1, exo2 and exo4 end at Vendome. Service downtown came back in December 2024. A newer extract, or the city stays out until then. No script finds such stale closures; look at each city's main terminus once.
  - Goal: Montreal's three lines end downtown
- T-8215 [P3] {L:real-networks} {waits:T-8193's city rebuild; then world data counts} Real networks built by country, players pick the zones
  - Context: Anita 12-28 wonders about building whole countries at a time toward a whole world network, players choosing which zones to include; today each of 42 cities is its own start. First step, world data: count lines, stations and lines left out for Taiwan, then Japan. No building before she has seen the counts.
  - Goal: Counts and a short design for her: one network per country, cut to the zones a player picks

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
- T-7697 [P3] {L:cleanup} The reference docs are a third shorter, easier to search (taking, 2026-12-28, agent t7697m)
  - Context: In: demand-worldwide (step 1), demand-runtime (step 2), ui-panels with the new ui-windows (step 3), ui-inspectors (T-8063), architecture. Left from notes/T-7697-plan.md: row C (the country sections and Tier 0, into a pipeline doc), ui-map, ui-building and code-map, last track-and-service, which splits into seven files.
  - Goal: An agent finds the rules for its part of the game in one short file
  - Other: Cut plans in notes/docs-review/*.md. After T-7696
- T-7992 [P3] {L:code-health} Take the two unused times out of the line setters
  - Context: Since T-7928 a line's stop and turning times come from its type. set_line_with_trains, set_bus_line and set_ferry_line still take both, read by tests alone, in about 100 test files. A scripted sweep, no player effect; do it when few trees hold sim tests.
  - Goal: The setters take no times, and tests that need odd ones say so in one place.
- T-7306 [P2] {L:checks} {waits:the laptop being free and a release build} First speed comparison on the laptop
  - Context: compare has not run with --on laptop yet, nor its core hold around each timed opening.
  - Goal: A release gets a verdict from the laptop too
- T-7377 [P2] {L:checks} Paused world runs start again when the landing ends
  - Context: Landing B of notes/T-7366-plan.md. A world run paused for a landing waits for somebody to write 'landed'. Tie the pause to the landing's process, so the job is ready again when it finishes, fails or dies. Starts after T-7324's verdict on 12-24, since both edit the same code. Astra, about 75 min, and an Opus review.
  - Goal: Nobody has to remember to restart a world run after a landing
  - Other: Plan: notes/T-7366-plan.md, landing B
- T-7524 [P3] {L:checks} {goal:T7} {waits:the read-only trial in notes/T-7524-plan.md step 1; then the track lead} Drawn crossovers that are not real track are counted
  - Context: Counted 12-28: 9 of 41 held saves, all old, draw a grey diagonal from single track onto double track that carries on: 343 at 125 places, most in one save. About half carry a line's route, so they can't simply go. Table: artifacts/trainworld/scratch/t7524/T-7524.md. The check lands once those saves open clean.
  - Goal: The check counts them where single track meets a double too, and each one found is real track or gone
  - Other: leads_at in ends.rs, diagonalLeads in checks/held-saves.mjs
- T-7903 [P2] {L:checks} Agents play the game with fewer hand-written probes
  - Context: {waits:2027-01-03, a week after landing 4} Landings 1 to 4 are on master (4 as T-8015, 288fb451d). On 2027-01-03 count again with the script notes/T-8015-plan.md names, then judge whether landing 5 (settled includes the lines' lanes) is still worth it.
  - Goal: A later week's count shows fewer failed calls and less hand-written page code
- T-8046 [P3] {L:checks} The figure comparison uses the save's own fares
  - Context: Second landing of T-8043 (notes/T-8043-plan.md): demand_mem charges 1.50 plus 0.10 a km for all, the game goes by country, city, line and zone. It touches game code, so it lands apart. Opus, about 60 min, after T-8043.
  - Goal: The comparison run and the game charge every trip the same fare
- T-8207 [P3] {L:checks} One board test expects seven working agents
  - Context: board/test_running_now.py fails on master since before T-8197: it expects '1 of 7 working', the code says 6. Read which is right. Fold into the next task that touches the board.
  - Goal: The board's tests all pass on master
- T-8222 [P3] {L:checks} Game checks say when they move a click
  - Context: trackPoint in checks/lib/reads.mjs quietly tries up to 30% further along the piece when the asked spot is covered. A T-8129 run clicked 285 m off that way, most likely, and it looked like a game fault. artifacts/trainworld/review/waypoint-285m-astra.md
  - Goal: A check on exact placing fails when its spot is covered; any other moved click is printed with the reason
- T-7936 [P3] {L:landings} Drop the bridge for old copies of cores.py
  - Context: T-7931 left three things for trees that still run the old cores.py: the in-use row, cores.py total, and pins in twpaths.ledgers. perf_compare.mjs also still handles an unfair mark nothing sets now. About 5 minutes, once every tree from before 12-26 17:15 has rebased or gone; cores.py lands by hand.
  - Goal: cores.py has one way of working
  - Other: notes/T-7931-plan.md

## Waits on a rebuild
- T-3270 [P3] {L:airports} Eurostat airport passengers for Europe
  - Context: Eurostat avia_paoa gives passengers by airport per year, a published source beside Wikidata. Her 12-13: fold in players' reports that airports and tourist spots feel too low (1797028617, 1796768698, 1796828130).
  - Other: notes/T-2896.md
- T-5904 [P3] {L:airports} Changi and Fukuoka airport points
  - Context: Discord bug reports (triage 12-09): Changi has a second airport demand point on a runway; Fukuoka's two terminals are placed apart. Data fix. artifacts/trainworld/scratch/triage/triage-2026-12-09.md
  - Goal: Each airport's demand points sit at its real terminals
- T-8110 [P2] {L:airports} {waits:world data's word tonight, 12-28 (its big run)} Dublin and 24 other airports get airport trips
  - Context: The pack builder skips an airport with no passenger count. Counts with sources for Dublin (T-5640's plan, with its 0.95) and nine others are in scratch/orchestrator/t8110; four more wait for Anita's download OK, three have a rough figure, eight none. Left: the rows in airport_passengers.csv, then one airports pass, after the border run.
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
- T-7559 [P2] {L:borders} {goal:D6} {waits:world data's word tonight, 12-28 (its big run)} Commute and everyday border multipliers for each border
  - Context: First step on master, its run is on 12-28 (notes/T-7559-plan.md). Left: China to Hong Kong is 48% over; Donegal moves 28% when Britain is solved alone; a multiplier is the same both ways, real commuting isn't; everyday trips were never fitted; the country view mixes long trips with commutes (Anita, 12-23: a lot of work before showing it).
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
- T-8039 [P3] {L:region-redraws} Indian zones carry their main town's name
  - Context: Found planning T-8027: many Indian zones carry the name of one small block or tehsil that isn't their main town, such as Airayan (1.8 million people), Bibhutpur (2.8 million), Zikzak, and Chamaria, whose biggest town is Barpeta. The names are plain words, so T-8027's rule for official names doesn't touch them. notes/T-8027-names.md, last paragraph.
  - Goal: Each Indian zone shows the name of the town or district people there would say, and no two share one
- T-8162 [P2] {L:region-redraws} {waits:world data's word tonight, 12-28 (its big run)} Fill the empty land in Malaysia and Brunei
  - Context: Anita 12-28: gaps near Brunei and in the center of the peninsula. 1.4M people are in no zone, nearly all because districts under 20 people a km2 are skipped. Studied: six new zones, and Kuching and Bandar Seri Begawan grow a little. Needs her look at the map and her OK for a 256 MB map file. After T-8110.
  - Goal: Malaysia and Brunei have no empty land where people live, and no existing zone loses land.
- T-1258 [P3] {L:jobs-places} Medical sites in China's countryside
  - Context: China's countryside packs hold few OSM medical sites (cnu: one hospital for 2.1M people), so in 528 of 742 packs most zones send every medical outing to a neighbour pack, 63-165 km off in the worst 25.
  - Goal: Most medical trips stay in their own county, from a fallback such as county seats or the capped beds spread.
  - Other: notes/someday.md

### Korea's next rebuild, and Toronto's (tor was only re-solved in T-1239)
Also T-1344's Toronto (T-282, T-357) and Seoul (T-504) items, T-1345's Toronto airport (T-283).

### Russia's build (held)
- T-791 [P3] {L:jobs-places} Moscow's jobs are too even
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
- T-7627 [P3] {L:world-rebuild} 1,342 zones list direct flights to places since redrawn
  - Context: Market packs' air_direct keep a redrawn zone's old place number (Toronto, Mumbai, Berlin), so the game adds 60 min to that air trip. Fix: one market_zones.py --air queue job beside the next solve; and heal_market, which checks only commute_place and everyday_place, checks air_direct too. Found 12-24 checking T-3838.
  - Goal: No zone's direct flights name an unregistered place, and a zone redraw refreshes them itself
Also T-1114's pipeline G (the nocar layer), in Code health.

### Any pack's next rebuild (lands pack by pack)
- T-315 [P3] {L:jobs-places} Tier 0 universities sized by their own enrolment
  - Context: Campuses are matched to universities by name now (895 US sites). Left: official enrolment (IPEDS) for the 228 US rows, as the built US packs do (T-1019), and campuses in France and Germany that have no published count yet.
  - Goal: Students on the right campuses: official counts in the US rows, and per institution in France and Germany.
  - Other: notes/T-315.md

## Someday
Short fields; the full context is in each task's notes file.
- T-6742 [P4] {L:world-rebuild} Fewer long trips from isolated places
  - Context: Her 12-16: someone in Yakutsk with no city nearby 'will probably just not go to other cities very often', yet income alone sets how many trips of 25-300 km people make: Yakutsk's make 2.3 times Russia's average. Long trips by purpose is dropped (Anita 12-27); holidays are a purpose of their own already. notes/T-6742.md, notes/T-6754.md
  - Goal: Isolated places make a believable number of long trips, by a design she agrees with before any fit or build.
  - Other: notes/T-6742.md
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
