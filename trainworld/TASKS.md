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
- T-8111 [P2] {L:world-tooling} {waits:world data's word that its night run of 12-28 is synced or undone} A build waiting for its folder holds no cores
  - Context: agent_cargo.py claims cores before it takes its build folder. T-7795's test waited 35 minutes for its own tree's folder (a figures run was in it) holding 2 of 14 cores, and its progress line didn't say which run it waited for.
  - Goal: Cores are claimed only once the folder is taken, and the waiting line names the run that has it.
- T-3764 [P3] {L:new-countries} {goal:D1} Fill the country gaps, Libya and Senegal, Mauritania, Mali next
  - Context: Nepal and Bhutan are in. Next, after 4 January 2027 (the population tile server is down): Libya, Senegal, the Gambia, Cape Verde, Guinea-Bissau, Guinea, Mauritania, Mali and Sri Lanka (you, 12-24). Then the rest of Africa, Yemen, Papua New Guinea, the Pacific. GRID3 is a source to look at for the African batches and Nigeria, which isn't a priority.
  - Goal: Each batch built and joined, next the Sahel countries, Libya and Sri Lanka.
  - Other: Folds T-2070: the next batch also confirms read-ahead. notes/T-3764.md
- T-3659 [P3] {L:solve-speed} Contributors' speed-up pull requests
  - Context: You, 2026-11-18: "PRs from caelum418 that have to do with speedups that we should look at". Both ported by hand with credit: 24 (layout about twice as fast), and 23's stations-only fares and once-a-zone logs (tree pr23, same figures to the bit, no saving visible on NYC). Its deferred walking times were left out.
  - Goal: Both replies posted after the sync that carries the ports; drafts in notes/T-3659.md.
  - Other: notes/T-3659.md
- T-8155 [P3] {L:solve-speed} A new line gets riders without a second edit
  - Context: Two players: Nanjing lines 5, 6 and 7 stay at 0 riders until a stop is changed (0.5.2.1, 1798443026, trips were still calculating), and a Boston tram line has 0 beside busy ones (Discord 1586597191269482658, share link). Not settled. T-7944 on master may cover the first.
  - Goal: A finished calculation never leaves a running line at 0 without a reason shown

## Demand

- T-4074 [P4] {L:loading} Spain blocks the game during football matches
  - Context: You, 11-23: "ok can leave as p4". From T-4071 (feedback 1795377906): Spanish ISPs block Cloudflare's shared addresses during LaLiga matches by court order. anita.garden and data.anita.garden both sit on them; the account server does not. A fallback would be a data mirror plus a page off Cloudflare, 4-6 h plus an upload at every publish.
  - Other: notes/T-4071.md group 3
- T-7560 [P3] {L:loading} {goal:P2} Map drawing keeps less graphics memory
  - Context: The 237 MB more than 0.4.7.4 is probably not real: the speed tool ran 0.4.7.4 with a blank map. About 485 MB on New York; 270-310 of it is accounted for. Known savings: T-7302's later landings free about 16 of the band record's 44 bytes per segment. First read 0.4.7.4 again with its map drawn (T-7306).
  - Goal: A New York sized game settles within 100 MB of 0.4.7.4, or what keeps the memory is written down
  - Other: notes/speed-0.4.7.4-vs-0.5.0.6.md, notes/T-6192.md
- T-7720 [P3] {L:loading} One worker layout in the code (taking, 2026-12-28, agent t7720)
  - Context: The test switches ?split=0 and ?split=all keep two older worker layouts alive. T-6260 may still compare with them; after it closes nothing needs them. Players see nothing. Left by T-7656.
  - Goal: Both switches and the layouts behind them are gone
  - Other: After T-6260
- T-8085 [P3] {L:loading} {after:T-7302} Keep less of the drawn network in memory
  - Context: On the big save the page's drawn network held 219 MB (12-21) and the clock worker keeps its own copy. T-7302 and the new line drawing already shrink it, so measure both copies again first. Anita asked 12-27 not to lose this.
  - Goal: Both copies are measured after T-7302, and what isn't needed is no longer kept
  - Other: notes/T-7397.md
- T-8127 [P2] {L:loading} The city you look at shows figures while loading
  - Context: Lost on 12-21 with T-7305: while a big save loads, the city in view waits about 190 s for its trips. Second plan (notes/T-8127-plan.md): the load's workers solve every city's morning first and send each city's figures at once: about 20 s after the lines, a pan at once. Astra, 85 min, after its check.
  - Goal: While a save loads, the city on screen gets an estimate within seconds, marked as calculating, and the save isn't ready later
- T-3215 [P3] {L:jobs-places} Canada's planned rows take census jobs
  - Context: The four Canadian metro rows (van mon cag edm) use the tier 0 jobs proxy. Census place of work by tract and home-end commuters would replace it, like England's BRES (T-3213 option B). Needs the Canada rebuild.
  - Goal: Campuses and job centres at their census jobs: UBC about 12,500 (6,360 now), SFU about 10,000 (3,400).
  - Other: UBC goes from 6,360 to about 12,500 jobs, SFU from 3,400 to about 10,000. Needs the Canada rebuild. notes/T-3213.md

## Performance
Ranked in notes/perf-survey.md and notes/T-1156.md (the all-China save) and notes/T-1200.md (slow CPUs).
- T-7229 [P3] {L:edit-speed} {waits:the current track simplifying, then a fresh plan} Automatic turnback crossovers wait as blueprint nodes
  - Context: Set aside 12-22 after three tries: at least seven places misread track that has a planned crossover on it, one of them storing stops in the wrong order. Some can already matter on master for crossovers the player draws. Needs the other design (splitting track while trains keep their places, 4-5 landings), after 0.5.1. The cleanup is T-7471.
  - Goal: A stop click on a busy trunk laying a turnback no longer reworks trains until leaving Edit stops; passing loops and planned track leave trains alone until Construct.
  - Other: notes/T-7229-diagnosis3.md lists the places. Design: notes/T-7229-design2.md, option 2 (Anita 12-27, 'ok yes lets do neat': a planned crossover is a real junction from the start); a fresh plan first, stop if it leaves the code no simpler. Passing loops and planned track too (from T-7244, her yes 12-20: 'if it simplifies / makes things more consistent'). Old code: scratch/treesweep-2026-12-23/t7229
- T-7249 [P3] {L:edit-speed} Held station changes draw their new curve over real track (taking, 2026-12-28, agent t7249)
  - Context: Her 12-20 yes to a-2026-12-20-14 and -15: a built station's change that waits for Construct (platform side, added platform) draws its new curve in blueprint blue, the built track still drawn as is; an unbuilt station on built track marks held platforms 'held until Construct'. Needs a plan after T-6566.
  - Goal: Every change waiting for Construct shows on the map and in the station picture
- T-7695 [P3] {L:edit-speed} Quick numbers for an edit made during a long recalculation
  - Context: Anita 12-24, on deleting the version that no longer runs (T-7656): 'i would liek this sort of feature back in some form later ideally. i think people had it for a bit and liked it when they had it.' It took an Asia edit from an estimated 299 s to 19 s. It needs a new design.
  - Goal: On a big network, an edit made while trips are being calculated shows its own riders within about 20 seconds
  - Other: notes/T-7656-plan.md, T-4220 in ARCHIVE.md. After T-7656
- T-7805 [P2] {L:edit-speed} {after:T-8115} A waypoint on unjoined track gets its answer at once
  - Context: On the big save, pointing a waypoint for line 35 at track joined to nothing (piece 4075) gave no answer in an hour. Asking first whether any track joins it to the line's stops answers it, about 12 lines. Third plan 12-28: notes/T-7805-plan.md. Line 227's slow spot has a way there and is T-8125
  - Goal: Pointing at track not joined to the line takes no longer than pointing at its own
  - Other: notes/T-7777.md; first trace which pass takes the time: by reading, the second one, which prices every place with no floor or limit
- T-7973 [P2] {L:edit-speed} Pointing at a platform trains can reach is quick
  - Context: The slowest click, platform 5515 on the big save, still takes about 193 G, above the two seconds. Count it again once T-8115 and T-8121 are in, which cut the same search; then decide whether a fourth landing pays.
  - Goal: These answer in under about 2 seconds, with the same answer
  - Other: notes/T-7973-plan.md with notes/T-7973-L3-check.md (its fixes go in the brief); counts: notes/T-7778.md
- T-8021 [P3] {L:edit-speed} Stored route price differs from its search
  - Context: Found by T-7993: on sao-paulo-day-925, taking any of 10 stops off line 17 fails the test build's assert_price, old way and new; one case 1150.53 s against 1151.74 s; Warsaw line 5: 2,174.1 s against 2,178.7 s (12-27). See also notes/T-7935.md (a stored route can cost 1-2 s more than the search said).
  - Goal: The two prices agree, or the check allows a difference shown to be harmless
- T-8115 [P2] {L:edit-speed} A waypoint one row off freezes edits for a minute
  - Context: Found by T-7781's builder on master: big save, line 227, a waypoint put in the stop list one row off its place takes 55.3 s, against 0.2 s in the right row. The route search runs away when the line must double back. notes/T-7781.md; row hovers could draw routes once fast (code in WIP commit 11c7507ff).
  - Goal: It takes about as long as in the right row, with the same route.
- T-8125 [P2] {L:edit-speed} {after:T-7805} The route estimate reverses a train only where it could
  - Context: After T-8115, big save: pointing at joined track 5.7 km off line 227 still takes about 80 s (piece 5248), and adding a waypoint a row off its place 48-114 G. By reading, the estimate that aims the search lets a train reverse at any node, so no place is ruled out. Plan 12-28: notes/T-8125-plan.md; it counts first
  - Goal: Both take a few seconds at most on the big save, with the same answers
  - Other: notes/T-7805-plan.md, last part; notes/T-8115-plan.md, What stays slow; net/aims.rs SideTable. Plan by the track lead
- T-8142 [P2] {L:edit-speed} {after:T-7805} A waypoint behind blueprint track doesn't freeze the game
  - Context: Counted in T-8115, on master too: on the big save a waypoint on a blueprint way round takes 573-610 G on line 227 (110-165 s) and 600-773 G on line 35. With only its middle built, line 227 wasn't done after 20 minutes. notes/T-8115.md.
  - Goal: Such a waypoint takes about as long as one on built track
- T-7640 [P1] {L:small-fixes} {waits:a player's answer} Bus lines that made money don't suddenly lose it
  - Context: A player on Discord (12-24, version not said): all their profitable bus lines have suddenly gone deep red. No cause found in the recent bus and cost changes.
  - Goal: The cause is known, and bus lines keep their profit when a game is updated
  - Other: notes/T-7640.md
- T-8019 [P3] {L:small-fixes} {after:T-7302} Three saves open with a track check banner
  - Context: Seen in passing, 12-27: Boston 'I5 routed rows apart' (line 126, node 8427, 3.96 m), and 'I5 drawn gap' there (2 places) once line 94 loses a waypoint (T-7993); trainsworld-sao-paulo-day-925 'I5 parted rails' and 'I5 drawn gap'; caracas-day-45 'I5 parted rails' on Line 1a. Players don't see the banner, but may see lines drawn slightly off.
  - Goal: The cause of each is known, and a gap a player can see is gone
- T-8040 [P3] {L:small-fixes} {waits:Anita: it changes a safety hook} The cloud guard mistakes folder names in text for calls
  - Context: Its hook refused three harmless commands on 12-27 because their quoted text named our tool folders. Cases, the change and what must hold: notes/guard-false-alarms.md.
  - Goal: Text that names a tool folder passes, and every real cloud call is judged exactly as before
- T-8057 [P2] {L:small-fixes} {after:T-8000} Blueprint edits survive a planned move beside them
  - Context: By reading, from T-8000's plan: on blueprint track that has a planned move, elevation and type changes are lost. Example: extend built track, drag the joint, then change the blueprint's elevation. After T-8000.
  - Goal: An elevation or type change on such track is kept, or refused with its reason
- T-8140 [P2] {L:small-fixes} Terminal button's hover says when no crossover fits
  - Context: Anita 12-28: 'yes terminal'. Since T-8116 the game says after a Terminal is built 'No room to fit a crossover, so trains turn back on one platform.' It is paid at once and not refunded, so the button's hover should say the same sentence before the click, only at stations where nothing fits.
  - Goal: You read it before paying, and it is true of what the click then does
- T-8149 [P2] {L:small-fixes} The page shows the pink train while its scripts load (taking, 2026-12-28, agent t8149)
  - Context: Anita, 12-28, about T-8088's logo on the blank page: 'it looks a bit cold. i'm wondering if we could reuse a version of this loading thing. with the pink train. doesnt have to be animated if thats hard. would be nice to have a progress bar.' She sent the loading card.
  - Goal: The blank page shows the loading card's pink train, the word Loading and an honest progress bar, and passes into the real card or start menu without a jump.
- T-8153 [P2] {L:small-fixes} The track panel lists the picked track's own lines
  - Context: At Shin-Osaka (0.5.2, report 1798408322, two pictures) picking one of six tracks lists the lines of another; inside and outside look swapped against the station panel and the trains drawn. Perhaps the same: Andy picks platform 4 and the panel shows 3 (0.5.1, 1798209216). T-7971 changed the highlight only, as far as read.
  - Goal: The lines listed, the trains drawn and the platform number agree on every track of a wide station
- T-8154 [P3] {L:small-fixes} A complex's panel has the button for separate station names
  - Context: Three players want joined stations or bus stops to keep their own names (1798298409, 1798305532, 1798356285). A link button in each station's header does it since 0.5, but the panel of the whole complex, which one of them pictured, doesn't show it.
  - Goal: A player who opens a complex finds how to name its stations separately
- T-8161 [P2] {L:small-fixes} Refused track says why in one short sentence
  - Context: Anita, 12-28, on issues.crossing (three sentences): 'also this rejection is too verbose. we dont need to say all this.' It becomes 'One track is still on its ramp where they cross.' Other refusals of track and stations run as long or say what to do: a list old to new goes to her first (docs/text-style.md example 28).
  - Goal: Every refusal says what is in the way in one short sentence, in all languages, and nothing about what to do.
- T-8164 [P2] {L:small-fixes} Station length set on Auto holds for every mode (taking, 2026-12-28, agent t8164)
  - Context: Anita, 12-28: 'whatever i set in auto mode just like applied to whatever im placing in auto mode'. Today 15 cars on Auto counts for train stations only; a maglev station gets its own 10. A tram stop then takes 4, the closest it can. Her words and the plan: notes/T-8164-plan.md.
  - Goal: On Auto the bar's length goes for every kind of station, or the closest it allows; a kind's own length counts only when picked.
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
- T-3654 [P3] {L:map-look} Draw on the map for planning
  - Context: Your pad, 2026-11-18, from Discord, "not high prio": "some people want draw on map tool for planning stuff. could add it in a discreet way, hideable".
  - Goal: A hideable layer for sketching plans on the map; a design to you first (what can be drawn, whether it saves and shares).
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
- T-7838 [P2] {L:demand-ideas} Waits stop at 30 minutes, rare trains reach fewer people
  - Context: Anita 12-25: a flat 30 minute limit on everyday waits, 'its just that only a fraction of people would take the trip at all'; no soft limit. Today the wait has no limit, and the share with a train in time only adds a few minutes. For 0.6; plan first, checks on saves.
  - Goal: An everyday first wait never counts over 30 minutes, and only people with a train soon enough can take it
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
  - Context: Stages 1 to 3 are in: the simulation, towers and the drawing. Left (notes/T-7883.md): 4 button, words and prices; 5 trips; 6 docs and wiki.
  - Goal: Players can build a cable car line that runs at the designed times and survives a save. All six stages must land before it closes.
  - Other: Plan: notes/T-7883-draw-plan.md (stage 1's: T-7883-plan.md). Design: notes/T-7883-track-design.md
- T-7985 [P3] {L:other-modes} Offer to turn old lines into Metro on first load
  - Context: Anita 12-24: 'on first load of old game i think offering to convert lines to metro would be nice yeah. optional.' It lists lines whose stops are under 2.55 km apart on average, with 12 cars or fewer.
  - Goal: The first time an old game opens under the 0.6 rules, the player can turn its close-stop lines into Metro in one click, or decline.
  - Other: Plan: notes/T-7985-plan.md
- T-8002 [P2] {L:other-modes} The Modes window shows every mode's figures
  - Context: Anita agreed the sheet 12-26: the window with the boxes is also the table of speeds, room, costs and track limits. Today it lists names and boxes only. Next rules only.
  - Goal: A player compares every mode's figures in the Modes window, each read from the game's own tables
  - Other: Plan: notes/T-8002-plan.md
- T-8117 [P2] {L:other-modes} {after:T-7883} A cable car line's texts say cabins
  - Context: Texts about a cable car line say trains where it has cabins. 122 texts choose between four vehicle nouns in 16 languages, and most use boat for whatever is left over, so a fifth noun can't just be added. Needed before 0.6 is published; after the cable button (stage 4).
  - Goal: Every text about a cable car line says cabins, and every other kind keeps its word, in all languages
- T-8123 [P3] {L:other-modes} Exact schedules say trams on tram lines
  - Context: The Exact schedules panel, its train table and Use exact stops say train on tram lines too, while the rest of a tram line's texts say tram. Found planning T-8117.
  - Goal: A tram line's exact schedule says trams, in every language
- T-8137 [P2] {L:other-modes} Monorail cars hold 130 riders
  - Context: New modes' plan has 130 riders a car, 195 at crush; the game still gives a metro's 160 / 240, which the Modes window showed (12-28). One figure in params.rs, notes/T-8137-plan.md {after:T-8002}.
  - Goal: A monorail car holds 130 riders, 195 at crush, everywhere the game shows or uses it, before 0.6
- T-8151 [P2] {L:other-modes} A cable car's riders count as its own kind
  - Context: {after:T-7883} Cable stage 5, notes/T-7883-trips-plan.md. The trip model takes any vehicle of 120 riders or fewer for a bus, so a 10-rider cabin gets a bus's 2 minute least wait. Also after T-8043, which reads the packed network's keys by name.
  - Goal: The game sends one kind per line, cabins wait and fill as designed, and no existing line's figures move.
- T-8152 [P2] {L:other-modes} The wiki covers cable cars, maglev and picking a mode
  - Context: {after:T-8151} {after:T-8002} {after:T-8137} Cable stage 6, notes/T-7883-wiki-plan.md: text only, Sonnet, about an hour, no plan check needed. Before 0.6.
  - Goal: The wiki has a cable car page and one on picking a mode, maglev and cable stand in its tables, and the docs match the code.
- T-8158 [P2] {L:other-modes} Maglev's automatic ramps keep the maglev's own speed
  - Context: Anita, 12-28, screenshot from 8800: 'was placing maglev track and saw that its autoramps are 160km/h.' The track around the ramps is far faster. Cause: one ramp that doesn't fit shortens every ramp of the drawn track to 200 m (notes/T-7581-maglev-ramps.md). High speed does the same.
  - Goal: An automatic ramp on maglev track doesn't slow it below what the kind and the slope allow, and the figure shown is the true one.
- T-8159 [P2] {L:other-modes} Track over water doesn't blame a platform behind it
  - Context: {after:T-8158} Anita, 12-28: 'if i put it near the water, it's like assuming something about how i want the ramp and then saying a platform blocks it.' The river is closer than the 750 m ramp, so the game lifts the piece laid before into Fitler Square's platform. Replayed on her save; fix about 40 lines, notes/T-7581-maglev-ramps.md.
  - Goal: A lifted piece that hits something is dropped, shorter ramps are tried, and otherwise it says 'Not enough space for bridge ramps'.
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
- T-3850 [P3] {L:community} {waits:Anita's answers on the friends plan} Friend requests and messages
  - Context: Design approved 12-01 but held until after v0.5: keep friends opt-in (off by default), allow searching by display name when enabled, and keep reporting quietly implemented. notes/T-3850.md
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
- T-7628 [P1] {L:map-look} {waits:12-28 evening, two days after 0.5.2 went out} Count lost map graphics after the next release
  - Context: Counted 12-25 on 0.5.1.1 (notes/T-7628-count.md): 98 losses in a running page in 13,432 plays on computers, 7.3 per 1,000 (0.5.1: 11.3), 34 of them repeats. The lighter settings for repeats (T-7759, T-7765) go out with 0.5.2. Count again two days after it, 'graphics context' rows without 'start'. Main cause of first losses not known.
  - Goal: 12 or fewer losses in 3,000 plays, and no player stuck in a loop
  - Other: Plan: notes/T-7628-plan2.md; notes/T-7628.md, notes/player-bugs-2026-12-24.md
- T-8092 [P2] {L:map-look} A player's track is still invisible since 0.5.2
  - Context: Eight reports, three since 0.5.2, one on 0.5.2.1, two of those with an Iris Xe 0x9A49 chip. A report now says whether the graphics card still holds the track (', buffers right' or ', buffers differ in ...'; reading table in notes/T-7665.md). Waits for the next report with the track gone: right means the drawing program fails, differ means the card lost the track. T-7302 changes that program in the next update.
  - Goal: A computer that paints an empty picture still shows track
- T-8156 [P3] {L:map-look} Anglesey is drawn as land
  - Context: Emily! on Discord, 12-27, with a picture: the whole island is painted as sea with its roads on top, while Holy Island and the mainland are right (1586931985064923289). Seen by anyone who looks at North Wales; other islands may have the same fault.
  - Goal: Anglesey is land at every zoom, and a check names any other island lost the same way

## Track and trains
- T-4853 [P3] {L:real-networks} Lines under construction and abandoned stations in the real network
  - Context: Pipeline extraction (real_extra.py, realgraph.py) and app layers, snap, and extra stations landed. Remaining: rebuild and upload extra tiles and realgraph for Japan and existing regions, update settingsTab.realAllTip, add changelog.
  - Goal: Lines under construction and abandoned stations shown in All, and track snaps to them.
  - Other: research/track-requests-2026-11-29.md row 50
- T-7690 [P3] {L:fares} No country counts as poorer than 0.02 of the US
  - Context: You, 12-24: "we should probably floor income (used in all purposes) to liek 0.02". Nine countries in the game are under it at market rates, Nigeria, Pakistan and Afghanistan among them. It raises their default fares; no trip counts change.
  - Goal: Every use of national income has the same floor, and the nine countries' fares, costs and rail share look sensible
  - Other: notes/T-7690.md
- T-4248 [P4] {L:track-drawing} Track across the 180th meridian
  - Context: Stage 1 built and landed switched off (sim geometry across 180). Stages 2-5 paused by you 11-29: deferred, wanted eventually; track merge and timetables first. Also the refusal within 5 degrees of a pole (her 12-15: 'not a deliberate thing'). P4 by her 12-15.
  - Goal: Track that crosses 180 and works like any other: sim drawing tools, then the app's lookups, map copies, picking and schematic (notes/T-4248.md).
  - Other: notes/T-4248.md
- T-6187 [P3] {L:track-drawing} Ghost of wide track on tight curves matches the track
  - Context: Her 12-11 playtest. By reading, ordinary two-track curves can't disagree any more (notes/T-6187.md). What's left: with 3 or more tracks, or tracks further apart, ghost_tangent in stroke.rs uses the plain smallest radius and the worker route_min_radius. One line, then one look at a tight U-turn, two tracks and four. After T-7999.
  - Goal: The ghost on a tight curve draws where the track will go
  - Other: notes/triage-2026-12-11-1630.md
- T-6450 [P3] {L:track-drawing} Type platform count and track count when placing
  - Context: Her 12-13 request: 'we should be able to type platform count when placing stations, and track count when placing track. nwe feature request. not that important.'
  - Goal: Placing a station or track, the player can type its platform or track count
- T-7302 [P2] {L:track-drawing} {goal:L3} The old line drawing is gone from the code
  - Context: Landing 2 is in. Left is landing 3: the middle pull and shared_mid go (4 bytes a segment). Until then, lines sharing one track are drawn on top of each other close in, once bundles open, and the middle pull still moves lines off their place.
  - Goal: One line drawing in the code, the ?places switch and shared_mid column gone, with nothing changed on the map
  - Other: notes/T-7302-mockup.md, notes/T-7425.md
- T-7619 [P4] {L:track-drawing} Changing a station re-lays its joining track smoothly
  - Context: Set aside by Anita on 12-24. Widening or narrowing a station slides the track joining it sideways, which can leave a bend at about 1 station in 140. A smooth curve costs about 120 lines and could refuse deleting a station. Come back when the slide can go from loading too.
  - Goal: After any station edit the joining track is one smooth curve, with no sideways slide left in the code
  - Other: notes/T-7619-plan.md
- T-8144 [P3] {L:track-drawing} The tightest curve the game proposes isn't refused
  - Context: Found in T-6187, on master too: a tangent curve asked at exactly the kind's smallest radius comes out 1 mm under it (tangent_arc's rounded points, then design_radii's floor, geom.rs), so preview_route says RadiusTooSmall. Second one: design_corners (stroke.rs) sets 29 m where four tracks need 31. notes/T-6187.md.
  - Goal: A curve the game itself proposes at the smallest radius can be built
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
- T-7751 [P2] {L:track-simplify} No automatic crossover stays that its line doesn't use
  - Context: Landings 1 and 2 are in, landing 3 isn't built (notes/T-7751-count-l3.md). Left: line T4B on the big save gets a crossover its trains never cross, kept for 0.0012 s of rounding, and a player would pay for it. Plan: notes/T-7751-plan3.md, built by T-8115's builder first, as its own commit
  - Goal: The game keeps no automatic crossover that no line uses
  - Other: notes/T-7746-crossovers.md family 2; compare with T-7727 landings B and C first; a direction change lays no crossover (Anita 12-26, T-7497 closed). Landing 3 (from T-7962): fit crossovers with 20 m free where it wants 28; the 4 saved lines in notes/T-7960.md
- T-7748 [P3] {L:track-simplify} Bus stop hover asks the sim, like train stops
  - Context: The app (map/busStopPick.ts) and the sim (track/bus.rs, hand_stops) each decide where a bus stop may go; T-7208 and T-7215 came from that. The app measures the 50 m gap straight, the sim along the road, so on a route that doubles back the hover can refuse a stop the click would take. Look at what T-7866 leaves first.
  - Goal: The hover is the click's dry run and the app's own copy of the rule is gone
  - Other: notes/T-7746-drawing.md family 4
- T-7758 [P3] {L:track-simplify} Pasting an old blueprint uses the save's own repairs (taking, 2026-12-28, agent t7758)
  - Context: From the bug fix review (T-7746): paste keeps its own shorter list of the repairs a save gets when it opens, so T-7381 was written twice and T-5706 had the same cause. No test pastes a real 0.4 blueprint: that test comes first.
  - Goal: One function repairs old track for a save and for a paste
  - Other: notes/T-7746-saves.md family 2
- T-7763 [P3] {L:track-simplify} The delete tool asks the sim where a delete stops (taking, 2026-12-28, agent t7763)
  - Context: First of two landings, planned and checked (notes/T-7763-plan.md): the sim sends each piece cut into its stretches, and the red, the length and the parts a click names come from it. No delete changes. Landing 2 is T-8133. After T-7999, which holds two of its files.
  - Goal: The sim sends each piece cut into its stretches, and the page's copies are gone
  - Other: notes/T-7746-app-rest.md
- T-8055 [P3] {L:track-simplify} A loop's first stop is stored once
  - Context: {after:T-8050} Landing C3 of notes/T-8050-plan.md, section 16, after C2: its first step (20 min) may close it as not worth doing. Opus.
  - Goal: Built, or closed with the reason
- T-8065 [P3] {L:track-simplify} A line's way back keeps no second stop list
  - Context: Plan judged by the track lead 12-28 (top of notes/T-8065-plan.md): RoutedBack.stops goes, the line's own list stays as the player's rows. Two landings, the route check and one-way readers first, then the field. The planner adds the missing parts, then a plan check. After T-7783 landing A, which edits the same files. The loop part is a task again, T-8165
  - Goal: Code that means one way reads that way's own stops, and none are stored twice
- T-8106 [P3] {L:track-simplify} A waypoint stays after the stop before it
  - Context: {after:T-8054} Landing A of notes/T-8106-plan.md, accepted by the track lead and checked, both folded in at its top. Building in the cloud (builder 2) since 12-28 07:21 on its T-8054; held-saves, edit-work, the save tests and the game run here.
  - Goal: One short rule finds a waypoint's place, and a one way loop can be turned round past any waypoint
- T-8129 [P3] {L:track-simplify} Any number of waypoints between two stops
  - Context: {after:T-7805} Landing B of notes/T-8106-plan.md (section 5; accepted by the track lead): the limit of four, its slot and line issue, and the text "There can be at most 4 waypoints between two stops." go. 25 min. The report gives a click's work at 4 and at 8 waypoints.
  - Goal: A fifth waypoint between two stops goes in like any other
- T-8133 [P3] {L:track-simplify} The delete tool's list also says station or track
  - Context: Second landing of notes/T-7763-plan.md {after:T-7763}: the page still chooses station or track and gets it wrong in rare places: a platform past a joint, a very short stretch between two cuts, a station not drawn at this zoom. Its section 5 has three small extras that wait for Anita.
  - Goal: Pointing at a platform always means that station, and a delete never takes a station away from the pointer
- T-8147 [P3] {L:track-simplify} A stop added after a station goes right after it
  - Context: Question 2 of notes/T-7783-plan.md: rule D4 says a new stop goes right after the chosen row, but with a waypoint in that gap it may land behind the waypoint. For stops only; after T-7783 landing A.
  - Goal: The row's + always adds the stop next to its row, waypoint or not
- T-8163 [P3] {L:track-simplify} Waypoint clicked on a one-way loop's other rail
  - Context: From T-8148's look at the landing build: on a one-way loop over double track, a waypoint put on the rail the line doesn't use is accepted, but goes between two other stops, with empty rows in the list. No player reported it. Steps and pictures: notes/T-8148.md.
  - Goal: A waypoint on the rail the loop does not use goes between the stops where the player clicked, or is refused there.
- T-6195 [P3] {L:track-rework} Add passing tracks lays the crossovers locals need
  - Context: Her 12-11: 'i do want actual crossovers to be laid. but not high prio. people can do it themselves. the main thing is that we clean up these fake crossovers first.' After T-6150, a local on a quad's inner track reaches new outer passing tracks only through real crossovers at the station's ends (notes/T-6150-diagnosis.md, t4796).
  - Goal: Add passing tracks lays the crossovers a stopping line needs to reach the passing tracks
- T-6873 [P3] {L:track-rework} {waits:the track goals to be done (her 12-16 rule)} Platforms of different lengths on one piece of track
  - Context: Folds in T-6874: a station placed level with a built one joins it as one station (sketch: notes/T-6318-plan-L3.md; its price is open). On 4 tracks drawn as one piece, a 120 m local and a 200 m express station can't stand level (notes/T-6318-plan-L2.md). Held under her 12-16 rule until the track goals are done.
  - Goal: A station click lays platforms of the length the bar shows, and one level with a built station joins it
- T-6334 [P2] {L:track-rework} {goal:T8} {waits:the track simplifying (T-8050, T-8054, T-7781, T-7302)} Track rules: the rows the rework changed, folded
  - Context: Her 12-12 trim pass and her 12-15 word target. T-6609 shortens the rows no open work touches. This task does the placement rows and the other rows T-6609 left alone, once the rework is in. E16 and E29 go; R8, R59, R85 and R86 merge. About 40 min, Opus.
  - Goal: docs/track-rules.md is about 3,800 words and still covers every behaviour, its close check finding nothing missing
  - Other: notes/T-6609-plan.md
- T-6660 [P4] {L:track-rework} {goal:T9} No refusal near the end of a track piece
  - Context: Her 12-15: 'too close to end of piece of track: i dont understand why this is a thing. can we remove it? it's confusing.' Stations, junctions, branches and crossovers are refused within 5 m of a piece's end (SPLIT_ROOM, about 15 places in sim/src/track). A click that close could use the existing point instead. Needs an Opus plan.
  - Goal: Placing a station, branch or crossover near the end of a piece of track works, and no message mentions 5 m
- T-7125 [P3] {L:track-rework} Switchback stops with trains leaving the same way
  - Context: 1 report with pictures, 12-15: at a Hakone-style switchback station one train never leaves, then vanishes. Reach: few. Get the save from the player if possible.
  - Goal: At a switchback station every train leaves the way it came in and none vanishes.
- T-7469 [P2] {L:track-rework} Newer saves also list lines that stopped while loading
  - Context: Folds in T-7570: games converted in the first v0.5 beta keep about 100 stopped lines no card names (notes/T-7570-plan.md). Her 12-22: yes to a card for every save. Today a line that stops while a current save loads goes unnoticed. The wording and two questions go to her.
  - Goal: A line that stops while any save loads, or that the beta's conversion stopped, is named on the card
  - Other: notes/T-7429.md. Needs a plan Plan: notes/T-7469-plan.md (checked, pass with fixes). Wording and two questions go to her
- T-7549 [P2] {L:track-rework} {goal:S1} Every line runs on the premade real networks
  - Context: Landing 1 is in (12-28). Eight cities built again: 779 of 783 lines run. Five ship (T-8128); Osaka's Kinosaki and L, Moscow 43 and Hong Kong Tramways are still left out, two causes, planned in T-8132 (its landing 2 is part of that). Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: All 1,838 lines on the 41 real networks run at start and on rebuild; Hong Kong 751, 751P and 761P go straight around Hang Mei Tsuen and Tin Shui Wai
  - Other: Found by T-6338; logs scratch/t6338/resave-all-1.log and -2.log; Berlin 43, 131 and 132 run with one track both ways near the end, the builder can do that itself (ends in notes/T-7497-plan.md). Hong Kong 751, 751P and 761P (from T-7682): for two of the three the track joins facing the wrong way, not a missing join (notes/T-7558-trace.md section 7)
- T-7783 [P2] {L:track-rework} One message adds, drops or moves a stop or waypoint
  - Context: The app sends different messages to the sim for the same act on a stop and on a waypoint, so undo, refusals and previews are handled twice. Last step of making them one thing. The stop removal guard, kept once in the line panel and once in the group view, folds in here too: a quick second click is queued in both (notes/T-8031-plan.md).
  - Goal: One message serves both, and the waypoint versions are gone
  - Other: notes/one-stop-model-plan.md landing 4; after T-7727 B
- T-7911 [P2] {L:track-rework} Terminals work the way players expect
  - Context: Anita, 12-26: a big part of the remaining track complaints, not urgent, for a later update. A line's end uses at most two platforms even where A says any platform, and one where trains turn past the station. 0.5.2 only explains it. Players' words and what the code does: notes/T-7911.md.
  - Goal: A design for you first: which platforms trains use at a line's end, and what the Terminal upgrade is for
  - Other: notes/T-7911.md
- T-7961 [P3] {L:track-rework} Crossovers where trains must turn away from a stop
  - Context: Some lines detour 30 to 300 km because the short way needs a train to pass a junction, turn on plain track and come back over a new crossover. The game never tries that; drawing it by hand works. 7 of 26 lines looked at (notes/T-7681-plan.md).
  - Goal: These lines get the crossover or an offer of it, or the message says where to draw one
  - Other: notes/T-7960.md; needs a change to rule R80, so its wording goes to Anita with the plan
- T-8000 [P3] {L:track-rework} No blueprint edit moves or shortens a built station
  - Context: From T-7885's review, by reading: dragging a corner or an end of blueprint track moves a built station that stands along it, for free, and changing the track's type (rail to tram) shortens its platform. Built stations at a piece's own end are safe.
  - Goal: A blueprint edit leaves a built station as it is, or refuses and says why; one rule for level, shape and type
  - Other: artifacts/trainworld/review/t7885-T-7885-code-written-20261227071721698714-neon.md, point 4 and 5; the track lead plans it, after T-7885
- T-8090 [P3] {L:track-rework} {after:T-7751} Drawn crossovers between two kinds curve as the slower kind
  - Context: From T-7751: a crossover a player draws between two kinds of track is checked with the larger radius (manual_crossover.rs xo_room, 50 m for high speed) but laid as the slower kind (25 m for regular), so some that would fit are refused. No player is known to have hit it. Ask TrackKind::slower, as automatic ones do.
  - Goal: A drawn crossover fits wherever its track would really fit
- T-8108 [P3] {L:track-rework} A branch dragged along climbing track ends at its level
  - Context: Found by a test of T-8057's builder: drag a planned branch's joint along constructed track that climbs, and the branch keeps the old level at the joint (move_node, 'it ends at another level than its node'). Older than T-8057. A player would see a step at the joint; not checked in the game. Plan: notes/T-8108-plan.md (Sonnet, about an hour).
  - Goal: The branch ends at the level of the track it joins, wherever its joint is dragged.
- T-8126 [P3] {L:track-rework} A stop's station choices follow a new station nearby
  - Context: By reading, on master too (T-8116): which station a stop uses can change when a station is placed nearby, but line_stamp doesn't hold those choices, so the open line's panel keeps the old list until another edit. Putting line_stop_picks in the stamp made edits on the big save 4 times dearer.
  - Goal: A new nearby station shows in the stop's choices at once, with no search per line on every edit
- T-8157 [P2] {L:track-rework} Riders board where trains call at both end platforms
  - Context: Dale X, 12-27, probably 0.5.2.1: at Xinzhuang trains call at one platform, turn behind the station and call at the other, but leave empty and fill from the second stop (305 departures, 0 boardings). Likely the second visit an end click adds (notes/T-7911.md); T-8050 stops that for new lines. Not reproduced. notes/player-sweep-2026-12-28.md.
  - Goal: Riders board at such an end, also on lines already built so, and its boardings count shows them
- T-8160 [P2] {L:track-rework} Boarding only for one line leaves the others alone
  - Context: Anita, 12-28: 'yeah boardong only should change juts that line.' Three players: setting it in one line's panel also changes the other lines stopping there. Two settings exist: the station's platform edges (T-3977) and the line's own stop (T-4013); see which one the panel's switch writes. Needs a short plan.
  - Goal: Boarding only or getting off only, set for one line at a stop, leaves every other line there as it was.
- T-8166 [P3] {L:track-rework} A level or type change may make a flat crossing
  - Context: Anita, 12-28: 'yes allow flat crossings when change level, unelss its really hard. not that high value.' {after:T-8161} Drawing track across other track makes a flat crossing; changing the level of track already there is refused. Landing B of notes/T-8161-plan.md, about 50 minutes, Neon.
  - Goal: Track that is already there can change to a level where it crosses other track flat, and the price has the crossing in it.
- T-7791 [P3] {L:timetables} Timetables let trains pass each other on single track
  - Context: Anita 12-24: 'timetables: yes i think so'. Her own idea, split off the old timetable task: on single track with passing places, a timetable is arranged so trains in opposite directions meet at stations. Today the game counts a line's two directions as one stream and leaves out waits for a meeting (T-3526). Needs a design first.
  - Goal: A player can set a timetable on a single track line where trains meet at stations with room to pass, and trains run that way
  - Other: DECISIONS.md, T-3526; design to Anita before building
- T-8073 [P2] {L:real-networks} Offer the 23 trial cities as real networks
  - Context: Anita 12-28: 'yes new cities', for 0.6, after a look at each on the map. The 23 with every line running stand in notes/T-8073.md. First each is opened in the game and looked at; the good ones ship through world data. Then menu entry, running side, names in all languages.
  - Goal: Each of the 23 can be picked as a real world network, and looks right on the map
- T-8128 [P2] {L:real-networks} The rebuilt city networks are checked and shipped
  - Context: Fukuoka, Madrid, Melbourne, Berlin and Saint Petersburg ship through world data (12-28). Osaka, Hong Kong and Moscow wait for T-8132. Toronto needs no new build: its shipped network runs all 40 lines.
  - Goal: Each rebuilt network that loses nothing is in the game, and the lines still left out have a named cause
- T-8132 [P2] {L:real-networks} A crossover finds a place before or after a bend
  - Context: Landing 1 of notes/T-8132-plan.md {after:T-8116}, checked, track lead agrees. 22 lines are left out of 11 rebuilt and trial cities. On about 8 the nearest place for the crossover at the line's end lies in a sharp bend and the game gives up there. San Francisco's L and one of Milan's 3s aren't explained: settled first, with a stop rule.
  - Goal: A line that ends just before a sharp bend gets its crossover before or after it, for players and for the city builder
- T-8135 [P2] {L:real-networks} Real networks' line ends run on by all that's missing
  - Context: Landing 2 of notes/T-8132-plan.md {after:T-8132}: a line end short of room to turn runs on by half a platform at most (realshared.py), so 13 lines still don't fit. Lift the limit only, no bend rule; then build 11 cities with lines left out and five complete ones (about 17 min, mine), and look at ends moved over 100 m.
  - Goal: Osaka, Hong Kong, Moscow and the trial cities build with every line running
- T-8141 [P2] {L:real-networks} A real network's end track keeps its bends
  - Context: From T-8138: realsave.rs traces the track before a line's last stop and drops every point it can't round, however far the track strays. San Francisco's L loses 22 m, Milan's 3 shrinks from 164 to 33 m, so no crossover fits. Rule: a trace straying over twice its tolerance is refused; the fallback keeps the points. notes/T-8138.md.
  - Goal: San Francisco's L and Milan's 3 run, with end track as long as the real one
- T-8145 [P2] {L:real-networks} New cities' lines have real names, colors and sides
  - Context: The look at 23 trial cities (notes/T-8073-look.md): 17 show a flaw. One line listed once per service pattern, train numbers or map ids as names, shuttles, zoo railways and two-station stubs as lines, commuter lines without their colors, trams or metros on the wrong side (rom lis bru sto, jak). General rules in realauto.py, not city by city.
  - Goal: The 23 cities can ship: main lines carry real names and colors, each runs on its metro's side, no stray lines
- T-8146 [P2] {L:real-networks} New cities' lines have the right colors and side
  - Context: Landing 2 of notes/T-8145-plan.md (2a to 2d), after T-8145 and T-8141: a master line takes its members' color, blue is thrown away only in Japan, one palette color per name, the side is measured from the mapped tracks (Brussels and Milan were built on the wrong side). Sonnet, about 55 minutes.
  - Goal: Mumbai, Kuala Lumpur, Jakarta, Stockholm, Rome, Lisbon and Brussels can ship with true colors and sides

## Held features

## Code health
- T-7596 [P1] {L:accounts-server} {waits:the server's counted pass, then Anita's yes to deleting} The account's old backups are deleted on the server
  - Context: Deployed 12-25 18:16: the server counts automatic backups over 30 days old once a day and deletes nothing (TRAINWORLD_EXPIRE). Deadline: 23.1 GB on 12-25 (+767 MB/day), 32 GiB alert about Jan 6, players refused at 40 GiB about Jan 17. Compare a pass with notes/T-3821-plan.md's probe, then Anita's yes to switch deleting on before then.
  - Goal: Automatic backups over 30 days old in a player's account are deleted, never a 0.4 original or a damaged save's last good copy.
  - Other: Backups indented under their copy, no trash button; delete questions count versions and backups; her words 12-23; backups over 30 days old are deleted (her yes 12-23), but never a 0.4 original or a damaged save's last good copy. notes/T-7596-plan.md, notes/T-3821-plan.md section 2 (if deleting frees too little, packing is designed there); the account's backups are a server landing of their own. After T-7593
- T-2375 [P4] {L:cleanup} Move debug probes out of main.ts
  - Context: The tsconfig part is done (T-3443). Left: about 125 lines of ?debug probes in main.ts, URL parameters read in 28 files, ten unused CSS classes.
  - Goal: The probes in their own module loaded only under ?debug, one module reads the URL parameters, the unused CSS gone.
  - Other: notes/T-2375.md, notes/T-2360.md stage 9.
- T-7697 [P3] {L:cleanup} The reference docs are a third shorter, easier to search
  - Context: In: demand-worldwide (step 1), demand-runtime (step 2), ui-panels with the new ui-windows (step 3), ui-inspectors (T-8063). Left from notes/T-7697-plan.md: row C (the country sections and Tier 0, into a pipeline doc), ui-map, architecture, ui-building and code-map, last track-and-service, which splits into seven files.
  - Goal: An agent finds the rules for its part of the game in one short file
  - Other: Cut plans in notes/docs-review/*.md. After T-7696
- T-6456 [P2] {L:code-health} Code health run 12-13, drawing, found and fixed by Neon
  - Context: Code health, drawing area. Done: 3, 4, 6 (T-7309), 7 and 10. Not worth doing: 5 (T-7394) and 9 (12-28: 90 minutes to split one long function, about 30 lines fewer, no duplicate or fault behind it). 1, 2 and 8 wait for the schematic freeze.
  - Goal: The drawing findings worth doing are fixed, one landing each, or filed with why not
- T-7457 [P3] {L:code-health} Small twin functions in the track code fold
  - Context: Finding 9 of the 12-13 track review: pairs in net/move_plan.rs, net.rs and net/stations.rs, about 25-70 lines (re-read 12-22: notes/T-6455-findings-1222.md). Also about 60 lines T-7546 left: MovePlan.off by members, not group roots (notes/track-lead.md, her 12-23 entry on planned moves). After T-7436, T-7454 and T-7546, which hold those files. Also T-7808's two island pair loops, wasm/wedge.rs join_island_pairs and station_islands_list; they differ on purpose, so the shared one takes that as an argument.
  - Goal: Each pair is one function, with nothing changed for a player
- T-7992 [P3] {L:code-health} Take the two unused times out of the line setters
  - Context: Since T-7928 a line's stop and turning times come from its type. set_line_with_trains, set_bus_line and set_ferry_line still take both, read by tests alone, in about 100 test files. A scripted sweep, no player effect; do it when few trees hold sim tests.
  - Goal: The setters take no times, and tests that need odd ones say so in one place.
- T-6606 [P2] {L:checks} {goal:T1} {waits:T-8017, T-8050 and T-7781, which change what its rows lay} Passing tracks and four new layouts join the edit table
  - Context: Landing 2 of notes/T-6573-plan.md, about 70 min, Astra. Adds the hotfix check's 96 passing rows laid with the tools, plus lengthening after a middle delete, two close stations, a double off a held island quad's end, and deleting one of two side-by-side stations, each followed by follow-on edits. Rows still faulty name the rework task that fixes them.
  - Goal: Passing tracks and the four layouts run in the table at every landing; each row either holds or names the open task that fixes it
  - Other: notes/T-6573-plan.md
- T-7182 [P3] {L:checks} Held saves swept for drawing banners after each 8800 build
  - Context: Landing 2 of notes/T-7149-plan.md: the clock worker's drawn sweep as one function shared by workers and a Node runner, run hidden after each 8800 build on held saves and her saves; new places go to the inbox. 0 s at landing (the gate form costs 15-40% of an app landing). About 45-60 min, Astra.
  - Goal: A drawing banner new on a held save after a build reaches the orchestrator within that build.
- T-7306 [P2] {L:checks} {waits:the laptop being free and a release build} First speed comparison on the laptop
  - Context: compare has not run with --on laptop yet, nor its core hold around each timed opening.
  - Goal: A release gets a verdict from the laptop too
- T-7377 [P2] {L:checks} Paused world runs start again when the landing ends
  - Context: Landing B of notes/T-7366-plan.md. A world run paused for a landing waits for somebody to write 'landed'. Tie the pause to the landing's process, so the job is ready again when it finishes, fails or dies. Starts after T-7324's verdict on 12-24, since both edit the same code. Astra, about 75 min, and an Opus review.
  - Goal: Nobody has to remember to restart a world run after a landing
  - Other: Plan: notes/T-7366-plan.md, landing B
- T-7524 [P3] {L:checks} {goal:T7} Drawn crossovers that are not real track are counted
  - Context: Where two-way single track meets double track, the map can draw a grey diagonal to the double's other track that can't be selected or deleted. The held saves check counts such links only between two multi-track pieces, so nobody knows if any save has one.
  - Goal: The check counts them where single track meets a double too, and each one found is real track or gone
  - Other: leads_at in ends.rs, diagonalLeads in checks/held-saves.mjs
- T-7903 [P2] {L:checks} Agents play the game with fewer hand-written probes
  - Context: landing 4 (one read for a line or a station, framed pictures), then landing 5 judged after a week's count
  - Goal: A later week's count shows fewer failed calls and less hand-written page code
- T-7904 [P3] {L:checks} The two unused MCP servers are gone
  - Context: Anita's yes 12-26 ('lets edlete the servers'). trainworld/mcp/, tools/mcp_server.mjs, tools/claude_play.py, tools/test_claude_play.py, and what names them: docs/code-map.md, tools/agent_watch.py, tools/worker_allowlist.py, .agents/hooks/orchestrator_agy.py (has uncommitted edits, not ours). Keep app/src/game/bridge.ts and artifacts/trainworld/claude-play/. After 0.5.2's commit.
  - Goal: Nothing in the repo starts or names the two servers, and the game page's bridge still works
- T-8043 [P2] {L:checks} The figure comparison sees trams, stairs and carry-on runs
  - Context: Found planning T-8034 (notes/T-8034-plan.md): demand_mem passes the solver only bus stretches and gaps, so the landing's figure diff misses changes to tram stops, stairs, passages, spans, islands and carry-on runs. Its --next run also uses today's riders a car for Train and High speed (notes/T-8014.md, end).
  - Goal: demand_mem gives the solver every network input the game does, under today's and the next rules
- T-8046 [P3] {L:checks} The figure comparison uses the save's own fares
  - Context: Second landing of T-8043 (notes/T-8043-plan.md): demand_mem charges 1.50 plus 0.10 a km for all, the game goes by country, city, line and zone. It touches game code, so it lands apart. Opus, about 60 min, after T-8043.
  - Goal: The comparison run and the game charge every trip the same fare
- T-8150 [P2] {L:checks} The board shows built work until it has landed
  - Context: Anita, 12-28, looking for the waypoint work: 'i also dont see anything about waypoints here'. Built trees are released, so they vanish while they wait or are checked in a landing round. A Claude builder resumed by message (t7805) isn't shown either. trainworld/board/build.py _waiting_items, _landing_items.
  - Goal: Every task that is built but not landed stands on the board as waiting to land or landing, and a resumed builder as working.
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
- T-8110 [P2] {L:airports} Dublin and 24 other airports get airport trips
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
- T-7559 [P2] {L:borders} {goal:D6} Commute and everyday border multipliers for each border
  - Context: First step built (notes/T-7559-plan.md), runs the night of 12-28. A multiplier works the same both ways, real commuting doesn't. Everyday trips were never fitted. The country view shows long trip multipliers beside trips that include commutes. Her 12-23: a lot of work before showing it. China to Hong Kong is 48% over; Donegal moved 28% when Britain was solved alone.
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
- T-5059 [P2] {L:region-redraws} Missing people and wrong zone borders, fixed at country rebuilds
  - Context: People in no zone, islands first (her 11-30): Lakshadweep, the Nicobars, San Andres, the Galapagos, Con Dao, Fernando de Noronha; also Solola, Bhamo, Carora, central Malaysia. Land in the wrong zone: Belarus, Egypt, Russia, Colombia, Abu Dhabi, Norway, Vietnam's four merges, players' four. By country: notes/zone-fixes-by-country.md, notes/T-5059.md. A redraw needs her look at a map first.
  - Goal: Every listed fix ships with its country's next rebuild.
  - Other: notes/T-5059.md
- T-5721 [P2] {L:region-redraws} Gate warns when a pack drives on the no-road fallback
  - Context: From T-5718's Neon review: a pack built with a wrong or empty road extract now passes the gate silently with flat 1.3x drive tables, where it used to crash. The gate should warn when a pack has drive tables but no road snap distance, so the fallback stays visible. About 20 minutes.
  - Goal: A pack on the no-road fallback shows a warning in its gate report.
- T-6033 [P3] {L:region-redraws} Tiny exclaves join the zone around them everywhere
  - Context: Her 12-10 rule: tiny exclaves always move into the zone that surrounds them, everywhere, whenever convenient. T-3033's Dagestan build adds the rule for named rows only. About 270 pieces under 25 km2 in about 190 zones, most under 5 km2. Needs a way to never leave a piece in neither zone when its owner rebuilds before its host.
  - Goal: Every rebuild moves tiny enclosed pieces to the zone around them, with no land left in neither zone; then checks/split_zones.py lists only rows with a known cause.
  - Other: Plan: notes/T-3033-absorb-plan.md (Dagestan version); check notes/T-3033-absorb-check.md case (c)
- T-8039 [P3] {L:region-redraws} Indian zones carry their main town's name
  - Context: Found planning T-8027: many Indian zones carry the name of one small block or tehsil that isn't their main town, such as Airayan (1.8 million people), Bibhutpur (2.8 million), Zikzak, and Chamaria, whose biggest town is Barpeta. The names are plain words, so T-8027's rule for official names doesn't touch them. notes/T-8027-names.md, last paragraph.
  - Goal: Each Indian zone shows the name of the town or district people there would say, and no two share one
- T-8162 [P2] {L:region-redraws} Fill the empty land in Malaysia and Brunei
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
