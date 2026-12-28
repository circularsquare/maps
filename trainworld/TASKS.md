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
- T-5885 [P2] {L:world-tooling} The gate's browser check needs nothing from 8800
  - Context: 12-10 15:36: 8800 died mid-run; the gate's Vite proxies /noritetsu to 8800, and the 502s counted as page errors, so Al-Shatra parked wrongly and Iraq's run stopped (Macau failed the same way). T-6084 makes 8800 less likely to die; nothing stops a restart mid-gate. The old one-build-per-run remainder is moot (about 6 s a chunk).
  - Goal: A gate's browser verdict never depends on 8800 being up, and every failed-load error names its URL.
- T-5933 [P2] {L:world-tooling} Res-9 and joint files move out of data/work
  - Context: Closure: delete the unmoved-data/work guard in built_dirs.py and notes/T-5933/move.py once t5933-move has run; Russia's rows' solve_region set by a queue job under the plan lock.
  - Goal: A wipe of data/work can no longer lose res-9 copies or joint files; every reader finds them through one path helper.
  - Other: artifacts/trainworld/review/blast-radius-fable-2026-12-09.md section B and D2
- T-6436 [P2] {L:world-tooling} The OSM sweep frees downloads no build will read again
  - Context: 12-13 the 15 GB cap refused Oslo and Prague: osm_sweep kept 8.5 GB nothing would read, Japan's regional extracts (no plan row names them) and gated airport rows' extracts (a join reads no OSM). Freed by hand. Fix: a gated row whose next step is a join, and an extract no row uses, count as done. After the 12-14 freeze.
  - Goal: A round of gated rebuilds before one join fits under the 15 GB cap without hand deletes
- T-6852 [P2] {L:world-tooling} Demand rules in one doc with a rules table
  - Context: Her 12-17: demand is spread over 11 docs (about 4,450 lines) that repeat each other; she wants one doc with a rules table like docs/track-rules.md. Landing 1 is in; left, one after another: who travels and calendar, mode choice and capacity, long trips and borders (after T-6730), then counting it like track's. Plan: notes/T-6852-plan.md
  - Goal: Each demand rule lives in one place, and its size can be counted like track's.
- T-6923 [P3] {L:world-tooling} Stuck-browser runner check fails on master
  - Context: checks/runner_fixes.py's 'a stuck browser session costs minutes, not the gate' fixture fails on clean master 167d23c9f (after T-6885 raised the gate game wait to 600 s): hang1 reports no progress for 0 min, 131 s. Cleanup also hits WinError 32 on a browser log. Found by t6920 (r-30d46edf). Decide whether the check or the runner is wrong.
  - Goal: The runner check passes on master again, so a stuck browser in a gate is caught by a check that works.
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
- T-3659 [P3] {L:solve-speed} Contributors' speed-up pull requests
  - Context: You, 2026-11-18: "PRs from caelum418 that have to do with speedups that we should look at". Both ported by hand with credit: 24 (layout about twice as fast), and 23's stations-only fares and once-a-zone logs (tree pr23, same figures to the bit, no saving visible on NYC). Its deferred walking times were left out.
  - Goal: Both replies posted after the sync that carries the ports; drafts in notes/T-3659.md.
  - Other: notes/T-3659.md

## Demand

- T-4074 [P4] {L:loading} Spain blocks the game during football matches
  - Context: You, 11-23: "ok can leave as p4". From T-4071 (feedback 1795377906): Spanish ISPs block Cloudflare's shared addresses during LaLiga matches by court order. anita.garden and data.anita.garden both sit on them; the account server does not. A fallback would be a data mirror plus a page off Cloudflare, 4-6 h plus an upload at every publish.
  - Other: notes/T-4071.md group 3
- T-7241 [P3] {L:loading} {goal:P3} A reached city's bare copy gets the quick path too
  - Context: From T-7080's plan: a city the lines reach that first shows its bare copy (figures with no rail) still waits for the whole save, because T-4359 counts it as loaded. Changing that reverses T-4359; measure first how often a panned city is in that state. About 30-40 min, Astra, after T-7080.
  - Goal: A city the lines reach settles without waiting for the whole save
- T-7521 [P3] {L:loading} Delete the old market drives layout
  - Context: After T-7520's new file is published, drives.rs, marketRule.ts and pack_integrity.py still read tables that hold every place's detours.
  - Goal: One layout to read, once the published data has market-zones.bin
  - Other: After T-7520 and a data release
- T-7560 [P3] {L:loading} {goal:P2} Map drawing keeps less graphics memory
  - Context: The 237 MB more than 0.4.7.4 is probably not real: the speed tool ran 0.4.7.4 with a blank map. About 485 MB on New York; 270-310 of it is accounted for. Known savings: T-7302's later landings free about 16 of the band record's 44 bytes per segment. First read 0.4.7.4 again with its map drawn (T-7306).
  - Goal: A New York sized game settles within 100 MB of 0.4.7.4, or what keeps the memory is written down
  - Other: notes/speed-0.4.7.4-vs-0.5.0.6.md, notes/T-6192.md
- T-7720 [P3] {L:loading} One worker layout in the code
  - Context: The test switches ?split=0 and ?split=all keep two older worker layouts alive. T-6260 may still compare with them; after it closes nothing needs them. Players see nothing. Left by T-7656.
  - Goal: Both switches and the layouts behind them are gone
  - Other: After T-6260
- T-7794 [P3] {L:loading} The browser tab's memory stops growing between versions
  - Context: Unnamed memory grew from about 581 to 750 MB across December's builds (r-75fff466), cause unknown. First fix the benchmark's label: what perf_bench calls native is mostly our own arrays (page, clock, trip workers), so record each one's array bytes and show the browser's own apart (Anita's yes, 12-27). checks/memory-breakdown.mjs already reads them. Then look for the growth.
  - Goal: The cause of the growth is known, and it is gone or worth what it costs
  - Other: artifacts/trainworld/scratch/orchestrator/old-reports-findings.md
- T-7919 [P1] {L:loading} Colored bubbles come early when a save opens (taking, 2026-12-27, agent t7919)
  - Context: Step 1 is in (typical save: colors at 43 s where master took 63, the final at 61 s on both). Left: the smoke's color limit on a first opening (measured 41 s on 3 cores), then step 2 of notes/T-7919.md if its numbers call for it.
  - Goal: First opening shows estimated colors well before the final, which comes at most slightly later
- T-7920 [P3] {L:loading} Trip numbers always belong to the network on the map
  - Context: Players can't open a save over another without a reload; only our own tools do. What a player can hit, rarely: after the game repairs itself from a crash with a line deleted since opening, panels and trains show other lines' riders until new figures come. Mostly removes code.
  - Goal: Figures worked out for another numbering are emptied in one place
  - Other: notes/T-7920-plan.md (the older notes/T-7920.md plans for the wrong case). After T-7922. Opus or Astra, under an hour
- T-8042 [P3] {L:loading} Restarted workers fetch their files the same patient way (taking, 2026-12-27, agent t8042)
  - Context: T-7937 landing 2 (notes/T-7937-plan.md): worker restarts and the clock worker's fixed 60 s limit go through T-7937's one owner for start files; four separate retry loops go. Opus, about 45 min, after T-7827; shares clockClient.ts with T-8006, T-8016 and T-7916.
  - Goal: Every worker's files are fetched by one owner with one retry rule
- T-8083 [P3] {L:loading} {after:T-8081} City trip calculations keep tables only for stations they use
  - Context: Anita said to build it, 12-27. Each city's trip calculation makes tables for every pair of stations on the whole network. On the big player save that is about 235 MB per worker at the peak, for a tiny city too. Plan has both parts, not yet checked by a second agent.
  - Goal: The city part's peak falls on the big save, with the same figures and no slower
  - Other: notes/T-8083-plan.md
- T-8084 [P3] {L:loading} {after:T-8083} Long trip calculations keep columns only for stations they use
  - Context: Anita said to build it, 12-27. Second half of the plan. The long trips' pass peaks about as high as the city part, so a worker's memory falls only when both are done.
  - Goal: A worker's peak on the big save falls by at least a quarter, with the same figures
  - Other: notes/T-8083-plan.md, part B
- T-8085 [P3] {L:loading} {after:T-7302} Keep less of the drawn network in memory
  - Context: On the big save the page's drawn network held 219 MB (12-21) and the clock worker keeps its own copy. T-7302 and the new line drawing already shrink it, so measure both copies again first. Anita asked 12-27 not to lose this.
  - Goal: Both copies are measured after T-7302, and what isn't needed is no longer kept
  - Other: notes/T-7397.md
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
- T-7249 [P3] {L:edit-speed} Held station changes draw their new curve over real track
  - Context: Her 12-20 yes to a-2026-12-20-14 and -15: a built station's change that waits for Construct (platform side, added platform) draws its new curve in blueprint blue, the built track still drawn as is; an unbuilt station on built track marks held platforms 'held until Construct'. Needs a plan after T-6566.
  - Goal: Every change waiting for Construct shows on the map and in the station picture
- T-7695 [P3] {L:edit-speed} Quick numbers for an edit made during a long recalculation
  - Context: Anita 12-24, on deleting the version that no longer runs (T-7656): 'i would liek this sort of feature back in some form later ideally. i think people had it for a bit and liked it when they had it.' It took an Asia edit from an estimated 299 s to 19 s. It needs a new design.
  - Goal: On a big network, an edit made while trips are being calculated shows its own riders within about 20 seconds
  - Other: notes/T-7656-plan.md, T-4220 in ARCHIVE.md. After T-7656
- T-7805 [P2] {L:edit-speed} {after:T-7781} Pointing a waypoint at unused track is quick
  - Context: On the big save, pointing at track the line doesn't use still takes about 57 s on line 227 (piece 5248), and gave no answer in an hour on line 35 (piece 4075), on master too. It holds up clicks. T-7777 made track the line uses quick.
  - Goal: Such a hover answers in under about 2 seconds, with the same answer
  - Other: notes/T-7777.md; first trace which pass takes the time: by reading, the second one, which prices every place with no floor or limit
- T-7811 [P3] {L:edit-speed} Loop hovers search a lap only where it could win
  - Context: Pointing at a new stop on the big save's line 28 (a loop) still takes 50.6 of 69.6 G after T-7744, about 6 s. 92% of it is a lap search run for each of about 100 places to see whether the loop opens.
  - Goal: That hover takes under a third of 50.6 G with the same answer
  - Other: notes/T-7744.md: the idea, and why its first proof fails for a loop that runs both ways (its floor is two laps, the open line one round trip). Waypoints on loops get the same with T-7727 B
- T-7966 [P2] {L:edit-speed} {after:T-8006} Undoing a stop click on a huge save is quick
  - Context: Undoing a stop click on a running line first works out the click's trains, then every line's again: 41-42 G on the big save, 3.6-5.9 G on Connor's Boston. The click itself is answered at once and its trains follow. The plan gives undo and redo that same path, and cancels a click whose train work hasn't begun.
  - Goal: An undo costs no more than the edit it takes back, on both big saves
  - Other: Plan: notes/T-7966-plan.md; counts: notes/T-7778.md (many.mjs)
- T-7970 [P2] {L:edit-speed} {waits:T-7751's second part, then a new count} One search lays all the crossovers a stop click needs
  - Context: Landing 1 is in: a trip's crossovers are laid whole from one search (Boston's line 60 at 5515 from 333 to 249 G a click). Its landing 2 (crossovers that can't be laid aren't offered) is now T-7751 landing 2, notes/T-7751-plan2.md. Left here: count 5515's trial build again after it, then close or say what is left
  - Goal: The trial build at 5515 goes from 173 to about 77 G, same answers
  - Other: notes/T-7935-plan.md, Landing 3 (needs its own short plan file to launch)
- T-7973 [P2] {L:edit-speed} Pointing at a platform trains can reach is quick
  - Context: Landing 1 and part A of landing 2 are in: a station's place is worked out once for all its platforms, and a station trains can't make a round trip through is refused with less searching (9506 36-67% less). Part B waits for T-7970 landing 1 and T-7977: 5515 and 573 still take far longer than the goal.
  - Goal: These answer in under about 2 seconds, with the same answer
  - Other: notes/T-7778.md (counts). Needs a plan from the track lead
- T-8003 [P2] {L:edit-speed} {waits:being built with T-8006} The loop buttons' question lets a waiting click go first
  - Context: Counted in T-7977 on the big save: working out what the loop buttons offer (loop_tiers) never pauses and takes up to 273 G, about 34 s, on line 35 (line 227 204 G, line 89 185 G). A click made meanwhile waits behind it. T-7977 gave hovers a pause between places.
  - Goal: A click waits at most about 2 seconds behind the loop buttons' question
- T-8006 [P2] {L:edit-speed} One long search under a hover holds up a click
  - Context: Left from T-7977. A hover now stops between places, not inside one place's search or trial build. Boston 5515 28 G (about 8 s), its platform 1:0 87 G (23 s); big save, first two places of line 227's waypoint at 5248 71 G (13 s). notes/T-7977.md.
  - Goal: A click waits at most about 2 seconds behind any hover, because a search can stop on the way or is shorter
- T-8020 [P2] {L:edit-speed} Departure checks fail after an edit on two Helsinki saves
  - Context: Found by T-7993: helsinki day-97 and day-99, line 11, stops 317 and 319 off: 'left alone, and its holds moved'; day-99, line 29, stop 687 off: 'late scoped eras differ' (old way only). On master too.
  - Goal: Known whether a line keeps stale holds after such an edit; fixed if so
- T-8021 [P3] {L:edit-speed} Stored route price differs from its search
  - Context: Found by T-7993: on sao-paulo-day-925, taking any of 10 stops off line 17 fails the test build's assert_price, old way and new; one case 1150.53 s against 1151.74 s. See also notes/T-7935.md (a stored route can cost 1-2 s more than the search said).
  - Goal: The two prices agree, or the check allows a difference shown to be harmless
- T-8059 [P3] {L:edit-speed} {waits:the cloud builder, which is on it} Weekend timetable changes reach every train under way
  - Context: Seen in T-8020 (notes/T-8020-diagnosis.md), by reading: LineTables::line_moved compares a missing weekend offset or split with 0, the game falls back to the weekday value. A changed line could be skipped, its trains under way jump once.
  - Goal: line_moved and the timetable read the weekend values through one function
- T-6613 [P3] {L:small-fixes} {waits:cloud builder 2 is building it} Moved trains reset and hold limits on the right day
  - Context: Found reviewing T-6569. Resetting a line's moved trains can leave a timed partner's shift on, if the partner was edited in the last hours. A shift held at its limit can run unclamped when its reference day is a holiday. On a shared holiday some pairs end under 90 s.
  - Goal: Resetting moves also resets timed partners, a held shift keeps its limit, and no pair on a holiday is under 90 s.
  - Other: artifacts/trainworld/claude-reviews/t6569-code2.md findings 1 and 2
- T-7640 [P1] {L:small-fixes} {waits:a player's answer} Bus lines that made money don't suddenly lose it
  - Context: A player on Discord (12-24, version not said): all their profitable bus lines have suddenly gone deep red. No cause found in the recent bus and cost changes.
  - Goal: The cause is known, and bus lines keep their profit when a game is updated
  - Other: notes/T-7640.md
- T-7644 [P3] {L:small-fixes} Editing mid-crossover track updates its level crossings
  - Context: Narrowing or deleting only a middle piece under a crossover over three or more pieces leaves its level crossings as they were until something nearby is edited or the save is reloaded. Found by reading, not seen in a game.
  - Goal: The live game and a reloaded one have the same level crossings after such an edit
  - Other: notes/T-7641.md. Seen 12-24 on Asahikawa before any edit: junctions 2968 and 3978 keep crossings a fresh read has none for (notes/T-7575.md)
- T-7647 [P3] {L:small-fixes} The trip explorer's distance fits the points clicked
  - Context: On a long trip the distance and drive are to the whole far zone, while the map draws a line between the two points: Reggio to Messina says 102 km (they are about 15 apart), Cosenza to Reggio 100 (about 144). Seen by world data, no player report.
  - Goal: Distance, drive and the drawn line are about the same two places, or the panel says which zones they are for
- T-7669 [P3] {L:small-fixes} Loop stop edits respect one-sided platforms
  - Context: Adding or removing a stop on a loop works out the second lap by turning the first one's list around. A station with a platform on one side only can then be asked for where trains have no platform, or be dropped from the lap that serves it. Found by reading. Part b must not land without part d: replacing every_pass alone loses a one-sided stop on the stem. A loop drawn stop by stop gets its second lap from autofill_in, not return_lap (T-7661).
  - Goal: Every stop edit on a loop gives each lap the stops its own track has platforms for
  - Other: notes/T-7661-check.md, parts b and d
- T-7734 [P3] {L:small-fixes} Drop the plainer drawing fallback for lines
  - Context: strokeCache.ts retries drawing in a plainer way when the picture fails (fits, asked, the retry). No report supports that it helps. Judge on the reports of the release with T-7665 and T-7650.
  - Goal: If no report says 'picture 0x' or 'no picture', the fallback is deleted
  - Other: notes/T-7650-plan.md; after the next release
- T-8019 [P3] {L:small-fixes} Three saves open with a track check banner
  - Context: Seen in passing, 12-27: Boston 'I5 routed rows apart' (line 126, node 8427, 3.96 m), and 'I5 drawn gap' there (2 places) once line 94 loses a waypoint (T-7993); trainsworld-sao-paulo-day-925 'I5 parted rails' and 'I5 drawn gap'; caracas-day-45 'I5 parted rails' on Line 1a. Players don't see the banner, but may see lines drawn slightly off.
  - Goal: The cause of each is known, and a gap a player can see is gone
- T-8023 [P3] {L:small-fixes} Moving a train that already left shows no change
  - Context: move_train.rs#move_range starts from the trip as it ran, so on a train already out the value stays 0min and each click stores the same 1 min again as a new undo step. The move counts from the next such departure. Read by T-7242's builder, not tested.
  - Goal: The arrows count from the stored move and the panel shows it, so clicks add up; no new text if it can be avoided
- T-8028 [P2] {L:small-fixes} Moving a train can make its neighbor skip a trip
  - Context: Moving a local or an express can lengthen an unmoved neighbor's trip (602 s in a test). timing.rs floor checks the next departure only for moved trains, so the late neighbor misses its return: a train appears at one end and goes at the other, or, at a set train count, the trip drops silently. notes/T-8024-check.md, end.
  - Goal: After any move every unmoved train makes its next trip, or the move is refused with its reason
- T-8040 [P3] {L:small-fixes} {waits:Anita: it changes a safety hook} The cloud guard mistakes folder names in text for calls
  - Context: Its hook refused three harmless commands on 12-27 because their quoted text named our tool folders. Cases, the change and what must hold: notes/guard-false-alarms.md.
  - Goal: Text that names a tool folder passes, and every real cloud call is judged exactly as before
- T-8049 [P2] {L:small-fixes} A page whose own scripts don't load says so
  - Context: Found by T-7937 (12-27): if the connection drops while the page's scripts load, main.ts never runs and the page stays blank for good. Needs a small separate script that reloads once, then shows a message with a reload button (new player string, drafted for Anita).
  - Goal: A start whose scripts fail to load reloads once by itself, and says what happened if that fails too
- T-8057 [P2] {L:small-fixes} {after:T-8000} Blueprint edits survive a planned move beside them
  - Context: By reading, from T-8000's plan: on blueprint track that has a planned move, elevation and type changes are lost. Example: extend built track, drag the joint, then change the blueprint's elevation. After T-8000.
  - Goal: An elevation or type change on such track is kept, or refused with its reason
- T-8062 [P2] {L:small-fixes} Errors from other scripts don't stop the game starting (taking, 2026-12-27, agent t8062)
  - Context: 13 phone rows in 0.5.2, none in 0.5.1.1: 'page setup threw: undefined is not an object'. Likely in-app browsers' own scripts: the start's error listener takes any window error, and since 0.5.2 the start waits once. notes/phone-setup-error-2026-12-27.md. LoadingScreen.tsx: after T-8049.
  - Goal: Only the game's own errors stop a start, and a crash row says where its error came from
- T-8066 [P3] {L:small-fixes} Points hold while an only line's end is moved
  - Context: By reading, from the fix study 12-27 (finished-figures-plan.md in artifacts/trainworld/review/fix-study-2026-12-27): in the half second before an edit reaches demand, scoreSettled in points.ts may answer idle, so points could dip to 0. Not known whether that reaches the leaderboards. The fare estimate may likewise take an older final figure and vanish early.
  - Goal: Points and the fare estimate never use a figure from before the edit
- T-8078 [P1] {L:small-fixes} {after:T-8074} {waits:T-8017 and T-8074, whose code it changes; its second part Anita's answer (a-2026-12-27-44, with the track lead)} A running line stops when a drawn crossover is constructed
  - Context: Found in T-8074 (notes/T-8074.md, Found not changed): a line already running before the crossover was drawn keeps running while it is drawn. Construct answers 0, then the line is broken and no issue is listed. All 8 cases, before and after T-8074's fix.
  - Goal: The line keeps running after Construct, or Construct says why it can't; the 8 cases are in the test
- T-8079 [P1] {L:small-fixes} {after:T-7775} {waits:cloud builder 2 is building it} Status shows how long builds take and wait
  - Context: Anita 12-27: 'after the fixes are in, lets keep measuring and if it's still longer than expected, keep investigating.' Later builds took 8 min instead of 3 for a day unnoticed. The run records already hold each build's time (notes/T-7775-builds-2026-12-27.md).
  - Goal: handoff.py status gives the last 6 hours' median for first and later builds and the wait for cores, and flags later builds over 4 minutes
- T-8086 [P1] {L:small-fixes} Domestic long trips get their last step
  - Context: Anita 12-27, to the Domestic session: 'oh yes, want', in 0.6; 'also dont want the 1.2x to be applied twice for abroad.' Pipeline only: a domestic_multiplier in longhaul.json on the registry's domestic and each row's fh; FAR_W is shared with trips abroad and stays. Plan: notes/T-8086-plan.md (design in notes/T-7600-plan.md). World data sets 1.2 itself.
  - Goal: The key is in at 1 with its test, so world data can set it to 1.2 in its night run
- T-8087 [P2] {L:small-fixes} {after:T-7775} No compile check just before a filtered test
  - Context: T-7775's plan, next step: the test build finds the same errors, and each check costs 4 to 6 minutes on a busy evening. Builders run one check, before they report.
  - Goal: A builder's edit is tested with one build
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
- T-7678 [P3] {L:other-modes} {goal:T6} A bus route redrawn to a blueprint station stays there
  - Context: Left by T-7544: a constructed bus route redrawn to end at a station that is still blueprint isn't held there once that station is constructed, so a nearer stop can take its end. Also, a route under 400 m with one station near both ends counts it as the start. No player report.
  - Goal: A bus route stays at the station drawn to (blueprint too), and while drawing, the highlight and dashed link show the station each stop will belong to
  - Other: notes/T-7544.md, notes/T-7544-plan.md last section. Preview (from T-7676): bus_quote sends no station today (wasm/bus.rs, app busLinks.ts)
- T-7795 [P2] {L:other-modes} {after:T-7883} Delete the switch that hides the new modes
  - Context: T-7694 hides the new modes behind one set of rules picked at start. At 0.6 the new rules become the only ones, so the switch, its address and its separate saves go. The plan lists what goes and what stays.
  - Goal: The game has one set of rules, the new ones, and no code reads the switch
  - Other: notes/T-7694-plan.md; Plan: notes/T-7795-plan.md. Nothing of hers to keep at the next address (her "no", 12-27)
- T-7883 [P2] {L:other-modes} Cable cars run as a kind of track (taking, 2026-12-27, agent t7883)
  - Context: Six stages (notes/T-7883-track-design.md, Stages): 1 sim kind/cabin/rules (now), 2 towers and prices, 3 drawing, 4 bar icon and tools, 5 trip model, 6 docs and wiki. Anita, 12-26: 'i lean towards making it like a train tbh'. Cable is a track kind, its cabin a train type; prices follow the new design, not T-4336's US$10M a km.
  - Goal: Players can build a cable car line that runs at the designed times and survives a save. Do not close after stage 1; all six stages must land.
  - Other: Plan: notes/T-7883-plan.md. Design: notes/T-7883-track-design.md
- T-7985 [P3] {L:other-modes} {waits:Anita's answer, through the New modes session} Offer to turn old lines into Metro on first load
  - Context: Anita 12-24: 'on first load of old game i think offering to convert lines to metro would be nice yeah. optional.' It lists lines whose stops are under 2.55 km apart on average, with 12 cars or fewer.
  - Goal: The first time an old game opens under the 0.6 rules, the player can turn its close-stop lines into Metro in one click, or decline.
  - Other: Plan: notes/T-7985-plan.md
- T-7999 [P2] {L:other-modes} Maglev track, stations and trains under the next rules
  - Context: Anita put maglev in the plan 12-24: 600 km/h, very dear, strict curves, running cost at world prices. Its other figures are guesses. Published play doesn't change. T-2201 is the old task for it.
  - Goal: A maglev line can be drawn, constructed, run at 600 km/h and saved, and its track is told from high speed at a glance
  - Other: Plan: notes/T-7999-plan.md
- T-8002 [P2] {L:other-modes} The Modes window shows every mode's figures
  - Context: Anita agreed the sheet 12-26: the window with the boxes is also the table of speeds, room, costs and track limits. Today it lists names and boxes only. Next rules only.
  - Goal: A player compares every mode's figures in the Modes window, each read from the game's own tables
  - Other: Plan: notes/T-8002-plan.md
- T-8004 [P2] {L:other-modes} Judge the new modes' numbers on the new long trips (taking, 2026-12-27, agent t8004)
  - Context: Hers, 12-25: 0.6 carries the long trips changes too, and she hopes cheaper upkeep for quiet lines makes up for lost demand.
  - Goal: Four players' games compared before the trips switch, after it, and with the new rules; one proposal to Anita for the final numbers.
  - Other: Plan: notes/T-7581-plan.md, 'Judged on the new long trips'. Run A comes before the trips switch lands.
  - Keep: artifacts/trainworld/scratch/t7995/before-switch/ (runs under today's rules; they can't be made again) until this is done
- T-8016 [P3] {L:other-modes} A game short of cars buys them when it opens
  - Context: Anita 12-27: 'it can just charge them money to be consistent', 'they can go negative?' An update that changes trains leaves some old games short, and the next edit is refused or billed for it. They are bought at opening at the usual price, below zero if need be, with the notice the game has.
  - Goal: A game that opens short of cars buys them then, and no edit is refused for them
  - Other: Plan: notes/T-8016-plan.md
- T-8068 [P2] {L:other-modes} The Lines gear filters by exact type of line
  - Context: Anita 12-27: 'we should be able to filter in lines view exact mode though, like metro vs intercity'. Metro, Train, Intercity and High speed each get a button in Show. Only the Lines view changes: statistics and the map stay. It comes in place of line tags; players' requests are in the notes.
  - Goal: A player shows or hides metro, train, intercity and high speed lines apart in the Lines tab
- T-8070 [P2] {L:other-modes} {after:T-8068} Statistics split metro and intercity from other trains
  - Context: Anita 12-27. The transit share bars and hovers, the trip explorer's shares, station departures and their filter. The map's Show modes and the pool of owned cars stay; a metro line still counts as a train line for achievements. Bars take the icon colors ("nearly identical colors is fine"), with a hover naming each: notes/T-8068.md.
  - Goal: Shares and departures show metro and intercity apart from trains under the 0.6 rules
- T-8071 [P3] {L:other-modes} {after:T-7795} The wiki tells the 0.6 rules only
  - Context: The second, small landing of notes/T-7795-plan.md: the wiki's pages drop today's train types and prices once the switch between the two sets of rules is gone. Docs only.
  - Goal: No wiki page states a rule the game no longer has
- T-8072 [P3] {L:other-modes} {after:T-8034} A tram's share of a train stands in one place
  - Context: TRAM_CARS in demand/api/service.rs multiplies what ridersScale already says, so the same share stands in two places. Send a tram's cars times its ridersScale and delete the multiply. No figure changes. Found writing notes/T-7795-plan.md.
  - Goal: One place says how much of a train a tram is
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
- T-8089 [P3] {L:passing-tracks} {after:T-8028} Locals keep their next trip when an express passes close
  - Context: On lines set by train count that share a merge, a local that waits for an express can miss its next trip: 529 of 8,790 a weekday on the big save, 25 on the typical one. T-8028 mends only trains timed with a moved one. From the track lead; steps in the notes.
  - Goal: Such a local makes its trip unless an express would run through it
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
- T-5887 [P3] {L:map-look} Station bubbles sometimes show a phrase in the local language
  - Context: Her 12-08 ~22:00: 'add local language speech bubbles occasionally to the emoji bubbles at stations.' Now and then a rider bubble at a station shows a short phrase in the place's own language instead of an emoji. Needs a phrase list per language and a way to pick the language from where the station is.
  - Goal: Riders at stations occasionally speak a short phrase in the local language
- T-6944 [P3] {L:map-look} Thin spits stay joined to land in schematic water
  - Context: anson-ryea's open-source PR 54: spits and necks like Sandy Hook break off as islands with the water button on. The patch predates the move to Rust and doesn't apply; T-3872 fixed part of it. First look whether it still breaks (NYC packs offline: a non-US spit), then take only its rejoin guard (Astra, 30-45 min); skip the coast re-fit.
  - Goal: A thin spit of land stays joined to the mainland in the schematic.
  - Other: notes/pr-survey-2026-12-17.md
- T-7628 [P1] {L:map-look} {waits:12-28 evening, two days after 0.5.2 went out} Count lost map graphics after the next release
  - Context: Counted 12-25 on 0.5.1.1 (notes/T-7628-count.md): 98 losses in a running page in 13,432 plays on computers, 7.3 per 1,000 (0.5.1: 11.3), 34 of them repeats. The lighter settings for repeats (T-7759, T-7765) go out with 0.5.2. Count again two days after it, 'graphics context' rows without 'start'. Main cause of first losses not known.
  - Goal: 12 or fewer losses in 3,000 plays, and no player stuck in a loop
  - Other: Plan: notes/T-7628-plan2.md; notes/T-7628.md, notes/player-bugs-2026-12-24.md
- T-7719 [P3] {L:map-look} Smooth panning with blueprints on the map
  - Context: A player with 116 lines and Intel UHD 730 graphics says the map lags on pan and zoom while blueprints are placed. No cause found; T-6946 looked at the same lag without blueprints.
  - Goal: Panning is as smooth with blueprints down as without
  - Other: Report 1798128301, notes/player-bugs-2026-12-24.md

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
- T-6187 [P3] {L:track-drawing} Ghost on a tight curve matches the track it lays
  - Context: Her 12-11 playtest: on really tight curves the ghost's band and its track lines disagree, or the band cuts across the existing line; the placed blueprint is fine. Cause unread; leads in notes/triage-2026-12-11-1630.md. Needs one reproduction; about 60-75 min.
  - Goal: The ghost on a tight curve draws where the track will go
  - Other: notes/triage-2026-12-11-1630.md
- T-6450 [P3] {L:track-drawing} Type platform count and track count when placing
  - Context: Her 12-13 request: 'we should be able to type platform count when placing stations, and track count when placing track. nwe feature request. not that important.'
  - Goal: Placing a station or track, the player can type its platform or track count
- T-7302 [P2] {L:track-drawing} {goal:L3} The old line drawing is gone from the code
  - Context: The old half of the band record and the dead shader terms go (landing 2), then the middle pull and shared_mid (landing 3). The 44 bytes a segment are the whole band record: landing 2 frees about 12 of them, landing 3 another 4.
  - Goal: One line drawing in the code, the ?places switch and shared_mid column gone, with nothing changed on the map
  - Other: notes/T-7302-mockup.md, notes/T-7425.md
- T-7619 [P4] {L:track-drawing} Changing a station re-lays its joining track smoothly
  - Context: Set aside by Anita on 12-24. Widening or narrowing a station slides the track joining it sideways, which can leave a bend at about 1 station in 140. A smooth curve costs about 120 lines and could refuse deleting a station. Come back when the slide can go from loading too.
  - Goal: After any station edit the joining track is one smooth curve, with no sideways slide left in the code
  - Other: notes/T-7619-plan.md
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
- T-7592 [P2] {L:releases} Last two New York checks and old Rust tests go (taking, 2026-12-27, agent t7592)
  - Context: Left: checks t1174 and edit-size, the AWS timing runs, and Rust tests that only run on request. t1174 finds trips 61 off, of 7.6 million, after a crashed calculation is replaced; cause unknown. Its patch and logs: artifacts/trainworld/scratch/t7592. Anita 12-23: get rid of any tests that only look at New York.
  - Goal: Nothing judges the game on New York's real network alone, and trips come out the same after a calculation restarts
  - Other: notes/T-7590.md. After T-7481. Also the noise limits in tools/perf_compare.mjs, measured on New York. From T-7410: if the line-order test stays, it reads the save given with --save and its scale is checked. From T-7424: the seven tests reading the missing nyc_real_track.json are deleted or moved to a player's save; if deleted, say what still checks the trip explorer and ferries on a big network
- T-8080 [P2] {L:releases} Speed comparisons and cloud timing runs use the typical save
  - Context: Landing B of notes/T-7592-plan.md, split from T-7592: AWS runs and perf_compare's normal ranges use the typical player save, the fuzz run goes. tools/aws/guard.py is a safety hook and stays as it is without Anita's word (T-8040).
  - Goal: No timing run or range is measured on New York's network
- T-8081 [P2] {L:releases} {waits:T-8034, which changes the same test files; then cloud builder 2} Rust tests that only read New York's network go
  - Context: Landing C of notes/T-7592-plan.md, split from T-7592: seven demand tests that read a missing file, nyc_day and the Woodside test go; five drawing tests take --save. No game code changes but one test-only switch.
  - Goal: No Rust test reads nyc_real_track.json or judges on New York alone
- T-5456 [P4] {L:track-simplify} Line variants for branches and short trips
  - Context: Her 12-14 wish; 12-25: 'line variants is like a p4 some day thing to think about again'. Its 0.5 half, end loops both ways and terminals with several platforms, came without variants. Design and her words: notes/T-5456.md.
  - Goal: Branches and short trips of one line show and run as one line
- T-7751 [P2] {L:track-simplify} One function for a crossover's place, time or refusal (taking, 2026-12-27, agent t7751)
  - Context: Landing 1 is in. Landing 2 is planned: the search offers a turn only where its crossover fits, which takes in T-7970's landing 2. After it and T-8017: offers after track is drawn (T-7769), and what is left of T-7406, T-7338, T-6903 (notes/T-7751-plan2.md, last section). Plan: notes/T-7751-plan2.md
  - Goal: One function gives place, time saved or reason; the game finds room wherever the player's own tool does; after any edit a line gets its needed crossover and quicker offers.
  - Other: notes/T-7746-crossovers.md family 2; compare with T-7727 landings B and C first; a direction change lays no crossover (Anita 12-26, T-7497 closed). Landing 3 (from T-7962): fit crossovers with 20 m free where it wants 28; the 4 saved lines in notes/T-7960.md
- T-7748 [P3] {L:track-simplify} Bus stop hover asks the sim, like train stops
  - Context: The app (map/busStopPick.ts) and the sim (track/bus.rs, hand_stops) each decide where a bus stop may go; T-7208 and T-7215 came from that. The app measures the 50 m gap straight, the sim along the road, so on a route that doubles back the hover can refuse a stop the click would take. Look at what T-7866 leaves first.
  - Goal: The hover is the click's dry run and the app's own copy of the rule is gone
  - Other: notes/T-7746-drawing.md family 4
- T-7754 [P3] {L:track-simplify} The sim says which region a charge belongs to
  - Context: From the bug fix review (T-7746): after a paid edit the page compares the map before and after to guess where the money went. First check the sim can list costs by place for every kind of edit. With or after T-7236.
  - Goal: The page's before and after comparison is gone (about 100 lines fewer) with the same money per region
  - Other: notes/T-7746-app-state.md family 3
- T-7756 [P3] {L:track-simplify} A line's boardings are stored one way
  - Context: From the bug fix review (T-7746): both directions are added together or listed one after the other, and some 30 places must know which. Medium risk, medium to large, so last of the five. T-7753 moved part of this into the sim 12-26: count the readers again first.
  - Goal: One layout for boardings, with no reader asking which it has
  - Other: notes/T-7746-app-state.md family 5
- T-7758 [P3] {L:track-simplify} Pasting an old blueprint uses the save's own repairs
  - Context: From the bug fix review (T-7746): paste keeps its own shorter list of the repairs a save gets when it opens, so T-7381 was written twice and T-5706 had the same cause. No test pastes a real 0.4 blueprint: that test comes first.
  - Goal: One function repairs old track for a save and for a paste
  - Other: notes/T-7746-saves.md family 2
- T-7761 [P3] {L:track-simplify} One list of crossovers a planned station will remove
  - Context: From the bug fix review (T-7746): that fact is handed through a dozen functions in two forms. About 55 to 85 lines fewer. An out-of-date list would fail quietly, so it is worked out where it is read or checked by a test.
  - Goal: One shared list replaces the two forms, with nothing changed for players
  - Other: notes/T-7746-stations.md family 2
- T-7763 [P3] {L:track-simplify} The delete tool asks the sim where a delete stops
  - Context: From the bug fix review (T-7746): the page works out the stretches a delete takes in about nine small functions with their own 4 m and 7 m margins, and the sim decides again. About 160 app lines out, 100 in. After T-7762 and T-7667.
  - Goal: The sim sends each piece cut into its stretches, and the page's copies are gone
  - Other: notes/T-7746-app-rest.md
- T-8017 [P1] {L:track-simplify} Waypoints stand in the line's own lists of stops (taking, 2026-12-27, agent t8017)
  - Context: Anita 12-27: a waypoint should be just like a stop. Landing B of T-8011's plan, after A (T-8011: one type holds a line's stops and waypoints). Opus, about 3 h. Its check (notes/T-8011-check2.md) found loading, pasting and five carry cases to settle first. Plan to come: notes/T-8017-plan.md.
  - Goal: A waypoint is an entry among a line's stops, and edits keep it where the player put it
- T-8050 [P1] {L:track-simplify} {waits:T-8017, whose code it changes} A line is one circle of stops, with no ends
  - Context: Landing C of T-8011's plan (outline at the end of notes/T-8011-plan.md), after T-8017. Anita 12-27: get rid of the end of a line. Today a normal line is still a way out and a way back that store each end stop twice. Needs its own plan, checked. Opus.
  - Goal: No edit asks whether a stop is an end, and an end stop is stored once
- T-8054 [P1] {L:track-simplify} {waits:T-8050, whose code it changes} Edits name a stop by its place in the circle
  - Context: {after:T-8050} Landing C2 of notes/T-8050-plan.md, section 15: Ring, cut and the end twins of open lines go, and an edit that names a place changes the one list, waypoints and all. About 220 lines out, 90 in. Opus, 170 min.
  - Goal: No edit asks how a line's end is stored
- T-8055 [P3] {L:track-simplify} A loop's first stop is stored once
  - Context: {after:T-8050} Landing C3 of notes/T-8050-plan.md, section 16, after C2: its first step (20 min) may close it as not worth doing. Opus.
  - Goal: Built, or closed with the reason
- T-8065 [P3] {L:track-simplify} {after:T-8054} A line's way back keeps no second stop list
  - Context: From the 12-27 study of fixes (T-7902, T-7500, T-7508, T-7554, T-7661). RoutedBack.stops repeats what return_rows works out, and readers that mean one way match the merged LineData.stops. The app shows one row per merged stop, so that contract is settled first. Needs a plan by the track lead, starting with a count of readers. Opus.
  - Goal: Code that means one way reads that way's own stops, and none are stored twice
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
- T-6906 [P3] {L:track-rework} Snap beside any single track
  - Context: Her 12-17: 'i'd like to be able to snap next to any single track. really. including like passing tracks.' T-6905 did most of it: new track lies clear of the outermost track. Left, by reading: with a passing track on one side only, new track on the other side, or further along, lands too far out (wasm/beside.rs, trackSnap.ts).
  - Goal: Snap beside works next to any one track of a piece, passing tracks included.
  - Other: notes/her-playtest-2026-12-17-evening.md
- T-7125 [P3] {L:track-rework} Switchback stops with trains leaving the same way
  - Context: 1 report with pictures, 12-15: at a Hakone-style switchback station one train never leaves, then vanishes. Reach: few. Get the save from the player if possible.
  - Goal: At a switchback station every train leaves the way it came in and none vanishes.
- T-7134 [P3] {L:track-rework} A platform on a two-way track serves both directions
  - Context: Her 12-19: 'i think ideally it would do both. how much complexity would that add? if its not easy lets just do whatever is simplest for now'. R17 says such a platform serves both; on a 3-track bundle's two-way middle track the code serves one. Plan first; if not simple, keep today's and reword R17, with her OK.
  - Goal: A single platform on a two-way track serves trains both ways, or R17 says what the game does
- T-7256 [P3] {L:track-rework} Shift-click makes a stop one way on loop lines too
  - Context: Her 12-20 yes (a-2026-12-20-25): 'shift click should be consistent and i dont see a reason why it shouldn't work here. not high prio'. On a loop run both ways the click already takes one way off, but the hover gives no hint, and a stop left on the way out can't be set back (wasm/lines.rs). One-way loops need nothing.
  - Goal: Shift-click makes a stop one way on any line, loops included
- T-7469 [P2] {L:track-rework} Newer saves also list lines that stopped while loading
  - Context: Folds in T-7570: games converted in the first v0.5 beta keep about 100 stopped lines no card names (notes/T-7570-plan.md). Her 12-22: yes to a card for every save. Today a line that stops while a current save loads goes unnoticed. The wording and two questions go to her.
  - Goal: A line that stops while any save loads, or that the beta's conversion stopped, is named on the card
  - Other: notes/T-7429.md. Needs a plan Plan: notes/T-7469-plan.md (checked, pass with fixes). Wording and two questions go to her
- T-7549 [P2] {L:track-rework} {goal:S1} {waits:T-7751, which may fix part} Every line runs on the premade real networks
  - Context: 6 of 1,838 lines stop when a new game opens (12-26; 30 on 12-23): Hong Kong 19, Berlin 43, 131 and 132, Osaka 3, Fukuoka 9. Built again from today's sources more stop, since the builder adds a turnback and then refuses it for a curve too tight. After T-7751, which may fix part.
  - Goal: All 1,838 lines on the 41 real networks run at start and on rebuild; Hong Kong 751, 751P and 761P go straight around Hang Mei Tsuen and Tin Shui Wai
  - Other: Found by T-6338; logs scratch/t6338/resave-all-1.log and -2.log; Berlin 43, 131 and 132 run with one track both ways near the end, the builder can do that itself (ends in notes/T-7497-plan.md). Hong Kong 751, 751P and 761P (from T-7682): for two of the three the track joins facing the wrong way, not a missing join (notes/T-7558-trace.md section 7)
- T-7781 [P1] {L:track-rework} {after:T-8017} Stops and waypoints share one hover and click path
  - Context: Anita 12-24: 'make waypoints consistent with stops so that we stop having to implement things twice'. Picking, pricing and hovering are written twice, so a waypoint shows no refusal reason or 'trains will reverse' before the click, and the buttons on stop rows show no route.
  - Goal: A waypoint's hover shows its route, any refusal reason and trains reversing, by the code stops use, and the second copy is gone
  - Other: notes/one-stop-model-plan.md landing 2; Plan: notes/T-7781-plan.md. Two cases for its new plan (from T-7556): an unreachable station says so on a broken line; with Shift the hover says only what the click does (T-7793)
- T-7783 [P2] {L:track-rework} {after:T-7781} One message adds, drops or moves a stop or waypoint
  - Context: The app sends different messages to the sim for the same act on a stop and on a waypoint, so undo, refusals and previews are handled twice. Last step of making them one thing. The stop removal guard, kept once in the line panel and once in the group view, folds in here too: a quick second click is queued in both (notes/T-8031-plan.md).
  - Goal: One message serves both, and the waypoint versions are gone
  - Other: notes/one-stop-model-plan.md landing 4; after T-7727 B
- T-7911 [P3] {L:track-rework} Terminals work the way players expect
  - Context: Anita, 12-26: a big part of the remaining track complaints, not urgent, for a later update. A line's end uses at most two platforms even where A says any platform, and one where trains turn past the station. 0.5.2 only explains it. Players' words and what the code does: notes/T-7911.md.
  - Goal: A design for you first: which platforms trains use at a line's end, and what the Terminal upgrade is for
  - Other: notes/T-7911.md
- T-7958 [P2] {L:track-rework} {goal:T1} The placed-track check also watches height
  - Context: After each edit on 8800 a check notes track that moved, but it only compares sideways positions. Cuts near a ramp slid the ramp up to 32 m and nothing noticed until Anita's Edinburgh line broke (12-26).
  - Goal: On 8800, an edit that changes the height of track it didn't edit is noted the way a sideways move is
  - Other: sim/src/track/invariants.rs (I3); needs a short plan from the track lead
- T-7961 [P3] {L:track-rework} Crossovers where trains must turn away from a stop
  - Context: Some lines detour 30 to 300 km because the short way needs a train to pass a junction, turn on plain track and come back over a new crossover. The game never tries that; drawing it by hand works. 7 of 26 lines looked at (notes/T-7681-plan.md).
  - Goal: These lines get the crossover or an offer of it, or the message says where to draw one
  - Other: notes/T-7960.md; needs a change to rule R80, so its wording goes to Anita with the plan
- T-8000 [P3] {L:track-rework} No blueprint edit moves or shortens a built station
  - Context: From T-7885's review, by reading: dragging a corner or an end of blueprint track moves a built station that stands along it, for free, and changing the track's type (rail to tram) shortens its platform. Built stations at a piece's own end are safe.
  - Goal: A blueprint edit leaves a built station as it is, or refuses and says why; one rule for level, shape and type
  - Other: artifacts/trainworld/review/t7885-T-7885-code-written-20261227071721698714-neon.md, point 4 and 5; the track lead plans it, after T-7885
- T-8074 [P2] {L:track-rework} {waits:cloud builder 1 is building it} A new line isn't sent back past a drawn crossover
  - Context: From T-7229's list of misread places (notes/T-7229-diagnosis3.md). By reading, not run: a planned line turns back against the track past a crossover drawn but not built, and may stop running once it is constructed. Step 1 is a test on master; if it holds, close. Opus, about 60 min.
  - Goal: A line made beside a drawn crossover still runs once both are constructed
  - Other: Plan: notes/T-8074-plan.md
- T-8090 [P3] {L:track-rework} {after:T-7751} Drawn crossovers between two kinds curve as the slower kind
  - Context: From T-7751: a crossover a player draws between two kinds of track is checked with the larger radius (manual_crossover.rs xo_room, 50 m for high speed) but laid as the slower kind (25 m for regular), so some that would fit are refused. No player is known to have hit it. Ask TrackKind::slower, as automatic ones do.
  - Goal: A drawn crossover fits wherever its track would really fit
- T-6352 [P3] {L:timetables} A train held behind another line's train shows as held
  - Context: From the flicker diagnosis (notes/flicker-2026-12-12.md): her new line's first train stood 15 minutes behind another line's train at the shared Palam Village platform, while its timetable showed it gone. A display lie, not a flicker.
  - Goal: A train held at a shared platform shows as waiting, and its timetable agrees
- T-7171 [P3] {L:timetables} Trains vanish when a timetable is set
  - Context: Report 1797626721-14486a66 (12-18, Japanese, picture): unexplained long stops, and trains disappear when the player tries to set a timetable. Reach: few. Ask for a save; may share a cause with T-7125.
  - Goal: Setting a timetable never removes a train, and no train stops longer than its timetable says.
- T-7791 [P3] {L:timetables} Timetables let trains pass each other on single track
  - Context: Anita 12-24: 'timetables: yes i think so'. Her own idea, split off the old timetable task: on single track with passing places, a timetable is arranged so trains in opposite directions meet at stations. Today the game counts a line's two directions as one stream and leaves out waits for a meeting (T-3526). Needs a design first.
  - Goal: A player can set a timetable on a single track line where trains meet at stations with room to pass, and trains run that way
  - Other: DECISIONS.md, T-3526; design to Anita before building
- T-5640 [P2] {L:real-networks} Small data gaps in Helsinki, Seoul line 6, Dublin airport
  - Context: Three data gaps. Report 1796233497 (12-02): Helsinki bridges missing from the road network. Report 1796189996 (12-02): Seoul line 6 Eungam loop missing in the real world network. Report 1796048534 (11-30): Dublin airport is only an errand and work place.
- T-8073 [P2] {L:real-networks} Trial build of about 40 new real networks
  - Context: Anita 12-27: 'yeah lets do both', the process streamlined first. pipeline/realauto.py builds Sydney, Melbourne, Chicago (players asked), then the biggest rail cities not in the game yet. Nothing ships. An agent compares each with the operator's or Wikipedia's list; failures are grouped by cause. How, and what to report: notes.
  - Goal: She sees which cities come out right on their own, and what stops the rest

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
  - Context: Step 1 is in: demand-worldwide.md is a third shorter. Left from notes/T-7697-plan.md: row C (the country sections and Tier 0, into a pipeline doc) and steps 2 to 5 (ui-inspectors is T-8063; then ui-panels, ui-map, demand-runtime and architecture; ui-building and code-map; last track-and-service, which splits into seven files).
  - Goal: An agent finds the rules for its part of the game in one short file
  - Other: Cut plans in notes/docs-review/*.md. After T-7696
- T-8064 [P3] {L:cleanup} {waits:t8017 and t7883, which hold its test files} Saves leave the repo
  - Context: Anita 12-27: 'would generally rather saves not be in the repo.' 13 .save files are tracked. Five are read by no code (T-125-northeast, on tools/opensource/export.py's list; T-6111-helsinki-day105, in docs/test-scenes.md; three in notes/T-3444-design/saves). Eight are read by checks or sim tests, so agent trees need another place to read them from.
  - Goal: No save is tracked, checks and tests still find theirs, and docs name the new place
- T-6456 [P2] {L:code-health} Code health run 12-13, drawing, found and fixed by Neon
  - Context: Code health, drawing area: finding 9 in notes/code-health-2026-12-13-drawing.md is left, filed under its own id when picked up; Done: 3, 4, 6 (T-7309), 7 and 10; 5 isn't worth it (T-7394). 1, 2 and 8 wait for the schematic freeze.
  - Goal: The drawing findings worth doing are fixed, one landing each, or filed with why not
- T-7457 [P3] {L:code-health} Small twin functions in the track code fold
  - Context: Finding 9 of the 12-13 track review: pairs in net/move_plan.rs, net.rs and net/stations.rs, about 25-70 lines (re-read 12-22: notes/T-6455-findings-1222.md). Also about 60 lines T-7546 left: MovePlan.off by members, not group roots (notes/track-lead.md, her 12-23 entry on planned moves). After T-7436, T-7454 and T-7546, which hold those files. Also T-7808's two island pair loops, wasm/wedge.rs join_island_pairs and station_islands_list; they differ on purpose, so the shared one takes that as an argument.
  - Goal: Each pair is one function, with nothing changed for a player
- T-7992 [P3] {L:code-health} Take the two unused times out of the line setters
  - Context: Since T-7928 a line's stop and turning times come from its type. set_line_with_trains, set_bus_line and set_ferry_line still take both, read by tests alone, in about 100 test files. A scripted sweep, no player effect; do it when few trees hold sim tests.
  - Goal: The setters take no times, and tests that need odd ones say so in one place.
- T-6581 [P2] {L:checks} {waits:cloud builder 1 is building it} A line keeps its fares and history through a reload
  - Context: Anita 12-14 asked for a small long run, since past fare bugs showed only after long play. Today fares depend on edits and reloads, not on days; four of six old bugs are caught nightly. Left: a deleted line shifts the numbers in a save, and multiples and money history must follow (0.4.7).
  - Goal: A one-second test, run nightly, fails when a multiple or money history lands on another line after a reload
  - Other: notes/T-6581-plan.md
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
- T-7323 [P3] {L:checks} Judge the Helium reads of 20 simulation plans
  - Context: Her yes 12-20. Three quick reads per simulation plan (undo, old saves, other readers): artifacts/trainworld/gemini/helium-read-*.md, tally in notes/T-7323.md. Keep them only if first reviews with a plan change fall from 30% to under 20%; else delete the step.
  - Goal: The step is kept or deleted on its numbers after 20 plans
- T-7377 [P2] {L:checks} Paused world runs start again when the landing ends
  - Context: Landing B of notes/T-7366-plan.md. A world run paused for a landing waits for somebody to write 'landed'. Tie the pause to the landing's process, so the job is ready again when it finishes, fails or dies. Starts after T-7324's verdict on 12-24, since both edit the same code. Astra, about 75 min, and an Opus review.
  - Goal: Nobody has to remember to restart a world run after a landing
  - Other: Plan: notes/T-7366-plan.md, landing B
- T-7524 [P3] {L:checks} {goal:T7} Drawn crossovers that are not real track are counted
  - Context: Where two-way single track meets double track, the map can draw a grey diagonal to the double's other track that can't be selected or deleted. The held saves check counts such links only between two multi-track pieces, so nobody knows if any save has one.
  - Goal: The check counts them where single track meets a double too, and each one found is real track or gone
  - Other: leads_at in ends.rs, diagonalLeads in checks/held-saves.mjs
- T-7715 [P3] {L:checks} A docs-only builder can start while track code is held
  - Context: brief.py --files none counts as no files named, so overlap.mjs refuses the start whenever another tree holds save.rs or net.rs. On 12-24 two docs jobs waited hours for that. Also (from T-6608): gates.mjs --deletes should pass a plan that deletes nothing, both as "none" and as an empty list.
  - Goal: A job that says it touches no code starts at once, and gates.mjs --deletes passes a plan that deletes nothing (both "none" and empty list)
  - Other: checks/overlap.mjs, the hotspots rule
- T-7775 [P1] {L:landings} Builders wait far less for Rust builds
  - Context: Each tree keeps its own build folder (landed 12-27). Left: judge the wait on a normal evening from the run records; builds meet the target, queueing for cores (7-14 min) still delays tests.
  - Goal: A Rust change's tests start within about 3 minutes on a normal evening, and a one-function edit's test build takes at most half of what it did
  - Other: notes/build-waits-2026-12-24.md (being written)
- T-7779 [P3] {L:checks} No false moved rail alarm after a delete
  - Context: Deleting a stretch beside a planned branch raises the red rule banner (I3, a rail moved 62.5 m) in dev builds and on 8800, though nothing moved: the cut at the branch probably reuses the deleted half's id. Players see nothing, but it misleads testing.
  - Goal: That delete raises nothing, and a rail that really moves still does
  - Other: notes/T-7762.md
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
- T-8061 [P3] {L:checks} The speeds self-test of t4153-net catches its own fault
  - Context: T-7302, 12-27: on asia, seed 1, it passes on another message (T-3896: 9573 phases laid out by line against 9132 counted) with no train speeds kept. Not checked on master. No player effect known: the tables are then read whole.
  - Goal: It fails only when speeds are kept wrongly, and phase tables match their count after a line goes
- T-7936 [P3] {L:landings} Drop the bridge for old copies of cores.py
  - Context: T-7931 left three things for trees that still run the old cores.py: the in-use row, cores.py total, and pins in twpaths.ledgers. perf_compare.mjs also still handles an unfair mark nothing sets now. About 5 minutes, once every tree from before 12-26 17:15 has rebased or gone; cores.py lands by hand.
  - Goal: cores.py has one way of working
  - Other: notes/T-7931-plan.md
- T-8033 [P3] {L:code-health} {waits:cloud builder 2 is building it} Tests hold when the city in view is calculated
  - Context: The planned rebuild of the DemandClient modules is dropped: 25 fixes in 14 days read, no common cause (notes/T-8033-plan.md). Five of seven faults about when to calculate landed without a test; T-7305's reached 0.5.0.4. Four cases in demandKept.test.ts, no production lines. Sonnet, about 35 min, before T-7241.
  - Goal: Putting each of the three old conditions back makes a test fail
- T-8034 [P3] {L:code-health} Replace 11 ordered network setters with one NetIn struct
  - Context: notes/code-health-2026-12-27-demand.md finding 2 (open since 11-28 #2): one network field crosses app/src/workers/ (demandClientCores.ts, demandProtocol.ts, demandClusters.ts, demandCache.ts, demandWorkerTools.ts; 11 set_* calls) and sim/src/demand/ (api.rs, api/setup.rs, api/service.rs, everyday.rs, intercity/exports.rs, intercity/setup.rs). Add NetIn, set_inputs per population, and a DemandNetwork-to-canonical check; drop stray set_stairs comment.
  - Goal: The 11 ordered set_* calls, duplicated Rust network input copies, unchecked canonical() field list, and orphaned set_stairs comment are gone.

## Waits on a rebuild
- T-3270 [P3] {L:airports} Eurostat airport passengers for Europe
  - Context: Eurostat avia_paoa gives passengers by airport per year, a published source beside Wikidata. Her 12-13: fold in players' reports that airports and tourist spots feel too low (1797028617, 1796768698, 1796828130).
  - Other: notes/T-2896.md
- T-5904 [P3] {L:airports} Changi and Fukuoka airport points
  - Context: Discord bug reports (triage 12-09): Changi has a second airport demand point on a runway; Fukuoka's two terminals are placed apart. Data fix. artifacts/trainworld/scratch/triage/triage-2026-12-09.md
  - Goal: Each airport's demand points sit at its real terminals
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
- T-8027 [P2] {L:region-redraws} {waits:the world data orchestrator} Places have everyday names, not official ones
  - Context: The 36 hand-set names and Sochi's alias go into zone-names.json, one run of zone_aliases.py, a freeze and sync, then the Japanese and Chinese names for the 89 zones (notes/T-8027-plan.md, Order)
  - Goal: A place around one city has the city's everyday name, any other its area's without the kind of authority; no two in a country share a name
  - Other: She sees old -> new for the 20 biggest and anything doubtful. notes/T-1995.md
- T-8039 [P3] {L:region-redraws} {after:T-8027} Indian zones carry their main town's name
  - Context: Found planning T-8027: many Indian zones carry the name of one small block or tehsil that isn't their main town, such as Airayan (1.8 million people), Bibhutpur (2.8 million), Zikzak, and Chamaria, whose biggest town is Barpeta. The names are plain words, so T-8027's rule for official names doesn't touch them. notes/T-8027-names.md, last paragraph.
  - Goal: Each Indian zone shows the name of the town or district people there would say, and no two share one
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
- T-8069 [P4] {L:small-fixes} {waits:cloud builder 2 is building it} Four outdated statements about demand in docs and comments
  - Context: From shortening demand-worldwide.md, listed with the right values in notes/T-7697.md: zones.md:525 (weekend commutes), network.rs:80 (island change), enrich_medical.py:26 (decay), upgrades.ts:20 (station building change). Nothing a player sees.
  - Goal: Each says what the code does
- T-8077 [P4] {L:small-fixes} {after:T-7795} Unused testing options leave the page address
  - Context: Anita 12-27: 'yeah lets do both'. About 24 names app/src reads that no check or tool uses. Each needs a look (docs, notes, unit tests, use by hand); one in doubt stays. The list is in the notes.
  - Goal: Every option the page reads is used by something
- T-8082 [P4] {L:small-fixes} Four more texts say train for buses and ferries
  - Context: Neon, reviewing T-8060: tripInspector.crowdingTip ('Once a train is 70% full'), marketTrip.averageTip, marketTrip.noTrain, and upgrades.waitingDoesAll (tram or train only). A player with a crowded bus or ferry route sees them.
  - Goal: Each names what the ride is, with the words T-8060 uses
- T-8088 [P4] {L:small-fixes} {after:T-8049} A small logo on the blank page while scripts load
  - Context: Anita 12-27, asked if she wants it on slow connections: 'uhh.... sure maybe'. From T-8049's plan: the page is blank until the scripts arrive. In index.html itself, no script and no new download; no text. After T-8049.
  - Goal: On a slow line the page has the logo at once, and it goes when the game draws
- T-7850 [P4] {L:track-rework} Lines find a shorter way by themselves
  - Context: Anita 12-25: 'find a shorter route button is a bit clunky and ideally we would jut automatically do it at some pt'. The button is dropped. Counted 12-26: 4 of the 10 held-save lines with a detour lose it once the game may lay its own crossover, and nothing says so until the line is edited. Existing track is T-7960.
  - Goal: A line with a long detour gets a shorter way without a click, where one exists
  - Other: notes/T-7681-plan.md, notes/T-7847.md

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
