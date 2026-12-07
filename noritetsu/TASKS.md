# noritetsu tasks

Open work, by priority (P1 now, P2 soon, P3 later). A finished task is deleted and gets a line in HISTORY.md.
`B#`, `S#`, `O#` are items in `../artifacts/noritetsu/review-2026-12-02.md`.

## P1

- N-003 One-way pairs and tram stop snapping, then rebuild
  - Context: Luas Green Line came in two pieces (user report 12-02). SNAP_ALONGSIDE on everywhere and stop-word duplicate merge are in build_model.py, uncommitted; B11, B4 (carry line ids), O11 (borders cache) being added. Trial and rebuild wait for her go on compute.
  - Goal: changed countries rebuilt, every moved line more right, data deployed.
- N-004 Server fixes in one shonei-server deploy
  - Context: S2 (trip stars in public views), S4 (refuse odd ride ids), B6 (keep totals when none sent), S6-S11 (mail, login, sign-up, storage, limiter, confirm link), API doc's first-sign-in rule. Her yes 12-02 to prepare; deploy waits for her.

## P2

- N-005 Cross-border stations and outlines (B8, B24): build_regions only, no country rebuild.
- N-007 Rest of the smaller page bugs: a stars-only import's undo bar reads "Imported 0 rides" (needs a message); after a failed shape fetch B7/B13 recover only on the next ask (review 12-03, minor); the B26 Australian 99.9% fix is unconfirmed (stop-to-stop rides leave 0.76-15 km unridden on Bairnsdale/Dennington, not the under-1 m sections); B16 (needs build_regions totals) and B18 (stars and list orders need changed-at times; until then stars that undo removes come back from the account on sync). The rest was fixed 2026-12-03, uncommitted.
- N-008 Straight chords that credit nothing (B10, 2,400 km) and the timetable check (B14). Build changes; rebuild.
- N-009 Speed for heavy users (O3, O4, O7): per-country totals, along.json only where there are rides, search.

- N-011 Same-named tram stops on different streets merged into one station
  - Context: DUP_RADIUS_M (500 m) folds e.g. Toronto's two "Dufferin Street" stops (Queen and King) into one record, so a stop is drawn on the wrong street. Splitting moves station ids (aliases carry them). After N-003's rebuild.
- N-013 jp twin test: the OSM Tsurumi Line now ships beside the register's (6.3% longer, just past the 6% twin limit); 29 near-twins already ship in jp. Look at the twin test itself (N-003 trial, HISTORY.md 2026-12-02).
- N-014 Australian register track lines that can't reach 100% (data): Bairnsdale's graph split at the Avon River bridge (au:621/au:624 end at different nodes), Dennington's isolated au:482 (0.758 km), Sydenham's 1.3 km of stopless spurs off non-station junctions (maps-cd: leave the page rule; fix in data). Probes in maps-cd's scratchpad n007 (steps15-17.js).
- N-016 New-lines refresh, run when she asks (her 12-03: "i will manually ask for a new lines refresh ... every country but ... by country so that if a country doesnt have any new lines we dont need to rerun it")
  - Context: each country is frozen at its Geofabrik extract (India: india-261002 OSM, NTES feed ~Nov 2025). Plan: one command; per country, ask OSM (Overpass, or Geofabrik's daily diffs) whether any rail route relation or station changed since that country's extract date; only those countries get a fresh extract and rebuild. Report: new, gone and changed lines per country, plus the ride check (every station pair of the live data still placeable, maps-cd's scratchpad ridecheck/check3.py with the agent's fixes, moved into tools/) as a gate. Register-only countries (jp N02 etc.) check their source's date instead. Deploy on her yes. Start after the 12-03 data deploy lands. First ask: Bengaluru Pink Line (her 12-03; the Yellow Line is already in).
- N-015 Import undo within about 5 s of an import, before its save goes out, can remove a star another device set just before (removal dated import+1 ms). Fix: until the import has reached the account, undo restores the pre-import time (or none). Review 2026-12-03, low.
- N-017 Faster builds, same output (her 12-03 ask). 12-03: 8 changes landed uncommitted (rinf, along, us/au_register, ownership; ru build_model 3,471 s/17 GB -> 827 s/4.3 GB, byte-identical on 7 countries); left: build_model.py items (rejoin cache, TrackGraph loops, place cumulative lengths) after its commit, au per-line loop (results: artifacts/noritetsu/build-speed-results-2026-12-03.md), build_tiles writing track_extra.json despite --out. Original notes: Code-reading proposals (agent 12-03; profile still to do): along.py measures identical rail geometries again and again (ru: 24,822 distinct of 61,569 sections) and keeps every pair in memory before two global sorts (ru build_model ~17 GB, rebuild.py's note says 3 GB); place samples from cumulative lengths; rinf.py rel_scores loops in Python even when no relation can score (ru 65 s, de 53, in 48); register_way_lines one GEOS call per pair (~450 s summed); build_tiles per-tile intersections (z10-13 ~30 min summed); us_register place_stations scans every way per station (us 188 s); TrackGraph/rinf grid loops; cache rejoin traces. Rule: byte-identical outputs on ru, de, fr, pl, jp, us, cn before/after, one change at a time. Runs only when compute is free.
- N-018 Mixed data for 2 hours after a deploy: her Cloudflare cache rule "noritetsu data" sets edge TTL 2 h, which overrides the files' Cache-Control no-store, so after the 12-03 deploy 147 of 600 country json files stayed old (Age up to 7200 s; Last-Modified 2026-10-09 is just their previous upload) until each edge copy expired. Harmless for saves (rides show unplaced until then). Fix so a deploy can't leave visitors on a mix: versioned data URLs (a build id in regions.json, which isn't cached, appended as ?v= to every data fetch), and deploy.py's verify checks with a plain fetch after the purge. Checker: artifacts/noritetsu/stale_check.py.
- N-020 China and Korea line ends, what the 12-07 junction build left (HISTORY.md 2026-12-07, cn_sources.md and kr_sources.md "Line ends and junctions"). (1) cn: 177 sections to a junction (6,361 km) left out because OSM tags the track neither high-speed nor passenger, nearly all conventional: 青藏线 into 西宁 (西宁 - 拉萨 does not trace), 京九线 into 北京大兴, 沪昆线 at 株洲 and 昆明. Needs other evidence (a per-line list of lines with passenger trains, or timetable data). (2) cn: connecting lines shaped as a Y or a V (温岭北联络线, 长东联络线, 白敦联络线 and others, listed in the build log) are left out, since the strip diagram can't ride them whole; splitting them into one line per leg would bring them in. (3) kr: 영주 - 강릉 does not trace: 영주 sits in a gap inside 영동선 at an unnamed station throat. (4) Not certain, worth a look: 神朔线 朔州 - 府谷 (169 km, no 12306 station between) and 沪昆线 上海西 - 嘉善 (passes 上海南 and 松江). Not doing: a trace that changes line at a station by itself (her 12-07 call); a Seoul - Busan KTX default (dropped).

## P3

- N-010 Simplify: one ride-field table everywhere (O1 rest, O2), one path search (O8), pick = replay (O9), dead
  code (O10), regions.json size (O12), id minting in one place (O13), shapes stored first-station-first (O14),
  old screenshots and probes out of the repo (O15).
