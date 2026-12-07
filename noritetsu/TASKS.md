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
- N-019 Japan tracks with no owner, from user reports 12-07 (Nozomi Hakata - Tokyo leaves Odawara - Atami unridden; Saikyo Shinjuku - Omiya leaves Shin-Okubo - Shinjuku unridden). Findings: artifacts/noritetsu/user-reports-2026-12-07/japan.md
  - Context: (1) tunnel ways only named trains run over have no owner (N02 drawn 65-106 m off; the throat rule skips named-train-only ways): 129 ways, 118 km in jp, 44 register sections with a hole. Fix in ownership.py: let them into the throat rule with matching kind and highspeed (a script trial placed 98 of 118 km correctly). (2) 山手貨物線 ways at Shinjuku go to the Chuo Line (nearer in N02); treat X貨物線 as naming X線 in register_way_lines and ownership.py. Shared code: ab.py jp plus a few countries, jp rebuild, compare_lines, build_regions, ride_check; only foot/along/ways should change.
- N-020 China and Korea lines that stop short of where they meet, from user reports 12-07 (Puffinman: connecting lines missing; Vulpes1agopus: Yantai disconnected). Findings: artifacts/noritetsu/user-reports-2026-12-07/china-korea.md
  - Context: cn/kr have no junction nodes, so junctionRoute never works there; lines end at their last own station (extend_ends caps at 30 km), so e.g. no G train south of Beijing West traces; 43 islands in cn, 6 in kr; passenger connecting track on no line ~1,250 route-km cn, ~110 kr. Fix: carry line ends on to the hub or junction they meet, build passenger connecting curves as short junction-ended lines (cn needs served_sections from tag evidence, since drop_unridden_sections wants OSM routes). ab.py cn kr, two ~15 min rebuilds.
- N-021 Korea's Seoul - Busan trace defaults to the conventional Gyeongbu Line, not the KTX (the trace's ranking puts a register line before a named train; page only). Not doing: a trace that changes line at a station by itself (her 12-07: a traced trip changes line only at a station the rider clicks).

## P3

- N-010 Simplify: one ride-field table everywhere (O1 rest, O2), one path search (O8), pick = replay (O9), dead
  code (O10), regions.json size (O12), id minting in one place (O13), shapes stored first-station-first (O14),
  old screenshots and probes out of the repo (O15).
