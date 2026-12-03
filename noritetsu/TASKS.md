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

## P3

- N-010 Simplify: one ride-field table everywhere (O1 rest, O2), one path search (O8), pick = replay (O9), dead
  code (O10), regions.json size (O12), id minting in one place (O13), shapes stored first-station-first (O14),
  old screenshots and probes out of the repo (O15).
