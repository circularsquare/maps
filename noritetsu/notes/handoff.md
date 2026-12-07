# Orchestrator handoff, noritetsu

Orchestrator: session 41093254-8d4d-4115-93aa-f6af83fa335b, name maps-cd, account 1, since 2026-12-03 01:58 UTC
Updated: 2026-12-04 04:25 UTC

Read noritetsu/CLAUDE.md, docs/orchestrator.md and TASKS.md first.

## PAUSED 2026-12-04 (her: "will shutter this project for now")

Nothing running, no agents, no core claims. Live: data deployed 12-03 17:22 UTC (all 600 country files verified
fresh 19:27); page pushed to the website repo 23:07 (516ac2d). Published site and dist/ agree.

Uncommitted in maps (her word needed to commit): the N-003 + us/it/ru rebuild (build_model.py, HISTORY.md,
cn/de/fr/ie/pl/ro _sources.md, dist/ page, i18n and regions.json), the N-017 speedups (along.py, rinf.py,
us_register.py, au_register.py, ownership.py, tools/rebuild.py), tools/ride_check.py (new), TASKS.md,
docs/orchestrator.md, this file. shonei-server: N-004 server fixes and the B18 API doc text, not deployed
(that deploy also ships trainworld's server work).

Kept for later in artifacts/noritetsu/: build-speed-results-2026-12-03.md (what landed, what's left),
rebuild3-2026-12-03/ (us/it/ru compare, ride check, regions), stale_check.py (live files vs dist/data).
Scratchpad copies may be gone; the 886 MB build-speed before-builds were deleted.

On restart: ask her to commit maps first; then TASKS.md (N-016 Bengaluru Pink Line was the next pick, then N-005,
N-011, N-018 versioned data URLs, the build_model.py half of N-017).

## State

- Page: everything through 12-03 04:41 UTC is committed and pushed (maps 340f178a8, website cb82f25): N-006 loading
  retries, N-007 page bugs (B19-B23, B25, page parts of B26, import-undo stars), the independent review's two fixes,
  five new strings (her ok, translated and reviewed, 301/301), and the mobile header (language pickers stack, account
  and leaderboard icons in the title row, "All lines", flush mode selector). Poster capped at 4096x4096 px (her ok).
- Published data is still the old build. 8800 serves dist/ live.
- deploy.py's busy check fires on any build_model process; with a build writing elsewhere, --skip-data --ignore-busy.
- Open idea for her (from maps-56): the context-cycling threshold (hook CYCLE_AT 500k = her autocompact 500k);
  proposed about 420k. Also asked by maps-56: whether the noritetsu orchestrator may commit freely. Not re-asked.
- Review: artifacts/noritetsu/review-2026-12-02.md (Fable). Text sweep: artifacts/noritetsu/text-review-2026-12-02.md.

## In flight

- N-003 rebuild DONE 06:35 UTC (a9c46954d8e67e503 via maps-56, which is now finished): all 120 countries into
  dist/data + regions.json, uncommitted, not deployed. Near-zero sections 579 -> 189; register lines unchanged except
  Jerusalem Red -0.01 km; Luas check passes on shipped files. Unaliased line ids: Bucharest tram 24 and Badaling
  downhill funicular (cn, 14 m stub), both accepted. Worse, left (HISTORY.md): jp Tsurumi twin (N-013), Tobu Skytree
  -0.97 km, Kobe Kosoku -0.95 km, pl SKM +3.0 km, ru ~25 suburban lines +1.7-5.7 km (yard one-way pairs), Turin M1
  loses Re Umberto (bad snap dropped, id carried). Uncommitted, its: build_model.py, HISTORY.md, cn/de/fr/ie/pl/ro
  _sources.md, dist/regions.json, dist/data. Result texts and scripts copied to artifacts/noritetsu/rebuild-2026-12-03.
  Dry-run 06:48 UTC clean: 1,400 files up (~290 MB), 4 deletes (it r1570940, sg m9663109 aliased; ro tram 24, cn
  funicular accepted). Data deploy needs her yes; N-005/N-011 wait until it's deployed.
- N-004: done by agent a0005d7483edd53aa, uncommitted in shonei-server (noritetsu.go, noritetsu_password.go,
  ratelimit.go, saves.go, recovery.go, docs/noritetsu-api.md, tests); go test passes. S13 skipped. Deploy the page
  first (cleanRides before the id check). shonei-server also holds trainworld's uncommitted work, so the deploy
  ships both; its CLAUDE.md noritetsu section is stale (2 MB save, confirm on visit). Open for her: confirmation
  mail cap 40/day + 1 per address; feedback mail (30/hour) shares Resend's 100/day.

- Overnight page pass (her 12-03 ~04:50: "work on anything that's a clear should-do"), uncommitted, no deploy:
  - Done by a78dde1a676a345ad (stopped at 400k context; don't resume): N-012 scale bar beside the attribution, mobile
    "i" button off the attribution, stars-only import undo label index.undoImportedStars "Imported # star(s)" (English
    only, her review; 301/302), B26 Australia findings -> N-014 (data, page rule left).
  - B18 done by a7ed05272869bb5f1 (resume for review fixes): data.changed {stars, orders} times, account.js only; server
    stores it as sent, public view drops it. maps-cd added its text to shonei-server docs/noritetsu-api.md (uncommitted,
    beside N-004's doc changes).
  - Independent review (aabe28cd1599e1614): fix before deploy #1 cross-account times in pull(), #2 orders-only import
    no redraw; also #3 undo restores replaced stamps, #4 About panel strip on landscape phone, #5 stars-only alert.
    All five fixed by a7ed05272869bb5f1 (05:33 UTC; #3 redesigned: undo takes back only marks still at the import's time,
    dated import+1 ms). Re-review: fine to deploy. Follow-up done (first sign-in clears UNDO). N-015 filed. READY for a
    page-only deploy on her yes; untranslated: index.undoImportedStars (her wording first). Old/new page bounce on removals is expected (no loop).
  - Then one independent Opus review of the whole overnight diff (also: do the account icons still show signed out
    with the server reachable? the 390 px shots without a stub server have none).

- Ride-safety check DONE (agent a0d843fee8887fd86): 781 of 3.77M live station pairs can't place after the rebuild, on 11 lines; rides are never deleted (kept, synced, exported; 0 km until placed). Real breaks: SEPTA T3, Rome tram 3 and 8, St Petersburg tram 3 split by the new alongside-refusal rule -> agent resumed 13:55 to fix in build_model.py and trial us/it/ru when cores free (trainworld holds all 14), and to add tools/ride_check.py. Accepted: Smolensk tram 4, Le Grand Large, Turin Re Umberto (bad snaps; per-line station alias idea goes with N-016), Changi Skytrain fake link, the 2 stubs. Data deploy waits for the us/it/ru rebuild.
- Split-tram fix (agent a0d843fee8887fd86, done 15:40, don't resume: 355k): build_model.py place_all/_rejoin (refused stops that rejoin pieces come back) + _bridge_touching (two stops on one path point in different pieces get a straight section); unit tests scratchpad ridecheck/agent/test_rejoin.py; trial us/it/ru: 4 lines whole, 39 lines gained only bridges, no station ids moved. New tools/ride_check.py (untracked; cache artifacts/noritetsu/ride_check_cache). maps-cd chose us/it/ru only (other countries' splits mostly predate the rebuild; they get bridges at their next refresh). Rebuild running 15:45 UTC, runner scratchpad ridecheck/rebuild3/run.py (pid in cores ledger, claim noritetsu-rebuild3), log ridecheck/rebuild3/run.log; then compare_lines diff, build_regions, ride_check into rebuild3/*.txt. Then: HISTORY.md line, dry-run, her deploy yes. DONE 16:47: us/it/ru rebuilt (61 min), register lines unchanged, ride_check: 71 pairs on the 7 accepted lines only. Dry-run 16:49 clean: 1,426 files (~293 MB), 4 deletes (same as before). HISTORY.md line written. Waiting on her deploy yes. 17:09: index.undoImportedStars translated (ja/zh-Hans/zh-TW, Opus translator + fresh reviewer, no changes; 302/302). Deploy ready on her yes (she asked 17:05 about save safety: answered, no risk of loss found). DEPLOYED 17:22 UTC (her "ok lets deploy"): R2 upload ok (cache-busted fetches match dist), page copied into website repo, NOT committed/pushed (maps or website). Verify failed: Cloudflare edge serves stale copies (cf-cache-status HIT, Last-Modified 2026-10-09, despite Cache-Control no-store) for 147 of 600 country json files checked (lines/stations/aliases...). Cause found 18:30: her cache rule "noritetsu data" sets edge TTL 2 h (overrides no-store); de/lines.json Age 6206 s at 18:29. Her call: wait it out, no purge. All edges fresh by ~19:22 UTC; recheck 19:27: 600 checked, 0 differ. Data deploy fully live. Website pushed 23:07 (her "could you push?"): 516ac2d. Maps still uncommitted. Long-term fix N-018. Checker: artifacts/noritetsu/stale_check.py.

- Compare zigzag DONE 14:00 (agent a4e9aca371cf0d0eb, account.js only, uncommitted): compare features oriented by station rank along the line (and by which way each stored shape actually runs); in "both", only sections both rode are offset, one-sided ones centred (feature property o). Shots in scratchpad cmpoffset (after_zoomcrop8.png). Her ok 14:05 ("looks good!"). Ships with the data deploy.

- Build speed (her 12-03 15:50; 16:12 "dont measure at the expense of currently running tasks. ideally just look at code for now"): agent a67c6fbe60ae56cde DONE 16:15, code reading only, no changes. Proposals filed as N-017 (along.py dedupe identical geometries + streaming pairs + cumulative lengths; rinf rel_scores skip/vectorize; register_way_lines vectorized GEOS; tiles bulk query; us_register place_stations index; graph loops; rejoin trace cache). ru build_model peaks ~17 GB (rebuild.py says 3 GB): don't run ru beside another big country. Plan: artifacts/noritetsu/build-speed-plan-2026-12-03.md. Her 16:25 "spawn a [Gemini] neon to audit the plan. if/when ready to go, yes make changes and test, keep compute usage low". Opus agent aafb132969426f2c5 was started by mistake and told to stop (partial notes scratchpad buildspeed2/audit.md; resumable to implement). Gemini Neon audit DONE 16:47 (artifacts/noritetsu/gemini/build-speed-audit.md: go/go-with-changes on 1,2,4-10, drop 3, adds rinf Pass 2 re-trace skip first). Opus agent aafb132969426f2c5 resumed 16:52 to implement in that order, 1-2 cores. DONE 19:50 (324k context; resume only for a small follow-up): 8 changes uncommitted in rinf.py, along.py, us_register.py, au_register.py, ownership.py, tools/rebuild.py; full builds byte-identical old vs new on be, cz, pl, ca, au, us, de; ru matches shipped except hash-seed key order (aliases.json, one geom file). ru build_model 3,471 s / 16-17 GB -> 827 s / 4.3 GB; de 850 -> 708 s, 6.8 -> 3.5 GB. Left: proposals 5, 8 (TrackGraph half), 9 wait for the build_model.py commit; tiles (6) not worth it as planned; au's 540 s per-line loop unprofiled. Found: build_tiles.py writes dist/data/<cc>/track_extra.json even with --out. Its notes: artifacts/noritetsu/build-speed-results-2026-12-03.md.

## Next

1. Her yes: data deploy + page deploy together (deploy.py, then she pushes or says push), and commit (build files,
   sources, HISTORY.md, dist/). Translate index.undoImportedStars once she's ok'd the wording (translator + reviewer).
2. HISTORY.md lines for N-006/N-007/B18/N-012 (the rebuild agent is done with HISTORY.md).
3. After the data deploy: N-005 cross-border stations (build_regions only), N-011 same-named tram stops.
4. N-013 jp twin test, N-014 Australian register fragments, N-015 undo window, N-007 rest (B16).

## Anita's standing asks

- 2026-12-02: noritetsu is lower priority than trainworld; no rush, slow and steady (about 3 cores, fewer if
  trainworld needs them).
- Riding one track counts the parallel track beside it (NYC 1 and 2); a country must reach 100% when every line does.
- Google Analytics stays on; the privacy page says so. Hetzner and nightly off-site backups run.
- Trainworld's files stay out of noritetsu's deploy.
- No public page for importing other formats; dist/rides-format.txt, linked from README.
