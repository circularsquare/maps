# Orchestrator handoff, noritetsu

Orchestrator: session 41093254-8d4d-4115-93aa-f6af83fa335b, name maps-cd, account 1, since 2026-12-03 01:58 UTC
Previous: session fbae9d66-f176-422a-b67e-b437bae4b764, name maps-56, handed over 2026-12-03 01:58 UTC, finishing in-flight work
Updated: 2026-12-03 04:41 UTC

Read noritetsu/CLAUDE.md, docs/orchestrator.md and TASKS.md first.

## State

- All of 12-02's work is committed and pushed (maps e31454231, website 3c8ee9f): languages ja/zh-Hans/zh-TW with
  trainworld's CJK fonts, text sweep, trophy button, ride-loss and privacy fixes, rides-format.txt, deploy.py
  excluding trainworld's files, and the untrialled build fixes (SNAP_ALONGSIDE everywhere, stop-word merge, B11,
  B4 line aliases, borders cache). The published page is this one; the published data is still the old build.
- shonei-server: the N-004 server fixes are uncommitted beside trainworld's own uncommitted work; not deployed.
- 8800 serves dist/ live, so it shows the working tree.
- Open idea for her: the context-cycling threshold (hook CYCLE_AT 500k) now equals her autocompact window (500k);
  proposed cycling at about 420k. Her call; not changed.
- Review: artifacts/noritetsu/review-2026-12-02.md (Fable). Text sweep: artifacts/noritetsu/text-review-2026-12-02.md.

## In flight

- N-006/N-007 (maps-cd): page bugs B7, B12, B13, B19-B23, B25, page parts of B26, import-undo stars fixed by Opus
  agent a78dde1a676a345ad (resume it for follow-ups), uncommitted in dist/ (index.html, account.js, poster.js, i18n).
  Five new strings ok'd by her 12-03, translated and reviewed (301/301 each). Poster capped at 4096x4096 px on every
  device (her ok). Ready for a page-only deploy (--skip-data) on her yes; commit on her word. HISTORY.md lines not
  written yet (trial agent may be writing there); add once N-003 lands. Still open in N-007: B16, B18.
  Her 12-03 02:40: independent Opus review (agent a827ee7d55913f453, started 02:40 UTC); if fine, page-only deploy is ok'd.
  Commit not explicitly ok'd. Review verdict: fine; two fixes sent back to a78dde1a676a345ad before deploy (B20 retry
  must check same account; undo-bar button while tracing), both done. Minor rest filed under N-007 in TASKS.md.
  DEPLOYED page-only 03:21 UTC (deploy.py --skip-data --ignore-busy; busy = the trial's build_model runs writing to
  maps-56's scratchpad). Website repo noritetsu/ changed, uncommitted, waiting for her push. maps dist/ uncommitted.
- URGENT (her 12-03 ~03:30): mobile language selector overlaps top-left panel; stack selectors when no room; account +
  leaderboard buttons into the title row, top right; "View all lines" -> "All lines" (all 4 languages); Travel tracker /
  All lines flush as one selector with a single 1px gray border between. Done by a78dde1a676a345ad, DEPLOYED page-only
  04:35 UTC into the website repo (uncommitted, her push). Noticed: on mobile the round "i" button sits over the map
  attribution text (was so before too); asked her whether to move it.
- All of the above committed and pushed 04:41 UTC on her word (maps: dist page files, i18n, TASKS.md, handoff; website:
  noritetsu/). Left uncommitted for the trial agent: build_model.py, HISTORY.md, fr_sources.md. Then page-only deploy (she pushes).

- N-001/N-002: live and tested by her ("looks ok"). Website 3c8ee9f, maps e31454231, both pushed 2026-12-02.
- The trial agent a9c46954d8e67e503 runs inside session maps-56's tab: its report goes to maps-56, which passes it on
  by SendMessage. If maps-56 is gone, check its output: scratchpad ab folder named in its report, dist/data mtimes,
  HISTORY.md's 2026-12-02 entry, `cores.py list` for claim noritetsu-trial.
- N-003: compute hold lifted (her 12-02). Agent a9c46954d8e67e503 is running the 14-country trial, then the
  rebuild of every country into dist/data if clean. Data deploy (`tools/deploy.py`) waits for her yes.
- N-003: code done by agent a9c46954d8e67e503 (Opus; resume it for the trial). Trial: 14 countries (ie us au ca
  ch de at pl cz jp gb fr ua ro), about 40 min on 6 cores, judge.py in scratchpad\buildfix. Then the rebuild is every
  country (OSM lines move everywhere; B4 aliases), about 75-90 min. Both wait for her compute go.

- N-004: done by agent a0005d7483edd53aa, uncommitted in shonei-server (noritetsu.go, noritetsu_password.go,
  ratelimit.go, saves.go, recovery.go, docs/noritetsu-api.md, tests); go test passes. S13 skipped. Deploy the page
  first (cleanRides before the id check). shonei-server also holds trainworld's uncommitted work, so the deploy
  ships both; its CLAUDE.md noritetsu section is stale (2 MB save, confirm on visit). Open for her: confirmation
  mail cap 40/day + 1 per address; feedback mail (30/hour) shares Resend's 100/day.

## Next

1. N-002 translators: once the setup lands, one Opus translator per language at once, then a fresh Opus reviewer
   each, then one screenshot pass (Sonnet). About 2 hours.
2. N-001: deploy.py --check and --dry-run, then ask her for the deploy yes (target about 01:00 12-03).
3. N-004: brief an Opus agent on shonei-server for the server fixes (it doesn't touch noritetsu files).
4. N-003 trial and rebuild once she lifts the compute hold.

## Anita's standing asks

- 2026-12-02: noritetsu is lower priority than trainworld; no rush, slow and steady (about 3 cores, fewer if
  trainworld needs them).
- Riding one track counts the parallel track beside it (NYC 1 and 2); a country must reach 100% when every line does.
- Google Analytics stays on; the privacy page says so. Hetzner and nightly off-site backups run.
- Trainworld's files stay out of noritetsu's deploy.
- No public page for importing other formats; dist/rides-format.txt, linked from README.
