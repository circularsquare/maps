# Orchestrator handoff, noritetsu

Orchestrator: session fbae9d66-f176-422a-b67e-b437bae4b764, name maps-56, account 1, since 2026-12-02 18:15
Updated: 2026-12-02 19:30

Read noritetsu/CLAUDE.md, docs/orchestrator.md and TASKS.md first.

## State

- Nothing committed since 2026-12-02. Uncommitted, all this session's: dist/ page files (text sweep, trophy
  button, ride-loss and privacy fixes, privacy/terms), dist/rides-format.txt, build_model.py (SNAP_ALONGSIDE on
  everywhere, stop-word duplicate merge), along.py comment, tools/deploy.py (trainworld files excluded), spec.md
  10a, README.md line, CLAUDE.md, TASKS.md, docs/, notes/.
- 8800 serves dist/ live, so it shows the working tree. Published site is the version from before 12-02.
- Review: artifacts/noritetsu/review-2026-12-02.md (Fable). Text sweep: artifacts/noritetsu/text-review-2026-12-02.md.

## In flight

- N-001/N-002: done and reviewed (ja, zh-Hans, zh-TW 296/296 each; i18n_check ok). `deploy.py --skip-data` ran
  2026-12-02 ~22:30: page files and i18n/ are in website/noritetsu, uncommitted, waiting for her push.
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

- 2026-12-02: ship languages and quick fixes within about 6 hours (from 19:15); no compute-heavy work until she says.
- Riding one track counts the parallel track beside it (NYC 1 and 2); a country must reach 100% when every line does.
- Google Analytics stays on; the privacy page says so. Hetzner and nightly off-site backups run.
- Trainworld's files stay out of noritetsu's deploy.
- No public page for importing other formats; dist/rides-format.txt, linked from README.
