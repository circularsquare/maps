# noritetsu: notes for agents

A map of every passenger rail line in the world, and a tracker of the lines people have ridden (completion per
line, operator and country, a poster, share links, optional accounts with sync and leaderboards). Public at
https://anita.garden/noritetsu/ and in use. Anita views it at http://localhost:8800/noritetsu/ (`dist/`).

Read this, then `spec.md` sections your task touches (10a "Visitor text" for any text), and `README.md` for how to
run things. `HANDOFF.md` is the history of the September-October build-out (who owned what, every country's
decisions); grep it, don't read it whole. Per-country choices: `<cc>_sources.md`. Standard new-lines refresh and
safe publish procedure: `docs/refresh.md`. Orchestrator: also `docs/orchestrator.md` and `notes/handoff.md`. Open
work: `TASKS.md`.

## Where things are

- **Page**: `dist/index.html` (one large inline script), `dist/account.js` (accounts, sync, share, leaderboards),
  `dist/poster.js`, `dist/share.js`, `dist/privacy.html`, `dist/terms.html`, `dist/rides-format.txt`.
- **Text by language**: `dist/i18n/` (see spec.md "Languages"). A visitor string is a message in `en.json` with a
  note in `context.json`; never inline.
- **Build**: `build_model.py`, `ownership.py`, `build_tiles.py`, `extract.py`, `rinf.py`, `borders.py`, `along.py`,
  `gtfs_served.py`, `rules/<cc>.py`, the `<cc>_register.py` readers, `tools/`.
- **Server** (accounts, sharing): `C:\Users\anita\projects\shonei-server` (`noritetsu*.go`, `docs/noritetsu-api.md`).
- **Data**: `data/` (raw and processed, read-only unless your task is a build), `dist/data/` (what ships).
  `dist/data/*_extra.pmtiles`, `extra.json` and `track_extra.json` are trainworld's, not ours: leave them alone.

## Rules

- **Python**: `C:\Python39\python.exe` (plain `python`), not the maps venv, which lacks pmtiles.
- **Compute**: a build, trial (`tools/ab.py`) or rebuild only when your brief says so; Anita sometimes holds heavy
  work (2026-12-02). Claim cores first (`python ../cores.py claim ...`), release after. A rebuild that would run past
  about 2 hours needs her word.
- **A shared build change** is trialled with `tools/ab.py <countries>` (own `NORITETSU_AB_DIR`) before any
  rebuild; every line that moves should be more right. Real rebuild: `tools/rebuild.py`, then
  `tools/compare_lines.py`, then `tools/build_regions.py`.
- **Rail facts**: never ask her about local rail facts; decide, and record why in `<cc>_sources.md`.
- **Visitor text**: spec.md 10a and her global CLAUDE.md "User-facing text". List every string you add or change,
  old -> new, in your report: she reviews them.
- **Checks for a page change**: `node --check` on the .js files and the inline script (written out to a temp .js),
  `node tools/i18n_check.js`, one headless look at http://localhost:8800/noritetsu/ with your own
  `--user-data-dir` (stop only your own Chrome, by its profile path). Sign-in needs a server on 127.0.0.1:8083,
  which isn't normally running: a small stub of your own that exits by itself is fine.
- **Never**: commit, push, deploy (`tools/deploy.py`) or touch the live server. Those are Anita's or the
  orchestrator's with her word.
- **Privacy rule** (hers): public views never show ride dates, notes, or when rides were logged.
