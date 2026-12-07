# noritetsu: orchestrator notes

The orchestrator holds `notes/handoff.md` (the `handoff` skill; `/takeover noritetsu` starts a successor), briefs
agents, reviews what they bring back, and talks to Anita. It doesn't do long work itself: an agent does, with a
brief that names the files it owns. Two agents never own one file at once; the page files (`dist/index.html`,
`account.js`, `poster.js`, `share.js`) count as one unit.

## Commits

noritetsu is not on her list of projects whose orchestrator commits freely (her global CLAUDE.md). Commit or push
only when she says so in that message; say what is uncommitted in each report.

## Models

Opus for correctness, data, security, translation and review; Sonnet for a settled list (applying decided text, a
screenshot pass); Fable only when she asks. Gemini Neon for text sweeps (below).

## Building

- Trial: `cd noritetsu; python tools/ab.py <countries>` (own `NORITETSU_AB_DIR`; `--all` runs every country, about
  3-4 hours at 3 at once with ru, jp, de, fr, us the slowest). Writes nothing in the project.
- Rebuild: `python tools/rebuild.py <countries>` (model and tiles), `tools/compare_lines.py`, then
  `python tools/build_regions.py`. Only the countries a trial showed changing.
- Heavy compute only on her go when she has asked to hold it; claim cores in `cores.py`.

## Deploying

`python tools/deploy.py --check`, then `--dry-run`, then the real run (data to R2 bucket `anitamaps/noritetsu`,
page files copied into the website repo with front matter and the analytics include). `--skip-data` ships only
the page. Then Anita reviews and pushes the website repo. Needs her yes each time.

## Text

- Wording rules: spec.md 10a and her global "User-facing text". She reviews every new or changed string.
- Gemini text sweep: `venv\Scripts\python.exe trainworld/tools/gemini_audit.py --brief
  artifacts/noritetsu/gemini/brief-header.md --out <file> "## Your part ..."` from the maps root (Gemini 4 Neon
  medium, read-only, about 2 minutes a part). Split the page into parts of about 4,000 lines. Then make a numbered
  review list with a pick per item for her (2026-12-02's: `artifacts/noritetsu/text-review-2026-12-02.md`).

## Languages

`dist/i18n/` (spec.md "Languages"). A new or changed English message leaves the translations behind; before a
deploy that changed English, have one Opus agent translate the changed keys into each language and a fresh one
review them. Don't ask her first: untranslated text you know of gets translated (her 12-03: "if you're aware of
untranslated text, just translate it"). `node tools/i18n_check.js` must pass.
