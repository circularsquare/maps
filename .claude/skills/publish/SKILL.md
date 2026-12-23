---
name: publish
description: Publish a trainworld update, or do one of the jobs that go with it (shonei-server deploy, open-source sync, PR reply, R2 purge). Run it when an update is about ready, before asking Anita for the publish yes
argument-hint: "[version]"
---

For the trainworld orchestrator. Every step that publishes, deploys or pushes the website happens only on Anita's
word for that exact action, never overnight. The permission check refuses deploys and ssh unless her latest message
says yes to that action. Commands run from the maps root.

## Before asking for the yes

- **Build the newest publishable freeze** (`freeze.py list` says which): `freeze.py build` and deploy refuse any freeze that, when it was made, lacked a zone once shipped or its intercity drives (T-5705; her 12-07: never publish with a city mid-rebuild). Mark it kept with `freeze.py keep <stamp> "<version>"` before `freeze.py build`, so newer freezes can't rotate it out and rebuilds can go on meanwhile, and clear it with `freeze.py keep <stamp> --off` once `--verify` passes (T-6255).
- **Real network starts** (T-6338): `freeze.py build` converts them. To check right after the cut: `venv\Scripts\python.exe <release tree>\trainworld\pipeline\realnet.py resave trainworld\data\frozen\<stamp>\packs\real artifacts\trainworld\publish\<stamp>\starts` (about 4 min on 1 core, plus a compile on 3). Add `nyc osa` for those two (under 1 min). Good: exit 0 and "41 starts, N of 1838 lines run" (1,808 on 12-23; stopped lines are listed). Failed: exit 1 and "<file> did not convert", with the reason above it; the build stops too. Never `ship` them.

0. **Release review.** Run one Gemini adversarial pass over everything since the last publish, plus every line in
   `trainworld/notes/release-findings.md` (trainworld/docs/orchestrator/publish.md "Release prep"); one fix round; clear
   the list after the publish.

1. **Changelog review (3-pass Neon + blind railfan audit, `docs/changelog-style.md`).**
   - Pass 1 (Neon via `gemini_audit.py`): dump `next.json` + commit log since last tag; hide reverted/hidden work, unreleased WIP regressions, and internal noise; fold iterative churn into single items or expanded feature groups; collapse Tier-2 minor fixes into `<area> bug fixes` (`collapsed: true`, dynamic `(N)` count); reword in plain lowercase prose (no LLMisms, respecting `edited != null`); sort by area and player impact; mark 1–8 `highlights`; apply on master via `changelog.py batch`.
   - Pass 2 (blind train-enthusiast via `gemini_audit.py --no-tools`): feed *only* `changelog.py preview --md` so a fresh reader with zero codebase access flags jargon, opaque mechanics, and bloat.
   - Pass 3 (Neon rewrite): apply targeted fixes via `changelog.py batch` preserving `CLAUDE.md` vocabulary (`trips`, `calculating trips`), log summary to `notes/changelog-review.md`, and tell her what changed. Run on demand and before release.
2. **Highlights & sections** (`T-3591`, `T-5267`, `T-5268`): when a release has >= 20 initially open lines (`top-level + expanded subitems`), `changelog.py publish` emits `sections: true` (collapsible area headers, Highlights moved out) and `collapsed: [...]` (default-collapsed fix groups); under 20 open lines, flat list with no headers.
3. **She edits the changelog on the board.** Put the items she will see on the board's Changelog view (hide what
   won't ship, set the start-menu line, adjust stars and "Start collapsed in game"). Publishing empties the board's list.
5. **Her OK on new player text.** A publish waits for her OK on every new player-visible line that she hasn't
   already acknowledged, in-game strings and changelog lines alike. Her yes to the release is not an OK on the wording, and neither is the board's changelog
   review. Put the exact strings in the message as the one blocking question, and hold the publish until she
   answers.
6. **Playtest list.** Give her one list covering everything shipping, from the unpublished changelog and the
   landings since the last publish (`git log` since the last publish commit), hidden items included. General steps,
   not exact ones ("make a bus line and add buses", "paint a fare zone, save and reload"), grouped by area, the
   riskiest first, on 8800. An update once went out too hastily without one. Only at this point, not throughout.
7. **New zones image** (T-3614): if the publish adds or grows zones, run
   `venv\Scripts\python.exe trainworld/tools/release/new_zones_map.py --version vX.Y.Z --after trainworld/data/frozen/<stamp>/packs/outlines.json`
   (add `--channel beta` for a beta). It compares that channel's published freeze with the freeze being built. Give
   her `artifacts/trainworld/review/<version>-new-zones.png`. Nothing new, no image.
8. **Zones that moved** (T-6385): `venv\Scripts\python.exe -I trainworld/pipeline/freeze.py moved <stamp>` (seconds) on
   the freeze being built; give her its line (with any warning) and the full path of moved.md, or one line saying
   nothing moved. If `freeze.py moved` lists zones in a country with a real network start, or a re-solve's plan asks
   for it, run `venv\Scripts\python.exe trainworld/tools/release/riders_check.py <stamp>` on the freeze being built
   (about 30 minutes on 4 cores) and give her the report's full path.
9. `checks/smoke8800.cmd` (light mode only, her 12-14; log `artifacts/trainworld/smoke8800-light.log`).
10. **The bench, all three saves** (T-4025, about 40 minutes with the build): `node trainworld/tools/perf_bench.mjs build
   <hash> --label <version>`, then `run artifacts/trainworld/perfbench/dist/<version> --label <version>`. Anything it
   flags (more than 10% worse than the last publish on CPU, memory, bytes or solver time) goes to her as a trade-off
   with the numbers, before the yes. Whether it is slower than the last release comes only from
   trainworld/docs/orchestrator/publish.md "The full speed test". After the publish: `perf_bench.mjs published <version> <version>`.

## Publishing the game

Commands in full: notes/T-924.md "Commands" (`tools/deploy.py --dry-run --version X`, then `--smoked`, website
push, `--verify`). Every publish gets a version and an entry in `app/src/ui/updates.ts`, written from the board's
changelog (T-3424):

1. Re-read the items against what ships.
2. `tools/changelog.py line "update vX.Y.Z: ..."`
3. `changelog.py publish --version vX.Y.Z --dry-run`, then without `--dry-run`. It writes her wording, hidden items
   left out, sorted by area, groups' items under them. It refuses an item with no area: `changelog.py set <id>
   --area ...`.
4. Translate the new `updates.vXYZ*` keys, and every key `node trainworld/checks/i18n.mjs --stale` lists as missing
   or stale in any language (docs/localization.md "Translating"); otherwise new interface text ships in English
   (T-4354 found 117 keys a language).
5. deploy.py. Its rclone can saturate her Wi-Fi upload and slow her game.
6. **When a beta series goes live** (0.5.1 for the 0.5 beta, T-7482), once `--verify` passes: check on the website that a
   save made in the beta is in the main game's list, then `tools/deploy.py --retire-beta` (the beta's page goes to the main
   game, its assets stay for open tabs) and push the website, on her word as any push. `trackBuild.ts` must name the
   released series in `MERGED_BETA` and the next one in `BETA_CHANNEL`; deploy.py refuses a beta from code that names
   another series, so a hotfix to the old beta is cut from its own release code.

## Wiki pages for the website (T-3447)

**On hold** (her 11-21: a player made a fan wiki; the link and pages are out of the website until she decides; the
last build sits in artifacts/trainworld/wikisite/site-hold). When she picks it up: `venv\Scripts\python.exe trainworld/tools/wiki_site.py` rebuilds the player wiki into the website clone (`projects/trainsworld/wiki/`, the wiki as of the newest release's changelog commit), then tell her it waits in ..\website for her push. Notes: notes/T-3447.md.

## Open-source copy (T-2913, notes/T-2913.md)

Synced at each game publish, under the same yes: `venv\Scripts\python.exe trainworld/tools/opensource/export.py`,
then `git push` in ..\trainsworld-export.

A PR is applied in maps by an agent (`gh pr diff`, `git apply`), checked like agent work, committed with the
contributor as co-author once she has seen it, and closed with a link after the next sync.

Replies on a PR are written for a person, whether or not the PR looks LLM-written: thanks first, plain words, what
we took and what we didn't with the main reason for each, short; internals only where they need them to act. Offer
rather than ask ("if you share the save, we can ..."), never a request of their time. She sees each reply before it
is posted.

## Servers and storage

- shonei-server: `.\deploy\deploy.ps1` from that repo, alone in its own PowerShell call; then `git push`
  separately, which her yes to the deploy covers.
- Old R2 versions: only through `python trainworld/tools/r2_purge.py <versions> [--yes]` (allowed by a permission
  rule; it refuses the live version, the newest 3 and anything not dated). Never a bare `rclone purge`.

## Right after a publish

Don't go idle. A publish tends to be followed by a quiet stretch while a lot is still open. Take a fresh look at
everything not done (TASKS.md by priority, her open asks, follow-ups agents filed, player reports since the
update), start what can go ahead, and send her a few bullets of what you are starting and what you'd do next.
