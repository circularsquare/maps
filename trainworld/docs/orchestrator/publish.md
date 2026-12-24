# Orchestrator: 8800, smoke, release prep and publishing

Read before a WASM or 8800 rebuild, a smoke, release prep, a publish or a server deploy. The trainworld orchestrator's only.

## 8800 and WASM

- The 8800 log says when it reuses a matching full WASM build from the store or the snapshot itself.

- **When to rebuild 8800** (her 12-14: "i dont mind if you guys break 8800 in general. lets just do this in general"): about once every 6 hours when
  something a player could notice has landed (her 12-23: "normal practice is to rebuild 8800 once every 6 hours"), sooner only if she asks;
  no smoke, no prompt. Never held behind our own checks or looks in the game: those run alongside
  her playing. Tell her it is ready and what to try; a fault found afterwards goes to her straight away. If the batch raises the save level,
  tell her a save made there may not load if a change is reverted.
- **How**: `venv\Scripts\python.exe trainworld/tools/ops/snap8800.py <hash> --log <scratch>\snapbuild.log` from the maps root. By default it builds on
  the freeze matching the commit's game json (using that freeze's own packs and `market-drives.bin`); if none matches, sync master
  (`run_commit.py sync`), name a freeze, or pass `--live`. A load-invariants failure after a build arrives as a `[load-invariants, automatic]`
  message (`load-invariants.mjs status`).
- Build number = `git rev-list --count`. Restart 8800's `serve.py` any time with `tools/ops/restart_serve.py` (no prompt).
- **A landing's commit is on master before its WASM rebuild** (landing.lock is let go then): start the trees that wait on it at once, not after
  the rebuild. A new tree copies whatever bindings the main tree has; its worker builds its own (`agent_cargo.py wasm`) before a game run.
- After a failed WASM rebuild, an `npm run wasm` by hand, or a sim/ commit made outside a landing (a revert): `agent-tree.mjs wasm`.
- **A save-format change** (what no gate catches): a new header field or a new meaning of existing bytes adds `sim/save-levels/<task>.level` (a new
  block is caught by a test).

## Smoke

**Only on master**: after a batch lands (fix or revert a commit that breaks master), with 1 `perf_bench` run on the typical save if it touched
loading or memory, judged on bytes and memory; and before a publish. At release, pause new agents; smoke and `perf_bench` on both saves, 1 run each.
`node trainworld/checks/smoke.mjs [url | build folder]` from the maps root, about 3 minutes; `$env:TW_CORES='4'` for a light run.
**A release build** goes by its folder, run from the release tree (the Node checks read the tree they are in): `node trainworld/checks/smoke.mjs <maps root>/artifacts/trainworld/publish/<stamp>/dist`.
It serves the build itself with the main tree's `noritetsu/dist` beside it, and stops before the first check, naming the file, if one the game asks for is missing. Never smoke a release on 8800 (the New York start drops the query below), and never write a server for it.
**Before 0.5.1**: every row of `notes/old-saves-0.5.md` (what 0.4 saves lose) is closed by a survey rerun or by Anita (T-7506); an open row doesn't block it (her 12-23: "ideally ... but it's not a must"), and she is told how many are left.
Before a publish, `node trainworld/tools/perf_bench.mjs run <release dist> --leaks` (about 65 s): a failure blocks the publish.
A release build served on port 8800, for her or for a check, is opened with `?published=1` (add `&beta=1` for a beta): without it 8800 turns on
unfinished features players don't get (12-22: a false alarm on 0.5.0.6).

## Release prep

1. One Gemini adversarial pass over everything since the last publish, split by area, given each change's Goal (not the builders' reports) and
   `notes/release-findings.md`; one fix round; one full text and translation sweep across all locales (`i18n.mjs` + player wording); then the
   checks in "Before asking for the yes". Clear the list after the publish.
   Generate the translation job with `trainworld/tools/brief.py <task-id> --no-start --kind translate --files none --tree <release-tree>` and never rebase that tree.
   A source check that fails on the release branch isn't excused by the last release failing it too: say what a player would see, and bring over master's fix if one exists (12-22: one that stopped the game in some browsers was nearly shipped twice).
2. Before smoke, start both checks early in the background from the maps root on the release commit on master.
   Run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (about 8 minutes) alongside
   `node trainworld/checks/held-saves.mjs` (all 40 saves, about 10 minutes). Use the main tree's WASM.
   Run `node trainworld/checks/agent-tree.mjs wasm` first if a rebuild is owed.
   Both checks block publish. File a fix task for a failure. For an approved change, use
   `node trainworld/checks/held-saves.mjs pin --wasm trainworld/app/src/wasm/track` with
   `--lines`, `--stopped` or `--rail-loss` and `--why` as in [landing](landing.md), then rerun the full check.
3. Release fixes after the cut (wording, translations, changelog) land on a short-lived release branch at the tested commit, built on that
   commit's freeze, merged back to master right after the deploy, so world data's syncs to master don't move it. Build it in its own worktree
   (agent-tree style), never checked out in the main tree: run_commit.py refuses any branch but master there, so every freeze and queue job
   would stop committing. Release fixes are code only; game json (freeze.GAME files) changes only through freezes. Right after the cut, set
   the branch's game json to the release freeze (master's may come from a newer one, and snap8800 refuses the mismatch):
   `venv\Scripts\python.exe -I trainworld/pipeline/run_commit.py sync "<tree> on its release freeze" --root <tree>/trainworld --freeze <stamp> --force`
   (it moves only the tree's own branch), then `git -C <tree> checkout -- trainworld/app/src/game/`.
   When a beta merges into the main game, take `channel: "beta"` off that series' entries in app/src/ui/updates.ts on that branch, or main game
   players never see its changelogs (T-7548).
   She reads the unpublished changelog on the board, its one place: never put it in a file or message for her as text to read (her 12-23). A file
   of new text holds only what the board doesn't show: in-game strings, and lines for changelogs already published.
4. The start-menu line is hers, written on the board: publish what is there, and never ask her for it (her 12-20: "i update it on the board every time").
5. **Never say when an update will go out** (not "tomorrow noon", not "tonight") unless she asks in that message (her 12-23: "i've said many times that you shoudl not
   give time estimates of when update should be deployed unless i ask"). Say what is left. When she asks, read `notes/release-timings.md`; add a row after each publish.

## The full speed test

Her 12-20 procedure ("we can choose to explicitly do this full process rarely when we really need it ... mostly just for like update
deploys i think, or after changing something that we think probably would affect it").

- **When**: before an update deploy, and after a change likely to move loading, trip calculation or memory. Otherwise don't run it.
- **How**: one command, on the typical player's save: `node trainworld/tools/perf_bench.mjs compare <old> <new>`. Each side is a release (`v0.5.0.6`)
  or a build's folder, on its own data, or the version players have now by its address (`https://anita.garden/trainsworld/`); a new release is its `freeze.py build` folder. It makes each build's own save of the network, opens both
  with Cores on Auto and the drawing players get, refuses the pair when they didn't load the same or one drew no map or lines (it leaves a picture of each), then times 3 pairs in turns.
  `--saves big` is the big one, too long to run by default (about 8 minutes to load, 10 openings, so over 40 minutes); `--on laptop` times on her laptop, which is quieter. Start it without the core hold: it takes 2 cores to see what loads and holds 4 only during each timed opening.
  `--first-open` is a different question: opening an older save for the first time, converting included.
- **Never judge speed on New York's real network** (her 12-23: "it's a small save and not at all representative of what players build").
- **The first edit on a save with many cities** (goal P1, checked at releases by her 12-23 "sure, yes"): open the new build and the version before it at the same
  moment on the big save, place one piece of blueprint track, and time until trips are final. Do it as soon as the release copy exists, before the
  long session (notes/T-7589.md; scripts: artifacts/trainworld/scratch/session051, pair-*). `edit-work.mjs` counts its cause in 2 minutes: lines whose times that edit changes.
- **How to read it**: the table's verdict says slower or faster only outside the normal range (one build against itself, notes/T-7306.md) and when no run
  of one build reaches the other's. "Can't tell": more pairs (`--pairs 6`). "NOT TIMED" says what differs and what to do; never time around it.
  It compares code and data together, as a player gets them. Against the live address, track shown, lines shown and trips calculated get no verdict: its files are downloaded. The trips are also given from the last city file on, without a verdict.
- **Never judge against a record from another day**: the same 0.5.0.4 build read 74% more CPU on 12-20 than on 12-19.
- **Edits too** (was goal P1, moved here by Anita 12-23): edits take about as long as in 0.5.0.6, timed on the same saves with
  `edit_bench.mjs`, both builds in turns. Her 12-22: edit speed is fine as it is, so this only catches a slowdown.
- **She gets the verdict only**, once the pair is in: "same as <version>, within the normal range", or what is slower, by how much, and the range.

## Publishing and servers

- Steps: the sections below. What needs her yes: the `publish` skill. Commands run from the maps root. Don't ask her when to publish or for the yes: she says when it's ready. Keep its checks (smoke, perf_bench, strings)
  current meanwhile; after a big batch of landings, run its changelog review step.
- Ask for a server deploy only when something can't be tested without it, or right before a publish; otherwise server changes wait for the next
  publish.
- Slow Pages deploys: `gh run list --repo circularsquare/circularsquare.github.io`.

## Before asking for the yes

- **Build the newest publishable freeze** (`freeze.py list` says which): `freeze.py build` and deploy refuse any freeze that, when it was made, lacked a zone once shipped or its intercity drives (T-5705; her 12-07: never publish with a city mid-rebuild). Mark it kept with `freeze.py keep <stamp> "<version>"` before `freeze.py build`, so newer freezes can't rotate it out and rebuilds can go on meanwhile, and clear it with `freeze.py keep <stamp> --off` once `--verify` passes (T-6255).
- **Real network starts** (T-6338): `freeze.py build` converts them. To check right after the cut: `venv\Scripts\python.exe <release tree>\trainworld\pipeline\realnet.py resave trainworld\data\frozen\<stamp>\packs\real artifacts\trainworld\publish\<stamp>\starts` (about 4 min on 1 core, plus a compile on 3). Add `nyc osa` for those two (under 1 min). Good: exit 0 and "41 starts, N of 1838 lines run" (1,808 on 12-23; stopped lines are listed). Failed: exit 1 and "<file> did not convert", with the reason above it; the build stops too. Never `ship` them.

0. **Release review.** Run one Gemini adversarial pass over everything since the last publish, plus every line in
   `trainworld/notes/release-findings.md` ("Release prep" above); one fix round; clear
   the list after the publish.

1. **Changelog review (3-pass Neon + blind railfan audit, `docs/changelog-style.md`).** Before she is told the list is on the board, a hotfix's short one too, and again after items are added
   (her 12-24: "please sort / do normal pass over changelog before bringing it to me").
   - Pass 1 (Neon via `gemini_audit.py`): dump `next.json` + commit log since last tag; hide reverted/hidden work, unreleased WIP regressions, and internal noise; fold iterative churn into single items or expanded feature groups; collapse Tier-2 minor fixes into `<area> bug fixes` (`collapsed: true`, dynamic `(N)` count); reword in plain lowercase prose (no LLMisms, respecting `edited != null`); sort by area and player impact; mark 1–8 `highlights`; apply on master via `changelog.py batch`.
   - Pass 2 (blind train-enthusiast via `gemini_audit.py --no-tools`): feed *only* `changelog.py preview --md` so a fresh reader with zero codebase access flags jargon, opaque mechanics, and bloat.
   - Pass 3 (Neon rewrite): apply targeted fixes via `changelog.py batch` preserving `CLAUDE.md` vocabulary (`trips`, `calculating trips`), log summary to `notes/changelog-review.md`, and tell her what changed. Run on demand and before release.
2. **Highlights & sections** (`T-3591`, `T-5267`, `T-5268`): when a release has >= 20 initially open lines (`top-level + expanded subitems`), `changelog.py publish` emits `sections: true` (collapsible area headers, Highlights moved out) and `collapsed: [...]` (default-collapsed fix groups); under 20 open lines, flat list with no headers.
3. **She edits the changelog on the board.** Put the items she will see on the board's Changelog view (hide what
   won't ship, set the start-menu line, adjust stars and "Start collapsed in game"). Publishing empties the board's list.
5. **Her OK on new player text** blocks the publish: the rule is in the `publish` skill.
6. **Playtest list.** Give her one list covering everything shipping, from the unpublished changelog and the
   landings since the last publish (`git log` since the last publish commit), hidden items included. General steps,
   not exact ones ("make a bus line and add buses", "paint a fare zone, save and reload"), grouped by area, the
   riskiest first, on 8800. An update once went out too hastily without one. Only at this point, not throughout.
7. **New zones image** (T-3614): before the publish, if it adds ground no zone covered before, run
   `venv\Scripts\python.exe trainworld/tools/release/new_zones_map.py --version vX.Y.Z --after trainworld/data/frozen/<stamp>/packs/outlines.json`
   (add `--channel beta` for a beta). It compares the outlines that channel's page serves now with the freeze
   being built, so run it before the publish: afterwards nothing shows as added. Give her
   `artifacts/trainworld/review/<version>-new-zones.png`. No new ground, no image. Add `--world` when it adds in many
   places or across a wide area (the default layout tears a very wide map).
8. **Zones that moved** (T-6385): `venv\Scripts\python.exe -I trainworld/pipeline/freeze.py moved <stamp>` (seconds) on
   the freeze being built; give her its line (with any warning) and the full path of moved.md, or one line saying
   nothing moved. If `freeze.py moved` lists zones in a country with a real network start, or a re-solve's plan asks
   for it, run `venv\Scripts\python.exe trainworld/tools/release/riders_check.py <stamp>` on the freeze being built
   (about 30 minutes on 4 cores) and give her the report's full path.
9. The smoke, from the release tree with `$env:TW_CORES='4'`: `node trainworld/checks/smoke.mjs <maps root>/artifacts/trainworld/publish/<stamp>/dist` (light mode only, her 12-14).
10. **The bench, all three saves** (T-4025, about 40 minutes with the build): `node trainworld/tools/perf_bench.mjs build
   <hash> --label <version>`, then `run artifacts/trainworld/perfbench/dist/<version> --label <version>`. Anything it
   flags (more than 10% worse than the last publish on CPU, memory, bytes or solver time) goes to her as a trade-off
   with the numbers, before the yes. Whether it is slower than the last release comes only from
   "The full speed test" above. After the publish: `perf_bench.mjs published <version> <version>`.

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
rather than ask ("if you share the save, we can ..."), never a request of their time. She sees each reply first
(the `publish` skill).

## Servers and storage

- shonei-server: `.\deploy\deploy.ps1` from that repo, alone in its own PowerShell call; then `git push`
  separately, which her yes to the deploy covers.
- Old R2 versions: only through `python trainworld/tools/r2_purge.py <versions> [--yes]` (allowed by a permission
  rule; it refuses the live version, the newest 3 and anything not dated). Never a bare `rclone purge`.

## Right after a publish

Don't go idle. A publish tends to be followed by a quiet stretch while a lot is still open. Take a fresh look at
everything not done (TASKS.md by priority, her open asks, follow-ups agents filed, player reports since the
update), start what can go ahead, and send her a few bullets of what you are starting and what you'd do next.
