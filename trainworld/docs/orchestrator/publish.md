# Orchestrator: 8800, smoke, release prep and publishing

Read before a WASM or 8800 rebuild, a smoke, release prep, a publish or a server deploy. The trainworld orchestrator's only.

## 8800 and WASM

- A sim landing starts a full WASM prebuild on spare cores alongside the light build. The 8800 log says when it reuses a matching full build from the store or the snapshot itself.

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

**Only on master**: after a batch lands (fix or revert a commit that breaks master), with 1 NYC `perf_bench` run if it touched
loading or memory, judged on bytes and memory; and before a publish. At release, pause new agents; smoke and `perf_bench` on all three saves, 1 run each.
`node trainworld/checks/smoke.mjs [url]` from the maps root, about 3 minutes; `$env:TW_CORES='4'` for a light run on your own Vite.
**Before 0.5.1**: every row of `notes/old-saves-0.5.md` (what 0.4 saves lose) is closed by a survey rerun or by Anita (T-7506); an open row doesn't block it (her 12-23: "ideally ... but it's not a must"), and she is told how many are left.
Before a publish, `node trainworld/tools/perf_bench.mjs run <release dist> --leaks` (about 65 s): a failure blocks the publish.
A release build served on port 8800, for her or for a check, is opened with `?published=1` (add `&beta=1` for a beta): without it 8800 turns on
unfinished features players don't get (12-22: a false alarm on 0.5.0.6). The smoke's New York start drops the query, so smoke a release build with `artifacts/trainworld/scratch/orchestrator/smoke-dist.mjs <dist> <maps root>`, not on 8800.

## Release prep (the `publish` skill)

1. One Gemini adversarial pass over everything since the last publish, split by area, given each change's Goal (not the builders' reports) and
   `notes/release-findings.md`; one fix round; one full text and translation sweep across all locales (`i18n.mjs` + player wording); then the
   skill's checks. Clear the list after the publish.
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
0. **Player reports come first**: run the scan (player-reports.md) and read bug-reports on Discord before the first build of a release, and again
   before asking for her yes. A bug in the last beta that loses trips, money or saves is looked into before anything is timed (12-23: the report that held 0.5.1
   was posted at 17:19 and first read at 21:00, after four builds).
4. The start-menu line is hers, written on the board: publish what is there, and never ask her for it (her 12-20: "i update it on the board every time").
5. **Never say when an update will go out** (not "tomorrow noon", not "tonight") unless she asks in that message (her 12-23: "i've said many times that you shoudl not
   give time estimates of when update should be deployed unless i ask"). Say what is left. When she asks, read `notes/release-timings.md`; add a row after each publish.

## The full speed test

Her 12-20 procedure ("we can choose to explicitly do this full process rarely when we really need it ... mostly just for like update
deploys i think, or after changing something that we think probably would affect it").

- **When**: before an update deploy, and after a change likely to move loading, trip calculation or memory. Otherwise don't run it.
- **How**: one command, about 35 minutes for New York (it says so when it starts): `node trainworld/tools/perf_bench.mjs compare <old> <new>`. Each side is a release (`v0.5.0.6`)
  or a build's folder, on its own data, or the version players have now by its address (`https://anita.garden/trainsworld/`); a new release is its `freeze.py build` folder. It makes each build's own save of the network, opens both
  with Cores on Auto and the drawing players get, refuses the pair when they didn't load the same or one drew no map or lines (it leaves a picture of each), then times 3 pairs in turns.
  `--saves nyc,tokyo` adds Tokyo; `--on laptop` times on her laptop, which is quieter. Start it without the core hold: it takes 2 cores to see what loads and holds 4 only during each timed opening.
  `--first-open` is a different question: opening an older save for the first time, converting included.
- **Never judge speed on New York's real network** (her 12-23: "it's a small save and not at all representative of what players build"). Pass `--saves` with
  saves players made until T-7590 makes them the default.
- **The first edit on a save with many cities** (goal P1, checked at releases by her 12-23 "sure, yes"): beside New York, open the new build and the
  version before it at the same moment on the Arab Homeland save (day 2305, about 100 cities), place one piece of blueprint track, and time until trips are
  final. Do it as soon as the release copy exists, before the long session. New York alone has 4 cities and hid a wait 7 times as long (notes/T-7589.md;
  scripts: artifacts/trainworld/scratch/session051, pair-*).
- **How to read it**: the table's verdict says slower or faster only outside the normal range (one build against itself, notes/T-7306.md) and when no run
  of one build reaches the other's. "Can't tell": more pairs (`--pairs 6`). "NOT TIMED" says what differs and what to do; never time around it.
  It compares code and data together, as a player gets them. Against the live address, track shown, lines shown and trips calculated get no verdict: its files are downloaded. The trips are also given from the last city file on, without a verdict.
- **Never judge against a record from another day**: the same 0.5.0.4 build read 74% more CPU on 12-20 than on 12-19.
- **Edits too** (was goal P1, moved here by Anita 12-23): edits take about as long as in 0.5.0.6, timed on the same saves with
  `edit_bench.mjs`, both builds in turns. Her 12-22: edit speed is fine as it is, so this only catches a slowdown.
- **She gets the verdict only**, once the pair is in: "same as <version>, within the normal range", or what is slower, by how much, and the range.

## Publishing and servers

- Steps: the `publish` skill. Don't ask her when to publish or for the yes: she says when it's ready. Keep its checks (smoke, perf_bench, strings)
  current meanwhile; after a big batch of landings, run its changelog review step.
- Ask for a server deploy only when something can't be tested without it, or right before a publish; otherwise server changes wait for the next
  publish.
- Slow Pages deploys: `gh run list --repo circularsquare/circularsquare.github.io`.
