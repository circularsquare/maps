# T-6605 plan: load changes keep every held save's line routes

Written against master 726d0dd72. Launches after T-6604 lands (orchestrator's call, 12-15). Paths are under
`trainworld/` unless they start with `artifacts/`. Builder: Astra (tooling). Nothing here was run; timings are from
T-6551's and T-6604's scratch runs.

## Plan check findings, folded (notes/T-6605-check.md, PASS WITH FIXES)
- **No run against post-T-6604 master:** right. Done step 4 runs the check on master's WASM (must pass). The baseline
  section is reworded for T-6604 landing first. The builder greps T-6604's landed diff for new load-only functions.
- **Trigger misses:** right, checked on master. Folded:
  - legacy.rs (whole file; its callers are save.rs, save/frame.rs, world/load.rs and net.rs);
  - `lay_old_loops` (loops.rs:500), `lay_old_passing` (passing.rs:622), `init_legacy_spreads` (net/spread.rs:1520),
    `mark_legacy_stations` (spread.rs:1834), `keep_backs` (perdir.rs:672), all called from world/load.rs:61-146;
  - `off_track_pairs` (net/conns.rs:481, called by `settle_old_joins` :761). It is also read by invariants.rs:473, so
    it can trigger a run that wasn't needed; that is accepted.
- **Dry runs see uncommitted work:** right. `saveLoadReason` reads the working tree against base (`git diff <base>`)
  plus untracked files under `trainworld/sim/` (`git ls-files --others --exclude-standard`). Tests pass a `head`
  commit instead.
- **No name-trigger test:** right. 0d3c0c090 triggers only through an `init_legacy_spreads` hunk header. 575a7abd6
  only moves a doc comment naming `lay_old_passing`, so comment lines (`//` after the +/-) are skipped, and it gives null.

## Simplest model and invariant
- **Invariant:** on every held save, each line that ran under the reference build still runs under the landing's
  build, with the same stop count, length within 1 m, and each run's drawn route more than 8 m off the reference for at
  most 100 m in total (measured both ways). A landing that touches save loading lands only if this holds.
- **Stored once:** the reference routes, written by the check's `pin` command. They are not worked out again from master
  on every landing.
- **Why nothing simpler works:** T-6551 passed 2,029 tests and "0 lines lost of 1,871" on the held saves. Lengths and
  stop counts alone miss the diagnosis's class C (22 lines, same length, another way), so routes must be compared.
- **The thresholds are the diagnosis's own** (scratch/t6604/classify.mjs, cmp.mjs: 8 m per point, 100 m off-route, 1 m
  length). They split the 316 changed lines cleanly:
  - every A and B line: length change 0 m, at most 31 m off-route;
  - every C, D and E line: at least 486 m off-route, or a length change of at least 720 m.
- **Fake links aside, decided by measuring.** There is no excused-line list and no fake-link detector.
  - The 75 fake-link lines (A1, A2) stay inside the thresholds.
  - Stop positions are not compared: an A2 line's stop moves to the next platform track (4 m, once 100 m).
  - A later fake-link removal that moves a line further is refused. Moving the reference or a threshold changes a
    check's expected result, so it waits for her answer (CLAUDE.md "A failing test").

## Baseline: a pinned reference, kept at master before T-6551
- **Why stored, not master's build in the same run:**
  - A master baseline counts whatever landed last as right; T-6551 showed master can be wrong. The goal says "old
    route": the route a player had before a conversion changed it.
  - One build per run instead of two: half the time, and no waiting on the main tree's WASM rebuild.
- **Why it stays at master before T-6551** (WASM ead7812584be, scratch/t6604/wasm-old, the diagnosis's baseline), not
  master with T-6604:
  - Those are the routes the held saves had.
  - T-6604 was checked only to 1% of length (its plan's done-when). A D line 806 m longer on 135 km (0.6%) passes 1%
    and fails here. Pinning master with T-6604 would bless any such leftover without anyone seeing it.
  - So done step 4 runs the check on post-T-6604 master. A pass confirms T-6604 to the gate's standard. A failure is
    T-6604's leftover: the builder stops and reports the lines (see step 4).
- **The reference's WASM is kept** beside it, so the reference can be extracted again if the extraction changes.
- **Cost:** a non-load landing that moves routes is caught only at the next load landing. `--new <main tree's WASM>`
  then shows whether master fails the same lines.
- **Excusing lines master already fails: rejected.** A line already off could quietly get worse, and the gate would
  become a judgement call.

## What "touches save loading" means (`saveLoadReason(dir, base, head?)`)
It reads the tree's working diff against base under `sim/` plus untracked files there, leaving out test files
(`*tests.rs`, `/tests/`). Any of these counts:
- **Paths:**
  - `sim/save-levels/` (a level added or removed);
  - `sim/src/track/save.rs` and `save/` (decode, encode, frame, migrate_runs);
  - `legacy.rs`;
  - `wasm/saves.rs` (`TrackApi::load`, `reroute_against_ways`, `stop_every_pass`);
  - `wasm/mend.rs` (load repair);
  - `world/load.rs` (`TrackWorld::loaded`).
- **Names**, on a changed non-comment line or in a changed hunk's enclosing-function header:
  - functions: `settle_old_joins`, `off_track_pairs` (net/conns.rs), `pin_station_runs` (ways.rs), `faces_onto_pieces`,
    `init_legacy_spreads`, `mark_legacy_stations` (net/spread.rs), `home_saved` (world/remap.rs), `tidy_network`
    (names.rs), `lay_old_loops` (loops.rs), `lay_old_passing` (passing.rs), `keep_backs` (perdir.rs), plus any
    load-only function T-6604 added (grep its landed diff);
  - markers: `save::…LEVEL`, `save::OLD_…`, `conns_old`, `cycle_lenient`, `load_older`, `load_level`.
- **Hunk headers:** they name the enclosing Rust function only with git's built-in rust driver, which a new
  `trainworld/.gitattributes` line (`*.rs diff=rust`) turns on. overlap.mjs:168 and keep_hunks.py:15 read only the
  numbers, so they are unaffected.
- **Wrong headers:** a changed signature line gets the previous function's name (669fe1ac2 shows `faces_onto_pieces`
  for a `lanes_around` change). A false positive costs one run, about 5 min; a miss is a T-6551.

## Changes
- **checks/held-saves.mjs (new)**
  - **CLI:**
    - `node trainworld/checks/held-saves.mjs [--new <wasm dir>]`: the default is this tree's `app/src/wasm/track`.
      Exit 0 passes, 1 refuses, 2 means machine trouble.
    - `pin --wasm <dir> --why "<text>" (--add <file.save> | --add-list <list.json> --from <folder>)... | --all`
      copies the saves in (bytes already held are skipped; a name clash gets its parent folder's name as a prefix),
      extracts them and merges them into the reference. Each pin appends `{at, wasm sha, saves, why}` to `pins`.
  - **Held folder** `artifacts/trainworld/held-saves/` (gitignored; `twpaths.mjs` `maps()` always resolves to the main
    tree): `saves/`, `wasm-<sha>/`, `verdicts/`, and `reference.json`.
    - Per save: sha1, load seconds, lines.
    - Per line: runs, stop count, length, and each run's spine points (`line_polylines` rows with `branch` -1, not
      hidden, every 3rd point plus the last, as extract.mjs keeps them).
  - **Opening a save** takes the game's steps (clockSaveOpen.ts `openSave`, clockGround.ts `openNetwork`): decode;
    convert the frame only when it isn't the new-game frame; `set_load_level(header.level ?? 0)`; load.
    - `set_load_older_update(true)` on every save. Every held save is old, and `isOlderRelease` would flip at each
      publish. convert_legacy_saves.mjs:131 does the same.
    - `trackFrameKind`, `frameKindNumber`/`NEW_GAME_FRAME` and `LINE_INFO_STRIDE`/`LINE_COL` come from the app through
      `loadApp`, once in the parent (as t2935-held-count.mjs:12 does).
    - The line_polylines strides come from `TrackApi.polyline_strides()`; `first` and `count` are its last two columns.
    - If saveFile.ts won't bundle, copy hotfix0503/common.mjs's frame test with its source named, and list the copy
      in the report.
  - **Metres:** `scaleOf` (common.mjs) and cmp.mjs `off()`, moved in as they are.
  - **Runs:** one child per save (`windowsHide`), the longest first.
    - Pool size: `cores.mjs` `corePlan()` with `TW_CORES_WANT=3`, `TW_CORES_MIN=2`. Korea's 244 s load bounds the
      run, so 3 cores take as long as 4: about 5 min.
    - A `checks/lib/progress.mjs` line for each save done, and at least once a minute.
  - **Memo:** `verdicts/<sha1 sim_bg.wasm>-<sha1 reference.json>-<sha1 this file>.json`, holding the failing lines in
    full. The run under landing.lock takes about 1 s when nothing moved.
  - **Refusal output**, last (runSteps keeps 40 lines): one line per failing line, at most 30, then the verdict path.
    For example: `game-day-324 L5 "Shiretoko Line": length 97,012 -> 267,990 m; route 142 km off, leaving at (x, y)`,
    `stopped`, `stops 12 -> 11`, `save no longer loads`.
  - **Exports** `saveLoadReason`. The CLI runs only when the file is run directly.
- **checks/agent-tree.mjs**
  - New `heldSaves(dir, base)`: when there is a reason, `rebuildTreeWasm` if `!treeWasmFresh`, then `runSteps`
    `['held saves', node, [checks/held-saves.mjs], root]`.
  - Called in `testBeforeLock` after the Rust step (the real run) and in `landTree` after `quickChecks` (a memo hit
    unless master's sim/ moved).
  - The finish and land dry runs print `would run the held-saves check: <reason>`.
  - One clause in the header. `--skip-checks` skips it.
- **checks/held-saves.test.mjs (new)**, `node --test` with `head` commits:
  - a4458a453 gives save-levels; 3fd43c4c4 gives wasm/mend.rs; 0d3c0c090 gives `init_legacy_spreads` (hunk header);
  - 575a7abd6 (comment only), 14b401939 and 726d0dd72 give null.
- **trainworld/.gitattributes (new):** `*.rs diff=rust`.
- **Docs:**
  - landing.md "Land and archive a tree", one bullet: what triggers the check; a refusal lists lines; re-pin
    (`pin --all --wasm <dir> --why "<ask id>"`) only with her answer.
  - CLAUDE.md testing budget: "the save checks" names `checks/held-saves.mjs`.
  - DECISIONS.md: the pinned pre-T-6551 reference, with the reasons above.
  - checks/INDEX.md regenerated (`tools/checks_index.py`); notes/T-6605.md.

## Production files
- trainworld/checks/held-saves.mjs#*, trainworld/checks/held-saves.test.mjs#*
- trainworld/checks/agent-tree.mjs#heldSaves#testBeforeLock#landTree (plus the two dry-run lines and the header)
- trainworld/.gitattributes, docs/orchestrator/landing.md, CLAUDE.md, DECISIONS.md, checks/INDEX.md, notes/T-6605.md
- Outside git, written by the first pin: artifacts/trainworld/held-saves/

## Readers, from a search
- **agent-tree.mjs:**
  - `testBeforeLock` :941, called at :1539 and :1804;
  - `landTree` :959 (checks :986-990), called at :1547 and :1807;
  - dry runs :1519, :1789;
  - reused unchanged: `rebuildTreeWasm` :838, `treeWasmFresh` :833, `runSteps` :678, `touchesSim` :659.
- **Run rights:** worker_allowlist.py:281 `checks_scripts()` lists every checks/*.mjs.
- **Strides:** `polyline_strides` at clock.worker.ts:301 and railPolylines.ts:20; `LINE_INFO_STRIDE`'s owner is
  infoRows.ts:35.
- **Hunk parsers:** overlap.mjs:168, keep_hunks.py:15, test_worker_allowlist.py:137 (all read only the numbers).
- **Owners:**
  - reference.json and the held folder: `pin`;
  - `saveLoadReason`: held-saves.mjs, read only by agent-tree.mjs;
  - the held list lives in reference.json; hotfix0503/held.json is read once.

## Deletes
files: (none)
Nothing tracked goes. Scratch hotfix0503 section 1 (s1.mjs) is superseded and stays as scratch.

## What the player will see
Nothing. This changes landings only. No player text, no changelog item.

## Not asked for (ideas, not built)
- **Gate round trips too?** Her old-save rule says "figures". Round trips on the B lines moved -8% to +27% through
  waiting, so they would need a tolerance she sets.
- **Let a landing pass when master already fails the same lines**, as long as it makes none worse?
- **Add each bug-report save she downloads to the held set** (`pin --add`)?

## Edit time, landing time, derived state
- **Edit time ok:** nothing runs in the game.
- **Landing time:** load landings only, about 5 min (plus about 2 min when the tree's WASM is stale) before
  landing.lock. Under the lock, only after a memo miss.
- **Derived state:** the verdict memo, keyed by content, so it can't go stale. The reference has one owner (`pin`) and
  moves only with her answer.

## Done command and tests (the fixtures are the diagnosis's builds)
1. **Pin:** `node trainworld/checks/held-saves.mjs pin --wasm artifacts/trainworld/scratch/t6604/wasm-old --add-list
   artifacts/trainworld/scratch/hotfix0503/held.json --from C:/Users/anita/Downloads --add
   artifacts/trainworld/scratch/orchestrator/berlin/trainsworld-berlin-day-2.save --why "master before T-6551
   (ead7812584be)"`. Expect 40 or 41 saves and about 1,871 running lines.
2. **`--new artifacts/trainworld/scratch/t6604/wasm-new`** (T-6551's build) exits 1.
   - **Stop rule:** the failing lines are exactly classes.tsv's 56 C, D and E rows, and none of the A or B rows (match
     them with a one-off script in the scratchpad).
   - If the sets differ, report the differences with their measures. Don't tune the thresholds.
3. **`--new artifacts/trainworld/scratch/t6604/wasm-old`** exits 0 with 0 failing lines.
4. **`--new <main tree's app/src/wasm/track>`** (post-T-6604 master) exits 0.
   - If it fails, stop and report the lines as `Ask Anita:`: fix them (a new task) or re-pin to master with T-6604.
   - Don't re-pin and don't change a threshold yourself.
5. `node --test trainworld/checks/held-saves.test.mjs`; `node trainworld/checks/gates.mjs --change tooling`.

## Estimate
- **Similar finished work:** T-6591 (+251/-65, 34 min launch to landing), T-6586 (+383/-258, 80 min), T-6602 (+230,
  14 min).
- **This task:** about 280 lines plus four runs of about 5 min each: **about 65-75 min, Astra.**

goal T3: true after T-6604 lands and this check confirms it (done step 4). Until then, still untrue on master (56
held-save lines run other ways), held by T-6604. After that, a load change that breaks held-save routes is refused at
landing.

VERDICT: simplest
