# T-6335 plan: a real network start loads at its pack's save level, as opening the pack as a file does

**Mid-build call (orchestrators 13 and 15, 12-12, from the code-written review artifacts/trainworld/claude-reviews/t6335.md):**
the pack writers stamp the encoder's save level in the header they write (pipeline/realnet.py `_game_bytes`, realsave.rs
`level` and the resave output), so a pack written from new track bytes never carries an older level and re-runs
repairs it already has. Same invariant as the plan's, enforced at write time too.

Written 12-12 against master 4d5f55b91, read only; nothing was run. Source: notes/T-6330.md (the probe, master
3b0b92a90). Paths under `trainworld/` unless they start with `sim/src/track/` (written in full below).

## The fault
`app/src/workers/clockSaveOpen.ts openSave` calls `openNetwork(net, fresh ? undefined : decoded.header.level ?? 0)`.
A new game from `data/packs/real/<id>.save` (`fresh` set) passes no level, so `TrackApi::load` takes this build's
`save::LEVEL` (90+) and treats the pack as written today. The packs were written at level 48 (T-3965's resave, commit
53d7a0fc8, LEVEL 48; T-3958 matched them byte for byte) and their headers carry no `level`. So every migration from 49
up is skipped on a new game: the old-cycle mend (`OLD_CYCLES` 73, `cycle_lenient`), the loop mend (`LOOPS_LEVEL` 80),
the off-track pair drop (`FAN_TRACK_LEVEL` 90), and the decode-time readings (`ENDS_LEVEL`, `AXIS_LEVEL`, `FACE_LEVEL`,
`BALLOON_LEVEL`, `ONES_LEVEL`, `PUSHFREE_LEVEL` in save/decode.rs). Opening the same pack as a file passes 0 and runs
them all: 1,714 of 1,838 lines run against 9 (probe). v0.4.7.2 worked because its LEVEL then matched the packs.

## Simplest model and invariant
- **Invariant:** the save level a network is loaded at is a fact of its bytes (the game header's `level`, 0 when
  absent), the same for every way it is opened: autosave, file, community, or a new game's start. A new game replaces
  the header's clock, money, fares and records, never its level.
- **Change:** `openSave` passes `decoded.header.level ?? 0` whether or not `fresh` is set. One expression; the `fresh`
  branch goes. A new game is then saved at this build's level, so the migrations run once, on the first load.
- **Why nothing simpler works, and why not store the mended network once instead.** The store-once option is to
  re-ship the 41 packs re-saved through the load (`realsave resave` at their level, header stamped). It bakes today's
  mend into data: T-6299, T-6332 and T-6336 then each need another 41-pack ship (an R2 data change at publish, her
  word) before new games see them, and the next migration repeats this bug for any pack not re-shipped. The rule above
  makes every pack, old or re-shipped, load correctly with no data change. A re-ship stays possible later as a
  load-time saving if the measured seconds call for it (below).
- **Why 0 and not 48 for these packs:** 0 is what a file open already uses and what the probe measured. Stamping 48 in
  the headers is a data ship for the steps at 47 and below only, which on these packs are no-ops or keep what showed:
  the station merge (stations are anchors since T-3965), building names (none), old station names (`old_names` keeps
  the shown name, only unbinding it), bus rows, single-track station ways. The test below checks the first; if any
  changes a station or a line's stops, stop (stop rule 3) and the orchestrator decides the stamp.

## Changes
- **app/src/workers/clockSaveOpen.ts `openSave`:** the `openNetwork` call takes the header's level for every load; the
  T-3647 comment above it says the level is the bytes', a new game's start included.
- **sim/src/bin/realsave.rs `resave`:** its doc comment's "A new game loads a start at this build's level and never
  merges" becomes: a start loads at its header's level (none, so 0), as a file does.
- **New ignored test** (below), the standing measure for T-6330's goal (more than 99% running), reused by T-6299,
  T-6332 and T-6336 to re-count.
- **Docs:** docs/track-and-service.md (line 1160, the merge paragraph): replace "A new game never merges: a real
  network's start is merged when it is built or re-saved" with: a real network's start is merged when it is built or
  re-saved (`realsave`, T-3965) and loads at its pack's level like any save. DECISIONS.md Track (or Saves): the load
  level is the bytes', absent is 0, new games included; packs not stamped or re-shipped (the reasons above).

## Readers, from a search (master)
| Thing | Readers | Owner |
|---|---|---|
| the level passed to `openNetwork` | app/src/workers/clockGround.ts:720 (`set_load_level`); sim/src/track/wasm/saves.rs:132 (taken), :134 (`decode_at` -> save/decode.rs:75-85, :503, :1271, :1911), :156, :162, :165, :169, :171, :199-200; app/src/workers/clockMain.ts:591 (`take_old_names`, from saves.rs:169) | clockSaveOpen.ts `openSave` (its only caller with a header); clockPanic.ts:238, :246 pass none (this build's bytes, right) |
| a pack header's `level` (absent) | clockSaveOpen.ts:339; sim/src/track/wasm/mend_tests.rs:400 `save_net` (`map_or(0)`, as the game); app/src/workers/saveFile.ts:376 (newer-save check: absent passes) | pipeline/realnet.py `gamesave` writes the header |
| `fresh` | clockSaveOpen.ts:310 (header), :319 (`converted`), :339 (this change), :342 (side flip), :351 (fares), :376 (lineage) | `NewGameSpec` |
| `load_stopped` / `load_stopped_links` after a new game | clockMain.ts:795-796 -> clockClient.ts:1205-1210: `realLoad` is false for `from: "new"`, so no stopped-lines notice and no legacy prompt on a new game (unchanged) | wasm/saves.rs |

Not readers: app/src/game/realShare.ts (precomputed shares from 11-18, when the starts' lines ran); NewGame.tsx (fetch
only); `save_stations` before the load (reads no level).

## Deletes
The `fresh ? undefined :` branch in `openSave`. Nothing else.

## What the player will see
Starting a new game from a real world network (Real world network in the new game sheet) now loads with the same
repairs as opening that network's file: each line end gets a turnback crossover, free and built, where one fits, and
the lines run with their trains. On today's beta almost every line of these starts is stopped (9 of 1,838 run); after,
about 1,714 run (93%, the probe's file-level figure), and the rest stay stopped as today: 25 fail their path check
(T-6336) and 99 find no way back (T-6299 and T-6332). The loading screen shows the extra old-network steps and takes
longer by the mend's seconds (measured below, per start). Clock, money and fares start fresh as before; no notice
about stopped lines appears on a new game, as today. No new text. Changelog (area track, `--fix`): "Real world
network starts run their lines again."

## Edit time and derived state
- No edit, preview or per-edit work changes. A new game from a real start pays the old-save load steps once (the
  mend's searches, about 1 s a line natively on Korea, likely less here); its later loads are current-level loads.
- Derived state: none. The level is read from the bytes at each load.

## Order with T-6299 and T-6332
- **Can land before either; no shared file.** T-6299 is sim only (its `load_timed` edit is in load_timing_tests.rs,
  where this adds a separate test fn: a rebase at most); T-6332 is world/load.rs and wasm/mend.rs.
- **T-6299:** packs at level 0 are below `OLD_CYCLES`, so they take the ordinary old-save mend with T-6299's legacy
  trials, not its "beta save once" rule (past `OLD_CYCLES` with no `LLT1`). Without T-6335, that beta rule would catch
  new-game starts by accident (level 90, no `LLT1`) while the decode-time readings stay wrong. A new game then saves
  with `LLT1` at today's level.
- **T-6332 does not need T-6335 to land** (its tests are Korea and hand saves), but its gain reaches new games only
  through this: fresh starts reach `mend_old_cycles` only at their pack's level. Land T-6335 first, then re-run its test
  after each of T-6299 and T-6332 to count what is left for T-6336 and the 99% goal.

## Tests and done
- **New, ignored, in sim/src/track/wasm/load_timing_tests.rs: `t6335_real_starts_run`.** Each `data/packs/real/*.save`
  loaded through `mend_tests::load_real` (the header's level, as the game now does; `T6335_LEVEL` loads at a given
  level instead, as `T6179_SAVE` names a save, so a run at `save::LEVEL` shows how new games loaded before this). Prints
  per start: rail lines, running, stopped by `NoWayBack`, `NoLapBack`, `LinePath`, station count, load seconds and the
  "mending old lines" step's seconds; then totals and the stopped ids. Asserts no count: figures are judged against
  the run at `save::LEVEL` in the same session and notes/T-6330.md.
- **Game run (App logic row):** with play.mjs, a new game from the Cairo start (8 lines, the smallest with every line
  stopped on master) on the tree's WASM: all 8 running, from 0 on master's build; no stopped-lines notice.
- Commands (Rust first, both in one session, the second in the background with wait.mjs on its log):
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6335_real_starts_run -- --ignored --nocapture`, then
  the same with `T6335_LEVEL` set to `save::LEVEL`'s number (`TrackApi::save_level`); `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `agent_cargo.py test`; `node trainworld/checks/gates.mjs --change fix`.

## Stop rules (the header-level run against the `save::LEVEL` run, same session, same build)
1. Premise: the `save::LEVEL` run has fewer lines running than the header-level run (probe: 9 against 1,714). If not,
   stop with both totals.
2. A rail line running in the `save::LEVEL` run is stopped in the header-level run: stop, list (probe: none).
3. A start whose station count or any line's forward stops differ between the two runs: stop, list (a step at 47 or
   below changed the pack; the stamp question above).
4. The game run's running count for Cairo differs from the header-level run's Cairo row: stop with both.
5. Any existing test fails: stop and ask with expected and got.
- Report, not a stop: the per-start table, totals against the probe's 1,714, new-game load seconds per start before
  and after with the five slowest and the percent added (London and Osaka, 171 lines each, likely worst).

## Production files
- trainworld/app/src/workers/clockSaveOpen.ts#openSave
- trainworld/sim/src/bin/realsave.rs#resave
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6335_real_starts_run (new)
- trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

## Estimate and builder
One expression, a doc comment, two doc lines and one print-only test like `t6179_day324_loads_in_time`, plus two
41-start runs (load time unknown: about 10-25 min each guessed, the mend at about 1 s a line or less) and one WASM
build with a game run (about 15 min): **about 60-75 min of one agent, mostly waiting. Builder: Astra** (load path;
Neon if Astra is busy).

VERDICT: simplest
