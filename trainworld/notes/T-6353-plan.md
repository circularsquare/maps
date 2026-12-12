# T-6353 plan: stopped lines are retried once on each new update

Check fixes folded 2026-12-12 (notes/T-6353-check.md).

Written 12-12 against master 84d8eb71b. Read only; nothing was run. Sim paths are under `trainworld/sim/src/track/`, app
paths under `trainworld/app/src/`. Background: notes/beta-saves-repair-2026-12-12.md.

## Simplest model and invariant
- **Store once: the save's header names the update that wrote it** (`SaveHeader.release`, the running build's
  `runningRelease()`, written by the one header writer beside `level`).
- **Invariant:** a load retries a save's stopped rail lines (once, with the existing load mend) exactly when its header
  names an older update than the running one, or none. The build that writes the header is the build whose load did
  that update's retry, so the stamp and the repaired network are always written together and never disagree.
- **Why not reuse something:** `SlotSummary.release` (T-5799) is on the IndexedDB card, not in the save: files,
  community copies and backups lose it, and `openSave` sees only bytes. `LLT1`'s `PLACER_VERSION` (T-6299) is a
  hand-bumped second key that never fires for fixes outside the placer (T-6323, T-6333); every fix ships in an update,
  so the update key covers it, and it is retired (Deletes). The save level moves only with format changes.
- **What "stopped" is:** a rail line whose derived `line_broken` is set and whose check is `NoWayBack` or `NoLapBack`
  (the mend's own `no_return` test in mend.rs): the cases the mend's repair (return trip, crossover search, free build,
  0.4-style turnback fallback, T-6299) can fix. A line broken by its path (deleted track, `LinePath`) has nothing for a
  crossover search to do; the route repairs that run on every load (`reroute_against_ways`, `stop_every_pass`) already
  retry it each load.
- **No pause state exists.** The track model has no "player stopped this line" flag; a line with zero trains is not
  broken and is untouched. A crossover spot the player removed stays removed (the placer reads `xo_drops`, T-5834).
- **Player's ring setting kept:** a retried ring set both ways that still can't run the other way stays both ways and
  broken (E26). R76's One way stays for the saves it covers today (below `LOOPS_LEVEL` and the lenient window).

## Places that change
- **app/src/game/release.ts**: new `isOlderRelease(saved: unknown): boolean`, beside `compareRelease`: true when `saved`
  is absent, or `compareRelease(saved, runningRelease())` is below 0; a name it can't compare counts as older unless it
  equals the running one.
- **app/src/workers/saveFile.ts**: `SaveHeader.release?: string` (doc: the update that wrote it; absent before T-6353,
  read as older) and `HEADER_FIELDS.release` (the typecheck makes the list complete).
- **app/src/workers/clockSaveOpen.ts**
  - `header`: adds `release: runningRelease()`.
  - `openSave`: passes `isOlderRelease(decoded.header.release)` to `openNetwork`, next to `decoded.header.level`.
    Read from `decoded.header`, as the level is: a new game from a real network start keeps its pack's network repairs.
- **app/src/workers/clockGround.ts** `openNetwork`: third parameter `older?: boolean`; calls
  `set_load_older_update(older)` beside `set_load_level` (panic recovery passes neither: this build's own bytes).
- **sim wasm.rs** `TrackApi`: field `load_older: bool` beside `load_level`, false in `new` (and `of_world` if it lists
  fields).
- **sim wasm/saves.rs**
  - new `set_load_older_update(older: bool)`, taken by the next `load` (`mem::take`, as `load_level`).
  - `load`: the `mend.retries` line keys on `older` (lines with legacy ends, for `retry_legacy`/T-6300), not on
    `saved_placer`. The `beta` list becomes `retry`: `level > OLD_CYCLES && older`, lines `line_broken` with
    `NoWayBack` or `NoLapBack`. Below `OLD_CYCLES` the lenient mend already takes every such line (`ran` includes
    `no_return`), so the guard keeps 0.4 saves exactly as today.
- **app/src/game/sharedSave.ts** `FIELDS` (`Record<keyof SaveHeader, ...>`): add `release: opt(str)`, or `npm run check`
  fails once `SaveHeader` has the field.
- **sim wasm/mend.rs** `mend_old_cycles`: parameter `beta` renamed `retry`. A retry line is one `m` holds only for the
  retry: `retry.binary_search(&l).is_ok()` and none of `lenient && ran(l) && check_line(l).is_err()`, `open_lap(l)`,
  `link_broken.contains(&l)`. Retry-only lines are left out of `one_way_old_rings`'s input and of `stopped`'s filter
  (they were stopped when saved; the load stopped nothing); a line the old rules already admitted (a level 74..79 ring,
  `OLD_CYCLES` 73 < level < `LOOPS_LEVEL` 80, that `open_lap` takes) keeps its One way try and its `stopped` report, as
  today, even when it is also in `retry` (whose `NoLapBack` now covers it). One predicate, used at both places.
- **sim save.rs, save/encode.rs, save/decode.rs, save/frame.rs, net.rs, net/store.rs**: see Deletes. `LLT1` bytes are
  unchanged.
- **sim save-levels/T-6353.level**: one line, "T-6353: the header's release, the update that wrote the save" (a new
  header field, docs/orchestrator-ref.md "A save-format change"; no blocks line). Level 91 to 92.
- **docs/track-and-service.md** "Old saves and turnbacks": the last three sentences become one rule: the first load in a
  newer update (or of a save from before T-6353) gives every stopped line one more repair try; `LLT1` holds the
  stations only.
- **docs/track-rules.md** D6 (code: `wasm/saves.rs` `load`; test: the new mend test). **SPEC.md** section 11, after the
  card-facts sentence: the header records the update that wrote it; the first load in a newer update retries its
  stopped lines once [T-6353]. **DECISIONS.md** (Track): load retries key on the update, not a placer revision.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `saved_placer` | net.rs:1225, net/store.rs:115, save/decode.rs:1328, save/encode.rs:96, :101, wasm/saves.rs:166, :203 | decode of `LLT1` (goes) |
| `PLACER_VERSION` | save.rs:391, save/encode.rs:96, save/tests.rs:902, wasm/saves.rs:166; mend_tests.rs:150-151 pokes its byte | save.rs (goes) |
| beta / retry list | wasm/saves.rs:202-208, wasm/mend.rs:64, :72, :89 | `TrackApi::load` |
| `mend.retries` | wasm/saves.rs:167, wasm/mend.rs:248, wasm/snapshot.rs:318 | `TrackApi::load` |
| `load_stopped` | wasm/saves.rs:279-280; app workers/clockMain.ts:795; bin/demand_mem.rs:371 | `TrackApi::load` |
| `load_level` / `set_load_level` | wasm.rs:283-284, :486, wasm/saves.rs:124-132; app workers/clockGround.ts:720; tools/convert_legacy_saves.mjs:130, :170; 30-odd tests (unchanged) | app `openSave` |
| header writer | workers/clockSaveOpen.ts:31-34 `header` (the only `game: "anitabuilder"` writer) | `header` |
| header fields | workers/saveFile.ts:363-377 (`HEADER_FIELDS`, `headerUnread`), game/sharedSave.ts:55-74 `FIELDS` (a `Record<keyof SaveHeader, ...>`: needs `release: opt(str)`), :114 (copies listed fields, so a community copy keeps `release`) | saveFile.ts |
| `converted` | save/frame.rs:6 (`use super::{decode, encode::converted}`), :25, :169 | encode.rs (goes) |
| `runningRelease` | game/release.ts:8, workers/clockSaveOpen.ts:182 (slot card), ui/SavesPanel.tsx:131-133 | release.ts |
| native "as the game loads it" | wasm/mend_tests.rs:576-581 `load_real_bytes` (used by load_timing_tests.rs:29, mend_tests.rs:23, :588) | mend_tests.rs |

- `saveNetKey` (workers/demandCache.ts:88-93) hashes named header fields only: the kept-trips key is unchanged.
- `load_real_bytes` and `convert_legacy_saves.mjs:130` (the input load) call `set_load_older_update(true)`: held saves
  carry no release, so they load as today. The verify reload at `:170` does not: it loads the converted save, which is
  this build's own. Packs carrying `release` is T-6338's job.
- `bin/demand_mem.rs:369` also calls `set_load_level`; it compiles unchanged and needs no `set_load_older_update`.

## Deletes
- `save::PLACER_VERSION` becomes `LLT1_REVISION: u64 = 1`, documented as retired: written as 1, read past.
- `Network::saved_placer` (net.rs, net/store.rs) and its decode assignment (the value is read and dropped).
- `encode_placer`'s `placer` parameter: `LLT1` is always written. `converted` and its comment go; save/frame.rs (the
  `use super::{decode, encode::converted}` at :6 and the calls at :25 and :169) uses `encode`, which is `converted`
  minus the placer value (same `BODY_LEVEL`, same `net.auto_turnbacks`), since the retry key now lives in the header,
  which conversion never touches.
- In mend_tests.rs: the `LLT1` slicing in `t6299_beta_save_stopped_line_tried_once` and the byte poke in
  `older_placer_save`, both replaced by `set_load_older_update(true)`.
- docs/track-and-service.md: the "placer's version" and "A 0.5 beta save without that block" sentences.

## Tests (each shows one claim)
- **mend_tests.rs `t6353_stopped_line_retried_once_per_update`** (replaces `t6299_beta_save_stopped_line_tried_once`).
  Fixture: `old_save()` (a 0.4-shaped line stopped `NoWayBack` on double track beside a running line, the Korea shape
  T-6299 built it from), with `LLT1` left in:
  - loaded plainly: line 0 stays broken, `load_mended` empty (a save from this update is not retried);
  - loaded with `set_load_older_update(true)`: `load_mended == [0]`, line 0 runs, trains `[4, 2, 0]` kept,
    `load_stopped` empty;
  - that game's `save()` loaded plainly: `load_mended` empty.
- **loop_way_tests.rs, level 74..79 ring** (the same file, one more case): a ring save at a level between `OLD_CYCLES`
  and `LOOPS_LEVEL`, loaded with `set_load_older_update(true)`, still gets the One way try and the `stopped` report it
  gets today.
- **`older_placer_save`**: loads `rolled_back_save().save()` with `set_load_older_update(true)`;
  `t6299_retry_lays_the_crossover_once_room_is_made` and `t6299_retry_keeps_history...` pass unchanged.
  `t6299_mend_rollback_keeps_the_turnback`'s `!retry_legacy_due()` holds as is.
- **loop_way_tests.rs `t6332_old_ring_on_one_way_track_loads_one_way`**, one more load: `LEVEL` with
  `set_load_older_update(true)` keeps the ring both ways and broken (`NoLapBack`), and `load_stopped` is empty.
- **Real beta save, before and after:** her Melbourne beta save (noyaxae, notes/noyaxae-melbourne-2026-12-12.md) through
  `t6179_day324_loads_in_time`, once before the edits and once after, in the tree. **Stop rule:** a line broken after
  that ran before, or a line mended before and not after, stops the work and goes in the report.
- **App:** no unit test (`isOlderRelease` is four lines). The typecheck covers `HEADER_FIELDS`; checks/t1826-saves.mjs
  covers header round trips and newer-save refusal.

## What the player will see
In 0.5.0.1, opening a 0.5 beta save repairs the same stopped lines as today, for free, and stopped rings get a
crossover try too, with no other change. Opening that game again in 0.5.0.1 repairs nothing and costs no extra time.
From the next update on, the first time each save opens, every line still not running gets one more free try with that
update's repairs: some start running, any crossovers they need are laid free and off the undo history, and the
"mending old lines" loading step shows for that one load. A line that stays stopped shows no new alert, since it was
stopped when saved. A game closed before it is saved retries on its next open with the same result.

## Edit time, load time, derived state
- **Edit time: nothing.** No edit, preview or per-edit save work changes.
- **Load time:** only on a retry load, once per update per save: about 0.2 s per stopped line (day-324's whole mend,
  19.7 s, 34% of its load) up to 1-2.5 s for a line whose search runs out (T-6252/T-6335), native; WASM slower. A
  save from the running update pays nothing new.
- **T-6324** (stored verdicts for lines saved broken) reads the same flag: it may skip a search only when the save is
  from the running update. One owner, `TrackApi.load_older`; T-6324 adds no key of its own.
- **Derived state:** the slot card's `SlotSummary.release` is a second copy of the header's value, written by the same
  save from the same `runningRelease()` call: a listing cache, named here per "one copy per rule".

## Production files
- trainworld/app/src/game/release.ts#isOlderRelease
- trainworld/app/src/workers/saveFile.ts#SaveHeader#HEADER_FIELDS
- trainworld/app/src/workers/clockSaveOpen.ts#header#openSave
- trainworld/app/src/workers/clockGround.ts#openNetwork
- trainworld/app/src/game/sharedSave.ts#FIELDS
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/sim/src/track/wasm/saves.rs#set_load_older_update#load
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles
- trainworld/sim/src/track/save.rs#LLT1_REVISION
- trainworld/sim/src/track/save/encode.rs#encode_as#converted#encode_placer
- trainworld/sim/src/track/save/decode.rs#decode
- trainworld/sim/src/track/save/frame.rs#*
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/store.rs#new
- trainworld/sim/src/track/save/tests.rs (the `LLT1` expected bytes)
- trainworld/sim/src/track/wasm/mend_tests.rs#t6353_stopped_line_retried_once_per_update#older_placer_save#load_real_bytes
- trainworld/sim/src/track/wasm/loop_way_tests.rs#t6332_old_ring_on_one_way_track_loads_one_way- trainworld/sim/save-levels/T-6353.level
- trainworld/tools/convert_legacy_saves.mjs
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md (D6), trainworld/SPEC.md (section 11),
  trainworld/DECISIONS.md

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save artifacts/trainworld/feedback/discord/bug-reports/1581374730730999848-1-trainsworld-melbourne-sandbox-day-336.save t6179_day324_loads_in_time -- --ignored --nocapture`, before and after (`--save` sets `T6179_SAVE`; no env prefix, so it runs in PowerShell)
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/t1826-saves.mjs`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (no route or capacity change) plus the save check; no benchmarks, no
  NYC figure diff (NYC's save loads as before on first open).
- Changelog: one raw item, area track, `--fix`: "The first time a save opens in a new update, lines that stopped
  running get one more try at the crossovers they need." `--note "T-6353"`.
- **Overlap:** t6323 edits wasm/mend.rs, mend_tests.rs and docs/track-and-service.md. Launch after it lands.
- **Estimate:** T-6332 (+50/-17, 20 min Astra) and T-6335 (+21/-11, 18 min Astra) are the nearest; this is about +90/-40
  across app and sim, plus a WASM build, the save check and two real-save runs: **45-55 min, Astra.**

VERDICT: simplest
edit time ok
derived state: the slot card's release copies the header's, written by the same save
visible: on the first open of a save in each new update, still-stopped lines get one free repair try; repeat opens change nothing
limits: retries cover NoWayBack and NoLapBack lines only (a broken path is retried by the every-load route repairs); a save opened and closed without saving pays the retry again; each publish must add its updates.ts entry (the publish skill already requires one), or its saves carry the previous name and the next update retries them once more
gaps: whether 0.5 beta-save rings, which may have run in 0.4, should also get R76's One way (default here: no, E26 keeps the player's setting; a question for Anita); possible ack: a retry lays free crossovers on lines the player left stopped in play; T-6310's v0.5 beta entry and every beta publish's own entry must land, since `runningRelease()` on master's beta channel still reads v0.4.7.2
