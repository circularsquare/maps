# T-6611 plan: a crossover stays single when its host goes single and back

**Call made mid-build, 12-15 21:42 (orchestrator, to t6611):** Design round (after Neon's FAIL, artifacts/trainworld/review/T-6611-neon-review.md): build the rewritten notes/T-6611-plan.md, with the three gap fixes in notes/T-6611-check.md section 5 (two missed BODY_LEVEL readers, the decoder's unknown-bit detail). Keep unfit's match with d.tracks.is_crossover() in place of crossover_shape; drop the compile.rs diff and the market-rows.json and registry.json hunks (git checkout them to master's). Then agent_cargo.py test --full, held-saves.mjs, agent_cargo.py check, gates, and report with Fate: done. A failing test: fix your own code; ask before you change any expected result.

**Call made mid-build, 12-15 21:46 (orchestrator, to t6611):** The orchestrator restored market-rows.json, registry.json and compile.rs in your tree to master's. Now build the rewritten notes/T-6611-plan.md with the three gap fixes in notes/T-6611-check.md section 5, then agent_cargo.py test --full, held-saves.mjs, agent_cargo.py check, gates, and report with Fate: done. If another command is refused, stop and name it.

**Call made mid-build, 12-15 21:53 (orchestrator, to t6611):** Heads-up from the orchestrator: t6562 also adds fields to the Network struct in sim/src/track/net.rs. It lands first; your tree rebases onto it before your landing (agent-tree.mjs rebase), keeping both sets of fields. Keep your Network change to the one never-saved bool the plan names, placed at the end of the struct.

**Call made mid-build, 12-15 22:26 (orchestrator, to t6611):** Orchestrator: t6671 also changes sim/src/track/wasm/crossovers.rs (spot_on_side_ex now calls a shared Network walk). It lands before you, as does t6562; your tree rebases onto both before your landing. Keep your crossovers.rs change to marking the crossover where it is laid (crossover_single_data) and leave spot_on_side_ex alone.

**Design round 12-15 (after Neon's FAIL, artifacts/trainworld/review/T-6611-neon-review.md):** the crossover is now a
mark stored once on the piece's track record, set when it is laid, saved, and read by the rebuild. The previous
version guessed it from shape (`beside_host(e, 1)`: a single with both ends `Link` beside a piece between the same two
nodes). Once the host goes single, its narrowed host matches that shape too (one track, both ends `Link`, same nodes,
length and midpoint), so the widen skipped the 2 hosts as well as the 2 crossovers (4 skipped, 2 is right). No guess on
shape, ports or offsets can tell them apart for certain; a mark laid with the piece can.

**Settled 12-15 (orchestrator 11), still holds:** the named test's expectation changes as planned (its crossovers stay
1 track with records equal; everything else still goes to 2): the spec already says a rebuild leaves crossovers
single. A crossover in the picked track is kept single and the rest is still rebuilt, never the whole rebuild refused
(GOALS Track 4). The string "A crossover stays single track." goes to her text review at landing.

Read-only plan on master 3da218de4. Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`.
Nothing was run. **One landing, about 45 min.** Rules enforced: R3, R4, R13 ("joins are stored at laying"), and
track-and-service.md "Single track as double" ("a crossover ... stay single and are refused").

## Model and invariant
**A piece laid as a crossover carries the mark `Tracks::is_crossover` from laying until it is deleted; a rebuild never
changes the track count of a marked piece, whatever its host's count is now.** One writer at laying
(`crossover_single_data`, which all four laying paths use), one reader for the rebuild (`unfit`), saved as one bit.
**Two facts, not two copies of one.** `is_crossover_single` (host_run's shape, 16 readers) stays as it is: it answers
"does this piece work as a crossover right now" (both ends on 2+ track), which capacity, turns and spreads need and
which really is false while the host is single. The mark answers "is this the player's crossover piece", which no
current state can answer after the host narrows. Nothing has to keep them in step.
**Existing stored fields checked; none says it.** `Join::Link` at both ends: the host's tracks get it too at laying
(`wire_crossover_end`). Edge flag bit 9 / `Network::auto_turnbacks` / `placed_turnbacks`: auto-laid turnbacks only,
not manual, drawn or scissors crossovers. Bit 3 / `loaded_crossovers`: T-338 diagonals from old saves, read and never
written. `TrackRec::off` and the stored eases: geometry (the S), the guess Neon rejected.
**Why on `Tracks`, not `TrackRec` or `EdgeData`.** `Tracks` is built in 9 places, all in tracks.rs (its fields are
private), and `unfit` already reads `d.tracks`. A `TrackRec` field means about 33 struct literals (20 in tests) and an
`EdgeData` field 72. The mark is held only on single track (like `set_join`/`set_way`: nothing on another count).
**Why nothing simpler works.** No mark: the narrowed host is the crossover's exact double (above). Refusing to narrow a
crossover's host, or deleting its crossovers with it, changes what the player can do (see "Not asked for").

## Changes
1. **tracks.rs `Tracks`**: a third private field, the crossover mark; `is_crossover()` and `mark_crossover()` (single
   track only). `new`, `single`, `from_recs` start unmarked; every method built from `self` keeps it (`all_built`,
   `released`, `laid_beside`, `reversed`, `keep_one`, `without`; `clone` and `cleared_at` already do). A split
   crossover's halves keep it, like their end ids.
2. **net/edit.rs `EdgeData::built_view`**: carries the mark onto its `from_recs` copy.
3. **wasm/crossovers.rs `crossover_single_data`**: marks the record. That covers every laying path: crossovers.rs
   (turnbacks, manual, the third caller) and route.rs's drawn crossover.
4. **wasm/rebuild.rs `unfit`**: keep the tree's `match`, with `d.tracks.is_crossover()` in place of
   `net.crossover_shape(e)`. Order stays: same count first, then Crossover, Planned, fits, OneWay.
5. **Save, TWT7 body level 16** (`save.rs` `XO_BODY_LEVEL` beside `OPEN_BODY_LEVEL`, `BODY_LEVEL` follows, its const
   assert, a "Level 16 (T-6611)" line in the body-level list). `encode.rs` `body_at` writes bit 10 of a piece's flags
   from `is_crossover()` at level 16 and above (and the flags comment names it). `decode.rs` `read_body` reads bit 10 at
   16 and above and marks the single after its `valid()` fallback; only bit 11 stays unknown there. New file
   `trainworld/sim/save-levels/T-6611.level`: "TWT7 body level 16: a piece laid as a crossover (Tracks::is_crossover),
   bit 10 of its flags".
6. **Old saves, once on load.** `read_body` sets a never-saved `Network` bool (beside `cycle_lenient`, net.rs; false in
   net/store.rs) for a body below 16. `TrackApi::load` (wasm/saves.rs), next to the `auto_turnbacks` restore, takes it
   and calls a new `Network::mark_laid_crossovers` (compile.rs, beside `orphan_host`): marks every live single where
   `is_crossover_single(e) || orphan_host(e).is_some()`. A crossover whose host was already single when the old save
   was made is not marked (it can't be told from its host); it widens as on master.
7. **Docs.** track-and-service.md "Single track as double": the tree's "(also one whose host was made single)" becomes
   "(a piece laid as one, `Tracks::is_crossover`, even while its host is single; `Issue::AddTrack` "Crossover")". The
   same doc's body-level sentence (the `OPEN_BODY_LEVEL` one) gains "from body level 16 a piece's flags' bit 10 marks a
   crossover, and an older save marks its crossovers once on load (`mark_laid_crossovers`)".
   **track-rules.md: no row changes** (adds 0, removes 0). R13 already says a crossover's joins are stored at laying.

## What the builder keeps from tree t6611
Keeps: rebuild.rs `unfit` (one line swapped, change 4) and the `single_refusal` comment; issues.ts, en.json,
context.json; both double_tests (unchanged: the crossovers are still found with `is_crossover_single` before the first
rebuild, and `last_skipped` still counts 2); the track-and-service.md line, reworded (change 7).
Drops: all of compile.rs's diff (`beside_host`, `crossover_shape`; `orphan_host` back to master's).
**Also drops** the diff's app/src/game/market-rows.json and registry.json hunks (a Bolivian zone "Warnes", `wae`):
not this task's, restore both to master's copy.

## Readers (search of master 3da218de4)
```
unfit                  wasm/rebuild.rs:434 (owner)  1130 (plan_edges' filter)
crossover_single_data  wasm/crossovers.rs:86 (owner)  805 1163 1600  wasm/route.rs:1047
Tracks(..) built       tracks.rs:170 (new) 320 (single) 330 (all_built) 345 (released) 349 (from_recs)
                       458 (laid_beside) 564 (reversed) 590 (keep_one) 611 (without)
from_recs on a piece   net/edit.rs:11 (built_view); save.rs:662, decode.rs:525 (fresh records)
piece flags bits       encode.rs:373 (writer: bit 9 auto_xo)  decode.rs:445 (bits 12+ unknown) 532 (10-11 unknown)
                       571 (bit 9 -> auto_turnbacks)
old-body load steps    decode.rs:200 (store_old_votes)  wasm/saves.rs:269-278 (auto_turnbacks -> placed_turnbacks)
is_crossover_single    compile.rs:816 (owner); 16 readers in 11 files, unchanged
```
Owner after: `Tracks` holds the mark; `crossover_single_data` sets it; `mark_laid_crossovers` only for old saves.

## Deletes
- Nothing on master. From the tree: `beside_host`, `crossover_shape` and the two unrelated data-file hunks.

## What the player will see
Making a stretch with crossovers single and then double again leaves each crossover a single crossover, and nothing
else moves. Before, the crossovers turned into double track lying on top of the line and one end moved about 4 m.
Picking only a crossover and asking for double track is refused with a reason. Saves from this build don't open in an
older one (a new save level, as every format change). Changelog (track, fix): "Making track double again no longer turns
its crossovers into double track". New string for review: `AddTrack:Crossover` -> "A crossover stays single track."

## Not asked for
- Idea: going single leaves each crossover as a short single beside the line, until the line is made double again.
  Refusing to make track with a crossover single, or removing its crossovers with it, would be tidier; worth a task
  only if she has met it.

## Edit time and derived state
`unfit` reads one stored bool per picked piece: cheaper than master. `mark_laid_crossovers` runs once per old save's
load, `host_run` per live single with both ends linked; no edit or preview does any of it. Derived state: none. The
mark is stored; `is_crossover_single` stays derived and means something else (Model).

## Tests (fixture: `run_stations`, wasm/double_tests.rs; crossover finder `is_crossover_single`, tests/util.rs:92)
- **high_speed_and_tram_track_go_single_and_back** (tree's version): no `moves_placed_rails` wrapper, so the rail check
  is on; crossovers 1 track with records equal; every other piece 2; `last_skipped` equals the crossover count (2).
- **t6611_a_crossover_alone_stays_single** (tree's version): refused `AddTrack:Crossover`, records and cash unchanged.
- **New, t6611_a_crossover_mark_survives_a_save** (save round trip as the wasm save tests do it, on the same fixture):
  a laid crossover is marked and its host is not; saved and loaded, the marks are the same; saved at body level 15
  (`encode_at`) and loaded through `TrackApi::load`, the crossovers are marked again and the hosts are not.
- **Kept as written**: the other double_tests, `t6551_panel_track_count_changes`, crossover, turn and save tests.
- **Stop rule**: any other expectation change (a save test comparing an old-level round trip with crossovers in it
  included), or edit table failures above master's in the same run: stop and report the test, expected, got. If the
  rail check fires on a host or a crossover after the fix, report the piece, end and distance (a separate task).

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
npm run check --prefix trainworld/app
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
Budget: "App logic" row plus the held-saves check (the load path changes). No benchmarks.

## Production files
```
trainworld/sim/src/track/tracks.rs#Tracks#new#single#all_built#released#from_recs#laid_beside#reversed#keep_one#without#is_crossover#mark_crossover
trainworld/sim/src/track/net/edit.rs#built_view
trainworld/sim/src/track/net.rs#Network
trainworld/sim/src/track/net/store.rs#new
trainworld/sim/src/track/compile.rs#mark_laid_crossovers
trainworld/sim/src/track/wasm/crossovers.rs#crossover_single_data
trainworld/sim/src/track/wasm/rebuild.rs#unfit#single_refusal
trainworld/sim/src/track/wasm/saves.rs#load
trainworld/sim/src/track/save.rs#XO_BODY_LEVEL#BODY_LEVEL
trainworld/sim/src/track/save/encode.rs#body_at
trainworld/sim/src/track/save/decode.rs#read_body
trainworld/sim/save-levels/T-6611.level
trainworld/sim/src/track/wasm/double_tests.rs#high_speed_and_tram_track_go_single_and_back#t6611_a_crossover_alone_stays_single#t6611_a_crossover_mark_survives_a_save
trainworld/app/src/game/issues.ts
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/context.json
trainworld/docs/track-and-service.md
```

## Goals, order, estimate
- T1: true for rebuilding track with crossovers on it.
- No {after:}: no spread code, not `drawn_added_track`; runs alongside T-6578, T-6580 and T-6610. A tree that also
  takes body level 16 first moves this one to 17 (the save.rs comment's rule).
- About 45 worker min: the mark and its copies 10, save bit, level file and old-save step 15, tree cleanup and the new
  test 10, runs 10 (the first Astra run took 21 min for the shape version). Builder: Astra, resumed in tree t6611 (it
  has the tree's context); Neon if the orchestrator prefers the track default.

VERDICT: simplest
