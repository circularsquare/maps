# T-6618 plan: old saves load without fake diagonal joins

**Call made mid-build, 12-18 04:44 (orchestrator, to t6618):** Opus review findings: artifacts/trainworld/claude-reviews/t6618.md (FIX, 2 findings, both code fixes, no plan change): fix 1 in replace_end (the short-piece case that moved e442's far end), fix 2 narrows the t6518 skip sets. Fix both, run t6518 once, then the full Rust suite (agent_cargo.py test --full), node --test held-saves.test.mjs, the held-saves check if your brief allows (else say it's owed to landing), and the gates, and report. Any held-save route, stop or rail change is a stop: report it, don't pin. Ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

Re-planned 12-18 on master 0918b91aa (T-6668 L1-L3, T-6726, T-6779, T-6821, T-6881 landed since the 12-16 plan). Replaces
the 12-16 plan, whose Neon check (notes/T-6618-check.md) failed on the Track 1 trade and two gaps. Probed in Node with
master's track WASM (built for a2b56adcd; nothing on the load path landed after it) on all 40 held saves, with a
scratchpad script not kept. No code was run otherwise. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. **One landing, Neon, about 65 min.**

## Goals (read first)
- **Track 3** ("Trains run only on the track you can see") becomes true on the held saves.
- **Track 1 is made less true for old saves:** "A placed track stays exactly where it is unless you edit that track or
  its own station." The load moves 1-4 rail ends by 1.5-6 m at each place below, once. **Her answered ask
  a-2026-12-16-14 picked exactly this** (option A, "i'm fine with mending these actually for old saves"), and her 12-17
  must list for 0.5.0.4 names T-6618. So it does not go back to her; landing passes `finish --goal-ok a-2026-12-16-14`.
  The version that keeps Track 1 is her option B (leave them as saved; Track 3 stays untrue on 6 old saves).
- **One difference from what she was shown:** the ask said 4 places on 3 saves. Master has 5 places on 6 saves: Helsinki
  days 105 and 106, node 968, were missed by the 12-16 probe (present on every archived master build since 12-16 01:53).
  Same kind, no line runs over it. Orchestrator's call whether that needs a line to her; I'd say it is covered.
- No refusal, rollback or undone edit is added (Track 4, 9 untouched); L2 gets truer. No task can close the Track 1
  gap: the move happens once per old save, and the only other way is option B.

## What is left on master (20 leads, 6 saves, 5 places)
Every one is a stored 1-to-1 join between two pieces of 2+ tracks whose rails end 1.5-6 m apart, so `leads_at` draws a
thin diagonal. The four slow saves (Korea, game 324, Polska, World Sandbox) and the other 30 have none.

| Save (level) | Node | Pieces (tracks, length) | Gap | Line over it |
|---|---|---|---|---|
| helsinki-day-95 (82) | 542 | e686 (2, 262 m; station 543's platform reaches the node) / e442 (2, 5 m) | 3, 3 | 36 |
| helsinki-day-95, -97 (82) | 623 | e533 or e534 (4, 245 m; station 624 pushes its outer track) / e528 or e529 (2, 188 m) | 6 | 23 (day 97) |
| helsinki-day-105, -106 (83) | 968 | e847 (4, 101 m, blueprint) / e848 (2, 75 m) and e849 (2, 90 m), built | 4 x4 | none |
| boblovespi-day-506 (87), -511 (90) | 4874 | e4075 (2, 88 m; station 4875 pushes it to the node) / e4073 (2, 10 m) | 3, 3 | 91 |
| boblovespi-day-506, -511 | 4914 | e4108 (2, 20 m) / e4106 (2, 58 m), both pushed by station 4911 | 1.5, 1.5 | 1 |

`settle_old_joins` keeps these joins on purpose; the joins are right, the rail ends are wrong.

## Simplest model and invariant
**Invariant: every stored join between two pieces of 2+ tracks meets within `LEAD_M`, measured as edits measure it
(`Network::unmet_joins`, T-6779).** Edits already hold it (`lay_joins`). Old saves reach it once, on load: every unmet
join's real rail ends go to `end_eases` together, which eases the end with more room before a platform onto the rail it
joins and leaves the other; the result is stored in the pieces' own `TrackEase` lists. Joins never change, so routes
don't. Same shape as `store_linked_ends` (T-6580): a one-time step below a new save level, its result stored.

**Why nothing simpler works.**
- Re-pairing: no rail across meets. Dropping the joins: lines 36, 23, 91, 1 stop (option C). Drawing the lead as full
  track: a drawing rule recomputed every frame over a rail stub nothing stores.
- Calling `lay_joins` at load: it is an edit step (undo ops, `Touch.joined`) and drops a pair it can't meet, which
  would stop a line silently. Load wants ease-or-report, so the step shares `unmet_joins` and `end_eases`, not the drop.
- Gating on `conns_old` (below 94): saves written by 0.5.0.3/0.5.0.4 after converting carry the gaps at 94-100.
  Hence a level. **No flag on `Network`:** `TrackApi::load` already holds `level` and gates its other one-time
  conversions on it (`OLD_STATION_WAYS`, `LOOPS_LEVEL`, `OLD_CYCLES`), so the 12-16 plan's `leads_old` field, its decode
  line and its `Network::new` line go.
- **Paste needs nothing** (fixes the check's gap 1): `paste` lays every pasted piece with `Op::lay`, so
  `apply_rerouted_inner` -> `lay_joins` -> `end_ops` eases each pasted end onto its joined rail and drops a pair still
  over `LEAD_M`. An old clip can't bring a fake diagonal in, and the pre-73 `ends_state` question never arises.

**Track rules (goal T8): 0 rows added, 0 removed, 0 reworded.** R9 ("Tracks meet end to end at nodes, and trains take
only the moves stored there") is the rule this makes true for old saves: its Code cell gains `ends.rs`
`meet_old_joins`. Its Check cell already names 5 tests (the gate's cap), so no test is added there.

## Changes
1. **ends.rs, new `Network::meet_old_joins`** beside `unmet_joins`: collect `[node, a, b]` for every stored pair at live
   nodes with 2+ ports; `unmet_joins(.., LEAD_M)`; put each result's real rail ends in one `LaidEnds::tracks`; one
   `end_eases`; store each list with `set_eases`, touch the piece, derive the touched pieces (as `store_linked_ends`).
2. **save.rs**: `MEETING_JOINS_LEVEL` (master's `LEVEL` plus one), its doc line, a `LEVEL >=` assert;
   `trainworld/sim/save-levels/T-6618.level` (no new bytes).
3. **wasm/saves.rs `load`**: after the `conns_old` settle block (joins final there) and before `rebuild_service`, call
   `meet_old_joins` when `level < MEETING_JOINS_LEVEL`.
4. **trainworld/checks/held-saves.mjs**: `extract` counts leads between two 2+ pieces (`track_rows`' lead rows against
   `edges_info`' track counts) and, when comparing, adds one failure per such save naming the nodes. It carries no line
   id, so `approveFailures` already refuses to pin it, which is right. `loadName` gains `meet_old_joins`. Header line
   says it also fails diagonal links.
5. **wasm/mend_tests.rs `t6518_held_saves_keep_station_pushes`, expected change on purpose** (her a-2026-12-16-14): its
   eases check (loaded net against `saved`) and its "repaired" rail check (loaded net against `TrackWorld::loaded`) skip
   an end where the loaded net's join between two 2+ pieces meets and `saved`'s same rails were over `LEAD_M` apart, and
   the test asserts the loaded net has no unmet join between 2+ pieces. All six saves are inside its 48-93 window, so
   it carries the invariant's claim; no new test.
6. **Docs.** track-rules.md R9 Code cell. docs/track-and-service.md, the sentence "Load preserves one-to-one hand links,
   including crossover hosts, even when the rails need a diagonal lead." becomes: "Load keeps one-to-one hand links,
   crossover hosts included. A save below `MEETING_JOINS_LEVEL` then has each join between two pieces of 2+ tracks
   whose rails end over `LEAD_M` apart eased once onto the rail it joins, the end with more room moving
   (`meet_old_joins`): placed rails move without an edit, a known gap against Track 1 that Anita took for old saves
   (a-2026-12-16-14)." Changelog: one item, track, `--fix`.

## Stop rules
- The new held-saves.mjs on master's WASM (`--new <main tree's app/src/wasm/track>`) and on the tree's, same run:
  master fails 6 saves with 20 leads, the tree 0. Any lead left: stop, report the node, pieces and their room.
- An eased end lands under a platform (t6518's `assert_pushes_kept`, or a station track moved): stop, report the piece.
- Any held-save route, stop or rail failure, or any expected result changing other than t6518's two checks: stop, ask.

## Held saves: the done check
`node trainworld/checks/held-saves.mjs` (the level file and `wasm/saves.rs` trigger it). **Expected: no line or rail
change on any save, so the landing pins nothing** (no `--pin`, `--stopped`, `--rail-loss`): joins don't change, so no
route or stop count does; piece lengths don't, so rail metres and run lengths don't; drawn routes move sideways 1.5-6 m,
under its 8 m off-route tolerance. Only helsinki-day-95, -97, -105, -106 and new-york-boblovespi-day-506, -511 change,
in rail ends alone (lines 36, 23, 91, 1 run over them). The lead failures go 6 saves -> 0. A moved route is a stop, not a pin.

## Readers, from a search (owner first)
```
unmet_joins     ends.rs:157 (owner)  world/reroute.rs:67 80 (lay_joins)
end_eases       ends.rs:360 (owner)  world/reroute.rs:432 (end_ops)  world/load.rs:240 (store_missing_ends)
                offset_tests.rs:65  spread_tests.rs:929
leads_at        ends.rs:488 (owner)  wasm/polylines.rs:139 449 666  wasm/service.rs:746  wasm/snapshot.rs:169 (drawing; unchanged)
track_rows      wasm/snapshot.rs:166 (owner)  app/src/workers/stateRowsParts.ts:388 (unchanged; held-saves.mjs reads it)
store_linked_ends (the pattern)  drawn.rs:324  world/load.rs:169  wasm/copy.rs:164  wasm/mend_tests.rs:626
load's settle block  wasm/saves.rs:143 load (owner)  :252 settle_old_joins  :260 rebuild_service
paste lays ends  wasm/copy.rs:327 Op::lay  world.rs:165  world/reroute.rs:144 lay_joins
levels          save.rs:462 STORED_JOINS_LEVEL  :464 LINKED_ENDS_LEVEL (owner)  save/decode.rs:68 69
held-saves.mjs  checks/held-saves.mjs:18 loadName :121 compare :143 extract (owner)  checks/agent-tree.mjs:51 687
                checks/held-saves.test.mjs:9 75
t6518 checks    wasm/mend_tests.rs:633 (eases) 638 (repaired rails), in :592; helpers :516 :556
```
Owners after: a rail's shape at a joint, its piece's `TrackEase` list; when the step runs, `TrackApi::load` by level.

## Deletes
Nothing in code; one doc sentence is replaced (item 6). Not built from the 12-16 plan: `leads_old`, the paste call, the new test.

## What the player will see
In old saves, a thin diagonal link between two double or quad tracks becomes a short bend in one of them, on the piece
with more room before a station, so station tracks stay put. In her held saves: Helsinki day 95 (two places), day 97,
days 105 and 106 (a planned quad meeting two built doubles; the quad's end should shift 4 m), and boblovespi's New York
days 506 and 511 (two places each). Lines 36, 23, 91 and 1 run along the bends with the same routes. Two bends will be
tight: 3 m over the 5 m piece at Helsinki 542, and 3 m over the 10 m piece at New York 4874. No strings.

## Not asked for (out of the build)
- Should the save update card say how many joints were straightened on load, for example "Track straightened at 2
  joints"? Today it lists only lines that stopped, lines given crossovers and stations that lost passing tracks.

## Edit time and derived state
Edit time: none. Once per load below the level (every save from before this build, once): one pass over the stored
pairs at nodes with 2+ ports, `end_eases` on the few unmet ends, a derive of the touched pieces. No whole-save work per
edit or preview. **Derived state: none**; the ramps are stored records saved at the new level, and no flag is kept.

## Production files
```
trainworld/sim/src/track/ends.rs#meet_old_joins
trainworld/sim/src/track/save.rs#MEETING_JOINS_LEVEL
trainworld/sim/src/track/wasm/saves.rs#load
trainworld/sim/src/track/wasm/mend_tests.rs#t6518_held_saves_keep_station_pushes
```
Other files: trainworld/sim/save-levels/T-6618.level, trainworld/checks/held-saves.mjs (`extract`, `loadName`, header),
trainworld/docs/track-rules.md (R9 Code cell), trainworld/docs/track-and-service.md.

## Done command and tests
No fixture: the held saves are the fixture (`artifacts/trainworld/held-saves/saves`, read in place by t6518 and
held-saves.mjs). t6431 and t6098 read their default paths (scratch/t6238/fetched, scratch/bastioni/fetched; present).
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6518_held_saves_keep_station_pushes -- --ignored --nocapture
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6431_boblovespi_joins_meet -- --ignored
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6098_bastioni_last_stop_round_trips -- --ignored
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6580_held_saves_keep_linked_ends -- --ignored
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node --test trainworld/checks/held-saves.test.mjs
node trainworld/checks/held-saves.mjs --new C:/Users/anita/projects/maps/trainworld/app/src/wasm/track   (master: 6 saves fail on leads)
node trainworld/checks/held-saves.mjs   (tree: 0 failures)
node trainworld/checks/gates.mjs --change fix
```
t6431, t6098, t6580 pass unchanged (t6580 loads through `TrackWorld::loaded`, untouched). Budget: "Trip figures, sim"
without `--full` (no route or capacity change); no figure diff, no benchmarks.

## Overlap, estimate
No open tree touches these functions (T-6668 done). A task adding a save level first: renumber `MEETING_JOINS_LEVEL`.
Neon. Similar: T-6580 (one-time load ease plus a level) 31 worker min; T-6668 L3 (Neon, load path, held saves) 84 min
launch to landing. This: method 15, level and load call 5, held-saves.mjs 10, t6518 10, runs 20, report 5: **about 65 min.**

VERDICT: simplest
