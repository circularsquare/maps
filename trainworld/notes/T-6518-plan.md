# T-6518 plan: old saves keep their station curves without a re-lay

Read-only plan, 12-15, on master deed8c98f (T-6501, T-6554, T-6551, T-6604, T-6519, T-6573 landed). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Nothing was built or run.
One landing, Gemini Neon, about 65 min. No save level.

## What master does now
In a save below level 87 (`PUSHFREE_LEVEL`; below 73 its ends are first stored as drawn) a track carried on from a
station can hold the station's push in its own ramp (`TrackEase`). `world/load.rs` `ends_push_free` **solves those
stations again** (`SpreadPlan::opened` into `apply_spread_updates`, over the old pushes plus the carry-on piece), then
stores the ramped ends again in the laid frame, which drops the push from the ramp. That is the last re-lay of a
station for track it didn't place, and it can move the station's own rails. Since T-6501 no edit fills
`SpreadPlan::opened`, so `StationThroatRoom` (raised only there, and only with `validate`, false on load) never shows.

## Model and invariant
**Loading never solves a station. A push an old save's ramp holds across a joint is written once into its station's
list by the same carry an edit uses (`carried_pushes`), and the ramp then loses it; every push the save stored stays
byte for byte. Where the edit would refuse (two pushed tracks meeting one end, `refused`), the ramp stays as saved.**
So an old save after load is in the state laying that track on this build would store: no ramp holds a push, each push
has one home (`Station::spread`), and one function writes it for edits and loads alike.

**Why nothing simpler works.** Keeping the ramps exactly as saved (the rework plan's section 5 line) moves no rail, but
master reads ramps in the laid frame, which leaves pushes out: the next edit that eases that end again (a track added
to the carry-on, a station edit whose solve walks onto it) drops the push (a 3 m gap at the joint) or adds it a second
time. It becomes right once T-6576 makes the drawn rail the only frame; that task then deletes this carry with
`carried_pushes` and the load step shrinks to nothing (see "Order"). Solving the station again (today) is what goes.

**The lie, for the orchestrator.** The goal's "every rail where it was" holds on every station's own pieces and on
every save at level 87 or above. On a carried-on piece of a 73-86 save the rail's two ends stay, but inside the old
ramp (a 40 m taper on doubles, an 80 m ease on singles) it takes the station's curve shape instead, as master's
conversion already does there. Master also moves the station's own pieces; this doesn't.

## Changes
1. **world/reroute.rs**, new `TrackWorld` fn `carry_spread_ops(carried, runs) -> Vec<Op>`: the block now inline in
   `apply_rerouted_inner` (each owner's `stored_spread` plus what `carried_pushes` adds, as `Op::Spread`).
   `apply_rerouted_inner` calls it; behaviour unchanged.
2. **world/load.rs `ends_push_free`**, the `WithPushes` half (the `None` half, ends stored as drawn, is unchanged):
   - Keep `ends_for` and the ends it checks. `opened_spreads` gives `(carried, refused)`; drop carried entries at a
     refused node; `carry_spread_ops(&carried, &[])` (each carry-on piece is its own stroke) applied with
     `apply_and_derive_with(.., false, false)` as today's spread batch is. No `SpreadPlan`, no `apply_spread_updates`.
   - The `retain` that picks ends to store again stays, minus the opened list: an end whose push is now carried has
     no carried entry left, so it is kept; an end at a refused node, or one `carried_pushes` added nothing for, keeps
     its ramp as saved. Then `end_ops(EndFrame::Laid)` as today.
   - Doc comment: "re-spreading stations onto one-to-one continuations" becomes the carry.
3. **ends.rs `opened_spreads`**: returns `(Vec<CarriedSpread>, Vec<u32>)`. The `opened` map, the `one_to_one` block
   that fills it and the `loose_reach` argument of `pushed` go. Doc comment and the module header line 3 follow.
   `CarriedSpread::one_to_one` stays (`carried_pushes`, `keeps_mend` read it).
4. **world/ops.rs**: `SpreadPlan::opened`, its emptiness test in `apply_spread_updates` and the `for (owner, extra)`
   loop with its `NoRoomToSpread` to `StationThroatRoom` mapping go.
5. **net/spread.rs `within_full_spread`** goes (its one reader was the opened block).
6. **net.rs `Issue::StationThroatRoom`** goes, with its arms in `wasm/copy.rs` `named` and `wasm/rebuild.rs`
   `culprits`, `app/src/game/issues.ts` `TEXT`, and the key `issues.stationThroatRoom` in `app/src/i18n/context.json`,
   all 16 `messages/*.json` and all 15 `sources/*.json`.
7. **wasm/mend.rs `keeps_mend`**: the two-value return. **Comments**: save.rs `PUSHFREE_LEVEL`, net.rs `EndsState`
   ("stations re-spread" becomes "pushes carried into their stations' lists").
8. **Docs.** docs/track-rules.md: R8 becomes "A station spreads again only for platform changes the player makes."
   (its `ends_push_free`, `opened_spreads` owners and `t6070_*` test move to R59). docs/track-and-service.md: the
   `StationThroatRoom` sentence goes. No rule changes; T-6334 folds rows later.

## Deletes
- `SpreadPlan::opened`, its loop in `apply_spread_updates`, and the `SpreadPlan` use in world/load.rs.
- The `opened` map in `opened_spreads`, its one-to-one fill and `loose_reach`; `Network::within_full_spread`.
- `Issue::StationThroatRoom`, its two match arms, its `issues.ts` entry, 31 i18n lines and its context line.
- The carry block inline in `apply_rerouted_inner` (now the shared fn). About 25 lines in, 110 out (i18n aside).

## Readers (from a search of master, tests named where they call it)
```
opened_spreads        ends.rs:393 (owner)  world/load.rs:269 280 293  world/reroute.rs:127  wasm/mend.rs:259  wasm/spread_tests.rs:4057
SpreadPlan::opened    world/ops.rs:1016 (owner) 205 307  world/load.rs:284
apply_spread_updates  world/ops.rs:172 (owner)  world/reroute.rs:182  world/history.rs:471 487  world/load.rs:288 (goes)
StationThroatRoom     net.rs:1053 (owner)  world/ops.rs:319  wasm/copy.rs:93  wasm/rebuild.rs:909  app/src/game/issues.ts:41
                      app/src/i18n/context.json:1227  messages/en.json:1229 (+15 languages)  sources/*.json (15)  docs/track-and-service.md:935
within_full_spread    net/spread.rs:1513 (owner)  ends.rs:429
carried_pushes        net/spread/way.rs:279 (owner)  world/reroute.rs:129  (+ world/load.rs, through carry_spread_ops)
CarriedSpread.one_to_one  ends.rs:85 (owner) 451 469  net/spread/way.rs:296 300-303  wasm/mend.rs:260  world/load.rs:270 294 (go)  wasm/spread_tests.rs:4058
EndsState::WithPushes net.rs:1470 (owner)  save/decode.rs:61  world/load.rs:230  wasm/spread_tests.rs:3905
```
Owners after the change: pushes, `Station::spread` (written by `Op::Spread` only); ramps, the track's `TrackEase` list.

## What the player will see
Loading an older save (below save level 87) no longer works out its stations' curves again: station tracks load where
they were saved. Track carried on from a station still meets it and takes the station's curve, as now. Nothing changes
for newer saves or for any edit. The refusal "Too close to a station for its tracks to come back together." goes; no
edit has raised it since T-6501. No changelog item (when in doubt, none). Strings: that line, old -> removed.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time:** no edit changes (`apply_rerouted_inner` runs the same code through a function). Load gets cheaper: one
  `carried_pushes` per carry-on piece instead of a station solve per owner. No whole-world scan in a loop, no cache
  skipped, no whole-save work per edit or preview.
- **Derived state:** none new. Carried pushes are stored in the station's list (`LSS1`), ramps in the track records.

## Tests
- **`t6070_old_station_ends_lose_the_push_on_load`** (wasm/spread_tests.rs; copy its `build_today`, `make_old`,
  `rail_gap_m`), changed with the rule:
  - Cases 1 (2 to 2) and 5 (4 to 2): as now (ramp gone, the list reaches the carry-on, joints meet within 1 mm, no
    speed drop), plus every push the save stored for that station kept byte for byte.
  - Case 6 (carry-on and turnout at one end), changed: both carried as an edit would, both ramps gone, saved pushes
    kept, both meet within 1 mm. Its pre-check asserts a non-one-to-one carried entry and no refused node.
  - Case 7 (no room), changed: carried, nothing to fail. Saved pushes kept; the 25 m piece meets the station and,
    at its far end, both pieces at the junction, within 1 mm. Cases 2, 3, 4 (refused, kept as saved), 8, 9 unchanged.
- **New, ignored: `t6518_held_saves_keep_station_pushes`** (wasm/mend_tests.rs; copy `t5531_real_saves_hold_invariants`'
  decode at :1038-1047, `save_net`, `load_real`). For each save in `artifacts/trainworld/held-saves/saves`, skip it
  before loading if its level is 87 or above. Else print the level, carry-ons converted, stations given carried pushes,
  and the largest rail move on any piece (`offset_tests::snapshot_rails` at 5 m, the decoded and derived network
  against the loaded one). Assert: every push the save stored is kept byte for byte, and every piece whose ramps
  changed meets each partner end within 1 mm. Run it once before the change and once after, in the same tree.
- Everything else passes unedited. **Stop and report** if any other test fails, if the held-saves check rejects a
  line, or if the new test finds a changed saved push or a gap: say which save, station and piece.

## Done command
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6518_held_saves_keep_station_pushes -- --ignored --nocapture
npm run check --prefix trainworld/app
node trainworld/checks/i18n.mjs --no-scan
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
The `--full` run includes T-6573's 274-row edit table (wasm/edit_table_tests.rs); the second line names it so a
mismatch with master is read first. The held-saves check is due: world/load.rs is on the load path. Budget row: "Trip
figures, sim" (the full suite, since a push sets train speed); no figure diff in the tree, no benchmarks.

## Production files
```
trainworld/sim/src/track/world/load.rs#ends_push_free
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#carry_spread_ops
trainworld/sim/src/track/ends.rs#opened_spreads
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan
trainworld/sim/src/track/net/spread.rs#within_full_spread
trainworld/sim/src/track/net.rs#Issue#EndsState
trainworld/sim/src/track/save.rs#PUSHFREE_LEVEL
trainworld/sim/src/track/wasm/copy.rs#named
trainworld/sim/src/track/wasm/rebuild.rs#culprits
trainworld/sim/src/track/wasm/mend.rs#keeps_mend
trainworld/sim/src/track/wasm/spread_tests.rs#t6070_old_station_ends_lose_the_push_on_load
trainworld/sim/src/track/wasm/mend_tests.rs#t6518_held_saves_keep_station_pushes
trainworld/app/src/game/issues.ts
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/*.json
trainworld/app/src/i18n/sources/*.json
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```

## Order against the rework (T-6576..T-6580)
- **Before T-6576 (task A), as the rework plan has it**; nothing it waits for is open. Not into A: A is about 90 min
  already, and it deletes `opened_spreads`, which today's load calls.
- **Amend A's files**: add `world/load.rs#ends_push_free` and `world/reroute.rs#carry_spread_ops`. When A deletes
  `carried_pushes` and the laid frame, the `WithPushes` load step becomes nothing (ramps stay as saved, rework plan
  section 5), and `EndsState::WithPushes` folds into `PushFree`.
- **Note for T-6578 (task C)**: "a track the new solve pushes and the store doesn't gets the new solve's push" counts
  the push twice on a piece whose ramp or centre line already carries it (A's new track off a station; old-save ramps
  after A). C's plan needs a line for it.
- T-6603 (`resettle`) and T-6617 (`lay_old_loops`) also edit world/load.rs: other functions, a rebase only.

## Estimate
About 65 min: code 20, tests 20 (t6070 cases and the new held-save test), full suite and edit table 10, WASM and the
held-saves check 15. Nearest finished: T-6604 (old-save conversion, +103/-54, Astra) 82 min; T-6519 (+178/-30) 18 min.
The rework plan's 40 left out the held-saves run and the new test. Builder: Gemini Neon (track work).
**Least sure of:** that `carried_pushes` with no stroke list gives a closing curve inside a short carry-on (case 7). If
it holds the push past the piece's far end instead, stop and report rather than add a load-only rule.

VERDICT: simplest
