# T-6070 plan: old saves drop stations' pushes from stored eases on load

**Call mid-build (12-11 07:35, orchestrator 6, from artifacts/trainworld/claude-reviews/t6070-opened-spreads.md, Opus: keep):**
the worker's change to `opened_spreads`' `has_own_push` check (it now asks about the partner track's key, not the station
piece's key) stays, live edits included. The old check compared two pieces' numbering, a bug: the refused list is
unchanged, and only the opened list differs, on a re-laid piece that already carries the station's push (4 to 2 now
behaves like 2 to 2). This overrides "never change that rule" below.

**Call before build (12-10, orchestrator 20, from T-6115's plan):** T-6070 runs after T-6115 (tracks carry on one to one
from a station's curve, decided per track in `opened_spreads`). This section wins over the lines below:
- "Kept as stored": replace "a change in track count" with "a turnout". Old k-of-n one-to-one joints are now opened
  and their ramps stripped.
- Step 4's keep check is per track: keep a ramped end unless its own track now carries the owner's push at that end
  (the question `has_own_push` asks).
- The "Refused joint" test builds a real turnout (a straight, unpicked single). Add one case: an old quad save with a
  double carried on from two of its tracks.
- The load step calls `opened_spreads`; never copy its rule. R8's wording builds on T-6115's.

Written 12-10 against master 34cef941e (T-5880 368fd8dc9 and T-6082 e23a35a80 landed). Paths are under
`trainworld/sim/src/track/` unless they start otherwise. Nothing here was run. Source: the 12-10 island-end diagnosis
(artifacts/trainworld/review/island-end-i3-diagnosis-2026-12-10.md), T-5880's plan (notes/T-5880-plan.md).

## Simplest model and invariant
- **Invariant (T-5880's, now for every save): no stored ease holds any part of a station's push.** A push reaches past
  a node only as a push in its own station's spread.
- **One load step does what laying the track again today would do, once.** It runs the two calls an edit already makes
  for the ends it lays (reroute.rs:98-107): `end_ops` (push-free `end_eases`) and `opened_spreads` +
  `apply_spread_updates` (the station's S carried onto a plain continuation). No new rule, no new writer.
- **Which ends count as laid:** every end with a stored ramp (a record of its track holding that end with a non-zero
  amplitude there). A stale copy is always such a ramp. Ends without one stay out, so at the station joint only the
  extension's end moves, never the station's own piece (with both ends laid, `end_eases` eases whichever comes first
  in node order, and could put the copy on the station's piece instead). An end with a ramp that already meets the rail
  across push-free is left as it is (`end_target` returns None), so a clean save changes nothing.
- **Saves below `ENDS_LEVEL` (no stored eases)** take the same step with every end laid, as `store_all_ends` does now,
  so their 3 m break past a station end (T-5880's report) is mended by the same spread step. `store_all_ends` is folded
  into it.
- **Kept as stored:** a ramped end at a node `opened_spreads` refuses (a branch, or a change in track count, where the push
  reaches), and the ramped ends of an extension whose station's spread recompute fails (no room for the S). Today's
  rules refuse those layouts, so there is no "as if laid today" to copy; removing the ease would break the rails by the
  push. This is the one place the invariant still fails, and only in saves from before this level.
- **Why nothing simpler:**
  - Stripping ramps without recomputing the station's spread leaves a 3 m break at every extension (T-5880's note).
  - Re-easing all ends (the diagnosis's first idea) is order-dependent at a joint where both sides are laid. It also
    re-decides ends the route tool pinned on purpose (R3: placed rails stay).
  - A hand-built test of "this ramp equals the push" duplicates the spread code. Whether a ramp still meets push-free is
    the test `end_target` already makes.

## Save level, and how it sits beside T-6082
- There are two level numbers. T-6082 raised the **TWT7 body level** to 13 (the bytes of a double's tracks). It also
  raised the **game save level** to 83 by adding `save-levels/T-6080.level` (BASE 59 + 24 files).
- T-6070 writes no new bytes, so the body level stays 13. The meaning changes ("stored eases hold no push"), so it adds
  `save-levels/T-6070.level`, and the game save level becomes **84**. A new constant in save.rs beside `ENDS_LEVEL`
  (`PUSHFREE_LEVEL = 84`) is a fixed literal, as the existing ones are (`OLD_CYCLES` explains why).
  `const _: () = assert!(LEVEL >= PUSHFREE_LEVEL)` sits beside it.
- If another level file lands first, the builder renumbers that one literal at rebase. It must equal the level of the
  first build that has this step. The save checks then tell.
- They coexist with no ordering between them. T-6082's step runs in decode (`pin_old_ways`, on the body level). This
  step runs later, in `reload_with`, on the game level, and reads eases and spreads, not ways. A save below both takes
  both.

## Changes
- **net.rs `Network`:** `ends_known: bool` becomes one load-only field with three states: none stored (below
  `ENDS_LEVEL`), stored with pushes (`ENDS_LEVEL` up to `PUSHFREE_LEVEL`), and push-free. It is never saved, like
  `faces_old`. One field, not a second bool beside the first.
- **net/store.rs `Network::new`:** a new network starts push-free.
- **save/decode.rs `decode_read_at`:** sets the state from `level` (where :75 sets `ends_known` today).
- **save.rs:** `PUSHFREE_LEVEL` with its doc line; the `ENDS_LEVEL` doc names the new step.
- **ends.rs:** new `Network::ramped_ends()`, the live, non-busway ends with a stored ramp (the same `holds(s)` and
  `d[w]` test `end_eases` uses when it replaces ramps, :200-207). `store_all_ends` goes.
- **world/load.rs:** new `TrackWorld::ends_push_free()`, called where `store_all_ends` is (:99-101), after
  `init_legacy_spreads`, because `opened_spreads` reads stored spreads:
  1. Laid = every end when none are stored, else `ramped_ends()`.
  2. `(opened, refused) = net.opened_spreads(&laid)`.
  3. `apply_spread_updates(plan, &[], false, false, ..)`, the edit's own path, seamed neighbours included, with
     `plan = SpreadPlan::default()` and then `plan.opened = opened` (its other fields are private to world/ops.rs, so
     struct-update syntax does not compile from load.rs). The undo op it returns is dropped, as `merge_old_stations`
     drops its own.
  4. Keep: ramped ends at a `refused` node, and ramped ends on an opened owner's extra pieces when its stored spread
     still lacks them afterwards (the recompute failed).
  5. `end_ops(laid minus keep)`, applied with `apply_and_derive_with(.., false, false)`; then the state is push-free.
- **world/ops.rs `SpreadPlan`:** unchanged. `Default` exists and `opened` is already `pub(super)`.
- **save-levels/T-6070.level** (new): "T-6070: adds no bytes; stored track eases hold no station push; a save below it
  has its ramped ends stored again once on load and stations re-spread onto plain extensions
  (`TrackWorld::ends_push_free`)".
- **docs/track-rules.md R8:** "Station spread is worked out on ... plain continuations a push reaches, and once when a
  save from before T-6070 loads". The code column adds `world/load.rs` `ends_push_free`.

## Deletes
- ends.rs `store_all_ends`, folded into `ends_push_free`, plus its mentions in the ends.rs module doc, net.rs:1466-1467
  and save.rs:331.
- net.rs `ends_known` (the three-state field takes its place).

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `ends_known` → the new state | decode.rs:75 sets it; load step clears it | load.rs:99; ends.rs:229; store.rs:212; save/tests.rs:1854, :1856, :1865, :1872 |
| `store_all_ends` | ends.rs:224 | load.rs:100 only (docs: ends.rs:2, :223; net.rs:1467; save.rs:331) |
| `opened_spreads` | ends.rs:236 | reroute.rs:106; mend.rs:106; new: load step |
| `end_ops` | reroute.rs:380 | reroute.rs:98; mend.rs:113; new: load step |
| `apply_spread_updates` | world/ops.rs:184 | reroute.rs:142; history.rs:434, :450; new: load step |
| `cluster_spread_ops` (reached through the above) | world/ops.rs:169 | ops.rs:257; wasm/move_plan.rs:632 |
| `set_station_spread` (the spread writer, by `Op::Spread`) | net/stations.rs:1049 | unchanged |
| save level consts | save.rs:320-372 | decode.rs:75-78, :1265; wasm/saves.rs (`OLD_CYCLES`, `OLD_BUILDING_NAMES`) |

## What the player will see
Opening a save from before this update: track laid on past a station's end before T-5880 now meets the station's
tracks the way new track does. The station's S curve carries on into it, and where a station there was deleted, the
short stubs it left are gone (the tracks run at their normal spacing). Editing near such a station no longer shifts
those rails. On 8800 that shift showed as the red I3 note. Where today's rules would refuse that layout (a branch or a
narrowing right where a station's tracks are still curving apart, or no room for the S), the track stays exactly as
saved. An island re-added after such a delete stays unspread until it is moved or placed again. No new text. Changelog:
one fix item (track, `--fix`), "Opening an older save, track laid on past a station's end now joins its tracks
cleanly." with `--note "extends T-5880's item to older saves"`.

## Edit time
Nothing per edit or preview. On load, once per save below level 84: one pass over the piece records for ramps,
`opened_spreads` over those ends (ports times pushes per piece, from the cached index), one spread compute per opened
station, and one `end_eases` over the ramped ends. `store_all_ends` already ran `end_eases` over every end of a pre-73
save, so this costs no more than that.

## Derived state
Nothing new to keep in sync. The step writes stored eases and spreads once, through the writers edits use (`Op::Edge`
from `end_ops`, `Op::Spread` from `apply_spread_updates`), then derives once. The three-state field lives only during
load.

## Tests (what each must show)
- **wasm/spread_tests.rs `t6070_old_station_ends_lose_the_push_on_load`**, on the T-5880 scene (`api()`, `route(a, 2)`,
  island at `nb`, 600 m double on from `nb`; the shape of her shot
  artifacts/trainworld/review/her-8800-2026-12-10/island-end-i3.png):
  - **Old state, as master stored it before T-5880:** the station's spread recomputed on its own piece only
    (`compute_station_spread_in(se, &[e], &[])`, stored with `set_station_spread`), and each of `ext`'s tracks given one record whose a-end amplitude is the
    drawn push at `nb` (`TrackEase::from_m` with `taper_lens`, set on the records as save/tests.rs:1679 does). Rails
    meet drawn at `nb`. Encode, `save::decode_at(.., PUSHFREE_LEVEL - 1)`, `TrackWorld::loaded`.
  - **After load:** `ext` has no eases; the station's spread has pushes on `ext`; rails meet at `nb` within 1 mm. `ext`'s
    rails match the T-5880 world (the same scene laid today) within 1 mm every 10 m.
  - **Station gone (her stubs):** the same old state with the station removed before encoding. After load, `ext` has no
    eases and both pieces run at ±2 m.
  - **Clean save:** the T-5880 world encoded at `PUSHFREE_LEVEL - 1` loads with every piece's records and every
    station's spread unchanged. Encoded at `LEVEL`, the step does not run.
  - **Refused joint:** the old state with a single laid on from `nb` instead of the double (records set by hand as
    above). It loads with its records and the spread unchanged. If that shape can't be built in 2 tries, leave this
    case out and say so.
- **save/tests.rs `t5474_pre_ends_save_stores_ends_once_on_load`:** asserts the new state, not `ends_known`. Otherwise
  it is unchanged in meaning.
- **wasm/mend_tests.rs `t5531_real_saves_hold_invariants`:** prints, per real save, the pieces whose records differ
  between the save as decoded (`save::decode_at` at its header level) and as loaded, and the stations whose spread
  differs. A save below `ENDS_LEVEL` lists every stored end there; say so beside the count. No second load at
  `LEVEL`: that skips every older load step too (NYC's header level is below several), so it is not master's
  behaviour.
- **Master's baseline:** before editing, the builder runs the existing t5531 once in its tree and keeps the printed
  break counts. The run after the change is compared with those.
- **Stop rules:**
  - `t5578_cut_and_laid_parts_meet_at_every_end`, t5474's test and the t5127/t5880 tests must pass unchanged in meaning.
  - In t5531, more I1/I2/I5 breaks than master's baseline run is the first unexpected failure: stop and report the
    list.

## Done command
- **Her island end first.** Her 12-10: "if i send you a screenshot it's likely already in a save that i've already
  sent you". So the Tallinn island end in artifacts/trainworld/review/her-8800-2026-12-10/island-end-i3.png and
  island-end-after-delete.png is likely in one of the saves under "Her saves" in docs/test-scenes.md (start with the
  Helsinki/Tallinn ones: `scratch/t6073/fetched/her-helsinki-day-99-lines46-47.save`,
  `scratch/bastioni/fetched/bastioni-helsinki-day-97.save`, `tallinn-repro-day77.save`). The builder looks there first
  for an island at a double's end with track laid on past it and a ramp at that end. If one has it, the builder loads it
  through the new step (`T5531_TALLINN` points t5531 at it). The report says which save it is, whether the joint is plain
  or refused (a branch there), and what the step did to it. If none has it, say so; the step still lands.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/t1826-saves.mjs` (a load
  change allows the save checks)
- `node trainworld/checks/gates.mjs --change fix`
- Budget "Trip figures, sim", without `--full`. A new S on an extension adds its speed limit there, so the orchestrator's
  NYC figure diff at landing is worth running.

## Production files
- trainworld/sim/src/track/ends.rs#store_all_ends#ramped_ends
- trainworld/sim/src/track/world/load.rs#reload_with#ends_push_free
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/store.rs#new
- trainworld/sim/src/track/save/decode.rs#decode_read_at
- trainworld/sim/src/track/save.rs#PUSHFREE_LEVEL#ENDS_LEVEL
- trainworld/sim/save-levels/T-6070.level
- trainworld/sim/src/track/wasm/spread_tests.rs#t6070_old_station_ends_lose_the_push_on_load
- trainworld/sim/src/track/save/tests.rs#t5474_pre_ends_save_stores_ends_once_on_load
- trainworld/sim/src/track/wasm/mend_tests.rs#t5531_real_saves_hold_invariants
- Read only: world/ops.rs (`apply_spread_updates`, `SpreadPlan`), world/reroute.rs (`end_ops`), net/spread.rs.
- Docs: docs/track-rules.md R8.
- **Overlap:** t6080 (T-6080 landing 2) and t6081 touch none of these files by their plans. t6081 adds an `Issue`
  variant to net.rs, which is far from the field.

## Estimate and builder
- About 70 lines of code and one new test with five cases. Similar load migrations ran 60 min (T-6029, launch to
  landing, +126/-109), 75 min (T-6062, +243/-228) and 110 min (T-5729, +200/-96). **About 50-60 min, Gemini Neon**
  (track work). Neon built T-5880 and has the context, so resume it if it is still at hand.

## Unsure
- The diagnosis reads her re-add case as a joint with a branch. If her joint has one, it is refused, and her island end
  keeps its stored ease: this step would not change it. The builder checks this on her saves first (Done command).
- A station whose spread was lost (re-added after the delete) is not re-spread. Only stations whose push reaches a laid
  end are re-spread.
- A clip pasted from an old save (wasm/copy.rs `paste`) keeps its eases as copied. Pastes never ran `store_all_ends`
  either.

VERDICT: simplest
