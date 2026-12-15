# T-6518 design round 2: keep old saves' ramps as saved, now

Read-only, 12-15, on master 4be589569 and the t6518 tree's uncommitted diff (base 5afeea08b). Nothing was run.
Paths under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`.
"Sure" = read in the code. "Guess" = inferred, not run.

## Simplest model and invariant

**An old save loads with every stored ramp (`TrackEase`) and every stored push (`Station::spread`) exactly as saved.
Load stores what was never stored (ends of a save below level 73, in the drawn frame, as today) and derives nothing
else; no station is solved and no ramp is re-laid on load.** This is T-6625's end state and the rework plan's section 5.
Every rail then lies where the save drew it, by construction: the drawn rail is `own + ramps + pushes (+ E16)`
(drawn.rs `Rail::off_at`), and all three are stored.

Why the carry (T-6518's plan) kept failing: it is a repair of derived state. Moving a push from a ramp into a station's
list needs (1) the carry, (2) a decision per group of ends, (3) a re-lay of the ramped ends in the laid frame
(`end_ops(EndFrame::Laid)`), and every shape the saves hold (a cancelling ramp on the station's own piece, a carry-on
plus a turnout, a linked single following a moved track) needs one more rule. Helsinki 524 losing four cancelling ramps
(3 m) is step 3 re-laying a ramp that was right as saved. That is her 12-07 "third stage of repair" stop.

## 1. What master does now (sure)

`world/load.rs` `ends_push_free`, for saves below level 87 (`PUSHFREE_LEVEL`; below 73 it first stores ends as
drawn, then falls into the same step):
- collects every ramped end (`ends.rs` `ramped_ends`), widened by `ends_for` to opposite ends where the station's own
  piece holds the push;
- asks `opened_spreads` which stations' pushes meet a one-to-one carry-on, drops refused and non-one-to-one nodes;
- **solves those stations again** (`SpreadPlan::opened` into `world/ops.rs` `apply_spread_updates`, which calls
  `compute_station_spread` with the carry-on allowed);
- then re-lays the remaining ramped ends in the laid frame (`end_ops(EndFrame::Laid)`), which drops the push from the
  ramp, and sets `EndsState::PushFree`.

What a player sees: on opening such a save, a station's curve is worked out again: its S runs on into the track laid
past it, the station's own rails can shift, and stubs left by a station deleted in an older build are straightened.
Yes, this re-solve is the "re-lay" T-6518's title names. How far master moves rails on her held saves is not measured
(the master baseline run stopped at Korea, the first file).

## 2. Keep everything as saved: can it land before T-6576?

Yes for the load. It is a deletion, and nothing on master needs the load to have moved pushes out of ramps, except
**station solves after the load**, which T-6576 landing 1 fixes. Readers checked:

| Reader | What it does with a ramp that holds a push | Result if kept as saved |
|---|---|---|
| drawn.rs `Rail::off_at`, `track_off_at`, `track_pos_at` | sum own + ramps + pushes | rails drawn as saved (sure) |
| ends.rs `end_eases` (`EndsState::PushFree` only picks sort order, ramp shape, room) | | fine once the state is set after load (sure) |
| net/conns.rs `off_track_in` (drawn) / `co_located_fan_in` (laid) | | joins as saved; fan-in test reads laid only for passing tracks (sure) |
| drawn.rs `node_rail` (node order, laid frame) | carry-on reads +push, station side not | same order the decode's first derive already computed (guess: ranks unchanged since both tracks of a double shift together) |
| net/spread.rs clearance (`track_laid_at` + pushes) | | consistent, laid + push = drawn (sure) |
| `init_legacy_spreads` (no `LSS1`) | would walk onto ramped track | not reached: `LSS1` predates stored ends (block order T-5170 < T-5403), so every 73-86 save has it (sure from save.rs comments) |
| **net/spread/way.rs `way_out`, `walk_legs`** (any station solve: that station's edit, a neighbour's edit or Construct re-fitting it, T-6577's list) | walks one-to-one joints onto the carry-on and pushes it; the ramp already holds the push | **push counted twice: a step at the joint up to the push size (about 3 m)** (sure for the walk; size a guess) |
| **world/ops.rs `apply_spread_updates` on a station delete** | station push goes, carry-on ramp stays | **gap at the joint of the push size** (sure) |
| world/reroute.rs `apply_rerouted_inner` (edit re-eases a carry-on end in the laid frame, then `carried_pushes`) | ramp eased to the unpushed rail, then the push carried into the list | meets again unless E29 refuses (sure) |
| wasm/mend.rs `mend_one`, world/history.rs | ease only track they lay | unaffected (sure) |

The two bold rows are what T-6576 landing 1 adds: `holds_own_shift` stops a station's walk at track that holds its
own shift (a saved carry-on is exactly that: laid rails differ by the push at the joint), and the re-ease after a
station edit or delete eases that end onto the moved rail. So:
- **Land keep-as-saved now; T-6576 landing 1 must land before the next publish.** Between the two, only edits on old
  saves (below level 87) near a station whose curve was carried onto later track can show the step or the gap. Her
  12-14 rule tests old saves for conversion only, and no publish happens without her word.
- The other order is worse: T-6576 landing 1 on master's load (no T-6518) puts its new stop inside master's load
  re-solve, so `t6070` cases 1 and 5 would change ("ramp gone, list reaches the carry-on" stops holding: the re-solve
  stops at the carry-on). Guess, but the walk is the same code.

## 3. The one landing (T-6518 re-scoped; takes T-6625's load half)

**Goes**
- load.rs `ends_push_free`: everything after the `None` arm (`ramped_ends` call, `ends_for`, `opened_spreads`,
  `SpreadPlan`, the retain, `end_ops(Laid)`). The `None` arm stays as is and sets the state itself. Doc comment: "stores
  ends once for saves below `ENDS_LEVEL`, in the drawn frame; nothing else is converted".
- net.rs `EndsState::WithPushes` folds into `PushFree`; save/decode.rs reads only `ENDS_LEVEL`. Optional, about 10
  sites: rename `PushFree` to `Stored`, since a stored ramp may now hold a push.
- ends.rs `ramped_ends` (load was its only production caller); `opened_spreads` loses `opened`, `loose_reach` and the
  else branch (the tree's change).
- world/ops.rs `SpreadPlan::opened` and its loop; net/spread.rs `within_full_spread`; `Issue::StationThroatRoom`,
  wasm/copy.rs, wasm/rebuild.rs, issues.ts, context.json, 16 messages, 15 sources (all the tree's change).
- save.rs `PUSHFREE_LEVEL` stays as a level marker (t6070 and save-levels/T-6070.level name it); comment says nothing
  converts at it any more.

**Stays**: `opened_spreads` (carried, refused), `carried_pushes`, `EndFrame::Laid`, all edit-time code. T-6576 landing 1
removes the edit carry; after it these have no callers, so landing 1 deletes them too (move from its landing 2), and
T-6625 shrinks to `EndFrame`, `even_hold`, `held_push`, `Issue::StationCurve` and its strings.

**From the t6518 tree**
- Keep: ends.rs `opened_spreads` 2-tuple, ops.rs `SpreadPlan::opened` removal, spread.rs `within_full_spread`
  removal, the `StationThroatRoom` removal with its i18n and docs lines, mend.rs 2-tuple, save.rs/net.rs comments
  (reworded to "kept as saved").
- Drop: load.rs carry (`carry_spread_ops(&carried, &[])`, the group retain), reroute.rs `carry_spread_ops`
  extraction (revert to master's inline block plus the 2-tuple; T-6576 deletes the block), the plan's t6070 changes.
- Not T-6518's: `app/src/game/registry.json` (drops Jakarta and Tasikmalaya) and `market-rows.json`. Leave them out of
  the landing.

**Tests**
- `t6518_held_saves_keep_station_pushes`, simplified: for each held save at level 73-86, decode and derive, load, and
  assert every piece's ramps and every station's pushes equal to the decoded save (`==`, so byte for byte) and every
  rail sampled every 5 m (`snapshot_rails`) within 1 mm. No joint check: joints are then as saved by construction, so
  the 1.5-4.8 mm geometry gaps the saves already hold (Korea, NYC, Polska, Helsinki 281/632) can't fail it. Saves
  below 73 are printed as skipped (their ends are stored for the first time; the 2 m moves the tree logged there come
  from other old-save passes, not this step). Keep its piece-id remap code only if a 73-86 save needs it.
- `t6070_old_station_ends_lose_the_push_on_load`, renamed `..._keep_their_ramps_on_load`, expectations changed on
  purpose (the rule changed): cases 1, 5, 6, 7 assert ramps and pushes equal to saved, rails meet at nb within 1 mm;
  case 2 (station gone) asserts the ramps kept (see 4); case 8 (below 73) asserts ext holds the ramp the drawn store
  gives, the list does not reach ext, rails meet at nb. Cases 3, 4, 9 unchanged. Drop the `ramped_ends` /
  `opened_spreads` pre-check in case 6.
- Done command as the plan's, plus `node trainworld/checks/held-saves.mjs` (load path). If it reports a figure change
  on a held save, pin it with the reason "ramps kept as saved, no station re-solve on load"; never re-pin the baseline.

**Size**: about 45 min (code 10, tests 15, runs 20). Nearest: T-6519 18 min, T-6604 82 min. Mostly deletes:
about 80 lines out of load.rs/ends.rs/ops.rs plus the 31 i18n lines, test code shrinks.

## 4. What a player sees, against today

- Opening a save from before the track-ends update (level below 87) moves no track: station curves and track past a
  station's end are exactly as last seen. Today the station's curve is worked out again on load and its tracks can
  shift. Track carried on past a station keeps its old shorter ramp (40 m on doubles, 80 m on singles) instead of
  taking the station's full S.
- Where a station was deleted next to such track in an older build, the leftover kink at the joint stays. Today's load
  (T-6070) straightens it. This undoes that part of T-6070 for saves never re-saved since. Simplest is to accept it;
  dropping those ramps on load would be a load repair again.
- "Too close to a station for its tracks to come back together." goes; no edit has raised it since T-6501.
- Train speeds on such carry-ons follow the saved ramp, as in the build that saved it (guess: figures may differ from
  today's master conversion by small amounts; held-saves.mjs shows it).
- Until T-6576 landing 1 (master only, not to be published): editing, lengthening or deleting such a station in an old
  save can leave a step or gap at that joint.
- Changelog: none (old-save load only). Strings: that refusal, old -> removed.

VERDICT: simplest; land keep-as-saved now as T-6518 (re-scoped, about 45 min), T-6576 landing 1 before the next publish
