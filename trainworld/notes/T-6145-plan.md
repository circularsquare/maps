# T-6145 plan: splitting a curve moves no rail over 1 cm

**Calls from the plan check (orchestrator 8, 12-11; notes/T-6145-check.md, PASS WITH FIXES), these win over the text
below:** `bridge.rs#settle`'s identical radius-shaving loop is in this landing (a split reaches it through
`hold_ramps`; one rule: nothing shrinks a stored radius). Fix the check's other two gaps as it states them.

Written 12-11 against master aec30a1ff, read only. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Nothing was run; her save was not loaded. Source: notes/quadloop-2026-12-11.md Part B; T-6111's trace
(notes/T-6111.md "Step 1 trace result").

## Simplest model and invariant
- **Invariant (R7, checked by I3):** a split stores each part's corners at the radius the parent is fitted at, and
  nothing shrinks a stored radius afterwards. The only change to the curve is the node and the cut arc's two new PIs
  going onto the 1 mm grid, which moves a rail less than 1 mm.
- **The fault is a repair loop, not the rounding.** `split_plan_in` ends with T-622's loop: while a part's fit has a
  `clamped` corner, every clamped set radius loses 0.05% a round, up to 10 rounds. T-622 (10-17) needed it because a
  set radius that didn't fit was then `ArcDoesNotFit`. T-1895 (11-02) made a set radius a maximum that the fit itself
  narrows by exactly the room it lacks (`geom.rs` `fit_capped`; `wasm/stroke.rs` `narrow_set_radii`'s doc already says
  a stored set radius stays and is narrowed by the fit while its legs are short). Since then the loop only overshoots.
- **Sizes (worked from the fit's formulas, not measured):**
  - Grid rounding turns a leg by at most 0.7 mm over its length. A kept corner's tangent then grows by about R x that
    angle / 2 (T-622's own example: 24.413 to 24.426 m on a 1,796 m curve), so its legs lack about 1 cm of room.
  - The fit narrowing by exactly that moves the corner's arc by about (missing room) x tan(half turn) / 2: under 0.5 mm
    for any turn. The cut arc's two halves (the `fits` radius, at most 1% under the arc's) move under 0.5 mm too.
  - One round of the loop takes 0.05% of the radius however little is missing: 0.9 m off 1,796 m. The arc's middle
    moves about dR x (sec(turn/2) - 1): 8 mm on R 500 turning 0.5 rad, 13 cm on 1,796 m turning 1 rad. Her 1.4 cm sits
    in that range; T-6111's 27 cm was the same loop on a narrowed corner.
- **Why not "exactly":** a point on an arc is almost never on the 1 mm grid, and the grid is the save's unit for every
  position and radius (`save.rs` `W::mm`, 45 sites in encode/decode). Exact parts would need a finer save unit for
  all of them (level bump, bigger saves) or parts that reference the parent's alignment (a new piece model). Both are
  far bigger than the fault and buy less than 1 mm. What is stored once is already stored once: the PIs and each
  corner's radius (`keep_radii`); the curve is derived by the fit. The loop is the only derive-then-repair step.
- **Why nothing simpler:** this is a delete. The node-side `fits` radius stays: without it a half's arc would overrun
  the node by up to `FIT_TOL` (1 cm), since the fit narrows only past that slack.

## Steps
1. **Confirm on her save first (stop rule).** New ignored test `wasm/mend_tests.rs` `t6145_her_moigu_curve_split`
   (save from env `T6145_SAVE`, default `artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`,
   loaded with `load_real` as `t6118_her_single_used_one_way` does).
   - Print the pieces within 300 m of the station named Moigu: id, track count, crossover flag, PIs with radii, and the
     fit's `clamped`. Name the curved host piece(s) beside the crossovers the edit laid, and say whether the piece at
     node 998 (her banner, if ids survive the load) is a crossover single.
   - On the curved host piece east of Moigu, apply two `Op::Split`s 58.1 m apart (the router's crossover, as in T-6111's
     trace) inside the arc beside the laid crossovers, in one batch, with the I3 probe as
     `invariants_tests.rs` `i3_quiet_on_middle_window_split` does. Print every I3 break and the worst centre-line move
     at 60 samples, and which corners were clamped before and after.
   - Run it on the unchanged tree first. **If master shows no I3 break and moves under 1 cm there, stop and report the
     printout**: the cause is then not the split (the second lead is E16, a split crossover single credited for push
     only, `invariants.rs` `rails_kept`). Otherwise copy the printed PIs and radii into step 3's fixture.
2. **`net/paths.rs` `split_plan_in`:** delete the T-622 loop and its comment (the block after the two `keep_radii`
   calls). Reword `split_plan`'s doc: every kept corner stores its fitted radius; where the grid leaves it a hair short
   of room the fit narrows it (T-1895); nothing else changes a radius.
3. **Unit test, `tests.rs` `t6145_a_crossover_split_on_a_curve_keeps_every_corner`**, beside
   `t6111_a_split_beside_a_narrowed_corner_keeps_the_centre_line` (same `world()`, `node`, `Op::Edge` setup and its
   `check_parts` sampler). The piece is step 1's curve: its PIs and set radii as printed, its track count. Two splits
   58.1 m apart inside the arc next to a kept corner with no straight between them. It must show:
   - the centre line at 60 samples moves under 1 mm (the t6111 test's figure);
   - no I3 break is noted (`invariants::take_noted`);
   - every corner carried over from the parent stores at least the radius it was fitted at before the split.
   Run it on master first: it must fail there (I3 or the move). If it passes on master, stop and report: step 1's
   shape doesn't reproduce.
4. **Docs.** `trainworld/docs/track-rules.md` R7: "Splitting a track keeps its centre line: each part keeps every
   corner at the radius it is fitted at, and only the 1 mm grid narrows one; it cuts its offset profile at the cut;
   joining two tracks puts their profiles end to end." Code column unchanged; Check column adds the two t6145 tests.
   `trainworld/docs/test-scenes.md` "Her saves": a row for the day-107 save ("Tallinn, Moigu: Line 51's stops moved
   to the quad's bottom pair, crossovers laid on the curve east of Moigu; her 12-11 I3 banner, 1.4 cm, node 998").

## Readers, from a search (master aec30a1ff)
| Thing | Readers | Owner |
|---|---|---|
| `split_plan` parts (radii change) | world/ops.rs:804 (`Op::Split`); wasm/draw.rs:90 (parts used); wasm/flyover.rs:710 (parts used); node only: wasm/crossovers.rs:696, :777, :914, :1296, wasm/draw.rs:47, :52, wasm/edits.rs:445, wasm/links.rs:1372, :1384; tests derived_route_tests.rs:299, :394, derived_tests.rs:62, :300, :360 | net/paths.rs |
| `split_plan_in` | net/paths.rs:525 only | net/paths.rs |
| the T-622 loop | net/paths.rs:659-673, no reader | (deleted) |
| `keep_radii` | net/paths.rs:657, :658; world/join.rs:39 (unchanged) | net/paths.rs |
| `Fit::clamped` (a part may now keep a hair-narrowed corner) | all on candidate shapes, none on stored pieces: bridge.rs:614, wasm/stroke.rs:12, :282, :407, wasm/beside.rs:111, wasm/flyover.rs:229, geom.rs:465; tests.rs:505 | geom.rs `fit_capped` |
| comments on split radii | derived_route_tests.rs:52, merc_tests.rs:203 (still true: the halves end on the grid) | - |

## Deletes
- `net/paths.rs` `split_plan_in`: the T-622 shrink loop and its comment. Nothing else.

## What the player will see
Nothing they could measure. On 8800 the I3 banner no longer shows when a crossover, station or turnback is laid on a
curve; in the published build the same edits stop shifting nearby curves by 1-3 cm, which nobody saw. No player text,
no changelog item.

## Edit time
Faster, slightly: each split loses up to 10 fits per part (20 per split). Nothing added per stop, pair, line or
preview.

## Derived state
None. Radii stay stored once on the PIs; the fit's narrowing is derived on every fit as today.

## Production files
- trainworld/sim/src/track/net/paths.rs#split_plan_in#split_plan
- trainworld/sim/src/track/tests.rs#t6145_a_crossover_split_on_a_curve_keeps_every_corner
- trainworld/sim/src/track/wasm/mend_tests.rs#t6145_her_moigu_curve_split
- trainworld/docs/track-rules.md (R7), trainworld/docs/test-scenes.md (Her saves)

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6145_her_moigu_curve_split -- --ignored --nocapture`,
  on the unchanged tree and after step 2, both printouts in notes/T-6145.md.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the unit test, `split_keeps_geometry_and_times_and_undoes_exactly`,
  the t6111 test, `invariants_tests.rs`, derived_route and merc tests all included).
- `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`: still 0 breaks.
- `node trainworld/checks/gates.mjs --change fix`. No WASM build or typecheck: no app or interface change.
- Fixtures: her save (step 1); `tests.rs` t6111 test's setup and `check_parts`; `invariants_tests.rs`
  `i3_quiet_on_middle_window_split` for the probe.
- Expected to change: no existing test. Any failure (a tangent-arc chain test such as `wasm/tests/platform_tests.rs`
  :69 or `wasm/station_sweep_tests.rs` :394, or a flyover test reading `clamped`): stop at the first and report.
- Budget: "Trip figures, sim" without `--full` (no route or capacity change; split radii move curve limits in the
  fifth digit at most). No NYC figure diff.

## Estimate and builder
About 45 min, Gemini Neon. Nearest finished: T-6111's last landing (`keep_radii`, tree t6111c), launched 11:16 and
landed 11:53, 37 min for +46/-23 lines. This adds the real-save step and one more test, about 15 lines out.

## Also seen (not this task)
- `bridge.rs` `settle` has the same 0.05% loop and accepts 25 cm off. A split reaches it when the cut moved a ramp
  (`split_plan_in`'s T-4112 hold), so a crossover on a curved ramp could still trip I3. Worth a task only if I3 shows
  there; the fit's narrowing would let its loop go too.
- T-5773 saw 1.4 cm of I3 on an eased split then join (`offset_tests.rs` `t5427_eased_split_then_join_is_the_piece`,
  reseeded around it, no task filed). Same figure, possibly the same loop; the builder may note whether the old seed
  passes after step 2, without hunting further.

VERDICT: simplest. One delete: since T-1895 the fit narrows a set radius by exactly the room it lacks, so the loop
that shrinks radii in 0.05% steps is a leftover repair whose overshoot is the moved rail.
