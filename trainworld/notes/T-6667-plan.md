# T-6667 plan: a removed Terminal scissors leg stays removed like any other crossover (E28 goes)

**Call made mid-build, 12-16 04:15 (orchestrator, to t6667):** Neon review PASS (artifacts/trainworld/gemini/t6667-review.md). Now the full suite once (agent_cargo.py test --full), agent_cargo.py check, wasm, node trainworld/checks/held-saves.mjs --new <your tree WASM directory>, gates, and report. A failing test: fix your own code; ask before you change any expected result.

Candidate 6 of artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md, her 12-15 "6: yes". Written
against master fb25b7ccb. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing
here was run. This is a removal: no rule is added, and R63's wording stays as it is.

## Simplest model and invariant
- **Invariant (R63, I-drop):** no crossover the game lays for line L passes through a spot in L's `xo_drops`, and a
  spot names exactly the crossover the player removed: **no other crossover standing there passes through it**.
- **What makes E28 special today.** The code is already one rule: `wasm/turns.rs` `lay_input` (cycle crossovers) and
  `ensure_terminal_scissors` (Terminal scissors) both lay, call `on_dropped`, and take the lay back if a new single
  passes through a dropped spot. What differs is the stored spot: `drop_auto_crossover` records the crossover's
  **midpoint** (`crossover_spot`). The two legs of a Terminal's scissors are laid as an X across the same two nodes
  (`ensure_terminal_scissors`, T-5462), so they cross at that midpoint: a dropped leg's spot also names the other leg.
  That is E28's "(its spot vetoes both X diagonals if re-laid)", and it is the only part of E28 that R63 doesn't say.
- **The fix: record a point only the dropped crossover passes through.** New `drop_spot(xo)`: the point a tenth of
  the way along the single's straight line from its a end to its b end (the same line `passes_through` measures from).
  - Why a tenth: for two X legs spanning the same nodes, a point at fraction t of one leg is about |2t - 1| pitches from
    the other. `passes_through` reaches half a pitch, so t must be under a quarter (or over three quarters). At 0.1 the
    other leg is 0.8 pitch away, 3.2 m on the 4 m pitch of a 58 m auto crossover (params.rs `TRACK_PITCH_M`,
    `AUTO_XO_V`), well past the 2 m reach; the point is still inside the segment, so the leg itself matches. One named
    const with that reason, beside `crossover_spot`.
  - A crossover laid again in the same place still passes through the point, as it passes through the midpoint today.
- Then E28 is R63 applied to scissors legs, which `droppable` already offers and `ensure_terminal_scissors` already
  checks; nothing of its own is left.
- **Simpler alternatives, and why not:**
  - Delete `ensure_terminal_scissors`' drop check: then a removed scissors leg comes back on the next stop edit,
    breaking R63.
  - Store each drop as the crossover's two ends: the most literal identity, but a new save block (LXD2) beside LXD1 and
    a second match rule for old saves' midpoints. About 30 min more for the same behaviour. The point keeps one stored
    shape and one match rule (`passes_through`).
- Old saves keep their midpoints and load as they are: there a dropped leg still vetoes its X partner. No conversion.

## Track rules (her 12-15 picks)
- **Removed: E28** ("A Terminal scissors leg the player removed is not laid again (and its spot vetoes both X
  diagonals if re-laid).").
- **R63 wording unchanged** ("A crossover the player removes from a line's proposals is never laid again for that line
  through the same spot."). Only its Code column gains `ensure_terminal_scissors`, `drop_spot`, and its Check column
  gains `t5834_a_terminal_scissors_leg_stays_dropped` and the new test below.
- Added 0, changed 0 (wording). Rows minus 1.
- Goal T8 still untrue after this plan; held by the other T8 tasks.

## Places that change
- **wasm/turns.rs**
  - New private `spot_along(xo, t)`: the quantised point at fraction t along the single's straight line, a end to b
    end (today's `crossover_spot` body with t in place of the half). `drop_spot(xo)` is `spot_along` at the named
    tenth; `crossover_spot(xo)` is `spot_along` at a half and becomes `#[cfg(test)]`, since after this change only
    tests call it (otherwise a dead-code warning in the WASM build). One body, no second copy of the two
    `track_pos_at` calls.
  - `droppable_crossovers` sends `drop_spot` instead of the midpoint (doc: "a point only that crossover passes through").
  - `drop_auto_crossover` records `drop_spot(xo)` in `xo_drops`. Its lookup (`passes_through` against the point the
    app sends back) is unchanged, and now picks the right leg of an X: today the midpoint the app sends matches both
    legs, and `find` takes whichever comes first.
  - Module doc (:6) and the doc comments of `droppable_crossovers`, `drop_auto_crossover`: "spot", not "plane midpoint".
  - `crossover_spot` stays the midpoint, test-only: reach_tests.rs and turns_tests.rs use it as a position (x
    thresholds).
  - `ensure_terminal_scissors`, `lay_input`, `on_dropped`, `passes_through`: unchanged.
- **net.rs** (`LineData::xo_drops` :627, `line_xo_drops` :1229) and **save.rs** (the `LXD1` paragraph, :60-61): "a
  point on each removed crossover" for "plane midpoints". The LXD1 bytes are unchanged; no save level bump.
- **docs/track-rules.md:** delete E28; R63's Code and Check columns as above. **docs/ui-building.md** "Removing proposed
  crossovers" already says "named by its spot": unchanged.

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `crossover_spot` | def wasm/turns.rs:100; :822 (`droppable_crossovers`), :839 (drop record); tests turns_tests.rs:607, :662, :685, :740-742; wasm/tests/reach_tests.rs:221-447 (positions only) | turns.rs |
| `passes_through` | def wasm/turns.rs:110; :135 (`on_dropped`), :835 (drop lookup); turns_tests.rs:708, :721 | turns.rs |
| `on_dropped` | def wasm/turns.rs:133; :434 (`lay_input`), :649 (`ensure_terminal_scissors`) | turns.rs |
| `xo_drops` / `line_xo_drops` | net.rs:627, :1229; net/store.rs:631, :649; net/edit.rs:472, :519; save/blocks/late.rs:580-623 (LXD1); save/frame.rs:85 (moves points with the frame, any point); wasm/copy.rs:372 (cleared on paste); wasm/turns.rs:134, :854; save/tests.rs:1462-1553, :2739-2765 | net/store.rs |
| `[edge, x, y]` from `droppable_crossovers` | app/src/workers/clockQueries.ts:29; app/src/map/xoDrop.ts:39-45 (keeps `at`, sends it back); app/src/workers/clockEdits.ts:488 | turns.rs |

The app only echoes the point back, so it needs no change. The save tests store arbitrary points and are unaffected.

## Deletes
- The E28 row.

## What the player will see
Remove one leg of a Terminal's scissors in Edit stops: that leg never comes back for the line, as now. The other leg,
if it is ever laid again (when something else removed it, for example lengthening the platform moves the scissors), now
comes back; today it stayed away too. Clicking one leg of a crossing pair now always removes that leg. On a save made
before this, a leg removed earlier still keeps its partner away. No new player text, no changelog item (too fiddly to
describe).

## Not asked for
- None.

## Edit time and derived state
- Edit time ok: one interpolation per droppable crossover; no new scan.
- Derived state: none. The spot is stored once, as now.

## Production files
- trainworld/sim/src/track/wasm/turns.rs#spot_along#drop_spot#crossover_spot#droppable_crossovers#drop_auto_crossover
- trainworld/sim/src/track/net.rs#LineData#Network
- trainworld/sim/src/track/save.rs (doc comment only)
- trainworld/sim/src/track/wasm/turns_tests.rs#t6667_a_dropped_scissors_leg_leaves_its_partner_free#t5834_a_dropped_crossover_is_not_laid_again#t5834_a_terminal_scissors_leg_stays_dropped#t5834_a_crossover_another_line_uses_is_not_droppable#t6127_dropping_the_last_way_to_turn_back_is_refused
- trainworld/docs/track-rules.md

## Tests
- **First, about 10 min, on master:** add `t6667_a_dropped_scissors_leg_leaves_its_partner_free` to turns_tests.rs:
  the `double(true)` scene with a Terminal bought at E, as `t5834_a_terminal_scissors_leg_stays_dropped` sets up; drop
  one of E's two legs; assert the kept leg passes through no spot in `line_xo_drops(l)`. It must fail on master. If it
  passes there, the legs in this scene are not an X: stop and report. (No fallback scene: `double_line()` lays its
  Terminal scissors on built track, so they are built and not droppable; her old saves test only conversion.)
- **Then the fix**, and the test passes.
- **Tests that drop by spot call `drop_spot`**, as the app now does: turns_tests.rs :607/:621/:639, :662/:664,
  :685/:689, :742/:745. A setup change (dropping the way the game does), allowed.
- **`t5834_a_dropped_crossover_is_not_laid_again`:** the stored spot is compared with `drop_spot` of the dropped
  crossover taken before the drop, instead of its midpoint x (:627-628). This changes an expected value because the plan
  changes what is stored; approved here.
- **Same test, its `no_single_near` checks (after each drop):** measure from the dropped crossover's midpoint taken
  before the drop (the test's own `xo_mid` of `e_xo`), not from the stored spot. The stored spot now sits about 23 m
  from that midpoint (0.4 of 58 m), so the 30 m margin measured from it would be nearly used up by a neighbour; from the
  midpoint the check is exactly as strong as today. Not loosened to `passes_through` (2 m reach).
- **`t5834_a_terminal_scissors_leg_stays_dropped`:** its doc tag "(E28)" becomes "(R63)".
- (`t6127_dropping_the_last_way_to_turn_back_is_refused` is rewritten by T-6666 to pick and drop by
  `droppable_crossovers`' triples; if T-6666 lands first, that test needs no change here.)

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Both allowed for Gemini and Claude. No WASM build or game run needed: the app is unchanged and the budget row is
  "Trip figures, sim" (Rust tests). The service is untouched, so the NYC figure diff can be skipped.

## Builder and estimate
- Gemini Neon. About **35 min**, plus the 10-minute master run: one small function, two call sites, doc comments, one
  new test and four test call sites. Similar: T-5834 (made the drop list, +346/-150, a far bigger change).
- Overlap: T-6666 rewrites `drop_auto_crossover`'s refusal and one test in turns_tests.rs; land one, rebase the other.
  In `drop_auto_crossover` this plan owns only the stored spot (`drop_spot`) and the doc's "plane midpoint"; T-6666
  owns the `ran` read, the take-back branch and the doc's `TurnbackNeeded` clause.
  t6544 edits turns.rs elsewhere (`runs_join`, `line_turns`); t6570 edits other tests in turns_tests.rs.

VERDICT: simplest (one stored point that names one crossover; the two-ends identity is the same behaviour at the cost
of a new save block)
edit time ok
derived state: none
visible: as asked
limits: E28 removed; its parenthetical held up "a dropped leg keeps both legs of the X away". Nothing depends on that.
