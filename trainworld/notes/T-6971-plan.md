# T-6971 plan: Express pair follows the Track spacing setting

**Call made mid-build, 12-18 12:38 (orchestrator, to t6971):** review findings: artifacts/trainworld/claude-reviews/t6971-review.md (FIX - 2). Mid-build call on finding 2 (PLAN CHANGE): take the review's simplest fix. When a carried end's gap differs from pair_gap, keep the existing swing from that end (the leg along the old pair's heading, then the QUAD_TAPER taper to the new gap), as open-ground ends already do; no kinked diagonal. Add a test for it (an old 8 m pair carried straight at 6 m spacing: gap 8 m at the joint with no kink, reaching the new gap after the taper). Fix finding 1 too, then run the full suite (agent_cargo.py test --full), changelog, gates --change fix, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule.

Written 12-18 by a read-only planner (p6970) against master 47844fd47, after T-6905 landed. Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run. Her words (a-2026-12-18-10,
on "Express pair always lays its second pair 8 m away"): "it should follow the setting!"

## Where an express pair is laid today
- **In the game, one place:** the 4 button carrying on from a loose end that has another double's loose end beside it
  in the same bundle (`bundle_end_beside`, within `LEVEL_WITH_M` 15 m). That is an older save's two-pair quad, or, since
  T-3949, a double drawn with Snap beside next to a double. `route_op_as` then lays two pairs (`quad`): the drawn pair,
  and an express pair from `express_verts`, with open-ground ends from `express_end`. Both put the express pair
  `QUAD_SPACING` = 8 m from the drawn pair, centre to centre, whatever Track spacing says.
- Since T-6905 a double beside a double sits at 2 x spacing (10 m at 5 m). Carrying the two on with the 4 button lays
  the new express pair at 8 m, so it swings 2 m in from the pair it continues.
- **Elsewhere, tests only:** Double up (`double_up`, `double_side`, `#[cfg(test)]` since T-4024) builds old quads at 8 m.
- **Snap beside** reaches `express_verts` with its gap as a multiple of `QUAD_SPACING` (`side * spacing / QUAD_SPACING`).

## Simplest model and invariant
- **Invariant: two side-by-side groups of track laid by one tool are one gap apart, and the gap has one formula:
  Track spacing plus each group's outer offset (`route_pitch + near_outer + new_outer`).** Snap beside already uses it
  (`beside_gap`). The express pair uses it with both pairs new doubles: `route_pitch + 2 x outer_offset_at(2,
  route_pitch)` = 2 x spacing, which is 8 m at the default 4 m, so nothing moves at the default.
- **Store once.** `QUAD_SPACING` goes. `express_verts` and `express_end` take the offset in ground metres and a side
  sign, in place of a "multiple of 8 m" side. The sum lives in one small helper beside `beside_gap` (`pair_gap`), which
  `beside_gap`, `route_op_as` and the test-only `double_side` all call.
- **Why nothing simpler works.** Changing the 8 to `route_pitch` inside `express_verts` would put the gap formula in a
  second place (it has no outer offsets), and Snap beside's call would still divide by a constant that no longer
  means anything.
- **Carrying on from an existing pair at another spacing** (an old save's 8 m quad, spacing now 6 m): the express pair
  starts at the old pair's loose end and its corners sit at the new gap, so it eases from 8 m to 12 m over its first
  leg, the way any new track returns to its own spacing (R6).
- **Track rules:** enforces R6 ("returning to their own spacing"), R1/R2 (the pairs stay one bundle). Rows added 0,
  removed 0, changed 0: that Track spacing sets the space between new parallel tracks is the only sane reading of the
  setting (T-4865: "for parallel tracks and snapping").

## Changes
1. **wasm/stroke.rs**
   - `QUAD_SPACING` goes.
   - `express_verts`: `side` becomes a sign (1 left, -1 right) and a new argument gives the offset in ground metres;
     `dg` is that offset, `d` is it times `kp` times the sign. T-1678's easing keeps using `dg`. Doc comment: "the
     offset" in place of `QUAD_SPACING`, and the "another size scales the spacing" sentence goes.
   - `express_end`: the same offset argument in place of `QUAD_SPACING`.
   - `LEVEL_WITH_M` doc: says what it is (how far the other pair's end may lie and still be its twin), dropping "track
     drawn beside track's 12 m", which is gone since T-6905. Value unchanged.
2. **wasm/beside.rs**
   - New `pair_gap(pitch, near_outer, new_outer)`: their sum. `beside_gap` returns it.
   - `beside_ends`: passes the side sign and `spacing` straight to `express_verts`; the `scale` line goes.
3. **wasm/route.rs `route_op_as`**, the quad block: the offset is `pair_gap(route_pitch, outer_m, outer_m)` (`outer_m`
   is already the double's outer offset when `quad`), passed to `express_end` and `express_verts`; `side` stays the
   sign it already is.
4. **wasm/crossings.rs `double_side`** (test-only): the same offset at the api's `route_pitch`, so old-quad fixtures at
   the default spacing stay at 8 m.
5. **wasm.rs**: the `pub use` drops `QUAD_SPACING`.
6. **Tests that read `QUAD_SPACING`**: wasm/across_tests.rs and wasm/stand_in_tests.rs use `2.0 * TRACK_PITCH_M` (their
   old quads are laid at the default spacing; same 8 m).
7. **docs/track-and-service.md** "Quad track", the legacy two-pair sentence: carrying on from two doubles side by side
   in one bundle, the 4 button lays two pairs, the second one Track spacing from the first (twice the spacing centre to
   centre).

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `QUAD_SPACING` | wasm/stroke.rs:303, :338, :339, :515 (and docs :318, :509); wasm/beside.rs:52; wasm.rs:536; across_tests.rs:20; stand_in_tests.rs:17 | gone; `pair_gap` |
| `express_verts` | wasm/beside.rs:69; wasm/route.rs:1426; wasm/crossings.rs:802 (test-only) | stroke.rs |
| `express_end` | wasm/route.rs:1418; wasm/crossings.rs:774 (test-only) | stroke.rs |
| `beside_gap` | wasm/route.rs:210; wasm/beside.rs:133; beside_tests.rs:21, :49, :64, :154, :213; bundle_tests.rs:53 | `pair_gap` |
| `outer_m` (quad) | wasm/route.rs:1212 | `route_op_as` |
| `LEVEL_WITH_M` (doc only) | wasm/stroke.rs:307, :437, :464; wasm/platpic.rs:375, :389 | unchanged |
| Docs | docs/track-and-service.md:436-437 | |

## Deletes
```
wasm/stroke.rs: QUAD_SPACING
wasm/beside.rs beside_ends: the `scale` line (spacing as a multiple of QUAD_SPACING)
wasm.rs: QUAD_SPACING from the pub use
```

## What the player will see
Where the 4 button carries on two double tracks lying side by side (a double drawn beside a double with Snap beside,
or four tracks from an older save), the new second pair is laid the Track spacing from the first: at 5 m spacing the
two pairs' middles are 10 m apart and the new pairs run straight on from the old ones, where today the second pair
swings in to 8 m. At the default 4 m nothing changes. At a wide spacing the second pair's inside curves are tighter, so
a curve that fitted at 8 m can now be refused with the normal "curve too tight", as Snap beside already is since
T-6905 (a T4 case). No new text or control. Changelog: one item, tracks area, `--fix`: "Four tracks carried on from two
double tracks side by side keep the Track spacing setting between the pairs, not 8 m."

## Not asked for
- At Track spacing over 7.5 m, two doubles side by side are more than 15 m apart, so the 4 button from their ends no
  longer finds the other pair (`LEVEL_WITH_M`) and lays one piece of 4 tracks instead of carrying both on. Should the
  reach follow the spacing too? It is also the reach for naming a station level with one across the bundle
  (platpic.rs). A follow-up task, if she says yes; I'd file it.
- Idea: the express pair's swing at an open-ground end (`QUAD_TAPER`, 150 m) is the last fixed distance in this code;
  it could take the length a ramp of that offset needs at the route's speed, as other spacing changes do.

## Goals
No refusal, rollback or undone edit is added that T4 doesn't list ("curve too tight" is on it). Track 2 holds: only
the new pieces move. No goal made less true.

## Edit time
None added: one sum per quad route; no scan, no cache skipped.

## Derived state
None. The gap is worked out from the setting and the pieces' stored offsets each time.

## Production files
- `trainworld/sim/src/track/wasm/stroke.rs#QUAD_SPACING#express_verts#express_end#LEVEL_WITH_M`
- `trainworld/sim/src/track/wasm/beside.rs#pair_gap#beside_gap#beside_ends`
- `trainworld/sim/src/track/wasm/route.rs#route_op_as`
- `trainworld/sim/src/track/wasm/crossings.rs#double_side`
- `trainworld/sim/src/track/wasm.rs#QUAD_SPACING` (the `pub use` line)
- Tests: `trainworld/sim/src/track/wasm/across_tests.rs#*` (the one constant), `trainworld/sim/src/track/wasm/stand_in_tests.rs#*` (the one constant), `trainworld/sim/src/track/wasm/quad_piece_tests.rs#an_old_quad_carries_on_as_two_pairs`
- Docs: `trainworld/docs/track-and-service.md`

## Tests (no new test names, so docs/track-rules.md is not touched; T-6609 is editing it)
- **`an_old_quad_carries_on_as_two_pairs` gains a block, laid the game's way:** Track spacing 5 m; a double 0 to 3000 m;
  a double drawn with Snap beside from x 0 to 3000 (10 m out, one bundle, copy `track_drawn_beside_shares_a_bundle`'s
  calls); the 4 button from the first double's loose end at 3000 out 600 m. Two pairs are laid; the new second pair
  lies 10 m (2 x 5) from the new first pair at its middle and at its far end, within 0.05 m. Its existing part (an old
  quad at the default spacing carrying on) keeps its expected results.
- Every other test keeps its expected result: at the default 4 m the offset is 8 m as before. Any that moves is a
  stop-and-ask (CLAUDE.md "A failing test").
- **Stop rule:** if the block's 4-button route lays one 4-track piece (no twin found), stop and report the two
  doubles' end positions.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full`, no figure diff, no game run. No app code changes.
- Overlap: none with T-6973 or T-6609. **T-6970 goes first**: both edit `beside_ends` (here one call line), and
  T-6970 serves goal T4. Not in parallel; the same builder can take T-6971 after T-6970 lands.

## Estimate and builder
Similar: T-6769 23 min (+203/-165), T-6762 43 min. This is about +45/-30 lines across five files plus one test block
and a doc sentence, no WASM: **about 40 min, Gemini Neon**.

VERDICT: simplest
edit time ok
derived state: none
visible: second pair carried on at the Track spacing (10 m apart at 5 m), unchanged at 4 m
