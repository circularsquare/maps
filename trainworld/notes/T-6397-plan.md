# T-6397 plan: a squeezed branch lead-in stays on the branched track

Written 12-13 against master d66f54021 plus T-6396's diff (tree t6396, read with `git diff`), read only; nothing here
was run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Sources:
notes/branch-easing-2026-12-12.md (case 2), notes/T-6396-plan.md, notes/T-5400.md, notes/T-6114.md.

## What happens now
- `route_op_as` lays a shifted route on the picked track's line (`lay_verts` with the shift: `on_track` moves each
  anchored end onto its rail, lead-ins and clicks follow), then moves the polyline back to the centre line
  (`moved_left(verts, -shift)`), because nodes sit on the centre line.
- That move is refused when a pinned end would jump more than 0.05 m or its lead-in leg would end up under 0.5 m
  (`bad_a`/`bad_b`). Then one of two branches runs:
  1. both ends pinned, no clicks: a hand-written re-lay between the nodes (`end_leads`, `tighten_leads`,
     `design_radii` at the cap widened by the shift), shift kept;
  2. any click or an open-ground end (T-5400, T-6114): `shift = 0`, `route_shift = 0`, re-laid on the centre line,
     and the end step eases the picked end 2 m (double) or 6 m (quad) over 80 m. That is the drift players see.
- How often branch 2 fires: `tighten_leads` floors a lead-in at 0.5 m, the same figure the check uses. A first bend
  toward the other tracks moves the lead-in corner back by shift x tan(turn/2), so any such bend whose lead-in sits
  at the floor counts as squeezed: a turn under 2 x atan(0.5 / (cap - shift)), so (with `lead_in_capped`'s 0.002 rad
  least turn) only at a design radius (`route_cap`) of about 500 m or less
  (target speed about 84 km/h or slower), and at any speed a sharp click close to the end. T-6396 sends more routes
  here (a branch onto plain track now has a shift), so it lands first and this follows.

## Simplest model and invariant
- **Invariant: once `route_end_targets` picks the shift, it is the stored base offset of every new piece. Where moving
  the track-line route back would squeeze a lead-in, the centre line is laid afresh from the end nodes, through the
  clicks moved back by the shift (open-ground ends moved as on the normal path), with curves widened by the shift.**
- This is today's branch 1 for every case: one re-lay instead of two branches. `lay_verts` already lays a centre line
  from nodes when given shift 0. It only needs the clicks and the widening as parameters. With no clicks and pinned
  ends it gives exactly branch 1's shape (same leads, same cap, no tangent arc since pinned ends have headings), so
  branch 1's routes do not move.
- **Why nothing simpler:**
  - Lowering the 0.5 m check toward 0: fixes the floor case only. A truly squeezed lead-in (sharp close click, leg
    at 0 or less) would still drop to the centre line.
  - Always lay the centre line from the nodes (no track-line lay and no move): moves the lead-in length of every
    shifted route (`tighten_leads` runs on the other line) and changes tests that pin shapes today, for no player gain.
  - Easing instead of shifting (keep shift 0 and lengthen the ease): stays a repair after the fact and still runs
    the track off its line.

## Changes
- **wasm/route.rs `route_op_as`:**
  - `lay_verts` takes the clicks to lay through, and the shift its curves are widened for, as parameters. Today it
    reads `pis` from the enclosing scope and widens by its own shift argument. The first call passes `pis` and the
    shift as both, so it lays as now.
  - The squeeze block (after `moved_ok` is None) becomes one branch. It runs when `moved_raw` is Some, or when there
    are no clicks and both ends are pinned (that case needs no moved points). It:
    1. moves each open-ground end to its `moved_raw` point and updates its `Op::Node`, the same code as the
       success branch's `free` half (factor it into one local helper used by both);
    2. takes the moved clicks from `moved_raw` (the indices from `first_click` for `pis.len()`);
    3. calls `lay_verts` with shift 0, the moved clicks, the widening by `shift`, each pinned end's heading
       pinned from `sa`/`sb` (`dirs`, as branch 1 does), and a throwaway arc buffer, not `self.route_arc`: an
       open-ground tangent route (test case 1, since `api()` turns tangent drawing on) would otherwise replace the
       ghost's helper circle, tangent to the track line from the first lay, with one tangent to the centre line;
    4. sets `laid` to the track-line lay, as branch 1 and the success branch do, so joins and picks read the route
       on its track;
    5. leaves `shift` and `route_shift` as they are.
  - The last `else` (`moved_raw` None with clicks or an open-ground end) still refuses with `Reversal(1)`.
  - Comments: one sentence on the invariant replaces the T-5400/T-6114 comment and the "Re-lay directly between the
    pinned end nodes" one.
- Nothing else in production. The ghost already moves verts by `route_shift` (draw.rs), and `TrackRec::off` is
  written from `shift` for every case after the block.
- **Docs:** none. docs/track-and-service.md "On the track's line" already says the piece keeps the offset as its base
  offset; this makes the squeezed case match it. R6 (docs/track-rules.md) waits on T-6396's ask a-2026-12-13-29;
  its draft ("lies on its off-centre ends' line") covers this too. Leave R6 alone and name the new test in the
  report so it joins R6's Check column with that rewording.
- **Changelog:** one item, area track, `--fix`, `--note "follows t6396-1"`: "Track drawn off one track of a double or
  quad with a gentle first bend toward the other tracks now leaves from that track, with no drift toward the middle."

## Readers, from a search (file:line, owner)
| Thing | Readers | Owner |
|---|---|---|
| `lay_verts` (closure) | route.rs:1224 (defined), :1263 (first lay), :1331 (centre-line fallback, goes) | wasm/route.rs `route_op_as` |
| hand re-lay (branch 1) | route.rs:1305-1325: `end_leads` :1312, `tighten_leads` :1322, `design_radii` :1324 (goes; `lay_verts` :1233, :1256, :1260 do the same) | wasm/route.rs `route_op_as` |
| `route_arc` (helper circle) | cleared and written in `lay_verts` route.rs:1225, :1239 (tangent routes); first lay route.rs:1263 passes it, the squeeze re-lay must not (above); read by the ghost | wasm/route.rs `route_op_as` |
| moved clicks' radii | `moved_left` keeps a set radius concentric (draw.rs:842-844); the re-lay's `design_radii` (geom.rs:458) keeps them, so the re-laid corners stay concentric with the clicked ones | geom.rs |
| `moved_left` | route.rs:1273; draw.rs:208, :209 (ghost onto the track line by `route_shift`) | wasm/draw.rs |
| `route_shift` | field wasm.rs:193, :445; set route.rs:115, :1220, :1330 (goes), crossings.rs:547; read draw.rs:204 | wasm/route.rs `route_op_as` |
| `TrackRec::off` written from `shift` | route.rs:1429-1430; read compile.rs:458, net/spread.rs:225, wasm/crossings.rs:317, :323, tracks.rs:391, :439, :556, save/decode.rs:1774, save/encode.rs:1506, wasm/draw.rs:595, wasm/crossovers.rs:103. None changes: singles with a base offset exist since T-4727 | tracks.rs `TrackRec` |
| `laid` / `seen` | route.rs:1436-1437; `link_ends` :1502, `bundle_ends` :1507, `pair_route_ends` :1515 | wasm/route.rs |
| Tests on these paths | offset_tests.rs:1469 `t5400_clicked_track_anchor_invariant` (open-ground and loose-end cases, anchors within 1.5 cm); T-6396's `t6396_a_branch_with_ends_on_different_lines_leaves_its_track`; T-6233 offset_tests.rs:558; connect_tests.rs:539 T-6186; T-5447 busway (`tram_leads`, shift 0, unaffected); T-6114 ghost tests. All must stay green | |

## Deletes
- The `shift = 0` fallback: the reset of `shift` and `route_shift` and its second `lay_verts` call.
- Branch 1's hand-written re-lay (`pa`/`pb`, `cap_s`, its `end_leads`/`tighten_leads`/`design_radii` copy), folded
  into `lay_verts`.
- The T-5400/T-6114 comment on the fallback.

## What the player will see
A track drawn off one track of a double or quad leaves along that track even when its first bend turns slightly
toward the other tracks. This was common at low target speeds, and at any speed with a sharp corner clicked close to
the start. Today such a track drifts 2 m (double) or 6 m (quad) toward the middle over its first 80 m and then
curves away. Track ending on open ground still ends where it was clicked. The ghost shows the same shape. Track
already laid does not move. No new text.

## Edit time
Unchanged. The squeeze path already makes a second `lay_verts` call; it still makes one. No scans, no cache skipped,
no whole-save work.

## Derived state
None. The shift is stored once (`TrackRec::off`). This removes the one path that threw the chosen shift away.

## Tests
- **First run, about 10 minutes, before touching route.rs:** write the test below and run
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6397`. It must fail on the `off` assertion (None
  on the tree with T-6396). If it passes, the fixture does not reach the squeeze block: stop and report (the turn
  window in "What happens now" is the lever, read from `lead_in_capped` and `tighten_leads`).
- **`t6397_a_squeezed_lead_in_keeps_its_track`** (offset_tests.rs, next to the t6396 test; helpers `api`, `ends`,
  `free`, `at_node`, `node_near`, `on_edge`, `stored_ends`, `track_of`, `set_route_join`, `set_design_speed`; copy
  the t6396 test's `check` closure shape):
  - Case 1, open-ground end: quad 0..1500 from free ends; `set_design_speed(20.0)` (design radius 29 m, so the
    lead-in sits at the floor); a single from the quad's end node joined to its north outer track (+6, as the t6396
    quad case joins) to open ground at (2500, -14), a first turn of about 0.02 rad toward the middle. It must show:
    the new piece stores `off` 600; its drawn offset is 6.0 m (1 mm) at every 5 m along it; its rail ends at the
    clicked point (1.5 cm, as `assert_anchored_route` measures); the quad's four rails keep their stored ends.
  - Case 2, two pinned ends with a click (T-6396's quad fixture: quad 0..1500, plain single 2100..4000): same speed
    and join, to the single's west node with one click at (1800, 0). It must show: every new piece stores `off` 600;
    the drawn offset is 6.0 m from the quad end to 80 m before the single; the last piece's `stored_ends` are
    [6.0, 0.0]; the quad's rails and the plain single keep their stored ends.
- **Stop rule:** after the change, any failing existing test: stop at the first and report test, expected and got,
  and which is right (CLAUDE.md). The comparison with master is the first run.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim", without `--full`: no saved track moves, so the orchestrator's NYC figure diff at
  landing should come out identical. No WASM build, no game run, no benchmark.

## Production files
- trainworld/sim/src/track/wasm/route.rs#route_op_as
- trainworld/sim/src/track/wasm/offset_tests.rs#t6397_a_squeezed_lead_in_keeps_its_track
- trainworld/changelog/next.json (through `tools/changelog.py add`)

## Overlap with open trees
- **t6396**: same function. This plan assumes its diff has landed; rebase onto it.
- **t6394, t6340, t6348**: no shared function (T-6394's and T-6340's plans name wasm/route.rs only for other code).
  Rebase only.

## Estimate and builder
- Similar: T-6396 (Astra, 16.7 min, one predicate, a two-case test, three doc edits), T-6145 (Astra, 14.8 min),
  T-6233 (Astra, 7.5 min). This one is a closure signature change, one merged branch (about 30 lines out, 15 in),
  a two-case test and a changelog item, plus the 10-minute first run: **30-40 min. Builder: Astra.** One run; no split.

VERDICT: simplest
edit time ok
derived state: none
visible: a branch whose first bend turns gently toward the other tracks leaves along its own track, no 80 m drift
gaps: the 0.5 m check equals `tighten_leads`' floor, so ordinary low-speed bends count as squeezed; after this that only costs a re-lay
