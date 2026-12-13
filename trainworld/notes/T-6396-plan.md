**Check findings taken (orchestrator 4, from notes/T-6396-check.md, Neon, PASS WITH FIXES):** in `end_target_offs` drop the `mid.abs() > 1e-4` guard, so a narrower centre-line piece (a plain single met by a double off a quad's outer pair) returns its centre-line targets (unconstrained) instead of `None`; bare nodes and out-of-order multi-piece picks still return `None` and so count as a centre line. R6's rule line waits for her OK (ask a-2026-12-13-29): the worker leaves the R6 row untouched.

# T-6396 plan: a branch with ends on different lines leaves its track

Written 12-13 against master 610ed9d99, read only; nothing here was run. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Sources: notes/branch-easing-2026-12-12.md (case 1), notes/T-6304-diag.md (form 4),
notes/T-4727.md, notes/T-6233-plan.md, DECISIONS.md (the T-4727 entry).

## What happens now
- A route's sideways shift (`TrackRec::off`, the line its rails run on) is chosen once, in wasm/route.rs
  `route_end_targets`: each anchored end gives the midpoint of the rails it meets (`end_target_offs`, unpushed), an
  open-ground end gives nothing. One value, or two that agree, become the shift; two that differ give 0.
- So a single off a double's outer track (+2 m) that ends on a plain single (0) differs, lies on the double's centre
  line, and the end step (ends.rs `end_eases`, lateral.rs `taper_lens`) eases its double end 2 m over 80 m: the drift
  toward the middle line players reported (Max Xiong, Connor, 12-12). On a quad's outer track it is 6 m, across the
  inner tracks; a double off a quad's outer pair (+4) onto a plain double (0) tapers 4 m over 40 m the same way.
- The 0 is T-4727's rule (DECISIONS 2026-11-30: "Ends on different lines keep the centre line"), made when no end
  step existed, so a shifted route ending on a centre-line track kinked there. Since T-5474/T-6114 every laid end is
  eased onto the rail it meets, so that reason is gone for an end that meets track.

## Simplest model and invariant
- **Invariant: a new route runs on the line of its ends that sit off their node's centre line; an end that meets track
  on its node's centre line (plain single, a plain double's middle) asks nothing, like open ground, and the end step
  eases that end onto it.** Two off-centre ends that disagree keep today's centre line (a single then blends between
  them over the whole piece, T-6233). An end at a node with no track keeps counting as a centre line (T-4727's Gemini
  finding 3: nothing there to ease onto).
- The base offset is the stored line and is now stored where the rail actually is; the ease (the repair) moves to the
  end whose track has no line of its own. Same amplitude, same length (`taper_lens` unchanged), other end.
- **Why nothing simpler:** it is one predicate in the one function that owns the shift. Rejected:
  - "Shift onto the larger offset" (also when both ends are off-centre): turns T-6233's whole-piece blend (her ack
    a-2026-12-11-60, "not easing makes sense") back into an 80 m jog for a double's +2 to a quad's +6.
  - Whole-piece blend for a single with one centre-line end (`taper_lens`): covers singles only (not a double off a
    quad), and redraws every E16 hand-linked single on load (drawn.rs `end_ramp` reads `taper_lens` live).
  - No shared centre line at all (T-5489, rails per track): about 50 landings, someday.
- **T-6397 is not the same fix.** Its drop to the centre line is the lead-in-collapse fallback in `route_op_as`
  (`shift = 0.0` after `moved_left` collapses an anchored lead-in, when the ends are not both pinned with no clicks).
  It shares the invariant ("the shift, once chosen, is never reset") but is a different block with its own geometry
  call (re-laying clicks and an open-ground end on the centre line at the shift, as the pinned-ends re-lay already does
  with no clicks). Not folded. File it `{after:T-6396}`: same function, and T-6396 sends more routes into that fallback,
  which then gives exactly master's shape, so T-6396 alone is never worse than master.

## Changes
- **wasm/route.rs `route_end_targets`:** the per-end midpoint becomes three cases: open ground, no constraint (as now);
  anchored with targets whose midpoint is within the existing 0.005 m of 0, no constraint (new); anchored with no
  targets (`end_target_offs` None: a bare node, an out-of-order several-piece pick), 0 as now. The match is unchanged.
  Rewrite its doc comment and the comment above its call in `route_op_as` (the T-4727/T-5091/T-5400/T-6114 block) to
  the invariant, one sentence each.
- Nothing else in production: `end_eases` already eases a centre-line end onto its track (its "One track" rank), the
  ghost reads `route_shift` (wasm/draw.rs), and singles with a base offset have been stored since T-4727.
- **wasm/offset_tests.rs:** `t4727_ends_on_different_lines_keep_the_centre_line` asserts master's rule; it becomes the
  T-6396 test (rename to `t6396_...`), see Tests.
- **Docs:** docs/track-rules.md R6, draft (24 words): "A new track lies on its off-centre ends' line, easing onto
  centre-line ends; where off-centre ends disagree, a single blends between them over the whole piece." Add the new
  test to its Check column; `wasm/route.rs` `route_end_targets` to Code. docs/track-and-service.md "On the track's line"
  paragraph: the "Ends on different lines (... ) keep the centre line" sentence becomes the invariant above.
  DECISIONS.md: one entry under the T-4727 one (which it supersedes in part): why a centre-line end no longer holds the
  route on the centre line, and why two disagreeing off-centre ends and a bare node still do.
- **Changelog:** one item, area track, `--fix`: "A track drawn off one track of a double or quad onto single track now
  leaves from that track, with no drift toward the middle first." No in-game strings.

## Readers, from a search (file:line, owner)
| Thing | Readers | Owner |
|---|---|---|
| `route_end_targets` | route.rs:1218 (`route_op_as`, only caller) | wasm/route.rs |
| `end_target_offs` | route.rs:1741, :1743 (`route_end_targets` only); unchanged | wasm/route.rs |
| the shift (`route_shift`) | set route.rs:1220; reset route.rs:1330 (collapse fallback, T-6397), :115, crossings.rs:547; read draw.rs:204 (ghost verts and labels on the track line) | wasm/route.rs `route_op_as` |
| `TrackRec::off`, written from the shift at route.rs:1419-1434 | compile.rs:458, net/spread.rs:224, wasm/crossings.rs:317/:323, tracks.rs:439/:556, save/decode.rs:1774, wasm/draw.rs:595, wasm/links.rs:453/:459, wasm/crossovers.rs:103; none changes (non-zero offsets on singles exist since T-4727) | tracks.rs `TrackRec` |
| `end_eases` (eases the centre-line end) | world/reroute.rs:396 (`end_ops`), world/load.rs:218, save/tests.rs:1929 | ends.rs |
| `route_op` / `route_op_as` callers | route.rs:1076, :1101; beside.rs:148 (shift 0 when beside, unaffected); stations.rs:586 (`free_station`, both ends free, unaffected) | wasm/route.rs |
| Tests on the old rule | offset_tests.rs:108 (changes, above); :151 `t4727_no_join_point_and_a_bare_node` (bare node, stays green); :558 T-6233 and connect_tests.rs:539 T-6186 (both ends off-centre, stay green); offset_tests.rs:1469 `t5400_clicked_track_anchor_invariant` (must stay green) | |

## Deletes
- T-4727's "ends on different lines keep the centre line" for an end meeting centre-line track: the sentence in
  docs/track-and-service.md, the matching words in DECISIONS.md (marked superseded in part), and the assertion
  `off == None` in the renamed test.

## What the player will see
A single drawn from one track of a double or quad to a plain single track, or a double drawn from two tracks of a quad
to a plain double, now leaves along the track it was drawn from. The small sideways step it needs moves to the far end,
where it eases onto the plain track over 80 m (40 m for a double), the same size of step as before. Track drawn
between two tracks that both sit off the middle keeps its current shape (one smooth line between them, from T-6233),
and so does track ending at a point with no track. Track already laid does not move, and the ghost shows the new
shape. No new text. Routes with clicked corners whose lead-in would be squeezed keep today's shape until T-6397.

## Edit time
Unchanged: one comparison per end on numbers already worked out.

## Derived state
None. The shift is stored once (`TrackRec::off`) as today; only which value is stored changes.

## Tests
- **First run, about 10 minutes, on master's code:** write the rewritten test (below) before touching route.rs and run
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6396` to show it fails on the `off` assertion. If it
  passes on master, stop and report: the cause is not `route_end_targets`.
- **`t6396_a_branch_with_ends_on_different_lines_leaves_its_track`** (offset_tests.rs, the t4727 test's own fixture:
  double 0..1000, a single shifted onto its north track at (1200, 2), a plain single at (2000, 100) to 3000, joined
  from the shifted single's loose end):
  - the new piece stores `off` 200 (it was None on master);
  - its drawn offset at every 5 m stays at 2.0 m (1 mm) from its a end to 80 m before its b end, and `stored_ends`
    gives [2.0, 0.0] (that assertion is master's and holds unchanged);
  - the existing single stays at [2.0, 2.0] (R3, master's assertion).
- **Same test, quad case** (fixture shape of T-6233/T-6186, her shape: quad 0..1500 from free ends, a plain single
  2100..4000, `set_route_join` on the quad's outer track as offset_tests.rs:569 does): the single stores `off` 600 and
  its offset is 6.0 m to 80 m before the single's end. If the join does not reach the quad's outer track, report it.
- **Double off a quad** is not tested: it needs a two-track pick (conns_tests.rs:1484's set-up) and the rule is the
  same line of code; say so in the report.
- **Stop rule:** after the change, any failing existing test other than the renamed one: stop at the first, report
  test, expected and got, and which is right (CLAUDE.md). The comparison with master is the first run.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix` (runs checks/track-rules.mjs on the R6 wording)
- Budget row "Trip figures, sim", without `--full`: no saved track moves, so the orchestrator's NYC figure diff at
  landing should come out identical. No WASM build, no game run, no benchmark.

## Production files
- trainworld/sim/src/track/wasm/route.rs#route_end_targets#route_op_as
- trainworld/sim/src/track/wasm/offset_tests.rs#t4727_ends_on_different_lines_keep_the_centre_line
- trainworld/docs/track-rules.md (R6), trainworld/docs/track-and-service.md ("On the track's line"), trainworld/DECISIONS.md

## Overlap with open trees
- **t6395** (notes/T-6395-plan.md): draw.rs `branch_end`, ends.rs `opened_spreads`, net/spread.rs, track-rules R59,
  track-and-service.md near :680. No shared function; different rows and paragraphs. A branch off a station's pushed
  track still reads unpushed offsets here, so its throat change is independent.
- **t6285** (track-rules D6, wasm/mend.rs, net/paths.rs), **t6392** (net/validate.rs, track-rules R18), **t6333**
  (crossover retry), **t6398** (load batching, notes/T-6336-batch-plan.md): no shared file but track-rules.md (other
  rows). Rebase only.
- **T-6397** (not running): same function family; land T-6396 first.

## Estimate and builder
- Similar: T-6233 (Astra, 7.5 min, +10/-2 lines, one rule and its test), T-6145 (Astra, 14.8 min). This one is about
  6 production lines, one rewritten test with two cases, three doc edits, one changelog item, plus the 10-minute
  first run: **25-35 min. Builder: Astra.** Well inside one run; no split.

VERDICT: simplest
edit time ok
derived state: none
visible: a single (or a double off a quad) drawn onto plain track leaves along its own track; the step moves to the far end
gaps: squeezed lead-ins with clicked corners keep the old shape until T-6397; two disagreeing off-centre ends keep T-6233's blend
