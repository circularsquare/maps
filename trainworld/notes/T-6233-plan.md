# T-6233 plan: a single between two tracks runs straight

Written against master d4a102976, read only; nothing here was run. Paths are under `trainworld/sim/src/track/`.
Her calls: ack a-2026-12-11-60 ("i think not easing makes sense") and a-2026-12-11-84 ("can file task to make it run
straight for later"). Rule row: R6 in docs/track-rules.md ("A new track tapers between its two ends, else shifts
sideways, else is refused"), which today's single does not do.

## What happens now
- A single's own offset is 0. Each end that meets a track off its piece's centre line gets a ramp record (ends.rs
  `end_eases`, stored at lay time, R4) whose lengths come from `taper_lens(1, d, len)` (lateral.rs): 80 m (`EASE_M`)
  at each eased end, Smooth, unless the two end deltas have opposite signs, which gives one S over the whole piece.
- So a single from a double's left track (+2 m) to a quad's outer left track (+6 m), or any two same-side ends the route's
  sideways shift doesn't absorb (wasm/route.rs `route_end_targets`: ends that disagree, a quad, Add beside, tram leads),
  swings back to the middle of its piece 80 m in and out again 80 m before the far end. Her shape in T-6186
  (connect_tests.rs:561-562, "D0 (+2) -> Q0 (+6)") is this case.
- `taper_lens` is the one owner of how a single eases; its other readers are drawn.rs `end_ramp` (E16, a single
  linked by hand onto one track of a wider piece, drawn live) and wasm/crossings.rs `drawn_added_track` (T-6186's
  remainder ramp).

## Simplest model and invariant
- **Invariant: a single track's laid profile runs from its offset at one end to its offset at the other over the whole
  piece, in one record; an end at the centre line (offset 0) keeps today's 80 m ease.**
- Two parts, both in the one place each rule lives:
  1. `taper_lens`: for one track with both ends eased, the ramps run the whole piece (today only when the signs differ).
     With Smooth ramps over the whole piece a record's two weights sum to 1 at every point (lateral.rs `ease_value`),
     so the rail is a smooth blend from one end offset to the other: equal offsets give a straight line beside the
     centre, unequal ones one gentle S, never back to 0 in between.
  2. `end_eases` on a 1-track piece: when the key is in `owed` (an edit laid either end, even with a zero delta), the key's whole-piece records (those holding both
     ends) fold into the new one (their values at both ends added to `d`, the old records dropped), so a single whose
     ends were laid in two edits still ends with one record that meets rule 1. Windowed records (a piece cut at a
     joint) are left as they are.
- **Why nothing simpler:** part 1 alone is right only for a single laid in one stroke; the next edit at one end zeroes
  that end of the record and adds a one-ended 80 m ramp, which swings back to the middle again (ends.rs: the
  `kept.d[w] = 0` loop). Shifting the whole route (route.rs) can't cover ends that disagree. A new flag on records
  ("laid straight") would be a second rule beside `taper_lens`.

## Precedence (docs/track-rules.md: player act > existing rails staying put > cheapest automatic choice > looks)
- Stored singles laid before keep their records: their ramp lengths are stored, so nothing moves until the player
  edits one of their ends (player act; the fold then redraws that single from end to end).
- Two places read `taper_lens` live and so redraw at once: E16 singles linked by hand at both ends (drawn.rs
  `end_ramp`), and old saves below `PUSHFREE_LEVEL`, whose ends `ends_push_free` stores once at load (world/load.rs:173)
  from the drawn frame. I decided these follow the one rule rather than keep a second copy of the old one: the rail
  moves sideways by at most the difference between its two end offsets, its nodes and length stay, crossings are found
  on centre lines (T-6186 plan), so no capacity or trip figure moves.

## Changes
- **lateral.rs `taper_lens`:** the `full` test for one track becomes "both ends eased", whatever the signs. Doc comment
  updated (one sentence).
- **ends.rs `end_eases`:** in the per-key loop, when the piece has one track, fold every record of that key holding both
  `0` and `len` into `d` before `taper_lens`, as above (this replaces the per-end `kept.d[w] = 0` loop for singles).
  Then the existing `recs != eases()` test stores the piece only if something changed. Multi-track pieces are unchanged.
- **docs/track-rules.md R6:** the row adds "a single runs from one end's offset to the other's over the whole piece";
  test column adds `wasm/offset_tests.rs` `t6233_single_between_tracks_runs_straight`.

## Readers, from a search
- `taper_lens`: drawn.rs:24 (`end_ramp`), ends.rs:246 (`end_eases`), wasm/crossings.rs:496 (`drawn_added_track`);
  tests wasm/offset_tests.rs:567, :575; wasm/spread_tests.rs:3406, :3501, :3578-3579, :3586 (one-ended or 2-track:
  unchanged). Owner: lateral.rs.
- `end_eases`: world/reroute.rs:396 (`end_ops`, every edit's ends and the ghost in `EndFrame::Drawn`), world/load.rs:173
  (`ends_push_free`), save/tests.rs:1868 (asserts empty after storing: still holds, a folded record is stored).
- `Shape::of(1)` stays Smooth (lateral.rs:46-48).
- The app draws rails from the sim (`draw_params` sends only `EASE_M` and `TAPER_M`, trackStrokes.ts:383-387); no
  copy of the rule there.

## Deletes
- The opposite-sign special case in `taper_lens` (it becomes part of the plain rule).

## What the player will see
A single track drawn from one track to another that sits off the middle (a double's left track to a quad's outer left
track, say) now runs on one smooth line between them. Today it bends back to the middle of its stretch about 80 m in
and bends out again 80 m before the far end, so two such singles can sit on top of each other in the middle. Singles
already laid keep their shape until the player changes one of their ends. Two kinds redraw at once on loading: a single
joined by hand onto one track of a double at both ends, and old saves whose track ends are stored for the first time.
A single that ends on the middle of a track (offset 0) still eases over 80 m. No new text, no changelog wording to
review; one changelog item (track, "A single track between two other tracks runs straight between them").

## Edit time
Unchanged: the fold reads the records of one piece already in hand.

## Derived state
None. The fold keeps one stored record per single where there were two.

## Tests
- **New, wasm/offset_tests.rs `t6233_single_between_tracks_runs_straight`**, fixture copied from connect_tests.rs:561-575
  (double 0..1500, quad 2100..4000):
  - D0 (+2) -> Q0 (+6): at every 5 m the single's drawn offset (`track_pos_at` against its centre line) stays between
    +2 and +6 and never decreases; one ease record on the piece.
  - D0 (+2) -> Q1 (+2): offset +2 along the whole piece (within 1 mm), whether the route shifted or not.
  - Fold: on the D0 -> Q0 piece, set the two records a single laid before this change has (one-ended 80 m at each
    end, as spread_tests.rs:3586 sets records by hand), then store `end_ops` for the quad end alone (`LaidEnds` of that
    end); the piece ends with one record and the first assertion holds.
- `t5171_draw_params_and_golden_vectors` case 1 (one-ended 80 m) and case 2 (S) unchanged; add one vector for a
  same-sign pair ([2, 6] over 400 m: 4 at s = 200).
- `t6186_ramped_singles_and_third_track_never_pinch` must stay green unchanged: its kept single's records are copied
  under the new key (crossings.rs), so both rails get the same whole-piece blend. If it fails, stop and report the
  case and gap; don't change the test.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  (I3/I5 on real saves after E16 redraws)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (no route or capacity moves). One screenshot of the D0 -> Q0 shape in the
  tree's own Vite is optional; the test is the proof.

## Production files
- trainworld/sim/src/track/lateral.rs#taper_lens
- trainworld/sim/src/track/ends.rs#end_eases
- trainworld/sim/src/track/wasm/offset_tests.rs#t6233_single_between_tracks_runs_straight#t5171_draw_params_and_golden_vectors
- trainworld/docs/track-rules.md (R6 row)

`--files "trainworld/sim/src/track/lateral.rs#taper_lens,trainworld/sim/src/track/ends.rs#end_eases,trainworld/sim/src/track/wasm/offset_tests.rs#t6233_single_between_tracks_runs_straight#t5171_draw_params_and_golden_vectors,trainworld/docs/track-rules.md,trainworld/notes/T-6233.md"`

Overlap: none with t6252 (net/cycle.rs, net/propose.rs) or t6261 (app corridors.ts), nor with T-6209's plan.

## Estimate and builder
- Similar: T-6145 (Astra, one ramp scale rule across a few fns, 15 min of build) and T-6186's ramp change (design2,
  one record rule in crossings.rs). About 20 lines of production change and one test.
- **35-45 min. Builder: Astra** (track rework).

VERDICT: simplest
edit time ok
derived state: none
visible: new singles between off-centre tracks run on one line between them; hand-linked singles and first-time stored ends on old saves redraw at once
gaps: E16 and old-save redraws are my call under one rule (decided, reversible; tell her); a single ending on a track's centre keeps the 80 m ease
