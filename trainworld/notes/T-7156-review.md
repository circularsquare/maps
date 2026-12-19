I found one real regression at junctions where a track splits, plus one plan-level gap. The other four areas you asked about check out.

## Findings, most severe first

**1. Step at a junction where a double's track splits (important, needs a small fix, no plan change).**
`end_meets_multi` (`drawn.rs:300-305`) fades the double's pull to 0 if *any* track its rail links to belongs to a 3+ track piece.
- `linked_ends` (`conns.rs:1330-1338`) returns every track linked across the switch, so a Y counts too: one leg into a 4-track station throat, the other onto a single or another double.
- A line on the non-4-track leg has its row on the double fade to 0 at the joint. The next piece doesn't: a single picks this double in `end_double` (`drawn.rs:221-236`) and sends the double's middle, and a following double sends its own middle.
- Result: a step of half the gap (2 m on a plain double, 5 m on a 10 m one) for rows that are not pair strokes. L1 had those ends matching, so this is new.
- Fix: fade only when the linked list is non-empty and every linked end is 3+ (`all`, not `any`). A mixed switch then keeps L1's behaviour. The plan's "what the rail across sends" has no single answer when several rails are across, so this is not a plan change.
- Low: the empty-links fallback at `:302` repeats the earlier T-7147 review's finding 3 (it fades toward any 3+ piece at the node).

**2. PLAN CHANGE (low): pairing is still decided for the whole stretch between stops.**
- `pair_fits` (`polylines.rs:594-605`, called at `:832`) needs the gap under 7 m at every point of the stretch. One island station unpairs the whole stretch, including kilometres of plain 4 m double before its spread starts.
- The renamed test writes this in: `polylines_tests.rs:597-604` asserts every row on the 2500-5500 piece is unpaired, the plain part included.
- Line view: no visible change, because with the floor two rows draw the same outline as a pair stroke.
- Traffic view: the pale band changes. A single row has lane 0, so its band is only one line wide (`rendererShaders.ts:327-329`); once the spread is wider than a line, a gap opens down the middle.
- Crossovers stop folding into a pair there (`polylines.rs:814-823`).
- This contradicts approved E19 ("close enough for one stroke to cover both … drawn as one stroke") and the plan's "4 m doubles are unchanged".
- Two ways out:
  - Cut rows where the gap crosses `PAIR_COVER_M`, as extra breaks in `cut_rows`. That adds a step to the plan.
  - Accept it and say in E19 that pairing is decided per stretch between stops. That rewords her approved rule.
- On the edge for simplicity: the plan's own deferred idea (drop pair strokes entirely) makes this disappear. I'd take the second option for this landing and fold the rest into that refactor task.

**3. Nit (simplicity): the fade decision is written twice.**
- `has_end_fade` (`drawn.rs:309-315`, used for the 30 m sample points) and the guards in `end_deltas` (`:370`, `:380`) encode the same choice.
- They agree today. I checked every branch, including a crossover whose host spans come back empty and a double with no partner track.
- If they drift, a fade is drawn without its sample point at 30 m, so the bend becomes a straight segment.
- Fix: build `end_deltas` from `has_end_fade(end)`.
- It is also recomputed on every `line_chainages` call (`sample_into`, `mid_chainages` twice, `frame_chainages` per `pair_fits` candidate). For crossover singles each call runs `host_run`, which projects and walks up to 16 pieces (`compile.rs:794-897`). This stays per row inside `line_polylines_by`, so it is not a new pass.

**4. Low, better than before: inside a station box a row may not reach its own rail.**
- The pull limit uses the uncapped line width (`rendererShaders.ts:476` passes cap 0), but the drawn line is capped (`:306`, `:339`).
- At an island station, where doubles are widest, a row is pulled up to half the full width but drawn narrower. It misses its rail by half the difference, so R38's "still covering its own track" doesn't hold inside the box.
- Before this change the row was pulled all the way to the middle, so this is an improvement, not a regression.

**Test gaps (low):**
- `t7156_double_fades_to_zero_at_multi_track_joint` doesn't call `check_i5`.
- Nothing covers a wide double (more than 7 m apart, not paired, the Mestre shape) at a 3+ track joint.
- Nothing covers the changed short-single case: a single under 30 m meeting a double at one end now fades to 0 at its far end (`drawn.rs:400-406`). It used to send m×(1 − len/30). This fixes the earlier review's finding 4; say so in the report.

## The five things you asked about

1. **`PAIR_COVER_M` has one copy.** PASS.
   - Defined at `params.rs:59`; read at `polylines.rs:602`, `snapshot.rs:268` and the Rust tests.
   - In the app only `strokeWidth.test.ts:718-720` reads index 5. `setDrawParams` (`trackStrokes.ts:425-429`) ignores it. No 7 or 1.75 in TS or GLSL.
   - The 1.75 comes from `lineGrowth`'s 4/7. The test's floor check (`strokeWidth.test.ts:739-745`) fails if the two drift.
2. **One end-fade rule.** PASS apart from finding 1.
   - Readers: `line_chainages` (`drawn.rs:115-131`), and through it `sample_into` (`polylines.rs:44`), `mid_chainages` (`:64-65`) and `frame_chainages` (`:586-589`). The fade itself is only read in `sample_into` (`:48`, `:55`).
   - `shared_mid_at` is gone, with no code references left.
   - The maths holds in every case:
     - Single under 30 m with doubles at both ends: goes straight from one end's value to the other.
     - Single under 30 m with a double at one end: goes to 0 at the far end.
     - Double meeting a 3+ track piece: exactly 0 at the joint, since the correction uses the same point and direction that `sample_into` uses at the end (`drawn.rs:381-383` against `polylines.rs:50-55`).
     - Short double between two 3+ track pieces: 0 at both ends.
   - Mestre node 10185: the 10 m double fades to 0, matching the 4-track piece's 0. The 30 m sample points match what is drawn.
3. **The `g - W` floor.** PASS.
   - CPU and GLSL are the same formula (`strokeWidth.ts:155`, `:160`). The "parting" check (`:133`) is exactly "spread > 0".
   - Rows on one track (lane 0) get max(0, −W) = 0, so never negative.
   - For pairs up to 1.75 track spacings, the floor never binds: the margin works out to W·(1 − (49/12)·x·(1 − x)), which is ≥ 0 for x = G/W ≥ 4/7. So 4 m to 7 m pair strokes look as before.
   - No other copy of the formula (searched for `* growth`).
4. **Renamed test.** PASS.
   - The old fixture was one 8 km piece, so it had no plain double to test "still pairs". Three chained doubles with the island on the middle one fits the plan.
   - Changed expectations: rows on the spread piece are unpaired and send half the gap (over 4.5 m seen); plain pieces pair; `check_i5` is kept.
   - The dropped window checks were about a pair stroke that no longer exists there. Nothing was loosened.
5. **Edit path.** PASS: only per-row drawing work, inside `line_polylines_by`.

Code: FAIL (finding 1, small fix)
Tests: PASS
Rules and docs: PASS (E19/R38 wording as approved; finding 2 is the exception)

VERDICT: PLAN CHANGE (low): pairing is decided per stretch between stops, so an island unpairs its whole stretch; reword E19 or cut rows at 7 m. Otherwise PASS once `end_meets_multi` fades only when every linked end is 3+.

**For you** (for the orchestrator to pass on to Anita)

Questions
- E19 says a stretch close enough for one stroke is drawn as one. In code, an island station unpairs the whole stretch between stops, including its plain 4 m part. Line view is unchanged; in Traffic view the pale band splits down the middle. Reword E19 to "per stretch between stops", or add cutting at 7 m to the plan? I'd reword now and leave the rest to the "drop pair strokes" refactor.

Test
- Traffic view, zoomed in, on a line through an island station on a double: check whether the pale band missing between the two tracks, all the way to the next stop, looks wrong.
