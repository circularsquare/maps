# T-7453: the last drawn gaps (line 15, Helsinki)

**Settled (orchestrator, 12-23).** Neon's diagnosis below was made by reading; treat it as a lead.
- **First the print of point 4**, as a throwaway: does each of the two places really have two doubles sharing one rail, 4.00 m between middles, ends facing each other? If not, stop and report.
- **Then the rule:** two stroke ends join when their middles are no further apart than half of each one's own width, plus 0.1 m. It replaces the fixed 3.6 m everywhere, `table.rs` line 158 included; no second limit beside it.
- **Joints lost by the tighter rule:** count the joints on Warsaw, Helsinki and New York before and after. Every joint that goes away is named with its lines and distance. If one that is a real join goes, stop and report.
- **The check in drawnJoins.ts** measures between the rails that meet, as point 3 says. It may not get looser anywhere else: a real gap must still show in a test.
- **`places_tests.rs` is T-7509's until it lands:** keep any lasting Rust test for after the rebase.
- **Done when:** both saves (artifacts/trainworld/scratch/t7514/helsinki.save, warsaw.save) zoom from 12 to 18.5 with no drawn gap banner, one game run each, and settled overlaps don't rise.
- Everything stays behind `?places=1`.

## Production files

- `trainworld/sim/src/track/places/near.rs`
- `trainworld/sim/src/track/places/table.rs`
- `trainworld/app/src/map/drawnJoins.ts`
- `trainworld/app/src/map/drawnJoins.test.ts`

## Diagnosis (Neon, by reading)

1. **Where 4.00 m comes from:** `TRACK_PITCH_M = 4.0` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L56)), the spacing between neighbouring parallel tracks. On Helsinki line 15 ([T-7514.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7514.md#L17-L19)), four tracks lie side by side (offsets −6, −2, +2, +6 m): piece 467 is a `LINE_PAIR` on the inner two (−2, +2 → mid 0 m) and piece 480 is a `LINE_PAIR` on one inner and one outer (+2, +6 → mid +4 m), emitted by `sample_mid` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L70-L86)). Their stroke midpoints are 4.00 m apart, exceeding `JOINT_M = 0.5 * PAIR_COVER_M + 0.1 = 3.6` m ([mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/mod.rs#L32)), so `find_joints` ([near.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/near.rs#L239)) skips them. From reading alone, one rail (+2 m) runs straight across 467 ↔ 480; how the second rail transitions (−2 ↔ +6) and which two row pairs fire cannot be told without printing the save.

2. **Drawing fault, not real track jumping — on both sides:** `i5Breaks` ([railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L346-L347)) and `parted rails` ([drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L138-L143)) check routed rails within `I5_JOIN_M = 0.5` m and did not fire. Two faults produce the banner:
   - **Zoomed out (`closed > 0`, z12–16.5):** because `find_joints` leaves 467 and 480 unjoined, their collapsed single-stroke midpoints have a real 4.00 m step on screen whenever they aren't at the same bundle slot.
   - **Zoomed in (`closed = 0`, z17.2 in `PLACE_KEYS`):** `places` is multiplied by `closed = 0` ([drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L89)), so no Rust change affects it; on screen the shared +2 m rails touch (0 px gap), but `joinGapPx` ([drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L113)) subtracts `0.5 * |ea.spread - eb.spread|` (= 0 for two equal doubles), reporting a false ~15 px gap.

3. **Simplest general fix (~25 lines, two files; the threshold `max(1, 0.25 * min width)` is NOT wrong):**
   - **Sim ([near.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/near.rs#L205-L256), ~15 lines):** store each stroke end's rail half-gap `half_m: [f64; 2]` from `0.5 * pt_col_lane * TRACK_PITCH_M` (swapped when `canonicalize_dir` flips the stroke), widen `max_d` to `PAIR_COVER_M + 0.1`, and join iff `gap_m <= p.half_m + q.half_m + 0.1`. This one rule replaces fixed `JOINT_M` for every case: single–single (≤ 0.1 m), double–single (≤ 2.1–3.6 m), and shared-rail double–double (≤ 4.1 m), while still rejecting separate parallel tracks (singles 4 m, double+single 6 m, doubles 8 m). `ease_onto_doubles` ([near.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/near.rs#L313-L371)) then eases the second double onto the first's middle (note: at `share = 0`, `lift_px` at [table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/table.rs#L351) caps the lift at `0.5 * lone_px`, which still covers 4 m up to the fold).
   - **Check ([drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L61-L116), ~10 lines):** have `drawnEnd` expose `railSide` (`-1 | 0 | 1`, already computed at line 78 for `laneVal > 0`), and in `joinGapPx` shift each end along `axis` by `railSide * 0.5 * spread` when `railSide` is set (keeping the `0.5 * |ea.spread - eb.spread|` fallback for synthetic tests without `railSide`).
   - **What else changes:** any shared-rail double–double join in any city now joins cleanly zoomed out and stops false-failing at `closed = 0`; existing single–single and double–single joints tighten from 3.6 m to `half_a + half_b + 0.1` m (a double can no longer accidentally join an unrelated single 3.5 m away unless it is actually a 7 m double).

4. **One print to settle what reading could not** (add as `#[ignore]` in `places_tests.rs`, run with `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test -- --ignored t7453_print_helsinki_l15 --nocapture`):
```rust
#[test] #[ignore] fn t7453_print_helsinki_l15() {
    let api = load_on_map_plane(&format!("{}/../../../artifacts/trainworld/scratch/t7514/helsinki.save", env!("CARGO_MANIFEST_DIR")));
    let buf = api.line_polylines();
    let (n, pts) = (buf[0] as usize, 1 + buf[0] as usize * LINE_STRIDE);
    let col = |i, c| buf[1 + i * LINE_STRIDE + c];
    let pt = |i, k| &buf[pts + (col(i, 15) as usize + k) * LINE_PT_STRIDE..];
    let strokes: Vec<usize> = (0..n).filter(|&i| col(i, 0) as u32 == 15 && col(i, 8) as u32 & LINE_STROKE != 0).collect();
    let routed: Vec<usize> = (0..n).filter(|&i| col(i, 0) as u32 == 15 && col(i, 8) as u32 & LINE_STROKE == 0).collect();
    for w in routed.windows(2) {
        let (p, q) = (w[0], w[1]);
        if col(p, 1) != col(q, 1) || col(p, 13) != col(q, 13) { continue; }
        let (pp, qp) = (col(p, 3) as u32, col(q, 3) as u32);
        if ![pp, qp].contains(&467) && ![pp, qp].contains(&480) { continue; }
        let (pe, qe) = (pt(p, col(p, 16) as usize - 1), pt(q, 0));
        let rg = (pe[0] - qe[0]).hypot(pe[1] - qe[1]) / merc_k(pe[1]);
        let (sp, sq) = (strokes.get(col(p, 14) as usize).copied(), strokes.get(col(q, 14) as usize).copied());
        println!("run={} br={} {pp}(k={})->{qp}(k={}) rail_gap={rg:.2}m strokes={sp:?}->{sq:?}", col(p, 1), col(p, 13), col(p, 4), col(q, 4));
    }
}
```

5. **Warsaw Central, lines 2 and 3:** **Yes, T-7513 fixed it.** [T-7513.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7513.md#L17-L22) shows Warsaw settled overlaps at zooms 14–15.4 dropped from 1 to 0, and [T-7513.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7513.md#L58-L62) explains the fix (`strays` in `bundle.rs` now absorbs a short tied end when the track it is tied to is in the same bundle).

6. **Files and overlap:**
   - **No overlap** with `order.rs#carry_one` (T-7509) or any T-7433 app file ([T-7461-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7461-plan.md#L65), [L117-L130](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7461-plan.md#L117-L130) explicitly leaves `drawnJoins.ts` untouched).
   - **Overlaps `places_tests.rs`** with T-7509 (building): add the Rust test after rebasing on T-7509.

**Files (Neon):** [near.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/near.rs) (`Tracks::from_polylines`, `find_joints`), [drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts) (`drawnEnd`, `joinGapPx`). Tests: `places_tests.rs`, `drawnJoins.test.ts`.
**Minutes for a builder:** ~45–60 min (one Rust + TS edit, WASM build, Helsinki + Warsaw game check).
**Unsure of:** whether the two 467/480 stroke ends have `cos <= JOINT_COS (-0.7)` and whether `table.rs:158` (`<= 2.0 * JOINT_M`) or `lift_px` at `share = 0` mid-fold hits any residual > 1 px gap at intermediate zooms (settled by the print + Helsinki check).
