VERDICT: simplest
- One reach (`passing_reach`) and one walk across plain joints (`passing_stretch`) in [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs), with no new files, no stored state, and no post-edit repair. The issues below are specification gaps inside `passing.rs`, not a reason to change the model.

2. edit time ok
- `passing_stretch` walks at most one reach (~80–230 m) per side with O(1) `passing_joint` checks; the fallback search (~7 steps) runs only when `crowded` or `split_plan` fails, and only on the passing button, its hover quote (`passing_quote`), or old-save load (`lay_old_passing`), never on general edits.

3. derived state: none
- No new fields on `Network`, `EdgeData`, `StationData`, or `TrackRec`; windows are computed at the act from stored track and station data.

4. visible: as asked
- Matches Anita's 12-14 rule: uniform parting across plain joints, line rails stay put, branches/crossovers inside the reach refuse with `PassingHere`, and neighbor-platform / cut-slope cases still shorten down to `base` (no new refusals outside her exception).

4b. limits: ok
- Stop rules compare `held-saves.mjs` and `edit_table_tests` against master in the same run (no fixed speed or memory numbers). Dropping `try_run`'s 1.0 m extra clearance keeps T-6554's 0 m close-check rule (`t6554_passing_window_half_m_from_neighbor_platform_accepted`), and changing `t6571_passing_tracks_with_branch_keep_spacing_along_platform` is Anita's 12-14 exception.

5. gaps: four fixes needed before launch
- **`passing_parting` returns `0.0` for island platforms and unfaced stations** ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L32-L44)): lines 35–37 return `0.0` whenever `!strip[0] && !strip[1]` (which is true for every 4 m island platform, including Paulstrasse, and every unfaced station). Because the plan keeps `passing_parting` as-is and uses it to extend the cut past the last joint crossed, island platforms get **no** extension past a joint: with a plain joint 60 m past an island (`reach` ~80 m from spread), the last piece is ~20 m (16.7 m radius, under `TRAM_MIN_RADIUS` 18 m at [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L359) and `MIN_RADIUS` 25 m at [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L9)), repeating T-6571 finding 3 and failing the plan's own island test. Fix: drop the `!strip` early return in `passing_parting` (so 4 m jumps also get their parting length) and specify what `passing_stretch` does if extending past the last joint crosses another joint (keep walking across `passing_joint`, stop at loose end, refuse at branch/crossover).
- **Existing test `t5578_cut_and_laid_parts_meet_at_every_end` will panic** ([offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L2359-L2380)): it places a 60 m station at `s in [40, 50, 60, 80]` m from an eased non-`passing_joint` node `j` (platform end 10–30 m from `j`, inside `passing_run` ~42 m) and calls `b.w.passing_ops(n, false).unwrap()` at line 2380. Under this plan those closer `s` values return `Err(PassingHere)` and panic; the plan's Readers table cited line 2380 but Tests omitted it.
- **Short ring / circle line double-visit** ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L253-L260), [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L285-L292)): if `passing_stretch` reaches the same far piece from both sides on a short ring (T-6570 finding 1), returning two `(e, w)` entries causes `passing_ops` to split `e` twice from stale lengths and `passing_quote` to double-count it. Merge same-piece windows in `passing_stretch`.
- **Node-station fallback when `passing_parting` is fixed** ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L142-L152)): the `None` arm has no fallback search to `base` on `crowded` or `split_plan` failure. Once `passing_parting` returns 80 m for 4 m jumps, node stations would jump from ~42 m to 80 m and could newly refuse near a neighbor station or slope unless they also fall back to `passing_run`.
- Readers, pricing (`passing_quote` reads `passing_windows`), fixtures, and done commands otherwise match master (minor test-reader omissions: `passing_batch` at [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L48), `lay_old_passing` at [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L516), and `crowded`'s `anchor_stretch` at [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L90)).

6. goal T4 still untrue: passing tracks part with one shape after this, but ramps while spread (T-6534), stops across street tram (T-6497), and platforms per track (T-6492) remain; held by T-6534, T-6497, T-6492.
goals: none further away

CHECK: PASS WITH FIXES
