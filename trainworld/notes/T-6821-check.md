1.
VERDICT: simplest
Laying the carried stroke at the wider count and easing its own extra tracks at the open-ground end through `LaidEnds.moves` -> `end_eases` ([ends.rs:360-379](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L360-L379)) and a shared `fan_pairs` pulled from `bundle_widen` ([conns.rs:1154-1214](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1154-L1214)) removes the Y machinery (`y_length`, `lay_y`, `lay_runs`, R105) without moving placed rails or adding an un-drawn piece. Width is read on demand from stored offsets (`end_places`), never stored.

2. edit time ok
`end_places` inspects one node's single piece; no whole-world scan is added. Carried previews skip `lay_runs` / `y_length` sketch-and-split trials ([draw.rs:582-615](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L582-L615), [draw.rs:949-980](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L949-L980)), doing less work than master.

3. derived state: none
The far-end merge is stored once as `TrackEase` records on the new piece (`end_eases`); an end's width is read from those stored offsets when a stroke starts or ends there.

4. visible: as asked
Matches Anita's 12-17 model (whole stroke laid and priced at the wider count, extra tracks meeting at the far end over 80 m, continuing at the narrower count, no separate Y piece). Unasked ideas (middle-two merge, price tag wording, multi-piece loose ends) stay out in Section 3 ([T-6821-plan.md:61-66](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6821-plan.md#L61-L66)).

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit is removed or widened (the stop rule forbids widening `MEET_M`).

5. gaps: three fixes needed before build:
- **`marked(op)` drops `LaidEnds.moves` (missing file in Sections 4, 5, 8):** [reroute.rs:533-552](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L533-L552) copies `ends`, `tracks`, `joints`, `runs`, and `added` from `Op::Laid(l)` but omits `l.moves` (previously `moves` was only populated directly in [ops.rs:288](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L288)). Pushing `Op::Laid(LaidEnds { moves: narrow_moves(...), .. })` from `route_op_as` will be silently dropped unless `marked` adds `laid.moves.extend(&l.moves)`.
- **Widening off a narrowed end (`end_places.len() < k < n`) in `carry_on` / `bundle_ends`:** e.g. drawing a double (`k = 2`) off a quad (`n = 4`) that narrowed to a single (`width = 1`), or 3 off a quad narrowed to 2. `tracks = max(k, width) = k`, so `n > k` still holds and `carry_on` ([draw.rs:935-947](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L935-L947)) returns `n` slots in `width < k` places, whereas `bundle_ends` ("slots at one place share one drawn track", [T-6821-plan.md:84-86](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6821-plan.md#L84-L86)) assumes `places.len() == k`. Fix: in `bundle_ends`'s carrying branch, map `0..k` onto `0..places.len()` with `fan_pairs` (which is 1-to-1 when `places.len() == k` and fans cleanly when `places.len() < k`), and add a test case for double off a quad-narrowed-to-single.
- **R66 rewording drops rules that no longer live in R57:** [T-6821-plan.md:38-39](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6821-plan.md#L38-L39) drops `"else the middle"` and `"across pieces"` from R66 saying they are R57's, but T-6483 already folded R57 and R69 into R66 and deleted R57 ([ARCHIVE.md:6](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L6); [track-rules.md:81](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L81)). Keep `"else the middle"` and `"across pieces"` (or equivalent) in R66 so the rules table stays complete under Track 8.
- All other readers (`carry_on`, `y_length`, `lay_y`, `lay_runs`, `part_route`, `bundle_widen`, `route_tracks`, `route_laid_ways`), the done command, pricing (no post-edit step; preview and laid both price the wider piece), and setup-only test list check out; no off-by-default setting is added.

6.
- goal T5: true after this plan (T-6483's close check in [ARCHIVE.md:6](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L6) left T-6821 as the only task holding T5, and no other open task in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md) carries `{goal:T5}`).
- goals: none further away — once Gap 3 above is fixed so R66 keeps the folded R57 clauses (Track 8 completeness). Track 1/2 keep placed rails fixed; Track 3 removes the 2 m direct-link gap; Track 4 adds no unlisted refusal; Track 8 drops R105 (-1 row).

CHECK: PASS WITH FIXES
