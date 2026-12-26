VERDICT: simplest

1. **Simpler model**
   VERDICT: simplest
   - Keeping 6 m preferred, 4 m fallback on `NoRoomToSpread`, and leaving 8 m+ gaps alone needs no save field (`Station::spread` already stores each track's push) and keeps normal double-track islands at 6 m. Keeping `init_legacy_spreads` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1652-L1680)) on the old rule is one-time on-load conversion for pre-`LSS1` saves ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L387)), not a second live model.
   - rule: A platform between two tracks takes 6 m where the tracks can make room, or down to 4 m where room is tight; tracks already 8 m or more apart stay where they are, and a laid platform keeps its width; exceptions:
     - Adding passing tracks beside a platform ([beside.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/beside.rs#L67-L144)) leaves 8 m+ spacing alone and otherwise uses 6 m without a 4 m retry — keep (it lays new track with no fixed place yet).
     - Facing side platforms on separate tracks ([wedge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/wedge.rs#L15-L21)) join as one island from 4 m clear width up without moving tracks — keep (separate-piece joined islands never push tracks).

2. **Edit time**
   edit time ok
   - The 4 m retry runs only when the 6 m solve returns `Err(NoRoomToSpread)`, bounding work to at most 2× one station's local spread solve. No whole-world scan in a loop, no skipped cache, and no whole-save work on edits or previews.

3. **Derived state**
   derived state: none
   - `Station::spread` is already stored; `spread_delta` reads the laid gap from `before.pushes`. `island_stretch` ([wedge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/wedge.rs#L318)) is already derived and only changes its threshold.

4. **Visible changes**
   visible: as asked
   - Matches Anita's 12-25 words in [T-7878.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7878.md#L7) (4 m minimum width applied to all platforms and reducing the 20 m clear); the builder also counts existing 8–9 m facing pairs on both saves in [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L1-L14).

5. **Limits**
   limits: loosened `NoRoomToSpread` refusal has no table row named in `wasm/edit_table_tests.rs` for the newly allowed layout (and `edit_table_tests.rs:251` hardcodes `PLATFORM_STRIP_M` in `overlap()`)
   - No stop rule uses a fixed speed or memory number; no track rule rows are added or rewritten (R3, R8, R16, R59, R85, R91, R104 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L43-L85) stay unchanged).
   - Fix: name a table row in [edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L454-L573) exercising the newly allowed narrow/tight spread layout, and update `overlap()` at [edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L250-L252) so a 4 m platform doesn't trip `TRACK_PITCH_M + PLATFORM_STRIP_M - 0.1`.

6. **Gaps**
   gaps: 5 code/gate fixes needed before launch
   - **`Room::Own` is not legacy-only:** [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L321-L324) also passes `Room::Own` to `compute_station_spread` to test whether a blueprint station moves built tracks. Keeping `Room::Own` at 6 m / no-leave-alone / 20 m clear will falsely hold blueprint faces on 8–9 m built tracks and skip the hold check when 6 m / 20 m fails but 4 m / 5 m succeeds. Give `init_legacy_spreads` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1659)) its own flag/variant instead of reusing `Room::Own`.
   - **Hover preview bypasses `compute_station_spread`:** Plan item 3 claims hover, click, price and check all share `compute_station_spread`. In master, `pick_pushes` ([across.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/across.rs#L148-L154)) calls `spread_of_with_nodes` -> `spread_groups` directly ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1067-L1071)), and `preview_station_pick` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L202)) passes `fast_spread = true` on accepted picks -> `pick_shifts` -> `spread_shifts_with_nodes` ([across.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/across.rs#L160-L164), [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1075-L1098)), which skips room checks and retries and would draw a 6 m ghost (or empty shifts if 6 m fails `hits_outside`) for an accepted 4 m placement. Put the 6 -> 4 retry in `spread_groups`, make `pick_shifts` / `spread_shifts_with_nodes` agree on 4 m placements, and add `wasm/across.rs` to Production files.
   - **`strips_clear` checks centre-to-centre distance, not clear platform width:** In [lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L335-L389), `gap = lateral + off * sign` is rail-centre-to-rail-centre, and master already compares `gap.abs() < PLATFORM_STRIP_M` (6 m centre-to-centre = 2 m clear, not 10 m). Setting `need = PLATFORM_STRIP_MIN_M` (4 m) would allow 0 m clear platform width. Keep `need` at 6 m (or `TRACK_PITCH_M + ...` if intended to match the new 4 m clear width, which would tighten master).
   - **`spread_delta` guard and `beside_delta`:** At [lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L521-L523), `spread_delta` rejects `pinned` if `Self::deficit(&ls.gaps, &ls.faces, g) > d[0] - d[1] + 1e-6`. On the 6 m first try of an edit to a kept 4 m station, checking 6 m `deficit` there will return `false` and widen the kept station to 6 m; line 521 must check against each gap's kept/min need. Also `beside_delta` ([lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L468-L488)) is listed in Production files without explaining how it avoids widening a stored 4 m station when `ls.shift` is solved at 6 m.
   - **Track test budget (`checks/track-rules.mjs`):** Plan lines 64–67 add 4+ new `#[test]` functions in `spread_tests.rs`, while every rule row it cites (R3, R8, R59, R85, R91, plus R16 and R104 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L43-L85)) already has 5/5 tests, and no existing test is named to extend, merge or delete. `unnamedTrackTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L156-L166)) will fail the landing. Name existing `spread_tests.rs` tests to extend (or tests to merge/delete).
   - *(Minor note: `wedge.rs:318` and `wedge.rs:432` both use `<= ... + 1e-6` and must flip to `< ... - 1e-6` for "4 m and over"; `d.mjs` at [d.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/narrow/d.mjs#L1-L8) is outside a worker's own scratch folder so the worker should read its geometry rather than execute it directly under [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L336-L338).)*

## Goals
- No goal id is in `T-7878`'s head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L727-L730).
- goals: none further away

CHECK: PASS WITH FIXES
