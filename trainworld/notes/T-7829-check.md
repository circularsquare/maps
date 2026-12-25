## T-7829 ([T-7829-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7829-plan.md))

1. **Simpler model**: simpler exists — `Network::connector(n, &p, &at, true)` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L399-L444)) is already the single source of truth that `build_node_tracks` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L805-L826)) uses to decide whether two track ends are joined across node `n` (ways aside). Writing a new `ends_joined` with a `TrackEnd::pos` fallback duplicates join logic and gets it wrong (see gaps).
   - rule: A track end joined to one across a non-station node shows the converging or diverging badge when no train move uses it, either way; exceptions: none.
   - VERDICT: FAIL - redo simpler: use `Network::connector(n, &p, &at, true)` as the single join test for `node_unusable` / `end_unusable`, `joined_ahead` and `wasm/lines.rs` instead of writing a new `ends_joined` with a `TrackEnd::pos` fallback.
2. **Edit time**: edit time ok (keep `self.one_sided(n)` as the cheap early-out in `node_unusable`, and build `connector` once per node rather than inside `end_unusable`'s inner loop).
3. **Derived state**: derived state: none.
4. **Visible**: visible: as asked.
5. **Limits**: limits: ok (proposed R58 is 24 words, within the 30-word limit; no fixed speed/memory numbers; no refusal removed).
6. **Gaps**: gaps:
   - **`TrackEnd::pos` cannot tell rails that meet, and real badges would vanish**: `TrackEnd::pos` is a per-side stacked coordinate ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L751-L781), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L68-L88)), not a cross-node position, and default `Auto` joins (`off_track` / `pair_window`) do not compare `pos` for equality. A one-way single (`pos = 0`) against a double (`pos = -2, +2`) or a branch shifted by `END_GAP_M` never has equal `pos`. Worse, on mixed nodes where `conns_at(n)` is non-empty for other pieces while an unlinked `Auto` single has `id == 0`, checking `conns_at(n)` alone drops its join — this directly breaks `t3164_one_way_pieces_no_train_can_use` ([lanes_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lanes_tests.rs#L180-L190)). `Network::connector(n, &p, &at, true)` handles stored pairs, `Join::Loose`, `Join::Link`, empty `conns_at(n)`, mixed nodes, and blueprint hosts identically to `compile_node`.
   - **Misstated `wasm/lines.rs` role**: the `node_unusable(u) != 0` block in `track_steps` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1328-L1341)) is called only by `hop_way` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1404)) with `with_ways = false` to distinguish `OneWayReach` from `LinePath` when a hop is already unreachable. A line's actual path never steps across it and cannot lose its path from changing it. (Still worth switching from `one_way_single || ends_paired` to `connector` so unjoined tracks report `LinePath`, not `OneWayReach`.)
   - **R58 test count**: R58 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L75) already names 5 tests; adding a new standalone test breaks the 5-test rule. Extend `t6081_opposite_ways_join_shows_unusable_badge` ([lane_preview_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lane_preview_tests.rs#L490-L540)) or `t3164_one_way_pieces_no_train_can_use` instead.
   - **Test / caller citations**: there is no `T-6085` test in `trainworld/sim`; [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1260) asserts `badged.len() == 3` and should be checked; `one_sided` has other callers ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1218), [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L518), tests) so it stays.
7. **Goals**: goals: none further away (once `Network::connector` is used instead of `TrackEnd::pos`).

CHECK: FAIL

---

## T-7830 ([T-7830-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7830-plan.md))

1. **Simpler model**:
VERDICT: simplest
   - rule: Planned platforms and planned tracks in the station panel's Platforms picture are drawn in the map's blueprint blue (light blue fill with blue outline/rails), while built ones keep their grey/direction colours; exceptions: dashed boxes stay (grey for a free place, blue for a built platform edge being removed at Construct) — keep, otherwise the player loses the distinction between an empty slot and a scheduled removal.
2. **Edit time**: edit time ok (UI render only).
3. **Derived state**: derived state: none.
4. **Visible**: visible: as asked (unifying solid `.held` edges with planned platforms matches her ask; she judges the screenshot).
5. **Limits**: limits: ok.
6. **Gaps**: gaps:
   - **Per-group `built`, not `StationInput.built`**: [PlatformPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PlatformPicture.tsx#L253-L254) draws multiple groups (`p.groups`) for joined/twin stations — including the plan's own screenshot case ("a planned complex beside a built one"). Checking `s.built` colours every group the same; check each group's station (`stationsByNum(w).get(g.station)?.built ?? s.built` or `w.nodes.get(g.station)?.stationBuilt ?? s.built`) and look up `edgeOf(w, r.piece)` per row for `trackBuilt`.
   - **Colour contrast & island borders**:
     - Light mode: `.pp-use path` ([style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L419)) draws boarding/disembarking chevrons in `var(--bg)` (`#fbf7f0`), which is nearly invisible on `#a9cdf3`. Use the blue edge/rail colour on planned/held solid platforms.
     - Dark mode: `#8db6ee` edges/rails/arrows against `#a9cdf3` fill have almost no contrast (both are bright pastel blue). Either keep the map's `#2f62b3` rails + `#a9cdf3` fill in both themes (as [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L242-L243) does) or use a darker blue fill in dark mode under `#8db6ee` edges/rails.
     - Islands (`.isl-a` / `.isl-b`, [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L442-L443)): drop the inner border (`border-bottom: 0` on `.isl-a`, `border-top: 0` on `.isl-b`) so planned island platforms don't get a double seam.
   - **Doc file path**: the plan cites `docs/ui-panels.md`, but the platform picture is documented in [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L983-L1018).
7. **Goals**: goals: none further away.

CHECK: PASS WITH FIXES
