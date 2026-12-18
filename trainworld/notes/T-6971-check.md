VERDICT: simplest

Split out of notes/T-6970-check.md, which checked T-6970 and T-6971 together; the full T-6971 section, with its file links, is there under "## T-6971: Express pair follows the Track spacing setting".

- Simplest: deleting `QUAD_SPACING` (stroke.rs) and passing the ground-metre offset into `express_verts` and `express_end` via one `pair_gap` helper shared by `beside_gap`, `route_op_as` and test-only `double_side`.
- edit time ok: one addition (`pair_gap`) per quad route; no scans or skipped caches.
- derived state: none (offset from `self.route_pitch` and `outer_m` on demand).
- visible: as asked (express pair follows `route_pitch`: 10 m at 5 m spacing, unchanged 8 m at 4 m; her 12-18 "it should follow the setting!").
- limits: ok.
- gaps: none (every reader of `QUAD_SPACING`, `express_verts`, `express_end`, `beside_gap` verified; fixture `an_old_quad_carries_on_as_two_pairs`; lands cleanly after T-6970).
- goals: none further away.

CHECK: PASS WITH FIXES
