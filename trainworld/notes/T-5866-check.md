VERDICT: simplest
edit time ok
derived state: none
visible: tapping a station's other platform where run 0 now stands in removes the stop instead of moving it (tell-after), saved lines of this shape gain the outward stop on reload, and until T-5685 the add-stop hover can draw run 0 on the listed platform while the click routes via the stand-in.
gaps: none (every reader of `stop_nodes_for(`, `match_run(`, `match_stops(`, `autofill`, `partner_back`, and `back_own` is accounted for; all six done-command gates are runnable by Neon per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L146-L160); fixtures `rig()`, `quad()`+Span3, and `kerbside_complex` are named; and the [service/build.rs:75](file:///C:/Users/anita/projects/maps/.tw-trees/t5675/trainworld/sim/src/track/service/build.rs#L75) slice bug in `.tw-trees/t5675` is flagged under "For T-5675").

All six earlier findings are resolved in the revised plan:
- `partner_back` ([perdir.rs:860](file:///C:/Users/anita/projects/maps/.tw-trees/t5675/trainworld/sim/src/track/perdir.rs#L860)) now compares `own` against run 0's nodes reversed and reads run 0's nodes in `platform_misses`.
- `run_nodes(.., 1)` order ([runs.rs:631-639](file:///C:/Users/anita/projects/maps/.tw-trees/t5675/trainworld/sim/src/track/runs.rs#L631-L639)) is reversed for `partner_back`, `part_back` (slicing whole-line `fwd`/`bwd` at `a..=b`), and `keep_backs`; note `.tw-trees/t5675`'s [perdir.rs:916-977](file:///C:/Users/anita/projects/maps/.tw-trees/t5675/trainworld/sim/src/track/perdir.rs#L916-L977) currently passes `&self.line_runs[i]` without a no-runs branch yet, so the builder should keep the `way_stops` fallback in `keep_backs` if T-5675 lands without it.
- [wasm/onetrack.rs:255-268](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L255-L268) gates the shortcut on `!net.runs_off_path(&d.runs, [&d.path, &back_path], balloon)` ([invariants.rs:161](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L161)) and falls through to `plan_removal_ops` otherwise.
- All five test `autofill` callers ([runs_tests.rs:585](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L585), [save/tests.rs:2129](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L2129), [wasm/balloon_tests.rs:222,287,363](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/balloon_tests.rs#L222)) are listed with their `PathHint` kinds.
- `open_end` ([wasm/route_search.rs:356-386](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L356-L386)) names outward and backward stops from run nodes so `every_pass` matches `lap`, with balloon and `unturn_at` updated alongside.
- Done-command prefixes and allowlist status match [worker_allowlist.py:146,158-160](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L146-L160).

PASS
