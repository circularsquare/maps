VERDICT: simplest
Departing from [T-6416-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6416-plan.md#L162-L224)'s centre-line `rank_lat` tie test is the right call: it leaves [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L350-L394) untouched (one production file, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L488-L624)), avoids misgrouping her island singles whose centre lines cross while their rails stay apart, and avoids dropping real marks on short/gentle double Ys. Returning `(port, TrackId)` from `linked_target` / `linked_onto` cleanly folds T-3969 (`shared_other`) and T-4727's `onto` offset cancellation into one rule.

2. edit time risk: calling `track_end_offs` and `Rail::pos_at` inside `compile_node` invokes `spread_all()` (whole-world `Scan::SpreadAll`) on trials and rollbacks where `derive_with` dropped the cache
- [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L220-L234) (`new_rail`, called by `track_end_offs` at [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L298-L305)) unconditionally calls `self.spread_all()` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1508-L1513), tracked as `Scan::SpreadAll` in [scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L71-L94)).
- [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L87-L93) drops `spread_index` whenever a node is deleted (`t.nodes.iter().any(|&n| !self.node_ok(n))`, which happens on every `apply_and_derive_trial` rollback in [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L295)) or a spread piece is touched; on master, `derive_with` only calls `spread_all()` via `rail_hits` when a centre-line crossing exists ([derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L483)).
- Fix: since `compile_node` explicitly excludes station pushes, compute unpushed end offsets and sample points using `track_laid_at` ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L255-L260)) + unpushed E16 link (`linked_rail_source` + `track_laid_at`) without calling `spread_all()`.

3. derived state: none
- `TrackEnd::pos` is already derived on every `compile_node`; no new stored or cached state is added, and station pushes are excluded.

4. visible: as asked
- Removes false Y marks and their junction delays where parallel tracks carry on side by side; real junctions keep their marks and delays; no new player text.

4b. limits: ok
- Stop rules and NYC load timing compare against master in the same run; no fixed speed/memory numbers and no removed penalties, rules, or test limits.

5. gaps: two missed readers of `TrackEnd::pos` / `move_at`, a >90° curve projection bug in the drawn-order test, and the `spread_all()` risk above
- **Missed readers** (both follow `TrackEnd::pos` without code changes, just missing from the plan's table): [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L770) (`n.move_at(v, p, q)` for incremental conflict pairs / `flag_nodes`) and [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L614) (`te.pos * pos_sign` for one-sided node end ordering). `linked_onto` / `linked_target` and `piece_width` reader lists match grep.
- **>90° curve bug in the drawn-order test**: projecting drawn rail points at `d = min(len_a, len_b, RANK_D)` onto the *node's* heading normal (`derive_node`'s `lat`) flips sign if parallel tracks turn more than 90° within `d` (e.g. a tram or metro curve with `R < 127 m` at `RANK_D = 200 m`), falsely splitting parallel curved tracks into separate groups. Fix: compare `(x1 - x2, y1 - y2)` against the local leaving heading's left normal at `d` (from `pos_at`'s `th`, oriented away from the node), and return false from "run together" if `edge_pieces(e).is_empty()` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L812-L816)).
- **Done command, tests, fixture, pricing**: `agent_cargo.py test --full` (which also runs `edit_scans_real_nyc`), the ignored Niigata save test, and `gates.mjs --change fix` are complete; fixtures reuse T-6416's real save and unit scene; no pricing/charging paths read `junction_crosses`.

CHECK: PASS WITH FIXES
