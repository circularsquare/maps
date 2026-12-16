# T-6685 L1 Diagnosis

## 1. Did master movement cause the 3 failures?
No. `t6685` was not rebased onto current `master`:
- `t6685` `HEAD`: `7728b92b59d76d3c21ea81da966886d238ada5f3` (right after `aac8984b3`, T-6674, which was already in `HEAD` before the worker started).
- `master`: `3ef403abdd0287d19ae407300c0443e1ce7a4065`.
- `git log --oneline HEAD..master -- trainworld/sim/` shows two sim landings on `master` not in `t6685`:
  - `d7b2ebfd1` (T-6580 stored linked ends)
  - `c304f14be` (T-5951 turnbacks through junctions)
- Neither T-6580 nor T-5951 is present in `t6685`. In `trainworld/notes/T-6685.md`, the 43-passing run was the pre-rewrite baseline (43 passed, 1 ignored = 44 total). After adding `scene_chain` (+1 -> 44 non-ignored, 1 ignored = 45 total) and rewriting `four_tracks()` and `triple()`, these 3 tests fail purely because of how the new scene setups interact with the player's tools.

## 2. Premise tested
**Premise:** Rewriting `four_tracks()` and `triple()` onto `chain_with_tracks` + player tools (`set_parts_tracks`, `add_line_via`) lays the same network as the old hand-written `Op::Edge` / `Op::Line` records.

**Refuted by two direct observations from temporary prints:**

### A. `trackplat_tests::t4035_anchor_on_three_tracks` & `trackplat_tests::t4035_station_on_home_piece_on_three_tracks`
Both fail at `trainworld/sim/src/track/wasm/trackplat_tests.rs:19` inside `triple()`:
```
assertion `left == right` failed: OneTrackHere { node: 0 }
```
Temporary print output in `triple()` (run on `t4035_anchor_on_three_tracks`):
```
PLAT before set_parts_tracks: ns=[0, 1, 2, 3, 4] ps=[1, 2] approaches=[0, 3]
PLAT after set_parts_tracks: r=0 skipped=0 issues=
PLAT edge 0: 0->5 tracks=2
PLAT edge 1: 1->2 tracks=3
PLAT edge 2: 2->3 tracks=3
PLAT edge 3: 3->6 tracks=1
PLAT edge 4: 5->1 tracks=1
PLAT edge 5: 6->4 tracks=2
PLAT station node 0: ports.n=1 end0=0 edge_tracks=2 st=Some((0, 2))
PLAT station node 4: ports.n=1 end0=5 edge_tracks=2 st=Some((0, 2))
```
- **Cause:** `chain_with_tracks(api(), 3, None)` lays 2-track approaches (`0->1`, `3->4`) and places 2-track stations at `w=0` and `e=4` *before* `triple()` calls `a.set_parts_tracks(&approaches, &[], 1)`. Because stations already stand on `0` and `4`, `set_parts_tracks` splits both approaches outside the stations, leaving 2-track stubs (`edge 0: 0->5 tracks=2`, `edge 5: 6->4 tracks=2`) under the end stations. When `triple()` next calls `a.set_station_tracks(0, true)`, `one_fits(0)` (`wasm/onetrack.rs:310-312`) requires `edge_tracks == 1` at a dead-end station (`p.n == 1`) and refuses with `OneTrackHere { node: 0 }`.
- **Why old code passed:** The old `triple()` overwrote `0->1` and `3->4` in place to 1 track via raw `Op::Edge`, so `w` and `e` stood on 1-track ends and `set_station_tracks(n, true)` succeeded.
- **What to change (scene setup only; keep all test assertions unchanged):** Draw the approaches at 1 track *before* placing stations `w` and `e` (e.g., parameterize `chain_routes` / `chain_with_tracks` with approach track count or `[1, 3, 3, 1]` routes so `w` and `e` are placed directly on 1-track ends, removing the `set_parts_tracks` split).

### B. `trackdraw_tests::t4034_the_app_is_told_each_entrys_track`
Fails at `trainworld/sim/src/track/wasm/trackdraw_tests.rs:52`:
```
assertion `left == right` failed: L2
  left: ([0, 0], [1, 3])
 right: ([0, 0], [3, 3])
```
Temporary print output in `t4034_the_app_is_told_each_entrys_track`:
```
DRAW edge 1: 1->9 tracks=4 recs=[(0, 3, Some(0), [Auto, Link]), (1, 3, Some(1), [Auto, Link]), (2, 1, Some(3), [Auto, Link]), (3, 2, Some(2), [Auto, Link])]
DRAW edge 2: 2->5 tracks=4 recs=[(0, 3, Some(0), [Auto, Link]), (1, 3, Some(1), [Auto, Link]), (2, 1, Some(3), [Auto, Link]), (3, 2, Some(2), [Auto, Link])]
DRAW edge 6: 5->6 tracks=1 recs=[(0, 3, None, [Link, Link])]
DRAW edge 9: 8->7 tracks=1 recs=[(0, 3, None, [Link, Link])]
DRAW edge 12: 10->9 tracks=1 recs=[(0, 3, None, [Link, Link])]
DRAW quads=[1, 2] order0=[2, 1, 0, 3] order1=[2, 1, 0, 3]
DRAW L2 fp=[(0, 1, 0), (1, 2, 0), (10, 2, 0), (11, 2, 0), (2, 2, 0), (4, 2, 0), (5, 2, 0), (3, 1, 0), (7, 1, 0), (8, 1, 0)] fwd=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0] bp=[(8, 1, 1), (9, 0, 0), (3, 0, 1), (5, 1, 1), (4, 1, 1), (2, 1, 1), (11, 1, 1), (12, 0, 0), (1, 3, 1), (0, 1, 1)] back=[0, 0, 1, 1, 1, 1, 1, 0, 3, 0] vias=[Via { piece: 1, key: 2, s: 1000.0, hop: (0, 4), hop_idx: 0, run: 0 }]
```
- **Cause:** `four_tracks()` uses `api_rich()` (with `auto_crossovers` on) and places `add_line_via(l, xm, k, 0.5)` on `xm` only. With auto-crossovers on, laying the lines + vias inserts three auto-crossovers (`edge 6` splitting `my`, `edge 9` splitting `y->e`, `edge 12` splitting `xm`). On `L2`'s return (`E -> W`), the router leaves `E` on `(8, 1, 1)`, crosses via `edge 9` to `y->e` key 0, runs across `my` (`5, 4, 2`) and `xm`'s east stub (`11`) on two-way **key 1** (`order` index `1`), and only crosses via `edge 12` onto **key 3** (`order` index `3`) on `xm`'s west stub (`edge 1`) to satisfy the return partner of the single via on `xm`. So `on(&back, &back_path)` on `quads = [1, 2]` sees `[1, 3]` (`my` key 1, `xm` key 3) instead of `[3, 3]`.
- **Why old code passed:** The old `four_tracks()` wrote `d.path` and `d.back.path` directly on `[xm, my]` without laying any crossovers, leaving `xm` and `my` unsplit and `L2`'s return on key 3 across both pieces.
- **What to change (scene setup only; keep all test assertions unchanged):** Turn auto-crossovers off in `four_tracks()` (use `api_no_auto()` or call `auto_off(&mut a)` before laying lines). Because both approaches are two-way on both tracks (`[both, both]`), no line needs a crossover to turn back or reach its track: `L2` reverses on `y->e` key 1 and returns directly via the 4x2 fan on `my` key 3 -> `xm` key 3, with `xm` and `my` unsplit.
