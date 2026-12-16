# T-6610 diagnosis

1. **Premise assumed:** A blueprint track added beside a built single-track island station can sit with its copied +6 m push until Construct, and Construct's followed-station solve can then move that blueprint track from +6 m to 0 m without tripping I3.
2. **Observation (instrumented run of `track::wasm::across::spread_tests::t6610_construct_keeps_the_built_single`):**
   - Steps 1–6 pass cleanly (`place`, first `construct_all`, 3→2, 2→1 `keep_one(2)` leaving built `key 2` at base +6 m + push +6 m = 12 m, and blueprint `add_track(-1)` adding planned `key 0` at base +2 m with copied push +6 m → drawn at `(2000.0, 8.0)`).
   - **The Construct edit (`paid` / second `construct_all`)** moves `key 0` (the added track, NOT the kept track `key 2`):
     - `STEP 7: paid (construct_all 2)`
     - `spread_delta enter added=Some([(0, 0)]) before_pushes=[Push { piece: 0, key: 2, ..., d: 6.0, ... }, Push { piece: 0, key: 0, ..., d: 6.0, ... }] lanes=[(0, 2, 6.0, false), (0, 0, 2.0, false)] init_shift=[3.0, -3.0]`
     - `spread_delta ok pinned=[6.0, 0.0] old=Some([3.0, -3.0])`
     - `apply_spread_updates sn=2 laid=false followed=true surviving=false added=Some([(0, 0)]) ... res=Ok([Push { piece: 0, key: 2, ..., d: 6.0, ... }])`
     - `invariant break: [Break { inv: "I3", line: 4294967295, node: 0, detail: "piece 0 track 0 rail moved 400.0 cm by station 2 at (2000.0, 8.0)" }]`
   - Code path: `plan_spread_edits` marks `(0, 0)` in `added`; `anchor_follow_ops` relays the platform onto `key 0`; `apply_spread_updates` calls `compute_station_spread` → `spread_groups` → `spread_delta`, which pins `key 2` at +6.0 m and sets `key 0` to 0.0 m (dropping its copied +6.0 m push).
   - `EditProbe::rails_kept` (`invariants.rs:594-680`) captures every live track before Construct (including planned `key 0` at `y = 8.0`), sees station 2 is not an edited station, and reports `rail_gap` = 400.0 cm (distance from `(2000.0, 8.0)` to nearest rail `key 2` at `y = 12.0`, while `key 0` itself moved 600 cm to `y = 2.0`).
3. **Cause:** **In the plan** (the exact conflict anticipated by the plan's stop rule on line 115: *"an I3 on the added track at Construct (I3 and the goal disagree)"*). The build matches the plan and the test fixture is a valid player sequence; `key 2` stayed put at +6 m, but delaying `key 0`'s spread until Construct moves an already-placed blueprint rail on Construct.
4. **Next run & `spread.rs`:**
   - Revise the plan so a blueprint track added beside a built single-track station is already laid at its final spread (0 m) at `add_track` time (or explicitly decide how Construct/I3 handles planned-track pushes; laying it at its final spread at `add_track` also avoids moving the drawn blueprint at Construct and aligns quote with charge).
   - Keep the `spread.rs` changes to `SpreadAsk::default()` (`added: None`) and `station_track_shift` (`spread_delta(..., None)`): both are required for compilation once `SpreadAsk` gains `added` and `spread_delta` takes `added` (and `station_track_shift` passing `None` is explicitly in plan item 4).

NEXT: plan change: resolve the Construct/I3 conflict where blueprint `add_track` copies +6 m onto the new track and Construct's followed-station solve moves that blueprint rail 6 m to 0 m.
