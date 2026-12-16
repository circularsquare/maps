# T-6580 Diagnosis 2 & Code-Written Review

## 1. Failure in `t6518_held_saves_keep_station_pushes`

### Premise assumed by the failed run
Converting linked single ends to stored `TrackEase` records changes no station push on an old save, so `api.w.net.stored_spread(n) == saved.stored_spread(n)` should hold after full game load (`load_real_bytes`) on every held save.

### Observation (from temporary prints in `mend_tests.rs` and `saves.rs`, since removed)
Running `track::wasm::mend::mend_tests::t6518_held_saves_keep_station_pushes --ignored --nocapture` on `trainsworld-helsinki-day-105.save` (level 83) produced:

```text
DIAG load after TrackWorld::loaded: edge_ok(593)=true spread(698)=[Push { piece: 615, key: 0, s: [0.0, 88.0001145521962], d: 3.0, l: [0.0, 0.0], v: [20.833333333333332, 20.833333333333332] }, Push { piece: 615, key: 1, s: [4.0, 88.0001145521962], d: -3.0, l: [68.74480696640644, 0.0], v: [20.833333333333332, 20.833333333333332] }, Push { piece: 593, key: 0, s: [315.47810954355566, 399.47822409575184], d: -3.0, l: [68.74480696640644, 0.0], v: [20.833333333333332, 20.833333333333332] }]
DIAG load before mend_old_cycles #1: link_broken=[0, 1, 22, 32] retry=[0, 1, 22, 23, 32, 35] edge_ok(593)=true
DIAG load after mend_old_cycles #1: edge_ok(593)=true spread(698)=[Push { piece: 615, key: 0, s: [0.0, 88.0001145521962], d: 3.0, l: [0.0, 0.0], v: [20.833333333333332, 20.833333333333332] }, Push { piece: 615, key: 1, s: [4.0, 88.0001145521962], d: -3.0, l: [68.74480696640644, 0.0], v: [20.833333333333332, 20.833333333333332] }, Push { piece: 854, key: 0, s: [82.17980712889099, 166.17992168108717], d: -3.0, l: [68.74480696640644, 0.0], v: [20.833333333333332, 20.833333333333332] }, Push { piece: 855, key: 0, s: [24.050209640157462, 108.05032419235364], d: -3.0, l: [68.74480696640644, 0.0], v: [20.833333333333332, 20.833333333333332] }]
DIAG helsinki: world.spread(698) = [Push { piece: 615, key: 0, ... }, Push { piece: 615, key: 1, ... }, Push { piece: 593, key: 0, s: [315.47810954355566, 399.47822409575184], d: -3.0, l: [68.74480696640644, 0.0], ... }]
DIAG helsinki: saved[593] a=692 b=722 len=311.47810954355566 tracks=3 eases=[TrackEase { key: 0, d: [-60000, 0], pos: [0, 3114781], len: [400000, 0], win: [-2147483648, 2147483647], shape: Linear }]
DIAG helsinki: net[854] a=973 b=974 len=58.12959748852776 tracks=3 eases=[]
DIAG helsinki: net[855] a=974 b=722 len=20.050209638739556 tracks=3 eases=[]
DIAG helsinki: NEW edge 854 a=973 b=974 len=58.13 tracks=3
DIAG helsinki: NEW edge 855 a=974 b=722 len=20.05 tracks=3
DIAG helsinki: NEW edge 856 a=974 b=973 len=58.13 tracks=1
```

### Cause & arithmetic verification
1. **`store_linked_ends()` and `TrackWorld::loaded` do not split piece 593 or alter station 698's pushes.** Right after `TrackWorld::loaded` (and in `world.net` from `load_fill`), `stored_spread(698)` has the exact 3 saved pushes including piece 593.
2. **`mend_old_cycles` #1 (`saves.rs:226`) lays turnback crossover `856` (`974 -> 973`, 1-track, `58.13 m`) onto piece `593` (`692 -> 722`, 3-track, `311.4781 m`), splitting `593` into three pieces:**
   - shortened `593` (`692 -> 973`): `len = 311.47810954 - 58.12959749 - 20.05020964 = 233.29830242 m`
   - `854` (`973 -> 974`): `len = 58.12959749 m`
   - `855` (`974 -> 722`): `len = 20.05020964 m`
3. **The push's place, magnitude, ramp length, and speed are completely unchanged across the split:**
   - Original push on `593`: `s = [315.47810954, 399.47822410]` (`4.0 m` to `88.00011455 m` past node `722`), `d = -3.0`, `l = [68.74480697, 0.0]`, `v = [20.83333333, 20.83333333]`. Its ramp begins at `315.4781 - 68.7448 = 246.7333 m` along original `593`.
   - Shortened `593` ends at `233.2983 m < 246.7333 m`, so the push no longer overlaps `593` and `Op::Split` drops it from `593`.
   - On `854`: `s = [82.17980713, 166.17992168]` = `[315.47810954 - 233.29830241, 399.47822410 - 233.29830241]` (ramp starts at `13.4350 m` on `854` = `246.7333 m` on original `593`), identical `d`, `l`, `v`.
   - On `855`: `s = [24.05020964, 108.05032419]` = `[20.05020964 + 4.0, 20.05020964 + 88.00011455]`, identical `d`, `l`, `v`.

### Verdict on Helsinki push
**Same push split across `854` and `855` by `mend_old_cycles` (no fault in T-6580).**
`t6518_held_saves_keep_station_pushes` (`mend_tests.rs:855-861`) compares raw piece IDs in `api.w.net` (post-repair) against `saved` even though line 863 already acknowledges `// Later line repairs can split pieces.` and only enforces the 1 mm check on `world.net` (`stage == "stored"`). Because `t6518_held_saves_keep_station_pushes` is `#[ignore]`, it was not run when later turnback/mending changes (such as `b3091d09d` / T-6671) landed after T-6518 (`79c3c8072`).

### Suggested test expectation update (orchestrator's call)
In `t6518_held_saves_keep_station_pushes` (`mend_tests.rs:855-861`), assert `world.net.stored_spread(n) == saved.stored_spread(n)` and `world.net.edge_recs[e].eases() == saved.edge_recs[e].eases()` (the `load_fill` / pre-repair world, matching line 863's comment and line 874's `if stage == "stored"`), instead of asserting piece-ID equality on `api.w.net` after `mend_old_cycles` has split pieces.

---

## 2. Code-Written Review Against `notes/T-6580-plan.md`

1. **One owner, live following deleted completely:** **PASS.** `new_rail` and `node_rail` build `Rail` with `ends: [None; 2]` (`Rail::ends` remains only for `moved_to` in `polylines.rs`). `linked_end_offs`, `linked_offsets`, and `derive_with`'s `followers` loop are removed. Old saves/clips write the ramp once into `TrackEase` via `store_linked_ends` (`world/load.rs` `resettle` after `store_missing_ends`, `wasm/copy.rs` `paste` after `derive`) and clear `links_old = false`. Subsequent station edits re-ease via `ends.rs` `stale_ends` -> `end_ops`.
2. **Any reader of the old live offsets left:** **PASS.** Zero remaining references to `linked_end_offs`, `linked_offsets`, `followers`, or `E16` in `trainworld/sim/` or `trainworld/docs/`. `linked_rail_source` is called only by `old_link_targets` (load conversion + T-6580 test) and `wasm/crossings.rs` `drawn_added_track` (which checks `rail_gap_at_join` on stored+pushed rails, not live E16).
3. **Edit time (any whole-world work added per edit):** **PASS.** `meeting_pairs` touches only pieces from `StationEdit::Remove`/`Reassign` and `Op::Spread` batches, deduplicated by `pieces: HashSet<u32>` and `nodes: BTreeMap<u32, _>`. `stale_ends` scans only `met.nodes`. `store_linked_ends` runs once on old load/paste only; removing `followers` from `derive_with` reduces per-edit work.
4. **Anything in the I3 change that hides a real gap:** **PASS (with note).** Deleting `RailPoint::moved` and the E16 forgiveness tightens I3 overall. Widening `moved_nodes` from `edited` to `edited.iter().chain(&neighbours)` matches plan step 6 (forgiving re-eased ramps at nodes moved by a neighbour's closing curve). As in T-6576, `moved_nodes` forgives any `end_ramps` delta at a moved node without checking its magnitude against the push delta (join meeting is checked by I5), and includes any non-zero push delta of a neighbour (a neighbour's illegal flat-span move would still fail I3 directly on the neighbour's piece via `culprit = Some(owner)`).
