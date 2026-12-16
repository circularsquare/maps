# T-6564 diagnosis: NYC edit bench regression (landing 9a1)

## Premise
Storing blueprint nodes on the host (`Tracks`' 4th field + `DerivedEdges::bp_hosts` + `PortIx` refactor) adds no work to edits that don't touch a blueprint node.

## Verdict
**The premise holds.** `t6564`'s 9a1 diff adds no whole-save scan, no hot-path allocation, and no measurable Rust slowdown on edits without blueprint nodes. The gap in `cmp6564b.txt` comes from comparing an un-rebased tree (`61d67230f`, 66 commits behind `master`) against `master` (`7e76ded06`) right after `dd055303c` (T-6713) landed, combined with edit-bench run-to-run variance (and `n = 1` on `end line here`).

## 1. Full diff audit (`git diff`, 25 files, +341/-91)
Every production file changed in `t6564` does zero extra work when no blueprint nodes exist:
- `tracks.rs`: `Tracks(Vec<TrackRec>, Vec<TrackEase>, bool, Vec<BlueprintNode>)` adds one empty `Vec` (0 heap allocations on default/clone; +12 B on wasm32). `max_end` chains an empty slice.
- `derived.rs`: `DerivedEdges::bp_hosts: HashMap<u32, u32>` is empty (0 heap allocations on default/clone).
- `net/edit.rs`: `set_edge` loops over `o.tracks.blueprint_nodes()` and `self.edge_recs[i].blueprint_nodes()` (0 iterations when empty). `built_view` adds only a `#[cfg(test)]` assert.
- `compile.rs`, `ends.rs`, `net/conns.rs`, `net/derive.rs`, `net/stations.rs`, `wasm/flyover.rs`, `wasm/lines.rs`: `PortIx(u8)` is 1 byte (identical to `u8`); `port_end` and `compiled_port_side` are direct `node_ports[n]` index reads; `PortIx::real(p)` is a single `u8` compare (`self.0 < p.n`, always `Some` with no virtual ports); `end_nodes` loops over an empty slice.
- `net/corridor.rs`, `world/join.rs`: O(1) `!blueprint_nodes().is_empty()` check.
- `lateral.rs`: `slice_lateral` loops over an empty slice; `Slice::apply` moves an empty `Vec`.
- `world/ops.rs`: `DeleteEdge` checks `bp_hosts.get(&node)` only when `node_ports[node].n == 0` (immediate `None` on empty map).
- `save.rs`, `save/blocks/late.rs`: `write_lpn1` early-returns when `bp_hosts.is_empty()` (save/load path only).
- WASM build profile verified: `trainworld/app/src/wasm/full.json` has `source`, `track`, and `demand` digests written at 01:57 AM by `snap_wasm.py` (`--profile wasm`), so `t6564` was not running a light `agent` build.

## 2. Direct Rust observation on `T-007-real-nyc.save`
Ran `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test track::wasm::scan_tests::edit_scans_real_nyc --nocapture` (which loads `T-007-real-nyc.save` and runs `drop_stop(1, 0)` on the same 49-stop line `edit_bench.mjs` edits, plus stop click and 98 routing searches):
```text
T5813 drop end stop: 0.10 s, [(Complexes, 0), (AnyOneWay, 4), (SpreadAll, 6), (TotalCost, 0), (RouteCycle, 7)]
T5813 stop click after hover: 0.14 s, [(Complexes, 0), (AnyOneWay, 6), (SpreadAll, 6), (TotalCost, 2), (RouteCycle, 7)]
T6283 cold table 1.0634ms (98 searches), stop click 115.7858ms
T5813 stop click: 0.16 s, [(Complexes, 0), (AnyOneWay, 6), (SpreadAll, 6), (TotalCost, 2), (RouteCycle, 58)]
T5813 service build: 0.04 s, [(Complexes, 0), (AnyOneWay, 0), (SpreadAll, 0), (TotalCost, 0), (RouteCycle, 0)]
```
Under `--profile agent` (`opt-level = 1`, assertions on), `drop_stop` takes 0.10 s with zero extra whole-world scans, and 98 routing searches (`table_from` / `port_end`) take 1.06 ms total.

## 3. Actual cause of the `cmp6564b.txt` gap
1. **Un-rebased tree missing `dd055303c` (T-6713) during the bench window:**
   - `t6564` is based on `61d67230f` (66 commits behind `master` `7e76ded06`, missing 7 code commits including `dd055303c`).
   - `dd055303c` ("Station clicks go ahead of the hover check and leftover map work...") landed on `master` at **03:57:10 EST** (`08:57:10 UTC`), changing `clockFollowUp.ts` (`schedulePiece` yields follow-up work while `cs.editsQueued > 0`), `clockQueries.ts` (`loopTiers` skips via `MessageChannel`), and `clock.worker.ts` (stale `previewStation` fast-fails).
   - In `trainworld/notes/edit-ledger.jsonl`: `T-6564b` ran `08:46–08:58 UTC` (`03:46–03:58 EST`, without `dd055303c`), and `master-6564b` ran `08:58–09:10 UTC` (`03:58–04:10 EST`, right after `dd055303c` landed).
2. **High sample variance and reversal from the pre-`dd055303c` run (`cmp6564.txt`):**
   - `t6564`'s `sim_bg.wasm` was untouched between `T-6564` (`02:02 EST`) and `T-6564b` (`03:46 EST`), yet `one way off: built` (an edit on 2 newly-drawn blueprint edges with 0 lines, `edit_bench.mjs:660`) went from **239 ms** (vs master **584 ms**, x0.4) in `cmp6564.txt` to `[581, 562, 576]` (vs master `[270, 333, 194]`) in `cmp6564b.txt`.
   - `group panel: drop an end stop, shows` was **120 vs 337** (x0.4) in `cmp6564.txt`, and `[336, 210, 320]` vs `[122, 317, 95]` (overlapping) in `cmp6564b.txt`.
   - `group panel: end line here, shows` had **`n = 1`** (`[855]` vs `[383]`), not 3 runs.
   - `rebuild: shows` (`[65, 731, 475]` vs `[134, 292, 623]`) and `stop click, removed: shows` (`[175, 100, 487]` vs `[769, 103, 120]`) overlap heavily; `master-6564b` was conversely slower on `double up` (246 vs 125), `station off` (665 vs 91), `groups: name` (630 vs 52), and `groups: look` (280 vs 55).

## Next step
No code change is needed in T-6564 (9a1). Rebase `t6564` onto `master` (picking up `dd055303c` and the other commits since `61d67230f`), rebuild full WASM via `snap_wasm.py`, and re-run the NYC comparison against the same base commit if confirmation is still desired before landing.
