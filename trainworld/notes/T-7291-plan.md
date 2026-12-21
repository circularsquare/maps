# T-7291 plan: the copied NYC, through the record setters

**Call made mid-build, 12-20 18:12 (orchestrator, to t7291):** Good. This change is test-only, so no separate code review now; the close check at landing reviews it. For copy.rs: add a '## Deletes' block to notes/T-7291.md listing trainworld/sim/src/track/net/copy.rs; the landing deletes it from that block. Then run the full Rust suite (agent_cargo.py test --full) and gates.mjs --change delete, and report Fate: done.

**Call made mid-build, 12-20 19:18 (orchestrator, to t7291):** Landing refused at the deletes check. Two fixes, nothing else: (1) you removed mod copy from net.rs but trainworld/sim/src/track/net/copy.rs is still in the tree: delete the file. (2) In notes/T-7291.md the ## Deletes block must use the checker's format, a line 'files: trainworld/sim/src/track/net/copy.rs' (see the top of checks/deletes.mjs). Then run node trainworld/checks/deletes.mjs trainworld/notes/T-7291.md, agent_cargo.py check, gates.mjs --change delete, and report Fate: done.

**Call made mid-build, 12-20 19:19 (orchestrator, answering t7291's question 1):** Done: copy.rs is deleted in your tree (git rm by the orchestrator). Run deletes.mjs, agent_cargo.py check and gates.mjs --change delete, and report. Question: "I updated notes/T-7291.md to use files: trainworld/sim/src/track/net/copy.rs, but I have no delete_file tool and rm/Remove-Item/git rm are not in the worker allowlist (worker_allowlist.py:9), and I must not work around it with a helper script. Can you delete C:/Users/anita/projects/maps/.tw-trees/t7291/trainworld/sim/src/track/net/copy.rs from your side (or allow Remove-Item for that file) so I can run deletes.mjs, agent_cargo.py check, and gates.mjs --change delete?"

Written 12-20 by an Opus planner (read-only) against master ddf91d186. Sim paths are under `trainworld/sim/src/track/`.
Nothing here was run.

**Differs from the T-6558 plan's 3a (notes/edit-speed-guard-plan.md "The fixture"), not from her ask:** that plan had the
copier take the whole `Network` and every id-bearing record apart by name, so a new field fails to compile. This plan drops
that. It taxed every later field: three trees in flight edit net/copy.rs only to keep it compiling (t7192b adds
`line_end_k`, t7286 `old_side_joins`, t7288 drops `edge_thru`), and the copies don't need to be perfect twins (below).

## Judgement
Yes: a much smaller copy does the same. Of T-7239's 1,143 lines, about 750 go and about 115 come back.
- **Not needed:** net/copy.rs (623), whose size is the `Network` destructuring (lines 63-241) and one hand-written line per
  field, padded for lazily grown tables (`copy_sparse`). Also the copies=1 encode-identity check, `block_slices`,
  `diff_blocks` and `check_twins` in save_size_tests.rs (about 115), which only debugged that copier.
- **Still needed:** `enrich_nyc` (util.rs, 195), which lays 20 of each table kind with the player tools, so a scan over any
  of them grows with the copies; the cache under artifacts/trainworld/save-size/; one `#[ignore]` test that the copies are right.

## Simplest model and invariant
- **Copy k is copy 0's records, written again through the network's own setters with every id plus k times copy 0's
  count and every x plus k times the step.** The setters (`set_node`, `set_edge`, `set_conns`, `set_station`,
  `set_station_spread`, `put_line_with_service`, `set_keep`) are how every edit and undo writes a record. They claim ids,
  grow lazy tables, keep `bp_hosts`, and raise `next_end` and `next_bundle` themselves. So the copier names no field it
  doesn't remap.
- **What the 2x and 4x copies must guarantee:**
  - (a) Each copy has its own stations, lines and track: no id in copy k points into another copy. Copies sit side by side
    at the same y, a step of NYC's node x extent plus 20 km apart, so no search reaches across.
  - (b) Copies 1 to k-1 are equal to one another, and each copy has every enriched table kind. Then a scan grows by N from
    one to two copies and by 2N from two to four, whatever copy 0 holds beyond them.
  - (c) Copy 0 keeps its ids at every size, and the copies' rail lines run as copy 0's do. T-6558 picks its branch piece
    by most running lines, then length, then lowest id, so a tie lands on copy 0.
  - The guard's rule (growth from two to four over 1.5 times growth from one to two) cancels anything constant. So
    record state the copies don't carry doesn't blind it: timetable state (phases, splits, paces, offsets, holds, moved
    trains, daily schedules, auto-space, the load table's saved stop picks, ranks) and a station's `legacy` redraw offer.
    The copies start from what the load gives them.
- **Why nothing simpler works:**
  - Paste (`wasm/copy.rs`) makes everything blueprint and goes through the checked edit, which may leave parts out.
  - Splicing the save bytes would remap ids in every block of about 3,600 lines of block code.
  - Copying only NYC's rail and laying `enrich_nyc` again in each copy needs no feature remaps, about 40 lines less. But x4
    would lay it 4 times on saves up to four NYCs big, the slow edits the guard measures. That runs again on every cold
    cache, and any util.rs change makes one: at a landing gate, minutes each time.
- **Track rules:** none touched; 0 rows added, 0 removed. **Goals:** none less true; it serves P1's guard.

## Changes
- **wasm/tests/util.rs**
  - New `append_copy(net, k, step)`. It reads copy 0's id ranges, captured before the first append: node, edge, line,
    station and keep counts, `next_end`, `next_bundle`, and the highest group id plus 1. It writes copy k in this order:
    - nodes, x shifted;
    - pieces: ends, track end ids (0 stays 0), blueprint nodes and their ends, the bundle id (none stays none), PIs and
      `thru` shifted;
    - each node's conns;
    - stations, with `id: Some(StationId(s + k*S))` so a multi-node station stays one, platforms' pieces, berth shifted;
    - each station's stored spread, once per station;
    - lines through `put_line_with_service`, verbatim (R102; `set_line` may refill runs): stops, path, runs (node,
      serves), vias, only, back, group and outer groups, and the bus, ferry and xo_drops points shifted;
    - links and apart pairs; kept stops (links remapped); buildings; the move plan's nodes, edges, anchors and off roots,
      as net/copy.rs:573-590 maps them (read it before deleting).
  - The pattern to copy is `TrackApi::ops_for` in wasm/copy.rs:301-393: the same remaps, but with ids from a fixed
    offset, nothing turned to blueprint, and day, fare and groups kept.
  - `copied_city`: load `enriched_nyc()`, append copies 1 to n-1 in place (no `Network` clone; it has none), then
    `touch_all`, `take_touch`, `derive` (the encoder reads derived spans). Encode with `encode_with_auto`, passing the seed's
    auto crossovers plus each copy's (`e + k*M`), then load and cache as now.
  - `copied_city_hash` drops copy.rs. Delete `copy_rs_path`.
- **wasm/tests/save_size_tests.rs**
  - `counts` returns a list of (name, count) pairs: the 14 now, with running rail lines split from running bus and ferry
    lines.
  - `copied_nyc_loads_at_x1_x2_x4` shows, in one report each: x1 has at least 20 of each enriched kind; x2 and x4 have
    exactly 2 and 4 times x1 of every count; and running rail lines at x2 and x4 are 2 and 4 times x1's, which is (c).
    Imports trimmed.
- **notes/edit-speed-guard-plan.md** "The fixture": the copy goes through the record setters, and copies don't carry
  timetable state. Rewritten in place.
- **Known traps from T-7239** (notes/T-7239.md), each handled by the setters above: lazily grown tables, `bp_hosts`,
  `next_end`, auto crossovers. t7288 removes `EdgeData::thru`: whichever of the two lands second drops the one `thru` shift.

## Deletes
- `net/copy.rs`, whole (623 lines), and its two lines in net.rs (`#[cfg(test)] mod copy;` and
  `pub(crate) use copy::copy_network;`).
- In save_size_tests.rs: the copies=1 identity check, `block_slices`, `diff_blocks`, `check_twins`, and the imports of
  `copy_network`, `path_edge`, `Network` and `save`.
- In util.rs: `copy_rs_path` and copy.rs in the hash.
- Lines: about 750 deleted, about 115 added. The fixture goes from 1,143 lines to about 510, `enrich_nyc`'s 195 the biggest part.
- The stale cached saves (artifacts/trainworld/save-size/nyc-x*-<old hash>.save, 9 files) wait until t6558 has rebased.
  Then the orchestrator deletes all but the current hash's.

## Readers, from a search
| What | Readers (file:line) | Owner |
|---|---|---|
| `copy_network` | net.rs:1728, :1730; save_size_tests.rs:3, :183, :215; util.rs:489. Trees t7192b, t7286, t7288 edit copy.rs (+3, +1, -2 lines); plans T-7192-plan.md:110, :181, T-7286-plan.md:39, :89, T-7288-plan.md:47, :105 | net/copy.rs, deleted |
| `copied_city` | util.rs:480; save_size_tests.rs:189, :218; tree t6558's save_size_tests.rs `mod count` `run` | util.rs |
| `copied_city_path`, `copied_city_hash`, `copy_rs_path` | util.rs:253-272, :482; save_size_tests.rs:219 | util.rs |
| `enriched_nyc` | util.rs:471, :488; save_size_tests.rs:180 | util.rs |
| `at_node`, `ends`, `free`, `live` (t6558 imports) | util.rs, unchanged | util.rs |
| Cached saves `nyc-x{1,2,4}-<hash>.save` | `copied_city`; 3c (T-7240) loads them in Node by this name (edit-speed-guard-plan.md:98-99) | util.rs |
| save_size_tests in `UNKEYED` | checks/track-rules.mjs:151, unchanged | track-rules.mjs |

## T-6558 and the order
- **What its guard relies on** (tree t6558, `save_size_tests.rs` `mod count`):
  - `copied_city(1|2|4)`, same name and signature;
  - copies east of copy 0 at the same y, with its scene 15 km south of every node at x -3000 to 9000;
  - guarantee (c) for its `busy` piece.
  The new copier keeps all three, and the 3a test proves (c).
- **Its list moves:** its checks/reach-known.json (3,083 groups, untracked in the tree) was made on master's x2 and x4.
  The new copies leave timetable state out, so a few growth counts may move.
- **T-7291 lands first.** Then:
  1. `agent-tree.mjs rebase t6558`. The only conflict is save_size_tests.rs's imports beside its `mod count`.
  2. Delete its reach-known.json.
  3. The orchestrator reruns its two commands, `edit-size.mjs --write` then plain: about 15 minutes, cold cache first.
  4. T-6558's report gives the new pair count beside 26,172.
- **Her pending ask** (a-2026-12-20-45, gate or by hand) is unchanged: per-landing cost is the same, and a cold cache
  costs one enrichment, as today.
- **If T-6558 lands first anyway,** T-7291's Done adds steps 2-3 and its landing carries the new list.
- **t7192b, t7286, t7288 rebase onto a deleted copy.rs:** resolve by deleting it. Their copy.rs lines only kept the old
  copier compiling.

## What the player will see
Nothing. Test code only, no player text, no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
Edit time ok: no game path changes. Derived state: none. The copies are derived once from the cached seed and loaded
through the ordinary load.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test save_size -- --ignored --nocapture`: cold cache, so it
  builds x1, x2, x4. Print each save's bytes beside master's cached ones (nyc-x*-274881faae314216.save: 265,107, 531,409,
  1,074,114). x1 should match exactly: it is the enriched seed saved, as master's copies=1 identity check proved.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change tooling`
- **Stop rule:** the 3a test passes. If a count is off after 2 runs, stop and report which count, x1's and the copy's. Don't
  loosen "exactly 2 and 4 times" to "grows".
- **Fixture:** the enriched NYC itself (`enriched_nyc`); the remap pattern is wasm/copy.rs `ops_for`.
- **Budget:** "Trip figures, sim" without `--full`; no figure diff, no benchmarks.

## Production files
- trainworld/sim/src/track/net/copy.rs#* (deleted)
- trainworld/sim/src/track/net.rs#copy_network (the two lines)
- trainworld/sim/src/track/wasm/tests/util.rs#append_copy#copied_city#copied_city_hash#copy_rs_path
- trainworld/sim/src/track/wasm/tests/save_size_tests.rs#counts#copied_nyc_loads_at_x1_x2_x4#check_twins#diff_blocks#block_slices
- trainworld/notes/edit-speed-guard-plan.md
- Read only: net/edit.rs, net/stations.rs, net/conns.rs, net/store.rs, wasm/copy.rs.

## Estimate and builder
- **Similar work:** T-7239 estimated 55 min for 280 lines and took seven runs, most of them on copier field bugs this plan
  removes. T-6556 (307 lines) took 21 min.
- **This one:** about 115 lines added and 750 deleted, plus one cold save_size run (about 5 min): **about 50 min**.
  Over the task's 30 because of the cold run and a new copier.
- **Builder:** Gemini Neon.

VERDICT: simplest
