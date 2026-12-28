VERDICT: simplest

1. **Simplest model:** Storing `order: Vec<i8>` on `NodeTracks` (for `k >= 3`) behind one owner `Network::moves_cross` replaces six inline crossing products and three helpers (`node_move_places`, `move_at`, `d_move_at`), while leaving `pos` untouched for `net/conns.rs` and straight-on sorting. Dropping `straight`/`PARTED_M` and `far_hits` removes both heuristic layers.
   - `rule: Two moves through a junction cross only if their drawn rails swap sides; exceptions: pieces sharing a start (within 2.01 m) keep the node's pos order unless either piece is under 200 m and two rails starting >= 0.5 m apart cross an odd number of times (keep — without it, short-first-piece branches lose their mark or get false waits where rank compares at unequal distances), and crossings past 200 m on pieces starting apart are not checked (keep — 0 hits on 20,289 pairs, matches master).`

2. **Edit time:** `edit time ok`
   - Bounded to touched nodes with `k >= 3`; ordinary `>= 200 m` branches sharing a start run no `chord_hits`. Held-save counts in [T-8098.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8098/trainworld/notes/T-8098.md#L46) already show load `chord_hits` `32 -> 32` (typical) and `322 -> 410` (big), and `edit-work.mjs` on typical and big is in the plan.

3. **Derived state:** `derived state: NodeTracks::order (Vec<i8>), built alongside pos in build_node_tracks (compile.rs) whenever compile_node runs, and compared in ends_seen/same_end (net/derive.rs) so order-only edits re-derive affected lines; Network::moves_cross is the single crossing owner.`

4. **Visible to player:** `visible: as asked`
   - Removes false waits/marks/flyover offers at wide throats and restores ~8 real short-branch crossings; no new UI or rule wording.

5. **Limits:** `limits: ok`
   - No fixed speed/memory stop rule (`edit-work.mjs` compares against master, >1% reports). R84 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L68) keeps its 22-word wording (<= 30), code column only. No refusal added or loosened.

6. **Gaps:** `gaps: three small implementation details to pin down before coding`
   - **Readers/tests/commands verified:** every caller of `node_move_places`, `move_at`, `d_move_at`, and crossing `.pos` products is in the plan (`capacity.rs:367,493,506,882`, `wasm/kept.rs:937`, `net/stations.rs:1735`, `net/stations/shift.rs:51`, `wasm/conns_tests.rs:128,509`, `wasm/lane_preview_tests.rs:479`); all other `.pos` readers stay. Extends existing R84 tests (`t6416_...`, `t3103_...`); `agent_cargo.py test --full` and `edit-work.mjs` are allowlisted and within budget.
   - **Focus checks & fixes needed:**
     1. **Fallback to `pos` matches master:** Yes, *only* if the fallback uses per-end `sign(nt.ends[g].pos - nt.ends[h].pos)` — **not** piece-level `by_rank` from the first attempt ([compile.rs:888](file:///C:/Users/anita/projects/maps/.tw-trees/t8098/trainworld/sim/src/track/compile.rs#L888)). For exact-2.0 m pairs in the same `pos` group (single between double, no third piece interfering), `pos` puts the single between the double's rails (`+1` / `-1`), whereas `by_rank` would put the whole piece on one side and disagree with master.
     2. **Exactly 2.0 m for crossing order only:** Keep `SAME_START_M = TRACK_PITCH_M / 2.0` (2.0 m) for both `together` (`pos`) **and** the linked-crossover check `if d.abs() < SAME_START_M { 0 }` ([compile.rs:900](file:///C:/Users/anita/projects/maps/.tw-trees/t8098/trainworld/sim/src/track/compile.rs#L900)); apply the `+ 0.01 m` slack only to the Case 1 vs Case 2 split in `order_ends`. Bumping `SAME_START_M` globally would make a crossover at `-2.0 m` return `0` (same track) against a single at `0.0 m`.
     3. **Under-200 m exception:** In Case 2's `< 200 m` rail check, filter out `meet_beyond` and `overlap` (`h.4`) hits just like Case 1 (otherwise two short pieces ending at the same next node count as crossing), and fall back to `pos` if two rail pairs cross an odd number of times to opposite sides.
     4. **First-attempt code to delete in `.tw-trees/t8098`:**
        - [compile.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8098/trainworld/sim/src/track/compile.rs): `PARTED_M` (`:341`), `EndRails::straight` (`:318-321`), the `parted` angle loop (`:971-987`), `far_hits` (`:1002-1025`) and its call (`:988-989`), `EndRails::pieces` and `EndRails::end` (`:288,296,812,817`; replace `pieces.is_empty()` with a `bool` or `rails.is_empty()`), `by_rank` (`:888`), and unused `LEVEL_H`/`cross` imports (`:23-24`).
        - [flyover_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8098/trainworld/sim/src/track/wasm/flyover_tests.rs#L97-L110): delete the `apart` quad-over-quad scene (`:97-109`) and assert `[slow, short]` (`:110`).
        - Also verify [drawn.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8098/trainworld/sim/src/track/drawn.rs) has no leftover probe diff.

## Goals

No goal tags on T-8098 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L516).
`goals: none further away`

CHECK: PASS WITH FIXES
