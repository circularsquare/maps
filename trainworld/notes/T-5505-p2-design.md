# T-5505 Part 2: Rust-side `lower_over_cap()` design (read-only)

Inputs read: `notes/T-5505.md`, `artifacts/trainworld/claude-reviews/firstmap-regression-r2.md`, `app/src/game/capLoad.ts`,
`sim/src/track/wasm/schedule.rs`, `sim/src/track/capacity.rs`, plus what they lead to (`capacity/limits.rs`,
`wasm/service.rs` `line_held`, `wasm/edits.rs` `run_off_history`, `world/history.rs` `services_settle`/`services_time`,
`world/settle.rs`, `world/load.rs` `retime`, `wasm/snapshot.rs` `lines_info`, `app/src/game/types.ts` `trainCap`).
No code was changed, no cargo or game runs, and nothing was benchmarked. Every timing below is from `notes/T-5505.md`.

## 1. What sequential lowering is (the reference semantics)

`lowerOverCap` (`capLoad.ts:29-44`), run once in `restart` (`workers/clockMain.ts:733`) while the undo stack is empty:

```
li = lines_info()                                 // read ONCE: trips li[i+10..12] and counts li[i+13..15] are S0's
for each line i in lines_info order:
  skip if line_period_count > 3 or line_auto is set (a headway line)
  skip if every count <= 1                        // line_held is not read
  d = line_held(id)                               // read FRESH, in S_{k} = the state after every earlier lowering
  s[lev] = d[36+lev] > 0 ? d[36+lev] : d[21+5*lev]   // capped headway, else the line's limit
  to[lev] = s > 0 ? min(n, trainCap(halves, tripS0[lev], s)) : n
  if to != trains: set_train_counts_unrecorded(id, to)   // = run_off_history(Op::TrainCounts, true): a full commit -> S_{k+1}
```

**Invariant (exact sequential):** line `i`'s target is `min(n_i, cap_i(held_i(S_{k(i)}), trip_i(S0)))`, where `S_{k(i)}` is
the fully committed state after every lowering of a line before `i` in `lines_info` order. The final model state is the
one those `k` commits produce, bit for bit.

## 2. Why exact sequential semantics needs one full commit per lowered line

The only thing that couples line `j` to the lowerings before it is `held_j`. `held_j` is a pure function of the
committed state, but that state can only be produced by the commit itself:

1. `line_held` (`wasm/service.rs:500-540`) reads `cap.line_limits(net)` and `cap.line_limits_lone(net, false)`. Each
   resource's figure for `j` is `tph_j + (1 - load) / a_j`, with `load = sum of every co-user's tph * occ`
   (`capacity.rs:248-269`). So it moves whenever any co-user's rate moves (`limits.rs:5-9`, `limits.rs:149-163`).
2. Rates (`net.line_tph`) come only from `settle_counts`' probe and fill loop (`settle.rs:796-985`), run over the edit's
   sharing closure (`history.rs:1209`, `settle.rs:246-269`). A headway line's counts follow `line_limits` in
   `auto_counts`/`trim_auto` (`settle.rs:507-564`). This is how hand-set A → headway C → hand-set D carries an effect
   across lines that share no resource (R2 Finding A). Flat and diamond crossings (`ResKind::Crossing`, with
   `Capacity::caps` exempting a yielding tram, `capacity.rs:153-155`) are ordinary limiting resources on that path.
3. `retime` runs on every commit (`history.rs:1296` → `load.rs:156-175`). Its `own_ends` → `settle_unpaced` is
   **unscoped** and moves headway-line counts when the trains' own timetables (gap pass) move a round trip. That couples
   lines that share only stops, not even a capacity resource. So no resource-based independence test (shared resources
   or the sharing closure) is sound.
4. The settle depends on the path it took: every `settle_counts` rewrites the global `settle_kept` (`settle.rs:977-982`)
   and the cycle keeps (`settle.rs:964-975`), and pacing state carries over (`pace_in`, `settle.rs:230-236`).
   Committing lowerings k and k+1 together therefore does not give the same state as committing them in turn, even
   where the targets agree.

Hence, under the exact invariant:
- The number of commits equals the number of lines lowered: 39 on Tokyo `t3939-standin-13zones-converted.save`.
- The last commit is needed for the final state. Each earlier one is needed because a later candidate's `line_held`
  reads its result.
- No "incremental capacity recompute" can stand in for a commit. Recomputing `line_limits` is already incremental and
  cheap (the 121 `line_held` reads took 34 ms in total). What costs time is producing the `line_tph`/`occ` it reads,
  which is the settle plus retime (~110–127 ms per commit, 4.1–5.0 s in total).
- Moving the loop into Rust leaves all 39 commits in place. It saves only the JS↔WASM boundary: 39 small calls, 39
  `line_held` `Vec<f64>` copies, and one `lines_info` copy. That is likely tens of ms out of ~5–6 s (estimated, not
  measured).

Side observation: sequential lowering is **not a fixed point** either. A later lowering can tighten an earlier lowered
line's cap by the same A→C→D path in reverse order. The next load then lowers that line again. That is the
reload-stability defect R2 attributed to batching, and the current code has it too. The lowered counts are saved
(`saves.dirty ||= saves.loadLowered`, `clockMain.ts:734`), so a real save pays this cost on its first load only, apart
from such leftovers. The perf bench pays it on every run because it reloads the same unlowered save.

## 3. Design A: exact Rust `lower_over_cap` (meets the brief's invariant; small gain)

WASM signature (in `sim/src/track/wasm/schedule.rs`, in the `#[wasm_bindgen] impl TrackApi` block next to
`set_train_counts_unrecorded`):

```rust
/// T-3165, T-5505: every hand-set count over its cap lowered, off the undo history, as `set_train_counts_unrecorded`
/// one line at a time in `lines_info` order: each line's limits are read after the lowerings before it (a lowering
/// moves other lines' limits through shared track and the headway lines between them), its round trips and counts as
/// the load left them. `most`: the panel's highest count (`MAX_TYPED_VEHICLES`). True if any was lowered.
pub fn lower_over_cap(&mut self, most: u32) -> bool {
    let info = self.lines_info();
    let mut lowered = false;
    for row in info.chunks_exact(LINE_INFO_STRIDE) {
        let id = row[0] as u32;
        // T-3542: four or five rows keep their counts; a headway line is capped by the settle (`auto_counts`)
        if self.line_period_count(id) > 3 || self.line_auto(id).len() == ROWS { continue; }
        let trains: [u32; ROWS] = std::array::from_fn(|lev| row[13 + lev] as u32);
        if trains.iter().all(|&n| n <= 1) { continue; }
        let held = self.line_held(id);
        let halves = self.line_loop(id) != 0 && !self.line_one_way(id);
        let to: [u32; ROWS] = std::array::from_fn(|lev| {
            // T-3526: the headway the count is capped by, else the line's limit
            let s = if held[12 * ROWS + lev] > 0.0 { held[12 * ROWS + lev] } else { held[7 * ROWS + 5 * lev] };
            if s > 0.0 { trains[lev].min(train_cap(halves, row[10 + lev], s, most)) } else { trains[lev] }
        });
        if to != trains && self.set_train_counts_unrecorded(id, to[0], to[1], to[2]) == 0 { lowered = true; }
    }
    lowered
}
```

and one free function, `train_cap(halves, trip_s, limit_s, most) -> u32`, holding `trainCap`'s rule
(`types.ts:420-425`): `k = 2 if halves else 1`; `most` if `!(trip_s > 0)`; else
`room = floor(trip_s / limit_s + 0.01)`, `min(most, max(k, room - room % k) + k)`. An infinite `limit_s` gives `room = 0`,
the same as JS.

- Size: ~25 lines of Rust plus ~8 for `train_cap`, with no branch the JS lacks. `LINE_INFO_STRIDE` (22, per
  `snapshot.rs:268-270`) needs a Rust constant if one is not already there; the app's copy is `workers/infoRows.ts`.
- Exactness: it runs the same reads and the same `train_counts(id, to, false)` commits in the same order on the same
  model, with trips and counts from the one `lines_info` read as in JS. So it is equal to the bit by construction.
  `line_loop`/`line_one_way` are read fresh as in JS; a count edit does not change them.
- **One copy per rule:** `trainCap` stays in TS for the inspector (`ui/inspector/schedule.tsx:167,221`). Design A
  would make a second copy of the rule in Rust. That is acceptable only if TS `trainCap` delegates to the WASM export,
  which needs the main thread to reach the track WASM (unverified). Otherwise it is a duplicated rule.
- App changes: `capLoad.ts` reduces to `loweredCounts` (if the inspector or tests still use it) or is deleted.
  `clockMain.ts:733` becomes `cs.api!.lower_over_cap(MAX_TYPED_VEHICLES)`. `capLoad.test.ts`'s `lowerOverCap` cases
  move to Rust.
- Tests: a Rust test in `sim/src/track/wasm/` builds three fixtures: (a) two hand-set lines over cap that share a
  section, (b) the R2 chain (hand A —R1— headway C —R2— hand D, with A and D sharing nothing), and (c) a flat
  `ResKind::Crossing` between two hand-set lines. For each, it asserts that `lower_over_cap` leaves `lines_info`, every
  `line_held` and `line_row_trains` identical to a reference loop in the test (`line_held` +
  `set_train_counts_unrecorded` per line, the JS algorithm).
- **Verdict:** correct but not worth landing for speed. It cannot remove the 39 commits (section 2), and it adds a
  second copy of `trainCap`.

## 4. Design B: Rust fixed point (removes the 6 s; changes the invariant; needs Anita's decision)

**Invariant (fixed point):** after loading, in the final committed state, no eligible hand-set line has a count above
its cap at that state's limits. Counts are only ever lowered, never raised, and the result is stable on reload: the
next load lowers nothing. This is what T-3165 promises the player, and it is stronger than the current sequential
lowering, which section 2 shows is not reload-stable.

```rust
pub fn lower_over_cap(&mut self, most: u32) -> bool {
    let mut lowered = false;
    for _ in 0..CAP_PASSES {                       // e.g. 8; counts only fall, so it ends anyway
        let info = self.lines_info();
        let ops: Vec<Op> = info.chunks_exact(LINE_INFO_STRIDE).filter_map(|row| self.cap_op(row, most)).collect();
        if ops.is_empty() || self.run_off_history(Op::Batch(ops), true) != 0 { break; }
        lowered = true;
    }
    lowered
}
```

`cap_op` is design A's loop body returning `Some(Op::TrainCounts { id, trains: Some(to), tph: d.tph })`, or
`Op::AutoTrains` as `train_counts` builds it (`schedule.rs:56`). It has no `high_rows` wrap, because lines with more
than three rows are skipped. Size: ~45 lines plus `train_cap`, with no special cases. Crossings and transitive headway
coupling are handled because each pass reads `line_held` at a fully committed state and repeats until nothing is over.
Nothing inspects resources, so the gap that R2 Finding A found in the old resource-disjoint batching cannot recur.

- Cost: one commit per pass that lowers something, plus a final pass of reads only. That is likely 2–3 commits on
  Tokyo (~0.3 s against 4.1–5.0 s, estimated, not measured).
- Differs from sequential: a line whose cap an earlier line's lowering would have raised (they share track directly) is
  lowered to its S0 cap, one or more trains lower than sequential gives. A later pass never raises it back. Where
  coupling goes through headway lines, it lowers further than sequential, which is what makes the result stable on
  reload.
- One batch is one undo unit (R2 Finding C). The undo stack is empty at `restart`, so this does not come up.
- Tests: the same three fixtures. Each asserts that every eligible line is at or below its cap after the call, that a
  second `lower_over_cap` returns false, that no count rose, and the pass count. NYC and Tokyo: compare the counts
  against design A and report the lines that differ and by how much.

## 5. Recommendation and what to change outside this tree

- **Ask Anita:** "Load cap lowering: keep it exactly one line at a time (Tokyo's first load stays ~5–6 s slower), or
  lower all over-cap lines together and repeat until none is over (~0.3 s, and stable on reload, but a line next to
  another lowered line may end one train lower than now)?" I recommend B.
- If exactness is kept, design A is not worth its rule duplication. A real saving would then have to come from the cost
  of the generic commit itself: settle versus `retime`/gap pass inside the ~110 ms. Measure it with the `settle_rounds`
  counter and a timer around `services_settle` and `services_time`. Any such change benefits every edit and is a
  separate task.
- `notes/T-5433.md:45` says `lowerOverCap` skips derived share lines (`line_share_of`) and lowers them with
  `line_totals`. The current `capLoad.ts` does neither, so the note and the code disagree. Check before implementing
  either design.
- TASKS.md (main tree): T-5505 Part 2 should say "blocked on Anita: exact (no speed-up possible beyond boundary) vs
  fixed-point (design B), see notes/T-5505-p2-design.md".
