# T-4442 Design & Implementation Plan: Scoped `retime` / `own_ends` and `settle_counts` (T-4785)

Date: 2026-12-06  
Agent: `t4442-retime-plan` (read-only design plan; zero edits to `sim/`, `app/`, or `checks/`, waiting on `T-5414` to land `sim/`)  
Prerequisite: `76d4f1a54` (`networkLines` cache) + `notes/T-4442-timing-post.md`

## 0. Post-T-5414 Reconciliation (2026-12-06)
Checked against `artifacts/trainworld/gemini/t5414-diff.patch`, `t5414-review.md` and the live `strict-cycle-option-a` tree. Re-grep at launch: that tree is still taking review fixes.
- **No conflict with this plan's edit files.** T-5414 does not touch `world/settle.rs`, `timing.rs`, `gap_pass.rs`, or `world/load.rs:156-175` (`retime`). Its only `load.rs` hunk is at `:552`, a mend on track in the right-hand flip. So every `settle.rs` / `timing.rs` / `load.rs` line below still holds. `service/build.rs` gets one in-place change at `:97` (`profile::same_limit`), so its line numbers below still hold too.
- **Shifted:** `world/history.rs`: `services_settle` scope set/reset `:1210/:1248` (weekend `:1266/:1270`), `services_time`'s `self.retime()` `:1297`. `capacity.rs`: `Capacity::update` `:1871` (per-resource `solve_one` `:2071`, `:2083`), `Capacity::probe` `:2106` (`solve_one` `:2121`), `fill` `:329`. These are `capacity.rs`'s numbers after the review fix to `terminal_stub_rails` (`:474-484`).
- **Corrected:** `gap_pass::components` is `gap_pass.rs:840` (`gap_moves` `:430`). `timing::clusters` is `timing.rs:149`.
- **More callers of `retime()`** (all run with `settle_scope == None`, so the whole-map behaviour stays). Section 5.5 missed these on master too: `world/history.rs:349` (`trial_with`), `world/load.rs:403` (`rework_buses`), `world/load.rs:425` (`allocate_unallocated`), `wasm/world_data.rs:80`.
- **New T-5414 load path:** `wasm/mend.rs` `mend_old_cycles` -> `reload_as_saved` (`:81`, sets `rates_from_save`/`pace_from_save`/`phases_placed`) -> `TrackWorld::reload` -> `reload_with(false, false)` -> `retime()`. The scoped `own_ends` settle must leave a mended save's figures as T-5414's `mend_tests` and `fleet_tests` expect. Add both to the section 8 test run.
- **Test-file overlap:** T-5414 edits `timing/tests.rs`; its weakening there is open ask `a-2026-12-06-7`. Put this plan's new isolation and parity tests in `world/tests.rs`, or wait until that ask is settled.

---

## 1. Problem Statement & Observed Numbers

After `76d4f1a54` (`networkLines` cache), Asia `clickrun` (`asianita-day568`, 221 lines, 4 station clicks on edge 1482 / Tokaido trunk) still has later clicks at **918 ms** (p90 **1,152 ms**):
- **Click 2 `queued: 794–870 ms`** behind Click 1's `settle: timing` (**704–798 ms** in WASM) + `rows` (**93–97 ms**).
- **Clicks 3–4 `post: 589–941 ms`** are 100% downstream of Click 2's worker stall (`mapBehind` holds Click 3+ until Click 2's `applied` + `edited` return).
- **`apply`: 58–99 ms** (in `handleEdit` -> `commit_local` -> `apply_checked_core`).

Cutting `settle: timing` from **704–798 ms -> < 50 ms** (and shrinking the downstream `rows` cascade) unlocks `< 100 ms` later clicks on Asia.

---

## 2. Why `keep_end_wait` Fails and Why `own_ends -> settle_unpaced(false)` Costs 704–798 ms

### 2.1 Why `own_ends` triggers on a single station click on edge 1482
Stage 5 (`4a7a1f5bc`) added 5% hysteresis (`keep_end_wait`, `sim/src/track/timing.rs:386–388`) and same-ends `end_wait` preservation (`sim/src/track/service/build.rs:640–646`) to stop *spurious* oscillation on untouched lines (Asia lines 33 and 69):
```rust
fn keep_end_wait(cur: f64, want: f64, hw: f64) -> bool {
    cur == want || (want > 0.0 && hw > 0.0 && cur >= want && cur < want + hw && cur <= want * (1.0 + OWN_END_KEEP))
}
```
This does **not** prevent `own_ends` from returning non-empty `moved` after a station placement on edge 1482, for two legitimate reasons:
1. **Real trunk timing change:** Adding a station on edge 1482 lengthens the 3-line Tokaido trunk's run durations (dwell + braking/accel) and shifts passing meets across all 5 `timing::retime` passes (`lead_in`, `passing_waits`, `floor`, `following`, and `tail_follow` added in `f1120991b`). Whenever any slot/run of a trunk headway line needs a longer stand (`want > cur`), drops to zero (`want == 0.0 && cur > 0.0`), drops by a whole headway (`cur >= want + hw`), or exceeds 5% above `want`, `keep_end_wait` **must** return `false`.
2. **One-sided upward drift:** `keep_end_wait` requires `cur >= want` (so a train never misses its next departure). Even a tiny upward headway/wait shift (`want > cur` by `0.01 s`, e.g. from `AUTO_SLACK` or a shared-track hold) returns `false` on round 0 to step `cur` up to the longer side.

### 2.2 Three compounding full-map bugs once `own_ends` returns even 1 line in `moved`
In `TrackWorld::retime()` (`sim/src/track/world/load.rs:156–175`):
```rust
for _ in 0..OWN_END_ROUNDS {
    if self.svc.timing_held.is_some() { break; }
    let moved = super::timing::own_ends(&self.net, &mut self.svc);
    if moved.is_empty() { break; }
    self.settle_unpaced(false);
    self.svc.note_changed(&moved);
    self.gap_and_time();
}
```
The instant `moved` is non-empty, **three compounding unscoped full-map passes** fire (up to `OWN_END_ROUNDS = 2` rounds):

1. **Bug A (`world/load.rs:171`): `self.settle_scope` is `None` during `retime()`.**
   - `services_settle` (`world/history.rs:1210,1248` post-T-5414) sets `self.settle_scope = Some(self.sharing_closure(&seeds))` and resets it to `None` before `services_time` calls `self.retime()`.
   - Therefore `self.settle_unpaced(false)` runs **unscoped** over all 221 Asia lines. Any unrelated line anywhere on the map that happens to be off its fleet (not in `settle_kept`, e.g. Asia lines `0, 4, 16, 64, 112, 147, 148, 159` observed in Stage 4) gets stepped, breaking its `gap_cache` and `timing_keys` too.

2. **Bug B (`world/settle.rs:507–564`): `auto_counts` and `trim_auto` ignore `self.settle_scope`.**
   - Both `auto_counts` (`settle.rs:507–537`, run up to `AUTO_ROUNDS = 5` times per `settle_unpaced`) and `trim_auto` (`settle.rs:542–564`) loop `for l in 0..self.net.line_count()` without checking `self.settle_scope`, mutating out-of-scope headway lines and unconditionally calling whole-map `cap.line_limits(&self.net)`, `overtake::passing_timed`, and `cap.bottlenecks`.
   - Furthermore, `settle_unpaced` line 493 (`if !moved && round > 0 { break; }`) runs a redundant `round == 1` even when `round == 0` had `!moved` and `settle_counts` moved nothing.

3. **Bug C (`world/settle.rs:798,922,948,953`): `settle_counts` passes ALL ~200+ `ids` to `probe_trips`, `cap.fill`, and `update_scoped` — even when `settle_scope` IS `Some`!**
   - Line 922: `self.svc.probe_trips(&self.net, &ids)` -> `cap.probe` (`capacity.rs:2106`, its `solve_one` `:2121`) checks `users_of(r).any(|u| rs[u.line])`, which is `true` for **every resource on the map**, calling `solve_one` on every resource on every settle round.
   - Line 953: `self.svc.update_scoped(&self.net, &[], &ids, true, Some((&[], &[])))` ->
     - `cap.update` (`capacity.rs:1871`, `solve_one` at `:2071`, `:2083`) calls `solve_one` on **every resource of every line**;
     - `service/build.rs:672–676` marks `affected[l] = true` for **all ~200+ lines** and runs `capacity::holds_for` on all of them;
     - `service/build.rs:724` sets **`ls.timed = None` on all ~200+ lines**;
     - `service/build.rs:757` calls **`self.note_changed(&ids)`**, marking **all ~200+ lines dirty** in `Service::changed`!
   - By contrast, `reshare_full` (`settle.rs:1133–1136`) right below `settle_counts` already passes only `moved` (`line_tph != was`) to `update_scoped` with the exact comment: *"a resource none of them uses solves as it did (the same service to the bit as updating every line, at a fraction of the time)"*.
   - **Direct cascade into `rows` (`93–97 ms`):** Because `settle_counts` dirties all ~200+ lines via `note_changed(&ids)` (and Bug A actually steps unrelated lines), the next `buildState` (`rows`) has to stamp all ~200+ lines (`wasm/touched.rs:156`) and rebuild rows/phases/polylines for every stepped line.

---

## 3. Exact Invariant (General Rule, Zero Flags)

> **Capacity-Component Isolation Invariant:**  
> Let `S = TrackWorld::sharing_closure(&seeds)` be the connected component closure of `seeds` in the `Service::cap` resource-user graph (`cap.res`, which includes every track section, single-track stretch, station/platform, junction, merge, crossing, passing wait [kind 13], and following loss [kind 11]).
> 1. **During `own_ends` (`TrackWorld::retime`):** `timing::own_ends` mutates only `svc.lines[l].end_wait` and `svc.lines[l].round_trip` for `l in moved`. No line `k ∉ sharing_closure(&moved)` shares any capacity resource (directly or transitively) with any `l ∈ moved`, so `k`'s `holds`, `round_trip`, `line_limits`, `bottlenecks`, `passing_timed`, `fill` share, `line_trains`, and `line_tph` are invariant under settling `moved`. Therefore `retime`'s `own_ends` settle is exact under `settle_scope = Some(sharing_closure(&moved))`.
> 2. **Inside `settle_unpaced` (`auto_counts`, `trim_auto`, `settle_counts`):** When `settle_scope = Some(S)`:
>    - Only lines `l ∈ S` may have `line_trains`, `line_tph`, or `settle_kept` updated; lines `k ∉ S` preserve their `line_trains`, `line_tph`, `settle_kept`, and `ls.timed`.
>    - Within any round of `settle_counts`, only lines whose `line_tph` was bumped (`probed_ids`) need to be passed to `probe_trips`, and only lines whose `line_tph` actually changed (`moved_ids`, `line_tph != rates`) need to be passed to `update_scoped`. Any capacity resource with no user in `probed_ids` (resp. `moved_ids`) has identical user rates and produces the bit-identical `(rho, delay)`.
> 3. **Downstream `gap_and_time` (`clamp_moves`, `gap_moves`, `timing::retime`, `tail_follow`):**
>    - `timing::clusters` (`timing.rs:149–185`) joins lines via `wait_point` and `is_follow` resources — a strict subset of `cap.res`. Every timing cluster containing a line in `moved` is a subset of `sharing_closure(&moved)`.
>    - `gap_pass::components` (`gap_pass.rs:840`, used by `gap_moves` `:430`) joins lines sharing a stop hop or held timing pair and caches per component (`gap_cache`); `timing::retime` caches per cluster (`timing_keys`, covering all 5 passes including `tail_follow`). Because lines `k ∉ S` keep their `line_tph`, `round_trip`, `holds`, and `ls.timed`, every untouched component/cluster hits its cache in O(1).

---

## 4. Concrete Implementation Plan (Non-Flag-Branching)

### 4.1 `sim/src/track/world/load.rs` — `TrackWorld::retime` (lines 156–175)
- In the `for _ in 0..OWN_END_ROUNDS` loop, wrap `self.settle_unpaced(false)` with `self.settle_scope`:
  ```rust
  let prev_scope = self.settle_scope.replace(self.sharing_closure(&moved));
  let settled = self.settle_unpaced(false);
  self.settle_scope = prev_scope;
  self.svc.note_changed(&moved);
  self.svc.note_changed(&settled);
  self.gap_and_time();
  ```
- Note: `self.svc.note_changed(&settled)` guarantees any line whose `line_trains` changed in `auto_counts`/`trim_auto` (even if `line_tph` stayed identical on full track) is still noted for `take_changed_lines`.

### 4.2 `sim/src/track/world/settle.rs` — `settle_unpaced`, `auto_counts`, `trim_auto`, `settle_counts`
All four functions respect `self.settle_scope` uniformly (one rule, zero special-case flags):

1. **`settle_unpaced(&mut self, full: bool)` (lines 480–502):**
   - Scope check on line 481: check `has_auto` only over lines in `self.settle_scope` (if no in-scope line has `line_auto.is_some()`, call `self.settle_counts(full)` directly and skip `AUTO_ROUNDS` + `trim_auto`).
   - In the `AUTO_ROUNDS` loop (lines 490–494):
     ```rust
     for round in 0..AUTO_ROUNDS {
         let moved = self.auto_counts(round + 1 == AUTO_ROUNDS);
         let settled = self.settle_counts(full);
         let changed = !settled.is_empty();
         affected.extend(settled);
         if !moved && (round > 0 || !changed) { break; }
     }
     ```
     (Bit-for-bit identical: if round 0 had neither a train-count move nor any rate/hold change in `settle_counts`, round 1 sees identical inputs and is a guaranteed no-op.)
   - At line 500, collect `trains_moved` (`line_trains[l] != first[l]`, restricted to scope) and call `self.svc.note_changed(&trains_moved)` so train-count-only changes are never missed by `take_changed_lines` once `update_scoped` no longer receives all `ids`.

2. **`auto_counts(&mut self, last: bool)` (lines 507–537):**
   - Read `let scope = self.settle_scope.as_deref();`.
   - Early return `false` if no line `l` with `scope.map_or(true, |s| s[l])` is an eligible headway line (avoids computing `line_limits` + `passing_timed` when unnecessary).
   - Inside `for l in 0..self.net.line_count()`, add `if !scope.map_or(true, |s| s[l]) { continue; }`.

3. **`trim_auto(&mut self)` (lines 542–564):**
   - Read `let scope = self.settle_scope.as_deref();`.
   - Early return `false` if no in-scope line is an eligible headway line (avoids `cap.bottlenecks`).
   - Inside `for l in 0..self.net.line_count()`, add `if !scope.map_or(true, |s| s[l]) { continue; }`.

4. **`settle_counts(&mut self, full: bool)` (lines 796–985):**
   - **Filter `ids` by `self.settle_scope` at line 798:**
     ```rust
     let scope = self.settle_scope.as_deref();
     let ids: Vec<u32> = (0..self.net.line_count() as u32)
         .filter(|&l| scope.map_or(true, |s| s[l as usize])
             && self.net.line_ok(l)
             && self.net.line_trains[l as usize].is_some()
             && self.net.daily_of(l as usize).is_none()
             && self.svc.lines[l as usize].ok)
         .collect();
     ```
     - **Important (`settle_kept` preservation, lines 977–982):** Replace `self.net.settle_kept.clear();` with:
       ```rust
       match self.settle_scope.as_deref() {
           Some(s) => self.net.settle_kept.retain(|e| !s.get(e.0 as usize).copied().unwrap_or(false)),
           None => self.net.settle_kept.clear(),
       }
       ```
       so out-of-scope lines' `settle_kept` entries are preserved untouched.
     - With `ids` already filtered by `scope`, `seen` (cycle detection), `swings`, `at`, `off`, `keep`, `cap.fill` (`want`), and `ls.trains` updates all run in **O(|scoped lines|)** instead of O(all 221 lines)!
   - **Pass only `probed_ids` to `probe_trips` (lines 912–934):**
     - Collect `probed_ids: Vec<u32>` (lines where `active[lev] && (full || off[j][lev])` bumped `line_tph *= 1.01`).
     - If `!full`, call `self.svc.probe_trips(&self.net, &probed_ids)` and index by `probed_ids`'s position for each bumped `j`.
     - If `full`, keep `self.svc.update_scoped(&self.net, &[], &probed_ids, true, Some((&[], &[])))` (which equals `&ids` when `full` is true).
   - **Pass only `moved` (`line_tph != rates`) to `update_scoped` (lines 953–959):**
     ```rust
     let moved: Vec<u32> = ids.iter().enumerate()
         .filter(|&(j, &id)| self.net.line_tph[id as usize] != rates[j])
         .map(|(_, &id)| id)
         .collect();
     if moved.is_empty() {
         break;
     }
     let d = self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[])));
     SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
     affected.extend(d.recomputed);
     ```
     - Mirrors `reshare_full` (`settle.rs:1135–1136`).
     - Eliminates solving all ~200+ lines' capacity resources, clearing `ls.timed = None` on ~200+ lines, and dirtying all ~200+ lines in `svc.note_changed`.
   - **Redundant `scope.map_or(...)` checks inside `settle_counts`:** Once `ids` is filtered by `scope` at line 798, the inner `scope.map_or(true, |s| s[id as usize])` guards at lines 882, 905, 906, 967 become tautologically true and can be simplified out!

---

## 5. Edge Cases & Correctness Audit

1. **Shared tracks / passing sidings / merges (`sharing_closure`):**
   - `sharing_closure(&moved)` traverses every `cap.res` (track, single track, station/platform, junction, merge, crossing, wait, follow). Any line sharing *any* resource directly or transitively with a line in `moved` is in scope and settled together.
   - `cap.fill(&self.net, &want, lev)` (`capacity.rs:325–380`) treats lines not in `want` as `fixed`, and because `scope` is a closed connected component of `cap.res`, no resource used by any `want` line has any out-of-scope user anyway.
2. **End stations & `same_ends` rebuilds:**
   - Interior station placement keeps `same_ends == true` (`service/build.rs:643–646`) and preserves `old_end_wait`.
   - Extending/shortening at an end sets `same_ends == false`, resets `end_wait = 0`, and `own_ends` recomputes it and puts the line in `moved`, settling `sharing_closure(&moved)`.
3. **Loop lines (`is_loop()`, `paired()`) and one-way lines (`one_way`):**
   - `own_end_slot` (`timing.rs:378–381`) excludes loops and one-way lines, so they never originate `moved`, but if they share track with a line in `moved`, `sharing_closure(&moved)` includes them and `settle_counts` / `auto_counts` / `trim_auto` handle their `paired()` (`each = 2`, even rounding) identically.
4. **Figure parity (load vs edit, NYC vs Asia):**
   - **On `reload_with` (`load.rs:74–94`):** Unscoped `settle_train_counts` (or `settle_unpaced` + `pace_merges`) has *already* settled every line on the map right before `self.retime()` at line 94. Scoping `own_ends`'s `settle_unpaced(false)` to `sharing_closure(&moved)` settles every line whose inputs changed since line 79 and produces the exact same figures for `moved` and its component.
   - **On edits (`services_time`):** Matches `services_settle`'s scope isolation (`world/history.rs:1210`) instead of leaking unscoped settles onto unrelated Asia lines (`0, 4, 16, ...`).
   - **NYC (`T-007-real-nyc.save`):** No line has timed variants (`Run::pattern` empty), so `own_ends` returns empty `moved`; `settle_counts`'s `&probed_ids` / `&moved` change is bit-for-bit identical.
5. **All callers of `settle_unpaced` and `retime` (exhaustively grepped):**
   - `settle_unpaced`:
     1. `world/load.rs:74` (`reload_with`, `settle_scope == None`) -> whole-map settle unchanged.
     2. `world/settle.rs:229,234` (`settle_train_counts`, `settle_scope` set by `services_settle` or `None` on load) -> now also scopes `auto_counts`, `trim_auto`, and `settle_counts`'s `probe_trips`/`update_scoped` cleanly! (Bonus speedup on `settle: rates and departures` too!)
     3. `world/load.rs:171` (`retime` -> `own_ends`) -> now sets `settle_scope = Some(sharing_closure(&moved))` and restores `prev_scope`.
   - `retime`:
     1. `world/load.rs:94` (`reload_with`)
     2. `world/history.rs:1297` (`services_time`)
     3. `world/history.rs:349` (`trial_with`), `world/load.rs:403` (`rework_buses`), `world/load.rs:425` (`allocate_unallocated`), `wasm/world_data.rs:80`, plus T-5414's `wasm/mend.rs` load mend via `reload` -> `reload_with` (all `settle_scope == None`)
     4. Direct test callers (`timing/tests.rs`, `overtake/tests.rs`, `world/tests.rs`) — all work identically.
   - `own_ends`: only called from `world/load.rs:167` and `timing/tests.rs`.
6. **Interaction with `tail_follow` and `gap_and_time`:**
   - `tail_follow` (`timing.rs:1247`) is already scoped to `res` of redone clusters.
   - `gap_moves` (`gap_pass.rs:430`) is already cached per component (`gap_cache`).
   - Once `own_ends` no longer perturbs out-of-scope lines and `settle_counts` no longer clears `ls.timed = None` on all 200+ lines, `gap_and_time()` in round 1/2 only re-solves the trunk component/cluster (~10–25 ms in WASM).
   - **Fallback check during native profiling:** When profiling on `asianita-day568` edge 1482 after landing this fix, still split `settle: timing` into `gap_and_time` (incl. `tail_follow` + `gap_pairs_changed` rounds) vs `own_ends` (`settle_unpaced`). If `gap_and_time` alone exceeds ~40 ms in WASM (e.g. if `tail_follow` or `gap_pairs_changed` loops extra rounds on the 3-line trunk), profile `tail_follow` / `gap_moves` next.

---

## 6. What Else Stays in `apply` (`58–99 ms`) and `rows` (`93–97 ms`) Toward `< 100 ms`

1. **`rows` (`93–97 ms`, `app/src/workers/clockMain.ts:532–670` -> `buildState`):**
   - **Expected drop from this `sim/` fix alone:** Eliminating `update_scoped(..., &ids, ...)` -> `svc.note_changed(&ids)` stops marking all 200+ lines dirty on every settle round, cutting `take_changed_lines` stamping (`wasm/touched.rs:156`) and line/phase rebuilds from ~200+ lines down to the ~3–10 lines actually touched.
   - **Remaining `rows` cost if still > 30 ms:** `buildState` runs synchronously as one `stateSteps` piece (`cs.piece = "rows"`): `drawnLists` + `railLists` (`sEdges`), `stateRows.nodes` (`sNodes`), `stateRows.lines` (`sLines`), `lineTable`/`samples`/`bendTables` (`sSamples` — loops all 221 lines to pack `Float32Array`s), `markers`/`flatLoads`/`crossings` (`sMarks`), `fullTrack` (`sFull`), and `stateRows.phases` (`sPhases`). On Asia, `sSamples` + `sMarks` + `sFull` run on every full state build; if Click 2 still lands behind `rows`, `stateSteps` can yield between `sLines` and `sSamples`/`sMarks`, or defer `rows` until no click is queued. Measure after the `sim/` fix first — if `settle: timing` drops from ~750 ms to < 50 ms, `rows` may no longer collide with Click 2's 300 ms cadence at all (or finish in < 30 ms).
2. **`apply` (`58–99 ms`, `app/src/workers/clock.worker.ts:605–707` -> `sim` `commit_local` + `apply_checked_core`):**
   - Inside `handleEdit`, `tB - tA` measures `commit_local` (`world/history.rs:458–491`): `total_and_built_cost()`, `apply_checked_core` (`apply_rerouted_checked` + `check` + `note_lines_with`), and `moves_no_train()`. Then `mapPatch(a)` (`cs.timing.patch`).
   - Note that `apply` (`58–99 ms`) is the synchronous cost of the click itself on 4c Asia WASM (with `post ~15 ms` + `queued ~0–20 ms`, a 58–99 ms `apply` puts `confirm` right around 80–120 ms).
   - Once `settle: timing` is < 50 ms, if `apply` itself keeps Asia later-click `confirm` over 100 ms, profile `apply_checked_core` (`apply_rerouted_checked`, `derive`, `check`, `total_and_built_cost`) natively on `asianita-day568` edge 1482 — especially after `T-5414` lands, since `T-5414` rewrites `net/paths.rs` and `net/cycle.rs` on the derive/reroute path!

---

## 7. Complete File & Symbol Touch List (Post-`T-5414` Implementation)

| File | Symbols | Change |
|---|---|---|
| `trainworld/sim/src/track/world/load.rs` | `TrackWorld::retime` | Scope `own_ends`'s `settle_unpaced(false)` with `self.settle_scope = Some(self.sharing_closure(&moved))` (save/restore `prev_scope`); `note_changed(&settled)` |
| `trainworld/sim/src/track/world/settle.rs` | `TrackWorld::settle_unpaced`, `auto_counts`, `trim_auto`, `settle_counts` | Respect `settle_scope` in `auto_counts`, `trim_auto`, and `settle_unpaced` (`has_auto` + round-0 no-op break + `note_changed(&trains_moved)`); filter `ids` by `settle_scope` in `settle_counts` while retaining out-of-scope `settle_kept`; pass only `probed_ids` to `probe_trips` and only `moved` (`line_tph != rates`) to `update_scoped` |
| `trainworld/sim/src/track/world/tests.rs` (`timing/tests.rs` is under T-5414 open ask `a-2026-12-06-7`) | New tests | 1) Disconnected-component isolation test: two independent components (one Shinkansen headway pair triggering `own_ends`, one unrelated line with slight fleet residual) -> `retime` settles the Shinkansen component and leaves the unrelated component's `line_tph`, `line_trains`, `settle_kept`, `ls.timed`, and `take_changed()` untouched. 2) Parity test: `settle_counts` with `&probed_ids`/`&moved` matches full-`&ids` rates, holds, `round_trip`, and `settle_kept` to the bit. |
| `trainworld/docs/track-and-service.md` | Section "Round trips on the trains' own waits" (~line 1426) | Note that `own_ends` settles only the moved lines and their shared-track closure (`sharing_closure`). |

Zero edits to `app/`, `checks/`, `capacity.rs`, or `net/` (no conflict with `T-5414` once landed).

---

## 8. Verification Plan (Post-`T-5414`)

1. **Rust unit & parity tests:** `python trainworld/tools/agent_cargo.py test` (both suites pass, including the new isolation + bit-parity tests, existing `own_ends` / `timing` / `world::run_tests` / `changed_tests` / `answer_tests`).
2. **Native profile on `asianita-day568` edge 1482:** Run `notes/T-4442/clickprobe.rs` (4 clicks on edge 1482) before/after:
   - Verify `SETTLE_UPDATES` and `settle: timing` native ms drop from `218–336 ms` to `< 25 ms` (expected `~10–20 ms`).
   - Verify `take_changed_lines()` after `retime` contains only the trunk cluster (~3–10 lines), not ~200+ lines.
   - Verify whether `gap_and_time` / `tail_follow` has any remaining hotspot (> 10 ms native).
   - Remove temporary probe binaries/instrumentation before finishing.
3. **Tree WASM build + typecheck:** `python trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`.
4. **Pinned 4c Asia & NYC `edit_bench`:**
   - Asia `--only clickrun --steps` on `asianita-day568` edge 1482: verify `settle: timing` drops from `704–798 ms` to `< 50 ms`, `rows` shrinks, Click 2 `queued` drops under `50 ms`, Clicks 3–4 `post` drop from `589–941 ms` to `~15 ms`, and check whether `apply` (`58–99 ms`) leaves later clicks under `100 ms` (or warrants a focused follow-up on `apply_checked_core`).
   - NYC `edit_bench` regression check: verify zero figure/timing regression.
5. **DECISIONS.md note (orchestrator):** Record that `TrackWorld::retime`'s `own_ends` settle is scoped to `sharing_closure(&moved)` (matching `services_settle`'s scope isolation, closing `T-4785`).
