VERDICT: simplest
- `Runs = [Vec<RunStop>; 2]` is read across the sim and save blocks; keeping the two copies with one owner (`runs::share_ends`, already run by `LineData::sync_stops` at [runs.rs:1135](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1135)) avoids a 4+ landing `Runs`/save rewrite for no extra player-visible gain.
- Folding `share_new_end` ([runs.rs:451](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L451)) into `share_ends` and replacing `remove_at`'s four `same_plat` branches ([runs.rs:390-398](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L390-L398)) with `end_twin` + `share_ends` removes duplication in two production files.

2. edit time ok
- `share_ends` already runs once per line write and per line at load; the added `.iter().any` check only runs when an open line's ends do not match, over one line's stops. No whole-world scan, no skipped cache, no extra preview work.

3. derived state: none
- No new derived state is added; the departing end copy already exists ([runs.rs:1080](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1080)), and this plan closes the two paths that bypassed `share_ends`.

4. visible: as asked
- Matches T-7155's goal and R22/R48 (keeping a picked platform when a one-way stop becomes a terminus).

4b. limits: ok
- Stop rule has no fixed speed or memory number; no penalty, rule, or test limit is removed; 0 track-rule rows added or reworded (R22 at [track-rules.md:101](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L101) stays 25 words, only Code/Check columns updated).

5. gaps: three fixes needed (readers table, done command, fixture, and pricing check out; no new off-by-default setting):
- **Load path won't route or mark `tashkent-1126.save` Line 2 broken (fails the plan's own `#[ignore]` test and T-7155's goal):** `read_llt1` ([late.rs:636](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L636)) calls `share_ends` on `c.net.line_runs[i]` without updating `line_stops` (still `[Bukhara St]`), and both `reload_with` ([load.rs:79](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L79)) and `settle_lines` ([load.rs:262](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L262), [:285](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L285) via `invariant_line` at [invariants.rs:164](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L164)) skip lines with empty `line_path`. Line 2 will load with `line_runs` joined, `line_stops` stale at length 1, `line_path = []`, and `line_broken = false` (still a "draft"). Fix: when `share_ends` changes `line_runs` on load (or for a non-broken rail line with `runs[0].len() >= 2` and empty `line_path`), sync `stops` via `set_line` and route it or mark it `line_broken`.
- **`end_twin` on the 1-stop "other side" state:** [platforms.rs:542-547](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L542-L547) only checks `!runs[o].is_empty()`, not `runs[0].len() >= 2 && runs[1].len() >= 2` (unlike `departing` at [runs.rs:227-228](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L227-L228)). Calling `end_twin` in `remove_at` on `[[A side 0], [A side 1]]` would return `Some((1, 0))` and delete both sides instead of leaving the other side. Guard `runs[0].len() >= 2 && runs[1].len() >= 2` in `end_twin`'s open-line branch (and compute `end_twin` before `runs[r].remove(idx)`).
- **Clear `one: false` on a promoted Pinned end:** when `share_ends` copies a `Pin::Pinned` stop to become a shared end, clear `one: false` (as `share_new_end` did at [runs.rs:456](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L456)) so a promoted one-way stop does not keep `one: true` at [runs.rs:91](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L91).

6. goals: none further away
- T-7155 has no goal tag in [TASKS.md:978](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L978); Track 6 gets truer (promoted Pinned ends keep their pick), and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) becomes less true (no new refusal, rollback, or rule count increase).

CHECK: PASS WITH FIXES
