### Verification of the three claims, the cross-section question, and the first check

- **Claim 1 (old saves):** Verified. In [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L387-L389), `move_off_through_tracks` (which calls `station_passing_state` at [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L142)) runs before `mark_laid_crossovers()` at [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L399-L401). On pre-`XO_BODY_LEVEL` saves ([decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L362)), `is_crossover()` is still `false` during that pass.
- **Claim 2 (drawn tail merge):** Verified. `drawn_tail_merge` builds its piece via `crossover_single_data` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L991)), which sets `tracks.mark_crossover()` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L88)). [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L829-L831) already guards `is_crossover() && self.merges_tail(...) != Some(true)` for this reason.
- **Claim 3 (player-drawn single from a loose passing-track end):** Verified. `drawn_crossover` cannot match a `Join::Loose` outer track because `pick_on_end_node` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L365-L398)) requires a partner on the 2-track host, so the draw falls through to `route_op_ramped`, which sets `Join::Link` at both 2+-track ends ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1398), [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1706)) without calling `mark_crossover()`. At that junction node, the two drawn singles sit at the outer passing-track positions (±6 m / ±9 m), distinct from the inner ±2 m rails, so distinct-position counting alone still returns 4. Drawn straight between the two centreline nodes, `host_run` (and thus `laid_crossover`, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1046-L1048)) matches it.
- **Which side is right:** The **planner is right**. `is_crossover()` alone fails all three cases; `laid_crossover(q) && merges_tail(q) != Some(true)` handles all three using two existing helpers ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L870), [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1046)).
- **Cross-section question:** Counting tracks side by side at the station's own cross-section does **not** avoid the question: a 4-track passing station and a 4-track quad-line station have the same 4-track cross-section at the station, and at a junction beyond it a crossover and a single-track branch both start on an existing rail of the 2-track line, so local cross-section counting cannot tell `station_stretch` whether to carry on or stop. `laid_crossover(q) && merges_tail(q) != Some(true)` is the simplest test that gets the reported case right.
- **Four points of the first check ([T-7631-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7631-check.md)):** Points 1–3 are answered (tail-merge exclusion and wrong `track_on_past_crossover` claim fixed, step 2 room test now counts `ports_at(node)` crossovers included, `line_ports` fast path now checks `ports_at(n).n <= 2` instead of `node_ports[n].n`). Point 4 (recording master's `held-saves.mjs` result in the plan) is still missing.

---

### Plan check

VERDICT: simplest

1. One shared `Network::line_ports(n)` helper in `net/corridor.rs` using existing `laid_crossover(q) && merges_tail(q) != Some(true)` serves laying, joining, and counting with no second model and no stored flag to keep in sync.
   - rule: Passing tracks run past crossovers and join the line at a branch, count/kind/way change, platform, slope or track end, and crossovers or branches sharing existing rails don't count as extra tracks; exceptions:
     - branch (or crossover fallback blocked by a close platform) closer than `min_ramp_len` stays unjoined — **keep** until Anita approves a Track 4 refusal (dropping it would lay a sub-minimum-radius curve);
     - loose ends already in old saves stay loose — **keep** (fixing on load would bend placed rails, violating Track 1, and cost money);
     - hand-drawn joins of a loose end with corners or on a curve still count as a track — **keep** (only affects already-loose ends; new passing tracks join automatically).

2. edit time ok
   - No whole-world scan inside a loop over stops, pairs, or lines. `line_ports` runs only at junctions visited by `station_stretch`, `meet_across`, and `fed_by`, and returns `ports_at(n)` directly when `ports_at(n).n <= 2`.

3. derived state: none
   - `line_ports(n)` filters `ports_at(n)` on the fly; nothing is cached or stored.

4. visible: as asked
   - Passing tracks past a crossover run longer and cost more (quoted before clicking); stations masked by a crossover or branch now count as having passing tracks and move `Auto` stops to outer platforms on Construct. No unasked UI or strings.

5. limits: ok
   - No fixed speed or memory stop rules; no refusal removed or loosened.
   - Word counts (max 30): R97 = 29 words, R82 = 29 words ([T-7631-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7631-plan.md#L62-L63)).

6. gaps: master's `held-saves.mjs` result is still missing from [T-7631-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7631-plan.md#L82) ("Master's result isn't known (nothing was run)"); record master's result in the plan before launch.
   - All other checks verified: all 4 production readers of `station_passing_state` match the plan ([upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L167), [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L40), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L289-L290), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L142)); `end_room` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L505)), `min_ramp_len` ([lateral.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/lateral.rs#L171)), and `check_passing_obstacle` ([offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1078-L1114)) match master; `station_add_quote` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L481-L482)) calls `station_segment` so quoted price tracks the new length; `agent_cargo.py test --full`, `agent_cargo.py wasm`, and `held-saves.mjs` fit the `sim` budget row and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L589); R82 and R97 each have 3 tests (< 5) in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L94) and [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L135).

### Goals

- T-7631 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L422).
- goals: none further away (under the default plan that leaves too-close branches unjoined; the optional branch refusal would make Track 4 further away and correctly waits on an answered ask naming Track 4).

CHECK: PASS WITH FIXES
