VERDICT: simplest
- `store_joins` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L575-L732)) stays the single owner of the lined-up join rule, and `add_track_plan` ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L89-L141)) only decides which segment ends stay `Join::Auto` vs `Join::Loose` so unjoined ends keep their connect dot (`loose_track_ends_from`, `link_pick`) and never merge into a joined single (`single_loop`).

2. edit time risk: Change 3 runs an extra `trial_light` per click and per price hover ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L42-L51), [T-6491-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6491-plan.md#L60-L69)), turning a 1-segment hover in `preview_add_track` from 2 trials into 3 (+50%).
- `trial_light` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L293-L327)) runs `total_and_built_cost()` ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L249), whole-save scan) twice whenever a segment touches a station or spread (`!t.stations.is_empty() || !t.spread_edges.is_empty()`), even though Change 3 discards the `EditResult` and only inspects `track_partner`. Use a no-cost sketch+joins inspection (or fold the 1-segment trial) instead of `trial_light`.

3. derived state: none
- Joins are stored pairs in `conns`, joined loose ends become stored `Join::Auto`, and the new track's way is stored in `TrackRec.way`, matching drawn track.

4. visible: as asked
- Matches her 12-14/12-16 words (auto-join aligned free ends including earlier loose ends, no merge into joined tracks, no other track's joins or ways change, nothing joined on load); no new UI or player text.

4b. limits: ok
- The hover stop rule compares against master in the same run (10% relative, [T-6491-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6491-plan.md#L138-L139)). Reversing the 11-21 loose-only rule and relaxing `!at[idx].loose` in `store_joins` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L620)) are named with what they affect (panel widen, passing tracks, flyovers).

5. gaps: multi-segment way propagation missing in Change 3; minor reader omission.
- **Multi-segment way bug:** Change 3 ([T-6491-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6491-plan.md#L64-L68)) ignores `p`'s way when `p` is another new track of the same edit. If two segments `S1` and `S2` are picked together and join at `X`, while `S1` joins a free track at `W` (taking its way) and `S2` joins nothing at `Y`, `S2` keeps its default opposite-neighbour way and can meet `S1` head-on at `X` (unlike adding `S1` then `S2` separately). Propagate noted ways across joined new segments in the batch.
- **Readers / callers:** `Join::Loose` / `.loose`, `store_joins`, and `carried_ways` readers match `git grep` (minor line-number drift in `tracks.rs`, `draw.rs`, `route.rs`). Add `app/src/workers/clockEdits.ts:255,785` (`add_track` / `preview_add_track`) to the callers list. Pricing and charging both go through `add_track_plan` ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L32-L52)), done command matches `CLAUDE.md`, fixtures exist in [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L158) and [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L502), and no off-by-default setting is added.

6. No `{goal:...}` tag on T-6491 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L793-L796)).
- goal T8 further away: the plan adds a new rule row `R102` (with an "otherwise" branch) to [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) ([T-6491-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6491-plan.md#L148-L150)) while removing no row, increasing the rule count above the 12-15 baseline of 118 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L16)). Reversing the 11-21 exception brings added tracks under existing R13/R68 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L96-L103)); either fold without adding a new rule/exception or get Anita's manual approval for the T8 trade per `CLAUDE.md`.

CHECK: FAIL
