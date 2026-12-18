VERDICT: simplest
Reusing `pair_past_merge` and `connected_pair` in a single `pair_through_joint` helper ([pair_walk.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L38-L69)) fixes the shared scissors finder ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L270-L304)) and `terminal_alt_ends` Step A ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1515-L1557)) without adding route inputs, branching search, or path-returning allocations to every finder caller.

2. edit time ok
`pair_through_joint` takes the existing `pair_on` fast path first ([pair_walk.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L61)) and only runs two `tracks_into` lookups at a plain joint where track count changes, bounded by `THROAT_MAX_M` and `WALK_LEGS`. No whole-world scan, skipped cache, or whole-save work is added.

3. derived state: none
The change is a pure walk step; no new fields, flags, or cached state are stored.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L367-L369): Line 3 on A at Regent St draws, pictures, and marks both platforms (and the same for any Terminal whose scissors sit past a track-count joint), with no new UI, text, or round-trip/capacity change.

4b. limits: ok
The stop rules in [T-6973-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6973-plan.md#L132-L135) use no fixed speed or memory numbers (round trip compares against master in the same run), and no penalty, rule, or test limit is removed.

5. gaps: post-T-6934 file/reader mismatch (`net/xo_room.rs`)
- On master, every reader of `crossover_on_side_info_net`, `terminal_alt_ends`, `pair_on`, and `turn_spreads` matches `git grep` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L270), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1455), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L485), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L796)).
- **Fix needed before launch:** the plan states it starts after T-6934, and [T-6934-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6934-plan3.md#L39) and [T-6934-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6934-plan3.md#L66-L67) move `crossover_on_side_info_net` out of `wasm/crossovers.rs` into [xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs) as `Network::crossover_on_side_info` and add `Network::turn_room` as a new reader (`mate[f]`). Update [T-6973-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6973-plan.md#L47-L49), its Readers table, and its Production files list to target `trainworld/sim/src/track/net/xo_room.rs#Network::crossover_on_side_info` (and note `Network::turn_room` as a reader; T-6934's soundness invariant holds automatically because `turn_room` and `lay_turn` share that method).
- Done command, fixtures ([diamond_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/diamond_tests.rs#L210-L213), [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1024), [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L36)), no off-by-default mode, and no post-edit pricing step are all sound.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L367) carries no `{goal:...}` tag in its head line. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44) is made less true: no refusal, rollback, or rule addition is introduced (D2 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L173) only updates Code/Check), and Track 3 and Lines 4 move closer at fanned Terminals.

CHECK: PASS WITH FIXES
