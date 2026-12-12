VERDICT: simplest
Reuses `TrackRec::partner` already stored and maintained by `Tracks::repair` ([tracks.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L198-L220)). Folds the three copies of picking the other platform slot ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L398-L399), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L486-L487), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1913-L1944)) into one `other_platform_slot` helper and the two copies of building `TurnNeed` into `turn_need_at`, net deleting code.

2. edit time ok
`other_platform_slot` is O(tracks) per line end, matching today's slot scan in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L398) and [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L486); `terminal_alt_ends` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1918-L1944)) does less work by dropping its per-slot loop of `crossover_on_side_info_net` lookups down to one pair.

3. derived state: none
Partner is already stored on `TrackRec` ([tracks.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L218)) and read on demand.

4. visible: as asked
A Terminal's X and drawn alternate platform sit on the arrival track and its partner (the pair the line runs on); an already-built X on an old save stays as player track and line 63 is no longer drawn onto the top track. (Minor wording note in the plan, not a code issue: toggling Terminal off and on at a built station charges the Terminal upgrade price via `run_priced(..., quoted, true)` at [upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L68-L70), not a separate crossover cost.)

4b. limits: ok
No fixed speed or memory numbers; no penalty, rule, or test limit removed.

5. gaps: one minor edge-case guard in `other_platform_slot`
- **Readers & `--files` verified:** `git grep` over `slot_has_platform`, `line_turns`, `cycle_has_terminal_scissors`, `TurnNeed`, `terminal_alt_ends`, `line_crossovers`, `upgrades::TERMINAL`, and `terminalEnds` ([terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L253-L298)) matches the plan's readers table line for line; no other reader of the Terminal's turning pair is missed, and the `--files` list matches the code.
- **Done command, fixture, pricing:** `agent_cargo.py test --full` matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L170); fixture `artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save` exists and `scenes::straight` is at [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L413); no edit-pricing step is added ([upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L62-L72) unchanged).
- **Fix:** in `other_platform_slot` ([T-6215-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6215-plan.md#L26-L29)), filter `!= s_in` on the partner lookup for bullet 3 ("else the partner even without a platform") as well as bullet 1, since a two-way track is its own partner ([tracks.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L230-L231)) and should return `None` rather than `Some(s_in)` when no other slot has a platform.

CHECK: PASS WITH FIXES
