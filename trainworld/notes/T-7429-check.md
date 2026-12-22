VERDICT: simplest

1. Single load-scoped `Option<Vec<bool>>` (`load_built`) on `TrackWorld` behind one owner `TrackWorld::was_built(l)`, read once in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L46-L75) and dropped at the end of `TrackApi::load` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L437-L438)) and `TrackWorld::loaded` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L24-L28)). Reusing `running_before_repairs` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L298-L302)) would miss `opened`'s `reload_with` steps, newer saves (`level >= LOOPS_LEVEL && !conns_old`), and broken lines on all-built track. All four load `of_quickest` calls are deleted with no old load ranking kept alongside.

2. edit time ok
   - One pass over `0..line_count()` per load; during edits `load_built` is `None` and `was_built(l)` adds only an `Option` check over existing `line_constructed(l)`. No whole-world scan in a loop or extra work on edits, trials, or previews.

3. derived state: none
   - `load_built` is a load-only snapshot (like `load_routed` and `load_no_passing` in [world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L532-L536)), never live during edits and dropped at the two load exits (`TrackApi::load`, `TrackWorld::loaded`).

4. visible: as asked
   - Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L700-L703): running lines stay on built track and keep running on load; waiting lines still wait; no new UI text. The "Not asked for" note is a question only, not built here.

5. limits: ok
   - Stop rules compare against existing tests and T-7426's landed `held-saves.mjs` result (no fixed speed/memory numbers). No penalty, rule, test limit, or refusal removed or loosened. R33 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L158)) has 0 rows added/removed/reworded (rule text unchanged, 26 words <= 30; code column gains `was_built`).

6. gaps: two small code gaps and one minor line-number slip:
   - **`Frozen::capture` has a second caller:** [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L468-L470) (`#[cfg(test)] Network::frozen_past`) calls `Frozen::capture(self, &OpInfo::default(), false)` with `&Network`, not `&TrackWorld`. Update that caller too (e.g., pass `Option<&[bool]>` as `None` there and `self.load_built.as_deref()` in [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L189)).
   - **`return_path` on a two-way closed loop with no stored return:** [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L306-L314) returns `vec![]` when `stops_closed(stops)` is true and `stored` is `None`. Judging a two-way line with no stored return via `return_path` would either skip checking partner tracks on a two-way closed loop (vacuous `all` on `vec![]`) or wrongly mark it unbuilt if non-emptiness is checked. Use `path.iter().rev().map(|&p| net.reverse_entry(p))` for any two-way line with no stored return (open or closed).
   - Minor citation slip in "Left alone": `service/build.rs:508` is [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L501) (and `:697` is `line_constructed_with`, same reason as `:746`).
   - Verified ok: all `of_quickest` and load-path `line_constructed` callers are accounted for; all four done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L293) and match the "Trip figures, sim" + save-check budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188-L218); R33 already has 5 tests (`MAX_TESTS = 5` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11)), so adding helpers under `t7334_built_route_first_through_construct_and_delete` ([tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1395-L1406)) stays within the cap; scene fixtures (`t7380_bypass_scene`, `t7194_old_express_moves_to_the_through_track`) and the 2-run stop instruction are present; `held-saves.mjs` compares against T-7426's landed result (not yet on master).

## Goals

- No goal tag on T-7429 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L700)).
- goals: none further away

CHECK: PASS WITH FIXES
