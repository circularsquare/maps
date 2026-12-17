VERDICT: simplest
- The plan reproduces first in [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L164-L185) before touching production code, which is right because reading master predicts all four shapes already join both tracks to B ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L261-L319), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L991-L1023), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1586-L1663), [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1838-L1918), [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L2068-L2078), [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L269-L312), [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L157-L172), [ways.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L447-L475)). If a shape fails, fixing the single disagreeing writer to follow `pair_window` (already the one owner of the taper rule) stores pairs once at laying with no post-edit repair.

2. edit time ok
- All candidate functions (`pair_window`, `nearest_pairs`, `clicked_ends`, `end_target`) operate strictly per node / per port pair at the drawn route's endpoints; no whole-world scan, skipped cache, or per-edit save work.

3. derived state: none
- Joins are stored once at laying (`Op::Conns` / `TrackRec::end`); no new derived or synced state is added.

4. visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L814-L817) ("A double drawn onto single track at a branch point joins both tracks and the single stays two-way") and explicitly keeps Add a track's R90 behaviour out under "Not asked for" ([T-6817-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6817-plan.md#L83-L86)).

4b. limits: ok
- The stop rule ([T-6817-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6817-plan.md#L54-L55)) is purely a reproduction gate (stop after 2 runs if all four shapes pass); no fixed speed/memory numbers and no removed penalties, rules, or test limits.

5. gaps: none
- Verified every reader in the plan's table by `git grep`: `nearest_pairs` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1902)), `pair_window` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L344), `:352`, `:427`, `:713`, `:741`), `keep_on_track` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L818), [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1916)), `end_pick` / `clicked_ends` ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L840), `:1079`, [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1620), `:1679`, `:2009`), `end_target` / `holds_double_apart` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L311), `:408`).
- Test helpers (`mates`, `moves` in [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L8), `:66`; `edge_way` in [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L18)), fixture (`t5186` part 2), done commands, and budget match master; disjoint from [T-6017-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6017-plan.md).

6. goals: none further away
- T-6817 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L814). Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no new refusal, rollback, or undone edit (T4, T9); existing track stays put and keeps its joins (T1, T2); R66's optional wording tweak adds 0 rules and no "except"/"unless" clause (T8, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L81)).

CHECK: PASS
