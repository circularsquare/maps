VERDICT: simplest
Storing `join_group` and `lowest_level` in `TRACK_SPECS` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L380-L409)), replacing `Issue::BuswayJoin` with `JoinsOwnOnly { node, kind }`, and reusing `GeomIssue::LevelRange` avoids any `if kind == Monorail` branches in T-4483.

2. edit time ok
`check_node_with` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L435-L438)) already walks `ports_at(n).ends()`, `check_edge` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L254-L262)) already builds `edge_vertices(e)` and only checks `lowest_level` when above `Lv::MIN`, and `kind_ok` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L453-L456)) reads two static spec rows.

3. derived state: none
`TrackKind` is stored once per edge (`edge_kind`, 3 bits in save flags at [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L459)); `join_group` and `lowest_level` are static `TRACK_SPECS` constants.

4. visible: as asked
Nothing visible changes after T-4483; the chain-end summary matches Anita's 11-25, 11-27, and 12-20 answers (including flat crossings, R108 joining, no below-ground UI/placement, and real-network monorails at 80 km/h), and the unasked beam-switch delay idea is left as a question under "Not asked for".

4b. limits: ok
No fixed speed or memory numbers in stop rules; no penalties, rules, or test limits removed; R108 is 18 words (<= 30 `MAX_WORDS` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8)), 1 sentence, 0 conditions, unique id (highest in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L135) is R107).

5. gaps: `unfit` in [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L483-L486) returns `Issue::BuswayTrack { edge: e }` whenever `!kind_ok(d, w)` (listed as a caller of `kind_ok` in the plan's Readers table, but neither T-4483 nor T-4486 updates it), so retyping a pick containing monorail will report `"Trains and trams can't run on busways"` via [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L104) and [rebuild.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/rebuild.ts#L64); generalize `BuswayTrack` (or schedule it explicitly in T-4486). Minor: in `check_edge` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L259-L262)), guard `p.level >= Lv::MIN && p.level < lowest_level` so a vertex below `-30` does not emit a duplicate `GeomIssue::LevelRange` after `fit_min` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L298-L300)). All other readers (`BuswayJoin`, `TrackKind`, `TRACK_KINDS`, `from_u8`, `family`, `LevelRange`, `route_op_ramped` at [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1055-L1086) + [bridges.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bridges.rs#L171)), done command, tests, and fixtures check out.

6. goals: none further away
Neither T-4335 nor T-4483 carries a `{serves:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L571-L582). Track 4 (refusals) and Track 8 (rule count, +1 row R108) are covered by Anita's 12-20 answers (flat crossings allowed, joining written as a rule, below ground refused and not offered in UI); no other goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) is moved further away.

CHECK: PASS WITH FIXES
