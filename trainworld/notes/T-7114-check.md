VERDICT: simplest
The plan enforces the existing `S_LEAST_V` (40 km/h) floor at the single owner (`spread_group` in [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1239-L1284)) on `joint_cap`, deletes the `Moved::joint_clamped` / `cap_soft` exemption, and adds `split: bool` on `Issue::NoRoomToSpread` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1034)) for the split-specific message. No new constant, no repair pass.

2. edit time ok
One length comparison (or `parting::fit_room` call) per S end inside `spread_group` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1239-L1243)); no new scans, caches, or per-edit save work.

3. derived state: none
Spreads remain stored once (`LSS1`), and the floor is checked only when `spread_group` computes them.

4. visible: as asked
Stations placed or edited so close to a split that their spread S falls below 40 km/h (or the track's own limit) are refused with `"The track splits too close to the platform."` / `"The track splits too close to the stop."`; mildly sharp ones still build, and existing stations stay put.

4b. limits: ok
No fixed speed or memory stop-rule numbers; removes only the `cap_soft` / `joint_clamped` bypass of `S_LEAST_V` rather than a rule or test limit. Proposed R104 is 27 words (<= 30 `MAX_WORDS` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8)), one sentence with one `;` and no `when`/`if`/`unless`.

5. gaps: `t6570_ring_close_stations_and_refresh_after_joint_clamp` block 2 also breaks
- **Missing breaking test block:** In [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L2647-L2662), block 2 places 4-track island station B (length 200 m, centred at `x = 1200.0`, right end `1300.0`) only **50.0 m** from the 4→2 narrowing joint at `x = 1350.0`. For a 4-track island (`PLATFORM_STRIP_M = 6.0`, [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L66)), outer tracks shift 6.0 m and `geom::s_len(6.0, S_LEAST_V)` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L216-L219), [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L71)) is **51.55 m > 50.0 m**, so B will be refused with `NoRoomToSpread:Split`. The plan ([T-7114-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7114-plan.md#L117-L122)) only lists block 3 (30 m). **Fix:** also list block 2 under "Expected results that change" and move its joint `j` out past `1352.0` (e.g. `1360.0`) so B builds while keeping the A–B `gap` cases intact.
- **Readers, done command, fixture:** All `NoRoomToSpread`, `joint_cap`, `joint_clamped`, and `cap_soft` readers match `git grep` ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L198-L200) `ROOM` and [toolParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolParts.ts#L53-L55) `LAYOUT_ISSUES` both split on `":"`; `same_issue` in [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L589-L596) uses `PartialEq`). Done command and fixture are complete; no new off-by-default setting and no new pricing step.

6. goals: none further away
No `{goal:...}` tag on T-7114 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L919-L921). The new station refusal touches Track 9 ("track curves too tightly" in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L18-L23)), which Anita's 12-19 words explicitly approved; Track 4 is untouched (`Room::Squeeze` / non-strict track edits); Track 8 rule count is unchanged (R104 rewritten in place with no "except"/"unless").

CHECK: PASS WITH FIXES
