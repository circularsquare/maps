VERDICT: simplest
- `Via` is already stored once ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L18-L30)); narrowing the partner clause in `via_hits` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L104-L109)) to when the own track lacks `path_dir(p)` and substituting the partner's key on reversed copies in `hop_vias` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L193-L240)) fixes both-ways pairs in ~20 lines with no save migration and without breaking old saves where `via_slot` ([wasm/vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L247-L311)) stored run-0 waypoints on the opposing track of a one-way pair.

2. edit time ok
- `via_hits` already resolves `self.track(q)` for the partner ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L108)); checking `self.track(q).way & want == 0` is O(1), and `hop_vias` does one partner lookup per reversed copy. No scan or skipped cache.

3. derived state: none
- `hop_vias` is called only by `cycle_vias` ([net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1301-L1303)) for ephemeral routing targets and never written back to `LineData::vias`.

4. visible: as asked
- Matches T-6488's goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L890-L893)): on both-ways pairs the waypoint's run uses the clicked track (or shows broken if unreachable) while the return uses the other track of the pair, matching existing double-track behaviour.

4b. limits: ok
- Stop rules ([T-6488-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6488-plan.md#L96-L97)) use no fixed speed/memory numbers; no penalty, rule, or test limit is removed.
- Rewritten R25 ([T-6488-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6488-plan.md#L39-L40)) is **26 words** (<= 30, 1 sentence with one `;`, 0 conditions, passing [checks/track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8-L120)) and accurately states the rule `via_hits` and `hop_vias` enforce (with the existing nuance that explicit `run == 1` waypoints do not copy onto run 0, [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L214)).

5. gaps: none
- Readers verified by `git grep`: all 6 `via_hits` sites ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L104), `:127`, `:305`; [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L449); [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L585); [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L140)), both `hop_vias` sites ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L163); [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1302)), and all 5 production `via_has_partner` sites match the plan (two test callers in [wasm/vias_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L288) and `:585` stay unaffected since `via_has_partner` keeps its signature).
- Done command (`agent_cargo.py test --full`, `held-saves.mjs`, `gates.mjs --change fix`), fixture (`double_line`), and no new settings/pricing steps all check out. (Minor polish: R25's Code column in [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L110) can also list `via_hits` alongside `hop_vias`.)

6. goal T6 still untrue: waypoints stay on their picked track after T-6488, but stations at joints/loose ends and manual bus stops still override picks; held by T-6485, T-6490 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L627), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L886))
goals: none further away

CHECK: PASS
