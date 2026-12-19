VERDICT: simplest
Deleting the `else if laid & bit != 0 { face_use(face, r) }` arm in [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L273-L279) drops the stale use at the single writer instead of holding a second copy until Construct.

2. edit time ok
`hold` in [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L273-L279) is a 2-side fold inside one station edit; removing the branch does less work with no scan, cache skip, or whole-save work.

3. derived state: none
No new state is added; the going-away edge's stale use bits in `PlatformAt::On.face` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L397-L399)) are cleared when `face_plan` is written.

4. visible: as asked
On a constructed station, clicking a platform edge past "Disembarking only" ([PlatformPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PlatformPicture.tsx#L156-L162)) or dragging it away clears the map chevrons at once while the platform stays laid until Construct, and Undo restores them; the click-cycle and tooltip ideas stay deferred under "Not asked for".

4b. limits: ok
No fixed speed/memory numbers; no penalty, rule, or test limit removed; 0 track-rule rows added or rewritten.

5. gaps: none
Readers verified by grep (`face_use`, `0x0c`/`0x30`/`0x3c`, `station_faces`, `face_plan`, `face_valid`): [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L415-L464), [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L35-L37) and [:554-566](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L554-L566) (`held` checks `edge_state != 0`, unaffected since laid side bit stays set), [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L226-L260), [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L272), [upgrade.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/upgrade.rs#L65-L66), [mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L906-L950), [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L570), [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L607-L623), [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L735). Done command, fixture ([platpic_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic_tests.rs#L57-L101)), and uncharged `Op::Station` path ([platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L317-L319)) all check out; no existing `set_platform_edges` test asserts the old kept use, and no new off-by-default setting is added.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L935-L937) has no `{goal:...}` tag on T-7120 (Track 6 belongs to the deferred Landing 3). Landing 1 adds no refusal, rollback, track shift, or rule, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) moves further away.

CHECK: PASS
