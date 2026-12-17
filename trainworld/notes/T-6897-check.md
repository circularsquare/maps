VERDICT: simplest
1. Deleting `settle_groups` ([groups.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/groups.rs#L171-L182)), its `remove_line` caller ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1068-L1074)), its TS mirror `settle` ([groupAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/groupAhead.ts#L14-L26)), and the `< 2` filters in `lineGroups`/`groupTree` ([lineGroups.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineGroups.ts#L19), [lineGroups.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineGroups.ts#L42)) removes the repair loop instead of adding a new rule, and reuses the existing `groupMembers` edit ([groups.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/groups.rs#L32-L62)) for the trash button. Deferring 0-line groups to a stored group table (second landing, for Anita's call) is the right boundary.

2. edit time ok
- Removing `settle_groups` from `run_chains` ([groups.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/groups.rs#L141)) and `remove_line` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1071)) and `settle` from `groupGuess` ([groupAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/groupAhead.ts#L68)) reduces per-edit work; `groupMembers` has `demand: "neutral"` ([editTraits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L173)).

3. derived state: none
- No new derived state is added; the existing per-line group copies ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1285-L1288)) are unchanged and already noted for removal in the second landing.

4. visible: as asked
- Matches Anita's 12-17 ask in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L315-L317) (1-line groups stay, trash button replaces Show on the map, R renames the group, Help's R row updated), with 0-line groups explicitly deferred to her call.

4b. limits: ok
- No fixed speed/memory stop rules and no penalties, rules, or test limits removed.

5. gaps:
- Missing `app/src/i18n/context.json` in "Places that change" and "Production files": adding the new `"Delete group"` key to [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json) without an entry in `context.json` will fail [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L118).
- Minor cleanup in the file list: [HelpPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/HelpPanel.tsx#L159) already reads `t("help.renameStation")` and needs no edit; in [GroupInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/GroupInspector.tsx#L17-L33), removing the locate button leaves `locateLine` unused (drop the import) and `groupTree` needs to be imported for the trash button's `groupMembers` call.
- Readers, callers, tests, done command, and fixture all check out: no Rust tests or `checks/` scripts assert dissolution below 2, `groupLayout` ([groupLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/groupLayout.ts#L167-L208)) handles 1 line cleanly, and `lineTitle.show` also stays on [BusStopInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusStopInspector.tsx#L79), [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L893), and [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L338).

6. goals: none further away
- T-6897 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L315). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true, and no refusal or rollback is added.

CHECK: PASS WITH FIXES
