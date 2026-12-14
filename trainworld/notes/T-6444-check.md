VERDICT: simplest
Removing `!s.port &&` in [StationUpgrades.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationUpgrades.tsx#L71) and keeping the heading/row rendered in [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L365-L366) with `members={asComplex && !s.port ? members : undefined}` keeps `StationUpgrades` as the single owner of row contents, avoids sim changes (`link_stations` already accepts ports at [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L24), [store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L343-L345)), and requires no new rules in [upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L98-L109).

edit time ok
No new scan, skipped cache, or per-edit/whole-save work; `PassageButton` ([StationUpgrades.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationUpgrades.tsx#L195-L215)) only reads `linksAmong([s.id])` on render, as at every other station.

derived state: none
Reads `s.port` and saved links directly ([StationUpgrades.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationUpgrades.tsx#L195-L201), [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L365-L366)).

visible: in complex view opened from a port, the port's own Waiting room button now appears beside Passage (before, the whole upgrades row was hidden there); otherwise as asked.
The plan explicitly flags this under "Not asked for" ([T-6444-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6444-plan.md#L76-L79)); keeping the port's own row avoids an extra complex-only special case.

limits: ok
No speed/memory numbers and no penalty, rule, or test limit removed.

gaps: step 4 of the game run in [T-6444-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6444-plan.md#L112) will test station view instead of complex view.
- After step 3 adds the passage while the port stays selected, `singleStation` is `null` and `members.length === 2`, so the panel is already in complex view ([complexView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/complexView.ts#L90-L105), [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L250-L251)). Clicking the port again while its complex is selected hits [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L728-L731) and calls `openAlone(hit.station)`, switching to station view. Fix: read `see('upgrades')` (and confirm the complex subtitle) right after step 3, or clear selection first before clicking the port again.
- Readers table, pricing/charging ([links.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/links.ts#L129-L130), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L30-L40)), docs ([ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L781-L783), [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L1100-L1105)), wiki, and existing checks/tests (`ferry_tests.rs:154-156`) all check out with no missing readers or broken callers.

CHECK: PASS WITH FIXES
