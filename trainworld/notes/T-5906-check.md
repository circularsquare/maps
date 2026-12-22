VERDICT: simplest
The plan uses one invariant (always show the best route when a path exists, with share 0 as the only signal that nobody rides) and one mode name key (`tripText.modeNone` via `modeName("none")`), deleting `CUT_OFF` (code 8), the lifted-route hiding rule, and the four duplicate `noRoute` i18n keys with no old model kept beside it ([T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L13-L20), [T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L81-L85)).

2. edit time ok
All sim work is inside query-only functions (`explain` in [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L598) and `market_trip_w` in [market_trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market_trip.rs#L209)), which run only when a panel or pair hover asks, never on edits, trials, or previews.

3. derived state: none
The fallback route gather in [market_trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market_trip.rs#L503-L507), the two new `everyday_apart` head counts, and `marketKinds`'s `none` in [trip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trip.ts#L363-L371) are computed on demand with nothing cached or stored across edits.

4. visible: renaming "No route" to "Not traveling" everywhere (city panel, selection panel, bubble hovers, split table, trip graph) replaces her 11-03 pick (T-2207) and differs from open ask `a-2026-12-22-13`, which told her those places would keep "No route" ([asks.json](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L11-L17), [T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L5-L8)).
That wider rename waits for her yes before building; the trip-panel route display, `MarketTrip` bar/share fixes, and `pairTag` fix can build once scoped or approved.

5. limits: ok
The stop rule compares rider totals against master in the same test ([T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L149)), no penalty or demand cutoff rule is removed (only display code 8 and the UI lifted-route hide), and 0 track rules are added or removed.

6. gaps:
- **Master results missing for existing game checks:** [T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L146) states "I don't know how the two game checks do there" instead of recording master's result for [t2215-no-route.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2215-no-route.mjs) and [t1148-market-rule.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1148-market-rule.mjs).
- **`mergeRoutes` `cut` and `BusiestRoutes` at share 0:** [trip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trip.ts#L415) computes `cut: Math.max(0, 1 - routes.reduce((s, r) => s + r.share, 0))`, which becomes `1` when falling back to a share-0 route; for averaged trips (`avg`), [TripInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TripInspector.tsx#L364-L393) (`BusiestRoutes`) would then render `Other routes 100%` unless `mergeRoutes` returns `cut: 0` at share 0 and `BusiestRoutes` handles share 0.
- **Minor step typo in check note:** [T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L142) says "step 4 also looks for a drawn route with the ferry", but the ferry is built and explored in step 5 ([t2215-no-route.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2215-no-route.mjs#L172-L199)), not step 4 ([t2215-no-route.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2215-no-route.mjs#L165-L170)).
- Checked and ok: all readers/owners match `git grep` (including `MT_HEAD` in [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L1217), `t2216.rs:176` expected change in [t2216.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/t2216.rs#L176), `everyday_apart` in [market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L114)); all listed commands plus `wiki_build.py` are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L826-L847); changelog area `demand` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)); budget rows match; "stop and report" after 2 runs is present ([T-5906-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5906-plan.md#L135)).

## Goals
No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L194-L197) for T-5906.
goals: none further away

CHECK: PASS WITH FIXES
