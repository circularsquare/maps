1.
VERDICT: simplest
Storing Auto's own length once beside the five kinds in `buildPlatforms` (`autoPlatform` in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L537-L541)) and clamping it on read via computed `stationLength` avoids any second system, sync/repair step, or old-setting fallback (missing `autoPlatform` seeds from the loaded train length).
rule: On Auto, the station length you set applies to every kind of station you place, clamped to the nearest length that kind allows, while each picked station kind keeps its own length; exceptions: none (Bus station and Port have no platform length).

2. edit time ok
`stationLength` and `platformRange` are O(1) Preact `computed` signals; no scan, cache skip, or per-edit work is added.

3. derived state: none
`stationLength` and `platformRange` are pure `computed` signals derived from `stationPlatform`, `stationTrack`, and `stationChoice` with nothing to refresh or invalidate after edits.

4. visible: as asked
Matches Anita's words in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L139-L140); the unasked hover text ("4 cars" over tram track) is explicitly held out of the build until she says yes.

5. limits: ok
No fixed speed/memory stop rule, no removed penalty/limit/refusal, and 0 track rule rows added or rewritten.

6. gaps:
   - **Auto with only some modes offered:** The plan computes Auto's stepper range from all of `STATION_TRACKS` (1–20 cars, `[20, 400]`) and only considers "Only Train left in Modes" ([T-8164-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8164-plan.md#L9), [L48](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8164-plan.md#L48)). When Tram is unticked in Modes while Bus, Ferry, Monorail, Rubber-tired, or Maglev is ticked, `visible.length > 1` so Auto stays offered ([ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L295-L297), [modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L141-L143)). With a fixed `[20, 400]` range, the bar lets the player step Auto to 1 car (20 m) — and 2 cars (40 m) with Train + Bus/Ferry — even though no offered track kind allows it, so the bar shows "1 car" while every placed station silently clamps up to 3 cars (or 2 cars). Fix: either compute Auto's stepper range from `TRACK_STATION_KINDS.filter(stationKindShown)` (placed in `modes.ts` or `ToolBar.tsx`, since [modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L13) imports `ui.ts`) and handle a saved `autoPlatform` below that range, or explicitly settle that Auto always spans 1–20 cars regardless of Modes.
   - **Saved browser settings:** A saved browser with no `autoPlatform` seeds Auto from `buildPlatforms.rail` (so a player who had `stationKind: "auto"`, `platform: 200`, `tramPlatform: 60` will now place 80 m tram stops on Auto instead of 60 m — expected from the rule, and picking Tram still restores 60 m). If Auto's stepper range is narrowed to offered modes, a browser that saved `autoPlatform: 20` before unticking Tram will load a value below the current offered minimum, so the stepper/clamping needs to handle that cleanly.
   - **False module-loop claim for `boarding.ts`:** [T-8164-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8164-plan.md#L21) claims importing `stepPlatform` from `boarding.ts` risks a loop because `boarding.ts` imports map code. On master, [boarding.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L8-L16) only imports `../map/profiles` ([profiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/profiles.ts#L1-L30) has zero imports), `./boats`, `./buses`, `./lineRuns`, `./trackSpecs`, and `@preact/signals` — none import `ui.ts`. Writing the one-line clamp in `ui.ts` is fine, or `ui.ts` can call `stepPlatform(track, len, 0)` directly, just remove the wrong cycle note.
   - **Readers & master claims verified:** Every reader of `buildPlatforms`, `stationPlatform`, `platFor`, and `stepPlatform` on master is in the plan's table (minor pre-existing note: during Auto's probe in [stationAuto.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationAuto.ts#L16-L34), `tk.snap` calls `tk.platFor(close[0].hit)` at [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L234) before `autoKind` updates on line 51, so overlapping-track ordering uses the previous `autoKind`'s length, same as master). Verified `PLATFORM_STEP = 20` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L152)), `Issue::PlatformLength` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1079-L1080)), `BRT_STATION_PLATFORM` ([toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L282)), `stationKinds.test.ts` already citing `docs/ui-building.md "Placing stations"` ([stationKinds.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stationKinds.test.ts#L1)), changelog area `track` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)), App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)), and worker allowlist for `ts-test.mjs`, typecheck, `play.mjs`, and `changelog.py` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305), [L494-L506](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L494-L506)).

## Goals

No goal tag on T-8164 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L139).
goals: none further away

CHECK: PASS WITH FIXES
