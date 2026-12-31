VERDICT: simplest

1. **Simplicity & rule**
   - Replaces [HelpTopicPanel](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/HelpPanel.tsx#L204-L245) and [TripSplitGraph.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TripSplitGraph.tsx) cleanly in one landing with no fallback or parallel model kept beside it; reuses existing `Modal`, `demandScenes.tsx`, and the `purposeTable.ts` generated-table pattern.
   - `rule: Opening Effective time from the Help panel or the trip explorer's "?" opens a centered window showing four worked trips, a two-scale mode-by-distance chart, weight lists, a share curve, and a Modes button; exceptions: a selected local trip with both transit and car options adds a filled "This trip" dot on the share curve clamped to 2.5x — keep (preserves the current trip-explorer link without cluttering unselected or intercity views).`

2. **Edit time**
   - `edit time ok`
   - Nothing runs during edits, previews, or loads; [T-8559-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8559-plan.md#L43-L44) computes ~120 points per mode line once on first open.

3. **Derived state**
   - `derived state: app/src/game/effectiveTable.ts, generated from sim/src/demand/ and sim/src/track/ and refreshed by write_effective_table whenever those rules change (guarded by effective_table_file_is_current).`
   - Storing a test-checked generated table matches [purpose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/purpose.rs#L399-L445) and avoids adding read-only WASM exports to the main thread. Runtime numbers (`fareWeight`, `travelWeight`, `startNodesAt`, `carCost`, `AIR_*`, `incomeGroups`) are called directly from existing `app/src/game/` functions, and `ratioShare` moves from deleted [TripSplitGraph.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TripSplitGraph.tsx#L10-L17) to `effectiveTime.ts`.

4. **Visible extras & controls**
   - `visible: as asked`
   - Matches Anita's 12-31 choices in [T-8559-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8559-design.md#L16-L36) (A + B's two-axis plot, lowest line double width, Train on left and Intercity on right, Modes button at bottom, selected trip's dot kept, bar-part hovers per [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L72-L76)).
   - `controls: EffectiveTimeSheet = Modal (ModesSheet.tsx / DemandSheet.tsx); bottom Modes button = HelpPanel.tsx EXPLAINERS .btn.text button` ([HelpPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/HelpPanel.tsx#L248-L252), [Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L64-L87)).

5. **Limits**
   - `limits: ok`
   - No fixed speed/memory stop rules, no penalties/rules/refusals loosened, and no track rule rows touched.

6. **Gaps**
   - `gaps: i18n deletion misses glossary.json (and non-en files in Production files); agent_cargo.py command uses bare --; effectiveTime.test.ts cites no docs heading; changelog --area unnamed.`
   - **i18n / glossary**: Deleting `helpTopic.timeBoard` will fail [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L157) unless `helpTopic.timeBoard` is removed from `except` in [glossary.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/glossary.json#L9) (and the new `Boarding` hover key will likely need `except` on the `boardings` term once translated). Also list `app/src/i18n/glossary.json`, `app/src/i18n/messages/*.json`, and `app/src/i18n/sources/*.json` in Production files ([i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L190), [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L212)), and note removing `.help-topic ul` from [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L541) alongside `style.css`.
   - **Worker command**: [T-8559-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8559-plan.md#L116) uses `agent_cargo.py test --demand write_effective_table -- --ignored`, but [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L18-L19) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L589) forbid a bare `--` (Astra runs it inside the sandbox). Change to `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand write_effective_table --ignored`. All other commands in lines 117–120 pass `worker_allowlist.py`. (Prerequisites `T-8567` and `T-8564` are still `taking` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L184), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L242), as line 3 notes.)
   - **New test docs heading**: Name the heading `effectiveTime.test.ts` will cite in its comment (e.g. [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L587) `## Help`).
   - **Changelog**: Name the `--area` for line 77 (e.g. `--area ui`).

## Goals
- No goal id is in `T-8559`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L248)).
- `goals: none further away` (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

## New player strings ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md))
- None of the new strings in [T-8559-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8559-plan.md#L66-L75) read as AI-written (no dashes, word-list hits, softeners, negative parallelism, or interface-noun agents), and they follow the word list (`Boarding`, `Disembarking`).
- Two small fixes before building:
  - `{time}, counts as {effective}` (line 73): also receives money (`$3.10, counts as 17 min`, line 18). Rename the placeholder to `{value}, counts as {effective}` so translators do not assume a duration.
  - Changelog (line 77): `"the effective time help is now a window with example trips, and a chart of every mode by distance"` — drop the comma/wordiness to fit [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L20): `"effective time help is now a window with example trips and a chart of modes by distance"`.

CHECK: PASS WITH FIXES
