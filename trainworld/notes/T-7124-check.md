VERDICT: simplest
Storing `key: PurposeKey` once on `PurposeTrips` ([demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts#L587-L592)) and sending `keys: PurposeKey[]` from the demand workers ([demandWorkerQuery.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerQuery.ts#L275-L276), [demandProtocol.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProtocol.ts#L682)) deletes the duplicate-id layer (`ROW_NAMES`, `EVERYDAY_NAMES`, `purposeLabel`, `shownName`, `LONGER_ROW`, `ROW_PURPOSES` name arrays, and all regex fallbacks in `purposeColour` and `PurposeBreakdown`) and lets TypeScript reject any label passed as a key.

2. edit time ok
Only runs when a bubble selection's `Flows` rows arrive and render ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L269-L280), [purposeRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/purposeRows.ts#L43-L83), [selectionTotal.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/selectionTotal.ts#L57-L66), [PurposeBreakdown.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PurposeBreakdown.tsx#L61-L106)); string/regex checks become direct key lookups and nothing runs per edit or per frame.

3. derived state: none
`PurposeTrips.key` is set once where each row is built ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L269-L280), [purposeRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/purposeRows.ts#L45), [selectionTotal.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/selectionTotal.ts#L64)); display text is produced at render via `purposeName(key)`.

4. visible: as asked
Non-English players see the movement-reasons graph in colour and get the four purpose-coverage hovers named in the task's Context ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L369-L371)). English is unchanged and no player text is added or changed.

4b. limits: ok
No fixed speed/memory stop rule, no removed penalty/rule/test limit, and no track rule rows touched.

5. gaps: missed reader `trainworld/checks/t325-bare-check.mjs:129`
- [t325-bare-check.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t325-bare-check.mjs#L129) compares `b.names` (from `bareFlows`) against `purposes[j].names` (from `purposes`). After renaming the wire field `names` -> `keys`, leaving it untouched causes `assert.deepEqual(undefined, undefined)` to silently pass without checking anything. Add it to the Readers table, Changes, and Production files (update to `b.keys` / `purposes[j].keys`, and note it alongside `t066-worker-check.mjs`).
- All other readers of `purposeColour`, `PurposeTrips`, `ROW_NAMES`, `EVERYDAY_NAMES`, `purposeLabel`, `shownName`, `ROW_PURPOSES`, `LONGER_ROW`, `PurposePart`, `bareFlows`, and `purposes` match our `git grep` search; `?lang=es` ([index.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/index.ts#L19)) and `--query` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L6)) are both supported.

6. goals: none further away
T-7124 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L369), and this selection-panel key cleanup does not regress any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS WITH FIXES
