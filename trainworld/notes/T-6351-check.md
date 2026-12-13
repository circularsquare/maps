VERDICT: simplest
Splitting [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L510-L525) into need/fetch/sync-verdict, deleting `waitsGroundBeforeQueue` ([clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L114-L116)) and `GROUND_POLLS` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L120-L122)), prefixing `blueprintQuote`/`lineCost` ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L80-L84)) with the 1/0 ground verdict, and posting one `blueprintGround` signal when background ground finishes is the simplest model that preserves exact final quotes without whole-save state sends.

2. edit time ok
- `blueprintPolylines`, `zonesOfPoints`, `roadKeys`, and `terrain_blocks_under(true)` already ran on every `blueprintQuote`/`lineCost` via `groundForBlueprint` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L210)); moving the sync check into `QUERY_HANDLERS` adds no new whole-world scan or loop over stops/lines.
- Queries stay debounced by `SETTLE_MS = 250` ([quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L24)) and paced by `POLL_READS` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L117-L119)).

3. derived state: none
- The `estimate` flag is computed per quote directly from the ground sets Construct already reads (`groundState.worldWaterIn`, `groundState.terrainIndexIn`, `masksIn`, `blocksIn`, `roadFeed.missing` in [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L518-L524)).
- Page-side caching stays in the existing per-version entries of [quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L12-L21), dropped when `blueprintGround` arrives.

4. visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L182-L184) and [flicker-2026-12-12.md](file:///C:/Users/anita/projects/maps/trainworld/notes/flicker-2026-12-12.md#L34-L43): blueprint total and planned-line Construct prices appear immediately with `~` and an estimate tooltip until ground arrives, then switch to the exact price; Construct keeps its 20 s wait.

4b. limits: ok
- No perf stop rule uses a fixed speed/memory number (the 2 s check in [t3196-download-stall.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs) is a stall-guard timeout like its existing 10 s query wait at line 53). No penalty, rule, or test limit is removed; Construct's `GROUND_WAIT_MS = 20_000` stays.

5. gaps: four small fixes to fold in (readers table, done command, fixture, and edit-charging paths are otherwise complete and verified against `git grep`)
- **`quotes.ts` `onBlueprintGround` with Build tab closed:** [T-6351-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6351-plan.md#L32) says to bump `quoteTick` if the blueprint answer is an estimate, and drop estimate entries from `lines`. Ensure `quoteTick` also bumps when `blueprint` is null/non-estimate and any entry was dropped from `lines`, otherwise `useLineQuote` ([quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L118-L123)) will not re-ask when only a line panel is open.
- **`BusInspector.tsx` BRT Construct button tooltip:** [T-6351-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6351-plan.md#L36) updates the price at [BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L399-L401), and line 58 says rail and bus Construct buttons get the estimate hover line, but `BrtRow`'s `<button class="btn text">` currently has no `data-tip`; add `data-tip={q?.estimate ? t("quote.estimateTip") : undefined}`.
- **Stale `need` / duplicate `blueprintGround` in `quoteGroundIn()`:** [T-6351-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6351-plan.md#L21) checks `blueprintGroundMissing(need)` when `fetchBlueprintGround(need)` settles. If the blueprint changed meanwhile, re-evaluating `blueprintGroundNeed()` before posting `{ kind: "blueprintGround" }` (and coalescing in-flight watchers) avoids a stale or burst-duplicated signal.
- **`t4170-one-path.mjs` caller risk:** [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs#L389-L395) awaits `qm.blueprintQuote(v, true)` and immediately asserts `near(tAll, aa.charge)` on `constructAll`. Because `blueprintQuote` no longer waits for `groundForBlueprint()`, if any tile under `rest` hasn't landed yet, `blueprintTotalNow` will return `undefined` and the click-guess assertion could fail. (Note also `protocolEdits.ts:570` comment on the 7-number layout.)

### Player strings review ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md), [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L43-L60))
| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `quote.estimate` | Blueprint total, Construct button | new | `~{money}` | keep (concise, code-formatted number, good CJK note in `context.json`) |
| `quote.estimateTip` | Hover under Blueprint total and planned-line Construct buttons | new | `Estimate until roads and terrain finish loading` | avoids awkward 7-word inanimate subject before bare "download" ("the roads and terrain under the blueprint download"), drops "under the blueprint" (redundant on Build tab, slightly off on a line's Construct button), and matches `issues.terrainMissing`/`issues.roadsMissing` ("did not load") and `CLAUDE.md` ("loads"); `Estimate until roads and terrain finish downloading` also works to match `statusTag.terrainDownloading` ("Downloading terrain…") |

CHECK: PASS WITH FIXES
