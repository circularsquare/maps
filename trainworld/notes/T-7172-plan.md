# T-7172 plan: failure counts say which part stopped, in English

Planner: read-only, 12-19. Builder: Astra (app only). No server change, no deploy.

## Differs from the ask (read first)
- "How long since its last message" cannot be sent as a number that groups. The page flags figures-stopped on a 2 s tick the moment
  a part passes 3 minutes (CLOCK_QUIET_MS, DEMAND_QUIET_MS), and sends once per page load, so the age is always about 3 min.
  The plan sends what the part was doing and the kind of its last message instead. The age stays in the feedback diagnosis lines.
- `failureLine` strips every number to N, so numbers would be useless in a line anyway. The figures line is built by us from fixed
  words and is not passed through `failureLine` (no player text can be in it).

## Model (one invariant)
A failure's report line is English and built where the failure is known, from fixed words; nothing translated reaches
`/trainworld/crash`. Nothing simpler: `crashCount.ts` only sees a bool (figuresStopped) or the shown (translated) string
(loadFailure), so the cause has to be handed to it. Rows added to docs/track-rules.md: 0, removed: 0 (no track rule).

## Changes
0. Stored once (Neon check, derived state): the English reason lives in the same value as the failure, never in a parallel one.
   `figuresWhy = signal("")` is the only written signal and `figuresStopped = computed(() => !!figuresWhy.value)` (nothing outside
   figuresStopped.ts writes it; readers unchanged). In loading.ts a private `failure = signal<{ shown: string; report: string } | null>`
   is the only written one; `loadFailure = computed(() => failure.value?.shown ?? null)` and `loadFailureReport = computed(...report)`.
   Every reader of `loadFailure` is unchanged (all read `.value`/`.peek()`; the one writer is `loadFailed`). No module variable.
1. `game/figuresStopped.ts#watchFigures`: the tick sets `figuresWhy` ("" when off). `watchFigures`
   takes two more args, `clockWhat: () => string` and `demandWhat: () => string`, called only when a side is over its limit.
   (`stuckSince` is non-null only while the network waits, so `quietWhat` leaves out any ", network waiting" suffix.)
   Line: `figures stopped: clock <clockWhat>`, `figures stopped: demand <demandWhat>`, or both joined with " + " (clock first).
2. `workers/clockClient.ts#ClockClient`: add `unansweredWhat()`: `unanswered <what>` from the first entry of `sent` (its `what` is
   already English, used by `diagnosis()`), plus ", others waiting" when `sent.size > 1`; no counts.
3. `workers/demandClient.ts#DemandClient` (next to `stuckSince`): add `quietWhat()`. Order: an open download -> `waiting on a download`;
   else any `solver.inUnit[k]` set -> `worker in a solve, last message <kind>`; else any `solver.heard[k]` -> `workers idle, last message <kind>`
   (kind of the newest heard); else `workers silent`. Export `demandQuietWhat` beside `demandStuckSince`.
4. `main.ts` (line with `watchFigures(` call): pass `() => client.unansweredWhat()` and `demandQuietWhat`.
5. `game/crashCount.ts#startCrashCount`: figures effect reports `figuresWhy.value` instead of the fixed string.
6. English for the translated load failures (the 8-way split). `game/loading.ts`: new signal `loadFailureReport` (string|null).
   `report?: string` is an optional last parameter passed down the whole path: `loadCannotFinish(why, game, report?)` ->
   `stopDemand(why, report?)` (`onLoadStop`, demandClient.ts `c.fail`) -> `DemandClient.fail(why, report?)` -> `loadFailed(why, retried, updated, report?)`,
   which stores `{ shown: why, report: report ?? why }` (`why` is already English for worker errors). `crashCount` reads
   `loadFailureReport` for the "load" kind. Callers pass English:
   - `workers/demandClientPacks.ts` (`this.h.fail(refusedWhy(refused.text))`, text from memoryCheck's translated `memoryCheck.zones`): `memory check refused, too many zones` (builder: use the refusal's kind if memoryCheck has one)
   - `main.ts` (`lastDied` call, outOfMemoryText): `page died last time, out of memory`
   - `main.ts` (pageStopped catch): `page setup threw: <message>`
   - `ui/LoadingScreen.tsx#startWatchdog` demandTimeout/simTimeout: `demand load quiet, step <step>` / `clock load quiet, step <step>` (step is English); pageStopped error handler: `page setup threw: <reason>`
   - `workers/clockClient.ts#failed`: `clock worker did not start: <why>` / `clock worker start timed out: <why>`
   - builder greps `loadFailKey|outOfMemoryText|loadFailText|refusedWhy|\.fail\(` callers for any other path that stores translated text in `loadFailure`.
   All these literals get `// i18n-ignore` (checks/i18n.mjs).
7. Server: none. `trainworld_crashes.go` stores the line verbatim (control chars and `|` to space, 120 runes, 300 keys per day per
   build/device then "other"). Lines here are a few dozen fixed variants, well under the cap. twstats already groups by line.
   `docs/trainworld-api.md` unchanged.

## Readers of what moves
- `figuresStopped` (now a computed, same `.value`/`.peek()` reads): crashCount.ts:50, InstallBanner.tsx:72, ui/FiguresStopped.tsx, game/demand.ts:365, main.ts:1155 (debug; also expose `why: figuresWhy` there for the done run). Owner: figuresStopped.ts.
- `loadFailure` (unchanged, still the shown text): crashCount.ts:46 stops reading it; all other readers (DemandStopped, StatusTag, LoadingScreen, FeedbackPanel, demandFeed, map/*) untouched.
- `watchFigures` callers: main.ts:409 only.
- `solver.heard` / `inUnit`: demandClient.ts:396 (diagnosis), demandClientSolve.ts:384/398, demandClientMemory.ts:355/387 (reset). quietWhat only reads.

## Deletes
- The fixed string `"figures stopped updating"` in crashCount.ts. Old failure lines in twstats stay as history; new ones appear under the new names (the table splits at the build that ships this).

## What the player will see
Nothing. No UI text changes. No changelog item (internals).

## Not asked for
None.

## Edit time / derived state
No scan in any edit path. `quietWhat` runs only on the 2 s tick while a side is already over its limit, and over at most the worker count.
Derived state: none stored twice. `figuresStopped` and `loadFailure`/`loadFailureReport` are computed from one written signal each (step 0).

## Production files
- app/src/game/figuresStopped.ts#watchFigures#figuresWhy
- app/src/game/crashCount.ts#startCrashCount
- app/src/game/loading.ts#loadFailed#loadCannotFinish#loadFailureReport
- app/src/workers/clockClient.ts#ClockClient#failed
- app/src/workers/demandClient.ts#DemandClient#demandQuietWhat#fail
- app/src/workers/demandClientPacks.ts (the refusedWhy fail call)
- app/src/main.ts (watchFigures call, two loadCannotFinish calls)
- app/src/ui/LoadingScreen.tsx#startWatchdog
- docs: trainworld/notes/T-4409.md untouched; docs/code-map.md only if it lists crashCount's inputs (grep first)

## Tests and done
- Typecheck: `npm run check --prefix trainworld/app`; gates `--change feature`? (kind: tooling-free app reporting, use `fix`).
- One unit test in the existing figures/crash test area (or new `crashCount.test.ts` if none): feed `watchFigures`-style inputs
  and show the line names clock when only the clock side is over, demand when only demand is, both joined when both; and that
  `loadCannotFinish(translatedText, game, "english")` leaves `loadFailure` as the shown text and `loadFailureReport` as the English.
  Fixture: none needed (pure inputs).
- One `?figuresMs=3000` game run (play.mjs) forcing a quiet side, reading `figuresWhy`. Budget row: App logic.

## Estimate and builder
About 40 minutes (small reporting change across 7 files, no rules, no server; similar to T-4409's app half). Builder Astra; Neon if Astra is out.

VERDICT: simplest
