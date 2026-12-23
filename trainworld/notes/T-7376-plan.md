# T-7376: tests and save checks with the new line drawing on

**Settled (orchestrator, 12-23), after notes/T-7376-check.md:**
- Build landing A once T-7433 and T-7531 are both on master (T-7531 repairs `t4509-zoom-edits`, the best check here).
- The check list uses full file names and leaves out `smoke.mjs`, which the landing agent runs: `t4170-one-path.mjs,t1007-panic.mjs,settings-matrix.mjs,t4509-zoom-edits.mjs,t2123-tutorial.mjs,t3556-play.mjs,t4214-waiting-clicks.mjs`.
- `linePlaces.test.ts` lies in `src/workers/`; its line 80 stays, since the lines after it test the switch off.
- The nightly then no longer covers the drawing players have: before a publish that still ships the old one, open the built game once in Line and in Traffic.

## Context

T-7302 turns the new drawing on for players and deletes the old one. T-7376 was meant to prove first that nothing real breaks. All of this is from reading; I ran nothing.

**Answer: fold T-7376 into T-7302, except for one small landing right after T-7433.**
- Most of T-7376 is old-drawing tests that T-7302 deletes anyway.
- The switch already exists. Change its default on dev pages and 8800, and the ordinary nightly run becomes the run with it on.
- Anita was already told 8800 would do this once T-7433 lands (`notes/handoff.md:24`).
- Saves are not involved.

## 1. What touches the drawing

**App tests** (`app/src/`)

| Test | With the new drawing on | Action |
|---|---|---|
| `map/linePlace`, `workers/linePlaces`, `map/trafficHold` (T-7433) | pass, they test it | keep |
| `map/crossoverPick`, `networkEval`, `oneWayMarks` | pass, they pass places in directly | keep |
| `map/railHit`, `stationWidth`, `curvedTerminus`, `trackWorld`, `lineAhead` | pass, they only share modules | keep |
| `map/strokeWidth` :938-1015, Line and Traffic equally wide | **fails**: it has no Traffic places, so Traffic reads 0. The rule is one a player sees | **rewrite now**: pass `hasTrafficPlaces`, compare through `placeAt` |
| `map/strokePost` :92-142, old bend table | **fails**: inner numbers | keep under `setPlaces(false)`, delete with T-7302 |
| `map/ribbonSlots` (and its `.z15.json`), `map/corridors` | pass, they call old code directly | delete with T-7302; `besideSamples` moves to `diagram/` |
| `map/bandConstants`, `map/drawnJoins` | pass | delete the old-drawing cases (slots, bends, the Traffic ribbon) with T-7302 |

**Rust:** nothing to run again. The switch does not exist there, and the layout's tests already run in the normal suite.

**Nightly checks** (62; these are the ones that draw lines)

| Check | Expected with it on | Last nightly, switch off |
|---|---|---|
| `smoke` | pass | ok |
| `t4170-one-path` | **watch**: a finished layout redraws the map 2.4 to 6 s after an edit, which may disturb its undo timing | ok |
| `t1007-panic` | pass; the restarted worker asks for a new layout | ok |
| `settings-matrix` | pass | flaky (32-bit case) |
| `t4509-zoom-edits` | the best check of the new drawing | **FAIL**: its lines never get built, so it draws nothing |
| `t2123-tutorial`, `t3556-play`, `t4214-waiting-clicks` | same as with it off | **FAIL** |
| `t4153-net` | same result; proves nothing about the new drawing, since it exits before any layout finishes | **FAIL** (Asia) |

- The failures are not from this work. T-7531 is fixing the nightly failures, and `t4153` has its own task.
- **`t4509` must be green before its result here counts.**
- The other nightly checks draw no lines, or only load a page. They need no extra run.
- `t1799-bands`, `t2222-band-sweep`, `t3264-overlaps`, `t3157-look` and `diagram-saves`, named in the older plan, are gone from `checks/INDEX.md`. Do not bring them back.
- With T-7302, `t4153` loses its old-band parts: `setBandCheck`, `bandSelfTest`, `bandWork`, `--traffic`, and the `corridors` fault.

## 2. The switch

`app/src/map/linePlace.ts:3` becomes:

`placesOn = localExtras() || <?places=1 in the address>`

- `localExtras()` (`app/src/game/localExtras.ts:9`) already means "a dev page or 8800, and not `?published=1`". `runtimeInvariants.ts:12` uses the same pattern.
- The page already sends the value to the clock worker (`clockClient.ts:482`, `clock.worker.ts:267`), so nothing else changes.
- **On:** dev pages, 8800, the nightly's browser checks (they use a dev server), and probably the app tests. The builder confirms the app tests by printing `placesOn` once.
- **Off:** the players' build. `?published=1` shows the old drawing on 8800, so no `?places=0` is needed.
- **Also off:** Node checks that bundle the app. That is fine, since none of them waits for a layout.
- `linePlace.test.ts:34`, `strokeWidth.test.ts:203` and `linePlaces.test.ts:80` turn the switch off partway. Remove those lines where the rest should pass with it on. Any case that needs the old drawing sets it off itself.

**T-7302 deletes:** `placesOn`, `setPlaces`, the `places` init field, `?places=1`, and every branch for "off".

**Cost:** until T-7302, the nightly no longer covers the drawing players have. If 0.5.1 publishes first, open the built game once in Line and Traffic view before publishing.

## 3. Saves: drop them

- Nothing of the new drawing is stored. The layout is a function of the lines' points (`sim/src/track/wasm/bundles.rs:50`), kept in worker memory and cleared on load.
- `saveFile.ts` and `clockSaves.ts` never mention it.
- Loading does not wait for it. Lines appear on their own tracks, then slide into bundles when the layout is done.
- The save checks stay in the nightly for their own reasons.

## 4. When the first layout fails

- **Line view:** lines stay on their own tracks, overlapping. The error is logged, and the next change to a line tries again (`linePlaces.ts:81-104`). Already tested at `linePlaces.test.ts:151-166`.
- **Traffic, first time:** the map stays in Line view. T-7461's plan said the next send of widths retries, but the code retries only when a line or the widths change (`trafficHold.ts:26-30`).
- Keep this. A retry loop would repeat the same failure.
- **Add one case** to `linePlaces.test.ts`, about 8 lines: Traffic's first layout fails, Line view's places stay, a line changes, and Traffic's layout arrives.

## 5. Left before asking Anita to turn it on

1. Traffic view uses the new drawing (T-7433, in review).
2. Lines stop changing sides between zoom 13 and 15 (T-7509).
3. The last two gaps, both on Helsinki line 15, are closed (T-7453, T-7516).
4. Hovering and clicking a line is fast again: about 3 ms now, 0.2 ms before (T-7450).
5. After an edit, lines stay in their bundles while the new layout is made (2.4 to 6.2 s in the background); only new pieces move (T-7399).
6. She has used it on 8800, and has seen any goal it makes less true.

These need not hold it: lines crossing as a bundle opens (T-7523), the Hoboken loop (T-7451), short crosses (T-7467).

## Landings and minutes

| Landing | Contents | Agent minutes |
|---|---|---|
| **A**, after T-7433 | the default, the `strokeWidth` rewrite, the `setPlaces(false)` lines, the Traffic failure case, docs | about 60 to 90, plus any real failure found |
| **In T-7302** | the test deletes above | about 45 on top of T-7302 |

These are guesses. Similar drawing tasks ran long (T-7478 took 162, T-7513 took 180). Close T-7376 with landing A, and T-7399 can then start.

## Verification of landing A

1. `npm run check --prefix trainworld/app`.
2. Each app test in the first table, once: `npm run test:ts --prefix trainworld/app -- src/map/<name>.test.ts`.
3. The drawing checks once, in the tree. This is an exception to the "no standing checks in your tree" rule, because it is the task itself:
   `node trainworld/checks/standing.mjs run --only smoke,t4170-one-path,t1007-panic,settings-matrix,t4509-zoom-edits,t2123-tutorial,t3556-play,t4214-waiting-clicks --state <scratch folder> --no-file`
   About 35 minutes of check time by the last nightly's figures.
4. Compare with master's latest results. Only a **new** failure belongs to this task.
5. One dev page in Line and Traffic view, then again with `?published=1`: new drawing, then old.

**Done when** no drawing check fails that passes on master, and `t4509` has passed with its lines really built.

## Production files

- `trainworld/app/src/map/linePlace.ts`

- `trainworld/app/src/map/strokeWidth.test.ts`
- `trainworld/app/src/map/strokePost.test.ts`
- `trainworld/app/src/map/linePlace.test.ts`
- `trainworld/app/src/workers/linePlaces.test.ts`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`

ui-map.md also says "with ?places=1"; T-7509 and T-7453 hold it, so leave that sentence to the landing agent and give its new text in the report.

VERDICT: PASS - fold T-7376 into T-7302: one small landing after T-7433 makes the new drawing the default on dev pages and 8800, the ordinary nightly tests it, and the old tests go with the old drawing.
