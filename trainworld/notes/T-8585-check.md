VERDICT: simplest

1. One function (`workers/ranInV04.ts`, renamed) handles every pre-0.6 save without `SaveHeader.running`, and `openSave` (`trainworld/app/src/workers/clockSaveOpen.ts:448`) calls it via `h.running ?? <fn>(a.lines_info(), lineDays, legacy)`. 0.6 saves already write `SaveHeader.running` (`clockSaveOpen.ts:49,55`, `clockPanic.ts:53-63`), so no second model or extra save field is added.
   - rule: When opening a pre-0.6 save without a stored `running` list, the opening card treats a line as having run if it has a `lineDays` entry on the save's newest day or the day before (within 7 days for 0.4).
   - exceptions:
     - 0.4 saves keep the 7-day window and fall back to every built or broken line when `lineDays` is empty or has an id past the last line (`ranInV04.ts:11,15-17`): **keep** (without it, 0.4 weekend-only lines and v0.3/pre-T-4713 saves lose stopped-line notices).
     - 0.5 saves with empty or unusable `lineDays` return `[]`: **keep** (without it, player-broken lines would be falsely named).
     - A 0.5 weekday-only line saved on a Sunday isn't named, and a line the player broke on the newest day or day before is named: **keep** (unavoidable without `SaveHeader.running`).

2. edit time ok — `openSave` (`clockSaveOpen.ts:448`) runs only on save load, never on edits, trials or previews, and scans `lines_info()` / `lineDays` once.

3. derived state: none — `ran` is computed once in `openSave` from `a.lines_info()` and `lineDays` (loaded at `clockSaveOpen.ts:414`) and passed straight to `restart` (`clockMain.ts:961`) -> `TrackApi::load_changes` (`sim/src/track/wasm/saves.rs:513-542`).

4. visible: as asked; controls: none new — reuses the existing Save update card (`ui/ToolNotes.tsx:262-311`) and its strings, matching Anita's 12-31 yes (`TASKS.md:96`).

5. limits: ok — no fixed speed/memory stop rule, no removed penalty/refusal/test limit, no track rule changes.

6. gaps:
   - **Broken caller omitted (`tools/old-save-survey.mjs:55-58,110`):** `old-save-survey.mjs` imports `ranInV04` from `@app/src/workers/ranInV04.ts` and calls `ranInV04(info, daysOf(lineDays))`. Renaming `ranInV04.ts` / `ranInV04` (and adding a `legacy` parameter) breaks it. Add `trainworld/tools/old-save-survey.mjs` to Production files and update its import and call (passing `legacy` from `head.level`).
   - **Doc update omitted (`docs/ui-panels.md:393-396`):** "Save update card" still says "Older v0.5 saves without that list skip those groups until saved again" and cites `workers/ranInV04.ts`. Add `trainworld/docs/ui-panels.md` to Production files and rewrite those sentences (also keep the `// docs/ui-panels.md "Save update card"` header comment on the renamed test file so `gates.mjs` `unpointedNewTests` at `checks/gates.mjs:223-228` passes).
   - **Out-of-range `lineDays` keys on 0.5 saves unspecified (`ranInV04.ts:11`):** `unusable` is `!days.size || Math.max(...days.keys()) >= info.length / LINE_INFO_STRIDE`. The plan says a 0.5 save "without a record names nothing" but does not state what happens if a 0.5 save carries pre-T-4713 `lineDays` whose keys exceed the dense line count. Specify that `unusable` (both empty `days` and out-of-range keys) returns `[]` for 0.5 (never the 0.4 `built || broken` fallback and never shifted-id matching), and add a unit test case for it.
   - **Browser check fixture is a `.track`, not a `.save` (`T-8585-plan.md:21`):** `artifacts/trainworld/scratch/live-saves/` has only `in/w995skpk-r3.track` (raw level-118 track bytes, no header). The `.save` file is `artifacts/trainworld/scratch/t7363/community/w995skpk-r3.save` at **level 41** (0.4), where line 50 does not stop in 0.6 (`notes/live-saves-0.6.md:19`). Either provide a level-118 `.save` combining `w995skpk-r3.save`'s header (`level: 118`, no `running`) with `in/w995skpk-r3.track` or instruct the worker to assemble it in scratch, and name the nothing-stopped 0.5 save to open (e.g. `checks/player-saves.json` `typical`).
   - **Checked and ok:**
     - Readers of `h.running`: `saveFile.ts:165,411`, `sharedSave.ts:69`, `clockSaveOpen.ts:49,55,448`; `h.running ?? ...` preserves an explicit empty `running: []` from 0.6 saves, and `fresh` keeps `ran = undefined`.
     - Missing/stale `lineDays` in `openSave`: `loadLineDays(h.lineDays, ledgerDay(h.clock))` (`clockSaveOpen.ts:414`, `clockMoney.ts:97-115`) drops entries after `h.clock` or older than 31 days (`LINE_DAYS = 31`), leaving `lineDays` empty -> `[]` for 0.5.
     - Card stays away when nothing changed: when no line in `ran` stopped, lost >50% trains, or got >5% longer (and no mend kinds 3–5 fired), `load_changes` (`saves.rs:513-542`) returns `[]`, `skipLegacy` is `true` for `!legacy` (`clockMain.ts:963`), and `ToolNotes.tsx:295` returns without opening `ask`.
     - Worker allowlist & budget: `tsc --noEmit`, `node trainworld/checks/gates.mjs`, `npm run test:ts --prefix trainworld/app src/workers/<name>.test.ts`, and `git rm` are all allowed (`tools/worker_allowlist.py:9,210,573,853`); checks fit the App logic budget.

## Goals

- No goal tag in `TASKS.md:95`.
- goals: none further away — Saves 1 (`GOALS.md:50`) is preserved for 0.4 saves and extended to 0.5 saves; all other goals are unaffected.

CHECK: PASS WITH FIXES
