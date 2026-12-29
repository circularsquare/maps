1. Simplest model:
VERDICT: simplest
- One file (`[stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L72-L85)`), ~15 lines, no second model or repair step; slicing `stretchMoneyOf` (lines 88–342) or moving it to a worker would be much larger, and throttling `demandByDay` globally would lag the line panel and demand views.
- rule: In Profit view, track colors and hover profit figures refresh at most every 3 s while trip results stream in, and once more 0.5 s after results stop; exceptions: switching the day shown passes at once (keep: otherwise weekday/weekend switching lags up to 3 s), and null in or out passes at once (keep: otherwise opening or switching saves shows blank or previous-save colors up to 3 s).

2. edit time ok
- Strictly reduces main-thread work while partial results arrive (at most 1 `stretchMoneyOf` call per 3 s instead of every publish). Outside Profit, `stretchMoney` is never read (`[main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L411-L416)`, `[trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L151-L155)`, `[trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L260)`), and the held-view watcher itself is O(1) on `demandView` changes.

3. derived state: held copy of `demandView` in `[stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L75-L85)`, refreshed by a watcher on `demandView` (immediately on `null` in/out or `day` change, otherwise 0.5 s quiet / 3 s max wait).
- Recomputing `stretchMoneyOf` on every live `demandView` change is the freeze; save switches reset `demandByDay` to `noDays()` (`[demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L118)`, `[demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L137)`), passing `null` through `demandView` (`[demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts#L321)`) to drop the held copy.
- Both Profit colors (`[main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L412)`) and Profit hovers (`[trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L152)`, `[trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L291)`) already read `stretchMoney` and keep doing so.

4. visible: as asked
- No new UI controls, text, or unasked side effects; the up-to-3 s lag during streaming results is the behavior requested in `[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L476-L478)`.

5. limits: ok
- No fixed speed/memory stop rule (`[T-8338-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8338-plan.md#L44)` checks call count and color equality with master), no refusal/penalty/limit removed or loosened, and no track rule rows touched.

6. gaps: three small plan fixes needed before launch:
- **Test command path** (`[T-8338-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8338-plan.md#L39)`): `node trainworld/checks/ts-test.mjs <tree>/trainworld/app/src/game/stretchMoney.test.ts` has a `<tree>/` prefix that does not resolve from inside a worker's tree root. Use the canonical allowlisted command `npm run test:ts --prefix trainworld/app src/game/stretchMoney.test.ts` (`[worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210)`, `[worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L601)`) or `node trainworld/checks/ts-test.mjs trainworld/app/src/game/stretchMoney.test.ts`.
- **Docs heading for new non-track test** (`[T-8338-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8338-plan.md#L38)`): name the heading `stretchMoney.test.ts`'s top comment will cite — `docs/ui-map.md` `"Track display"` (`[ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L321)`, Profit bullet at lines 374–395).
- **Game run save and fallback** (`[T-8338-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8338-plan.md#L40)`): name which save from `[player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L2-L12)` (`typical` or `big`) the one game run uses, and add `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.
- Verified ok: single owner (`stretchMoney`) and all readers (`main.ts:412`, `trackHover.ts:152, 291`); fits `App logic` budget (`[CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)`); no existing game checks, off-by-default settings, or post-edit pricing steps involved.

## Goals

- No goal id in T-8338's head tag (`[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L476)`).
- goals: none further away

CHECK: PASS WITH FIXES
