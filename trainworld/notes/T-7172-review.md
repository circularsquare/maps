**VERDICT: PASS.** I found nothing to fix in T-7172. Crash reports now say which part stopped, in English, and nothing a player sees has changed. I only read code; I didn't run the new unit test or the typecheck.

**Simplicity.** This is the simplest model that works. Each failure has one written value, and everything else is computed from it:
- `figuresWhy` is the only written figures signal, and `figuresStopped` is computed from it (`game/figuresStopped.ts:21-22`).
- In `loading.ts:102-105`, a private `failure` holds the shown text and the English report together, written once in `loadFailed` (`loading.ts:495`). `loadFailure` and `loadFailureReport` are both computed from it.
- No module variable carries the reason on the side, and nothing is repaired after the fact.

**1. One owner per piece of state: PASS.** Nothing in the app or in `checks/` writes `loadFailure` or `figuresStopped` any more. Both are now read-only signals, so the typecheck would refuse any write. `loadFailure` and `loadFailureReport` change together from the same write, so neither can be stale.

**2. Readers: PASS.** Every reader uses `.value` or `.peek()` and sees the same value at the same moment as before.
- `loadFailure`:
  - `loading.ts:112`, `:176`, `:486`, `:581`
  - `demandFeed.ts:59`
  - `commuterView.ts:63`, `:68`
  - `demandLayers.ts:335`
  - `zoneLoading.ts:175`, `:178`
  - `DemandStopped.tsx:20`
  - `FeedbackPanel.tsx:74`
  - `InstallBanner.tsx:72`
  - `LoadingScreen.tsx:43`, `:81`, `:179`
  - `RetryNote.tsx:25`
  - `Spinner.tsx:13`
  - `StatusTag.tsx:237`, `:273`, `:288`
  - `TrainInspector.tsx:96`
- `figuresStopped`:
  - `demand.ts:365`
  - `FiguresStopped.tsx:13`
  - `InstallBanner.tsx:72`
  - `main.ts:1156` (debug)
- The old setters were `loadFailed` (`loading.ts:492`) and the figures timer (`figuresStopped.ts:55`). `crashCount.ts:46` and `:50` now read `loadFailureReport` and `figuresWhy`.
- While figures stay stopped, the reason text can change from tick to tick, for example when a second clock message starts waiting. `figuresStopped` stays true through that, so the notice and the other readers don't re-render. The loading screen's error still comes from `loadFailure`, which still holds the shown text.

**3. OOM retry: PASS.**
- `oomRetry.ts:72` receives the English report and `oomRetry.ts:79` passes it on when it gives up.
- The handler still returns true while a reload is under way (`oomRetry.ts:73`). During the retry no failure is stored, so nothing is sent. The load failure is sent once, after giving up or after the reload.
- Memory detection still checks the shown text (`loading.ts:493`), as before.

**4. Nothing on the edit path or every frame: PASS.**
- The two describers are called only on the 2-second figures timer, and only for a side that is already past its 3-minute limit (`figuresStopped.ts:49-53`).
- `quietWhat` loops over the demand workers once, at most every 2 seconds (`demandClient.ts:428-440`).

**5. English only, no player text changed: PASS.**
- Every caller that stores translated text now passes an English report:
  - `main.ts:213` and `main.ts:220`
  - `LoadingScreen.tsx:190` and `:200`
  - `clockClient.ts:582`
  - `demandClientPacks.ts:253`
- The other paths into `fail` and `loadFailed` already pass English. These are `demandClientMemory.ts:163`, `:165`, `:201`, `:252` and `:307`, `demandClientSolve.ts:385`, and `loading.ts:273`, `:592` and `:601`. The loading step text (`noteLoad`, `noteClockStep`) is English too.
- The new figures lines contain only fixed words: clock message names and demand message kinds. The longest comes to about 105 characters, under the server's limit of 120.
- No translation key or shown string changed.

**Nits** (no change needed):
- The figures line skips `failureLine`, so the page doesn't cut it to 120 characters itself. The server cuts it, and no player text can be in it.
- The new test covers clock-only, demand-only, both, recovery, and the shown text versus the English report. It doesn't cover the OOM retry path.

VERDICT: PASS
