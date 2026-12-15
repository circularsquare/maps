VERDICT: simplest
The plan stores one `settled` (`{ svc, day }`) in [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts) written only at the two whole-final producers (`publish` at `round >= ROUNDS && !s.rough` before `withFocus`, line 252–270, and `refreshDays`, line 221–224), and exposes it through one `settledDemand` signal in [demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts) updated by `showSettled()`. Moving the two judgement readers ([achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts) and [demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts)) to `settledDemand` eliminates the in-place `final: true` inheritance across all six partial writers without repairing each writer.

2. edit time ok
`showSettled()` is two comparisons (`settled.svc === latest()` and `!gameLoadArmed()`). `demandFigures` ([achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L414-L425)) now runs only on settled finals and edit-start clears rather than on every intermediate cluster, step, or refine publish; no scans or caches are skipped.

3. derived state: `settledDemand` in [demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts), derived from `DemandClientPublish.settled`, `DemandClient.latest()`, and `gameLoadArmed()` by `showSettled()` alone
Every mutation of those three inputs is covered: `publish` final and `refreshDays` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L223), [L269](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L269)), both branches of `submitNetwork` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L630-L680)), and the `gameStamp` effect after `holdForGameLoad` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1235-L1245); `holdForGameLoad` has no other caller).

4. visible: achievement rings in [AchievementsView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AchievementsView.tsx#L19-L64) show "–" (and the Transfers world hover in [achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L161) is blank) while trips recalculate after an edit
The plan already flags this under "Not asked for" with an `Ask Anita:` question.

4b. limits: ok
The stop rule is retry-based (2 runs), with no fixed speed or memory threshold. Dropping `!v?.final` in `demandFigures` removes only a redundant check; [t4117-coarse-goals.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4117-coarse-goals.mjs) stays intact and is in the done command.

5. gaps: one minor edge case on cross-game load after a pool failure
- All readers of `mainDemandByDay`, `demandFigures`, `marketWaiting`, and `figuresKept` match a `git grep` of the repo (the only unlisted reference is [t2266-fare-lag.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2266-fare-lag.mjs#L40-L62), which tests fare income only and is unaffected). Done command and fixture (`T-007-real-nyc.save`, `t4117-coarse-goals.mjs`, typecheck, `gates.mjs --change fix`) match `trainworld/CLAUDE.md`; edit pricing is untouched.
- **Fix:** If the demand pool has already failed (`this.failed` / `loadFailure` true) and the player loads a different save, `holdForGameLoad` returns early without setting `holdArmed` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L172-L180)) and `submitNetwork` returns early before updating `waiting`/`cur` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L629)), so `showSettled()` on `gameStamp` would keep the previous save's `settledDemand` in the new save. In the `gameStamp` effect, clear `pub.settled = null` when `this.failed` is true before calling `pub.showSettled()`.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L314-L316) carries no `GOALS.md` head tag for T-6641, and nothing in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) (T1–T8, L1–L4, P1–P3, D1–D5) is made less true.

CHECK: PASS WITH FIXES
