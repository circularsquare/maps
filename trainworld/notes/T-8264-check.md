VERDICT: simplest

1. **Simplicity:** Keeping one score entry per game with the existing permanent `modded` mark (and `sandbox` compatibility bit) and one shared eligibility check across readers is the simplest model that works; no second table, history, or migration is added ([T-8264-plan.md]).
   - rule: A modded game sends its scores to your account marked as modded, and they never appear on leaderboards or Community scores; exceptions: (1) earlier Community shares keep the snapshot score from before the game was modded (keep — existing snapshot contract, or drop if Anita wants retroactive withdrawal, [T-8264-plan.md]); (2) unpublished/dev pages cannot store full modded figures (426) and send only the mark-only notice (keep — blocks dev figures while still immediately hiding a previously ranked game, [T-8264-plan.md]); (3) beta builds send no scores at all (keep — [account.ts]).

2. **edit time ok.** Score submission runs only on the 15 s interval and `visibilitychange` from already-settled figures, never during edits ([account.ts], [account.ts]).

3. **derived state:** `GameEntry.sandbox` and `GameEntry.sent` in `localStorage` ([account.ts]) are existing client caches of server state, and `Sandbox: true` beside `Modded: true` on the server is a compatibility bit ([T-8264-plan.md]). On the client, `e.sandbox` is read not only in `sendScores` but also in `gameForShare` ([account.ts]) and `dropOnce` ([account.ts]), so ignoring `e.sandbox` in `sendScores` without updating `dropOnce` leaves deleted local modded scores un-deleted on the server.

4. **visible: as asked.** No new or changed player text; keeps `"Modded games are not listed"` ([Leaderboard.tsx], [T-8264-plan.md]).

5. **limits: ok.** No fixed speed/memory stop rule, no track rules touched, and existing figure validation, published-build check (426), and 20-game cap stay intact ([T-8264-plan.md]).

6. **gaps:**
   - **Deletion bug in `dropOnce()`:** Plan says deleting a game removes its figures ([T-8264-plan.md]), but [account.ts] gates `DELETE trainworld/score/${e.id}` on `if ((e.sent && !e.sandbox) || e.shared)`. If modded submissions still set `e.sandbox = true` ([account.ts]), deleting a local unshared modded save skips `DELETE` and orphans its stored figures on the server.
   - **Unspecified client edge cases in `account.ts`:** (a) A save that is both `modded` and `sandbox` or `copy` — currently `latch()` checks `m.modded` first ([account.ts]); specify that genuine sandbox/copy games do not send `mode: "modded"` figures. (b) On 426 `unpublished` for `mode: "modded"`, `sendScores` must fall back to sending `{mode: "sandbox", modded: true}` when `!e.sandbox` so a previously ranked game is still hidden promptly ([T-8264-plan.md]). (c) Note what happens on 400 from an older server if deployed out of order (currently [account.ts] would retry every 15 s without sending the latch).
   - **Missing worker/test plan details:** The plan does not list exact done commands, master results for any existing game checks, or a docs heading for any new non-track test; also `go` / `shonei-server` edits are outside the `maps` worker allowlist ([worker_allowlist.py]).
   - **Minor citation drift & open edge:** Plan cites `TASKS.md:240–242` instead of [TASKS.md]; the "earlier Community shares" edge ([T-8264-plan.md]) needs confirmation if Anita wants anything other than keeping snapshots.
   - **Unverified `shonei-server` code:** Reading files under `C:/Users/anita/projects/shonei-server` was denied by the workspace permission check in this session, so all server line citations and server-side reader/storage claims could not be verified directly from code.

## Goals

- No numbered goal id in T-8264's head tag ([TASKS.md]).
- **goals: none further away** (checked all sections of [GOALS.md]).

## Clearing the mark & readers

- **Order of requests (same game id):** For `PUT` sequences (notice / modded / normal), the plan keeps `Modded` permanent and returns 403 on `mode: "normal"` ([T-8264-plan.md]; unverified in `shonei-server`). **Gap/unsure:** The plan does not address `DELETE /trainworld/score/<id>` followed by `PUT /trainworld/score/<id>` with `mode: "normal"` (nor 20-game eviction followed by re-PUT); if `DELETE` removes the entry without a tombstone, that sequence clears the mark on that id (consistent with the existing honest-client threat model in [T-3707.md], where token holders can already forge requests).
- **New game id:** On an honest client, `SaveHeader.modded` is persisted in the save ([clockSaveOpen.ts], [clockSaveOpen.ts]) and `withModded` only appends ([clockState.ts]), so a new id (export/import, fork) still submits as modded. On the server alone, the mark is per game id, so a crafted `PUT` under a fresh id is not blocked.
- **Copy:** Local copies keep `SaveHeader.modded`; Community share copies keep `modded` in [sharedSave.ts] and are also marked `copy` (`unranked`, [account.ts]). Cannot clear the mark.
- **Second device:** Cloud sync carries `SaveHeader.modded`, so a second device opens the save as modded; an older unmodded copy on a second device sharing the same game id gets 403 from the server once device 1 marks that id.
- **Does any reader show a marked game's figures?** Client achievement counts skip modded saves ([achievementCounts.ts]) and the leaderboard UI shows `"Modded games are not listed"` ([Leaderboard.tsx]). Server readers could not be verified directly here; per [T-8264-plan.md], all live readers exclude marked games, with the single "on the edge" exception of an earlier clean Community share retaining its pre-mod snapshot score ([T-8264-plan.md]).

CHECK: PASS WITH FIXES
