# T-6801 diagnosis: "load dialogs did not clear" on dist/v0474-bench (read only, nothing run)

**Premise the run assumed.** `startup` reads "ready" within 30 s of the save's lines arriving, so the wait in `dismissLoadDialogs`
covers only the dialogs that come with a load.

**Observation.** checks/lib.mjs:145 returns 'pending' while `startup.value !== 'ready'`. edit_bench.mjs:1200 calls it with the
default 30 s (lib.mjs:139), right after `openGame`, which returns once the imported save's lines are in (play.mjs:176).
In 0.4.7.4, `startup` turns "ready" only in `loadComplete` (game/loading.ts:159), and `loadComplete` returns early while a newer
whole-game load is armed (:152). The ?new=1 page's empty game therefore hands `startup` to the NYC import, whose hold ends at
the full final: `HOLD_ROUND = ROUNDS` (0.4.7.4 workers/demandClient.ts:153; master ends the hold sooner, at EARLY_ROUND,
demandLoadModel.ts:35). On 12-16, NYC on v0.4.7.2 drew its first map at 10.4 s and became playable at 80-82 s
(perfbench/compare-2026-12-161858.json). The failed run died 57 s in: about 27 s to open, then the 30 s wait.
- The wait is new for dist builds. Before T-6758 (7ef701e08) the check imported `/src/game/loading.ts`, which throws on a
  bundle and was caught as 'clear'. No dist run, including the 12-12 v0.4.7.2 Belgrade one, ever waited on `startup`.
- The stand-ins are not at fault. `legacyPromptPending` (false) and `loadChanges` ([]) are constants that say "clear", and
  `pendingVersion` is read only after loading. With no open dialog (an open one fails differently, at lib.mjs:153), only
  `startup` can keep the state 'pending'. `startup` is bound to 0.4.7.4's real signal (bench main.ts, the window.tw group)
  and reports the load truthfully.
- Master passed, most likely because there `startup` turned "ready" from the empty game before the import armed its hold.
  This is a race the harness never meant to rely on.

**Cause.** The harness uses `startup` as a stand-in for "the load's dialogs have had their chance" and allows it 30 s. On
0.4.7.4 with NYC, `startup` stays "loading" until the full trips final, about 70 s after the map.
Second possibility, not ruled out by reading: `startup` is "failed". The dist carries today's nyc.market.json (rewritten
12-17 00:23 for T-6732's new long-trip rule; v0.4.7.2's dist had the 11-30 file) and master's uncommitted game JSON
(market-rows, registry). If 0.4.7.4's demand cannot read them, `loadCannotFinish` sets "failed" (0.4.7.4 loading.ts:405) and
the wait can never end.

**Smallest fix (harness, master).** At edit_bench.mjs:1200, pass the trips wait as the timeout:
`dismissLoadDialogs(g.page, { timeout: Number(opt('final-wait', 900)) * 1000 })`. The quiet pass waits for that final anyway,
and on master `startup` is already "ready", so master's numbers are unchanged. Also make lib.mjs throw at once on "failed"
and name `startup.value` in its timeout message, so the second possibility shows itself.
Do not change the bench commit: a `startup` stand-in that reports "ready" early would break the plan's invariant.
If the rerun reports "failed", the dist's data is the problem. Rebuild with the packs 0.4.7.4 shipped with, or stop as the
plan's stop rule says.

**Plan change.** Yes, a small one. "Master: no file changes" becomes one line in edit_bench.mjs (plus the lib.mjs message),
a tooling change. The rest of the plan stands.
