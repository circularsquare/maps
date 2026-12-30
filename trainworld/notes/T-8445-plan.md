# T-8445 plan: Close unused test games after 4 min when others wait

**Call made mid-build, 12-30 09:17 (orchestrator, to t8445):** You are right: the waiting list is maps()/cores-waiting.json by twpaths, and TW_TEST_ROOT for tests; drop CORES_LEDGER. For a slip of this size in a draft plan, take the code's way, say so in the report and carry on. Now build steps 1 to 4 and the unit tests.

**Fault & cause:** [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L214), [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L326-L332), and [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L487-L490) only close a game after `conf.idle` (30 min) regardless of `cores.py` waiters; `lastUsed` only updates on request arrival ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L403)), not while `busy` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L422-L427)) or during background page work; `shutdown` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L387-L394)) deletes `<port>.json`, so `pick` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L118-L128)) only says `no game open`.
**No-pid hand claims:** Do not need the 4-min close. [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L88) and [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L462) already drop them after 6 h (not forever), `cores.py` has no activity signal to tell idle from a long job, and on Windows non-pooled no-pid claims are excluded from `refusal()`/`room()` after 60 s ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L583), [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L589)).
**Rule:** a game holding a core claim is unused when no call is in flight; while someone else waits for cores, it closes after 4 unused minutes, and the next call says why.

1. **[cores.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/cores.mjs):** Add `othersWaiting(ownName)` reading `<maps>/cores-waiting.json` (or beside `CORES_LEDGER`): return `false` immediately if missing/empty, else `true` iff any row with a `pid` and `name !== ownName` passes `ownerAlive(w.pid, w.t, w.born)` ([cores.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/cores.mjs#L61-L68)).
2. **play.mjs:** set `lastUsed` when a call ends too, and count a call in flight as use. Nothing is read from the page: waiting for trips or a drawing is always a call (`wait.final()`, `wait.settled()`), and a game closed by mistake costs one reopening (orchestrator, 12-30: simpler than asking the page what it is doing).
3. **[play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs) (`stopReason` & timer):** Extend `stopReason(conf, phase, lastUsed, { isAlive, waiting, busy, held })` so when `held && phase === 'ready' && !busy && waiting`, the cap is `Math.min(conf.idle, 4)` min (reason: `unused for 4 min while others waited for cores`). In the 30 s timer (`:487-L490`), only call `othersWaiting(lease?.name)` once `Date.now() - lastUsed >= Math.min(conf.idle, 4) * 60000`.
4. **[play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs) (next-call notice):** When `shutdown` stops for a `stopReason`, write `<port>.closed.json` (`{ port, tree, what, reason, at }`) before `removeState`; clear it on `start`. When `pick` (`:118-L128`) finds no live game, consume any matching `.closed.json` (by `--port`, or latest for `TREE`) and include `closed: <reason>` in `fail()`. Nothing removed (`--idle` stays for the no-waiter cap).

**Proof:** unit tests in checks/play-calls.test.mjs: 4 minutes with a waiter, 30 without; a call in flight or no claim exempt; the close reason is told once.
**Strings & changelog:** None (dev/test tooling only; players do not see it).

Budget: tooling

## Production files
- `trainworld/checks/play.mjs`
- `trainworld/checks/cores.mjs`
