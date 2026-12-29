### Doubt first: is this too much machinery for the goal?

**Yes.** The goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L489-L491) is only *"Nobody has to remember to restart a world run after a landing."* The plan adds a second pause mechanism, a polling wait loop with lock release/retake inside `publish`, a per-PID marker directory, and a new `paused` job status across four production files for an event that almost never happens.

**Count since 12-10** *(note: this read-only shell allows only `git grep`, `git ls-files`, and `Get-ChildItem`, so `git log` on `notes/rebuildq.json` could not be run; counts below are from [state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L620-L2524), all `.stop` files and logs in `artifacts/trainworld/rebuildq/`, and `trainworld/notes/`)*:
- **Total `.stop` files since 12-10:** 10 (all between 12-15 and 12-22; **0** from 12-23 through 12-28).
  - **Confirmed stopped for a landing (4):** `t5571-bo-w1` on 12-15 for T-6700 ([state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L1640)), `t6853-test` on 12-17 for T-6947 ([state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L1795)), `t5548-ar-cl` on 12-22 for T-7440 ([state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L2189)), and `t5548-ng` on 12-22 for T-5993 ([state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L2223)). Since T-7301 landed on 12-20, `sim/` landings no longer trigger `busy` at all.
  - **Not for a landing (4):** `t6922-harvest` (slow Geofabrik, [state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L1784)), two `t6995-ca` stops (switching to 6 cores and moving the runner, [t6995-ca-20261221-135133.log](file:///C:/Users/anita/projects/maps/artifacts/trainworld/rebuildq/t6995-ca-20261221-135133.log#L4), [t6995-ca-20261221-135420.log](file:///C:/Users/anita/projects/maps/artifacts/trainworld/rebuildq/t6995-ca-20261221-135420.log#L6)), and `t5548-fit-before3` (Anita's reboot, [state.json](file:///C:/Users/anita/projects/maps/trainworld/data/work/rebuildq/state.json#L2234)).
  - **Unclear without `git log` / transcripts (2):** `t6814-us-build` (12-17, `.stop` says `anita`, no `again` text in `state.json`) and `t6996-br` (12-20, stopped at 00:55 by `anita` and 01:25/06:00 by `STOP file`; `again` was overwritten by a later prejoin retry).
- **Times "landed" was forgotten:** **0** recorded in `notes/`, `ARCHIVE.md`, `handoff-world.md`, or `state.json` (unknown if any occurred only in chat/commit messages).

**Comparison with the smallest model** *(the pause names its owner PID and a 30-minute limit; `rebuildq.py run` stays alive while that pause is active, lifts it when the owner exits or 30 minutes pass, and restarts the stopped job; landings keep refusing as today)*:
- **What [T-7377-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7377-plan.md) adds beyond that:**
  1. Removes the early `jobRefusal` from `finish`/`land` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1599), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1870)) and puts a 30-minute wait/poll/unlock/relock loop inside `publish` ([landing.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/landing.mjs#L111-L124)) that calls `rebuildq.py` to stop running jobs automatically.
  2. Adds a new `data/work/landing-pause/<pid>.json` marker directory supporting multiple concurrent waiting landings.
  3. Adds a new non-terminal `"paused"` job status to `state.json` and `end_record` that every reader (`rebuildq.py`, `stalled.py`, `handoff.py`) has to know.
- **Does anyone need it?** No. With ~4 landing pauses in 18 days (0 in the last 6 days) and 0 recorded multi-landing pause races, nobody needs `publish` to negotiate with the queue or juggle a second lock-release protocol (a risk [T-6700-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6700-check.md#L25) already rejected). Keeping the landing refusal as-is and giving `rebuildq.py pause` an owner PID, 30-minute expiry, and list of stopped job IDs to forget/re-queue when the runner lifts it meets the goal in one file (`tools/rebuildq.py`) with zero changes to `landing.mjs`, `agent-tree.mjs`, or `stalled.py`, and no new `"paused"` job state.

---

### Plan check

1. **simpler exists:** Give `rebuildq.py pause` an owner PID and 30-minute limit (stored in `STOP` along with any job ID(s) stopped for it), have `rebuildq.py run` stay alive while that pause is live and lift it + forget the stopped record when the owner dies or 30 minutes pass, and leave `agent-tree.mjs` / `landing.mjs` refusing as today. No `landing-pause/<pid>.json`, no wait loop in `publish`, and no new `"paused"` status.
   rule: Tooling-only (no player-facing rule); exceptions: none.
2. **edit time ok** — tooling and docs only; no game, app, or sim code touched.
3. **derived state:** `paused` job status in `state.json` paired with `data/work/landing-pause/<pid>.json` markers; `job_status`, `why_not`, `exec_job.begin`, and `stalled.py` must interpret both together, and `handoff.py` `_stop()` ([handoff.py](file:///C:/Users/anita/projects/maps/trainworld/tools/handoff.py#L645-L655)) only reads `STOP`, so it would miss active landing pauses. Storing the owner PID, expiry, and job ID to resume in `STOP` avoids a second store and a new job state.
4. **visible: as asked** — nothing player-visible.
5. **limits: ok** — no fixed speed/memory numbers and no track rules; early `jobRefusal` removal in `finish`/`land` is intentional in the plan (though unnecessary in the simpler model).
6. **gaps:**
   - `checks/chain.test.mjs:298` also mocks `jobRefusal() { assert.ok(locked); }` ([chain.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/chain.test.mjs#L298)), not listed in the plan's tests.
   - `rebuildq.py` `status_data()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1106)) treats any record with `ended` as `last`, and `status()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1125)) prints `"X ago"` when `ended` is set, which a `"paused"` record would carry while blocked/ready.
   - `tools/handoff.py` `_stop()` ([handoff.py](file:///C:/Users/anita/projects/maps/trainworld/tools/handoff.py#L645-L655)) only checks `rebuildq.pause_reason()` (`STOP`), not `landing-pause/*.json`.
   - `checks/agent-tree.mjs` is at 1,968 of 2,000 lines; adding the wait/pause loop there risks tripping the 2,000-line gate.
   - New tests outside track (`test_rebuildq.py`, `landing-commit.test.mjs`) do not name the docs heading their comments will cite.
   - Done commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L215) (`unittest`, `node --test`, `gates.mjs`; verified by reading the allowlist, not running it). Folding T-8207 ([test_running_now.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_running_now.py#L305), where `tasks.TARGET_AGENTS` is 6 at [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L115)) is accurate, though T-7377 does not otherwise touch `board/`.

### Goals

- No `{goal:...}` tag on T-7377 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L489)).
- **goals: none further away** (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

VERDICT: FAIL - redo simpler: store the pause's owner PID, 30-minute expiry, and stopped job ID(s) in `rebuildq.py`'s existing `STOP` pause, keep `rebuildq.py run` alive while that pause is live so it lifts the pause and restarts the job when the owner exits or 30 minutes pass, and leave `agent-tree.mjs` / `landing.mjs` refusing as today.
CHECK: FAIL
