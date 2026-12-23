VERDICT: simplest

1. Simpler model & rule:
   - Single ledger (`cores.json`), no dual model or caller changes; adds per-row measurement keys (`cpu`, `seen`, `idle`) and `owner`/`owner_born` for no-pid claims, and skips `idle >= 600` in `claimed()` ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L343-L346)).
   - rule: A claim whose processes have done nothing for 10 minutes stops counting against the cap, and counts again as soon as they work; exceptions:
     - `claude.exe`, `agy.exe`, `codex.exe` ignore their own CPU and count only descendants — **keep** (without it, an idle talking agent keeps its hand claim alive).
     - No-pid claims with no `TW_CLAIM_PID` and no `claude.exe` ancestor keep only the 6-hour limit — **keep** (unmeasurable standalone shell claims).
     - Detached jobs claimed without `--pid` stop counting after 10 minutes — **keep** (no parent link; stderr tells caller to pass `--pid`).
     - Child claims nesting inside an idle outer claim use the plain sum of `cores` ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L423-L430)) — **keep** (otherwise a child inside an idle claim gets granted 0).
     - Non-Windows or failed `NtQuerySystemInformation` snapshot leaves all claims counted — **keep** (safe fallback).

2. edit time ok
   - Tooling only (`cores.py` and tests); no game, sim, or app edit path is touched.

3. derived state: none
   - `cpu`, `seen`, `idle` are persisted measurement history (cannot be recomputed from current state), and `owner`/`owner_born` are recorded once at claim time like `pid`/`born`.

4. visible: as asked
   - Tooling-only ledger change; nothing player-visible.

5. limits: ok
   - The 50 ms snapshot target ([T-7551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7551-plan.md#L100)) adjusts polling spacing for a new Windows API call with no master equivalent, and the 5% line ([T-7551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7551-plan.md#L101)) is a calibration check that stops and reports if no single threshold separates real work from an idle session. No penalty, refusal, or test limit is loosened; not a track change.

6. gaps:
   - **Fix 1 — Protected bookkeeping files cannot be edited by the worker:** [T-7551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7551-plan.md#L109-L113) and [T-7551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7551-plan.md#L122-L127) assign `CLAUDE.md` and `trainworld/DECISIONS.md` to the worker and say to copy all four files from the worker's tree. Both are in `BOOKKEEPING_FILES` ([twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L43-L47)) and blocked for workers ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L210), [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L192), [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L73), [tree_guard.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/tree_guard.py#L28)). Have the worker edit only `cores.py` and `trainworld/tools/test_cores.py`; the orchestrator applies the `CLAUDE.md` and `trainworld/DECISIONS.md` edits in the main tree at landing (keeping the `DECISIONS.md` entry <= 50 words with a source tag like `(Anita, T-7551)` for [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1658-L1662)).
   - **Fix 2 — `report_pruned()` message when a no-pid claim's `owner` dies:** [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L373-L377) branches only on `c.get("pid")`, so a no-pid claim pruned because its `owner` exited ([T-7551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7551-plan.md#L39-L40)) would wrongly print `older than 6 h with no pid`. Add a branch for `owner` gone.
   - **Fix 3 — Measurement commands under the worker allowlist:** `venv\Scripts\python.exe -m unittest trainworld/tools/test_cores.py` and `python cores.py list` are allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L276-L280), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L480-L486)), while `python -c` is refused ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L9)). State in the brief that the snapshot timing and CPU-share measurements ([T-7551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7551-plan.md#L99-L101)) run via a script in the worker's scratch folder (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L285), and under `bench_hold.ps1` per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L609-L612)).
   - Verified master claims and callers: `claimed()` must skip `idle >= 600` in both its unpooled and pooled branches so [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L535-L536) sees lent cores; [board/build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py#L223-L227) and [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L365-L375) parse the updated `list` output; [isochrone/tools/terrain/launch.py](file:///C:/Users/anita/projects/maps/isochrone/tools/terrain/launch.py#L13-L14) and [liveddensity/run_epochs.py](file:///C:/Users/anita/projects/maps/liveddensity/run_epochs.py#L70) pass `--pid`; [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L460) drops after 8 s quiet; [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L808) refuses changes outside `trainworld/`; [board/watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L85) has `BUSY_POLL = 60`; existing [test_cores.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_cores.py#L1-L334) tests still pass.

## Goals

- No `{goal:...}` tag on `T-7551` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L846)).
- goals: none further away

CHECK: PASS WITH FIXES
