VERDICT: simplest
Storing each rule once on [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md), computing word counts and cited files on read in [checks/track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs), and asking the completeness question in [tools/close_check.py](file:///C:/Users/anita/projects/maps/trainworld/tools/close_check.py) only when a diff touches the rules page or track/rule files avoids any review stamp, second copy, or silent written rule. Splitting free rows (T-6609) from held placement rows (T-6334 after T-6580) avoids merge conflicts with active rework trees.

2. edit time ok
No game or sim code is changed; `close_check.py` only runs at landing time, adding two `node` calls and ~5k tokens to the reviewer brief on track/rules landings ([T-6609-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6609-plan.md#L125-L126)).

3. derived state: none
Word counts and `codeFiles` are computed on read from [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md); folded IDs live once in Part C's `Folded:` line; the held-lines list lives only in the launch brief ([T-6609-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6609-plan.md#L127-L128)).

4. visible: as asked
No game code, player text, or changelog item changes; the rules page and close check are agent-only ([T-6609-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6609-plan.md#L112-L113)).

4b. limits: ok
No stop rule uses a fixed speed or memory number (`--words` is compared against master in the same run). Removed items name what held them up: [traps.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/traps.md#L20) (already run by [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L118-L128), and task G adds duplicate-ID checks to `rowIssues`) and the unbuilt 10% hysteresis clause in [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L84) (replaced by the close-check question and T8). Row limits in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8-L39) stay intact.

5. gaps: four small fixes needed
- **Missed readers of fold candidates R62 and R76:** [T-6609-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6609-plan.md#L100-L101) says R62 and R76 have no citation outside the page, but [docs/track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L407) cites `R76`, [docs/track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1913) cites `R62`, and row E26 in [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L199) cites `(R76)`. If R76 folds into R62, update E26's reference (and `track-and-service.md:407`).
- **`track-rules.mjs` `--file`/`--files` root & path matching:** The CLI in [checks/track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L80-L82) always resolves against master's `TW` root even when `--file` points to a worktree or fake test tree; pass or derive `root` for `--files` so new tree files and [test_close_check.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_close_check.py#L46-L65)'s fake tree work. Also normalize `resolveFile` paths (OS-native absolute) to match `git diff --name-only` (`trainworld/...` forward slashes), and handle missing `docs/track-rules.md` in the test fixture.
- **Task G done command:** G edits [checks/gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L118-L145), so include `node --test trainworld/checks/gates.test.mjs` alongside `track-rules.test.mjs` and `test_close_check.py`; note `wc -w` in [T-6609-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6609-plan.md#L140-L141) is not a built-in Windows PowerShell cmdlet.
- **`--rest T-6334` prerequisite:** [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L828-L830) does not yet give T-6334 `{goal:T8}` or the ~3,800-word target; rewrite T-6334 before T-6609's close check runs so `--rest T-6334` holds the remaining ~500 words.

6. goal T8 still untrue: T-6609 lands at ~4,300 words because 35 placement lines (1,353 words) are held for the track rework; held by T-6334
goals: none further away
T8 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L12)) reaches ~3,800 words once T-6334 lands after T-6580; no other goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected.

CHECK: PASS WITH FIXES
