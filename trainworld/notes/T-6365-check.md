VERDICT: simplest
- Board side reuses `twfeedback.adminKey` in `localStorage` and `../twfeedback/builds.json` ([served.json](file:///C:/Users/anita/projects/maps/served.json#L48-L60), [builds.json](file:///C:/Users/anita/projects/maps/trainworld/tools/feedback-inbox/builds.json#L1-L39)) rather than adding a second build table or key prompt.
- Server side (not directly readable from this workspace; checked from the plan text) computes `buildBrowsers` from open-day play records and stores counts once at day close via one helper, matching `Hist` with no second live counter.

2. edit time ok
- No game or sim code is touched; changes are only in `shonei-server` and [trainworld/board/](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L229-L267).

3. derived state: none
- Open-day `buildBrowsers` is computed from play records until day close then stored once; version families are computed on render from `builds.json`.

4. visible: as asked
- No in-game player-visible changes; only Anita's local `twboard` view gains the "Players by version" box.

4b. limits: ok
- Stop rule compares response totals directly against the test pings (no fixed speed/memory threshold). No penalty, rule, or test limit removed; 0 track rule rows added or rewritten.

5. gaps: two small fixes needed, plus `shonei-server` unverified due to workspace boundary
- **Fix 1 — don't `await loadPlays()` in `board.js#load`**: the plan puts `await loadPlays()` next to `await loadLineCounts()` ([board.js](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L253-L262)). `line-counts.json` is local, whereas `loadPlays()` fetches `https://market.anita.garden/trainworld/stats?days=14` over the internet; awaiting it before `render()` will stall the whole board on load and every 2-minute `AUTO_REBUILD_MS` rebuild ([board.js](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L154), [board-boot.js](file:///C:/Users/anita/projects/maps/trainworld/board/board-boot.js#L76)) whenever the remote server is slow or offline. Start `loadPlays()` without `await` and have it call `renderPlays()` when it resolves (if `view === 'board'`).
- **Fix 2 — worktree screenshot mount for `../twfeedback/builds.json`**: `../twfeedback/builds.json` relies on `/twboard/` and `/twfeedback/` being sibling mounts ([served.json](file:///C:/Users/anita/projects/maps/served.json#L48-L60)). `localhost:8800` serves the main repo's `trainworld/board`, not a worktree, and serving only `trainworld/board` will 404 on `../twfeedback/builds.json`. Specify in the done command that the builder serves both `/twboard/` (from the worktree) and `/twfeedback/` as siblings for the screenshot.
- **Unverified (`shonei-server`)**: `read_file` on `C:\Users\anita\projects\shonei-server\trainworld_playtime.go` was refused by the sandbox (outside the `maps` workspace), so `shonei-server` line numbers, `ptPlay`/`ptDay`/`rollLocked`/`handleStats`, `cors.go:66`, and `tools/trainworld_plays.py:56-62` could not be checked against code here.
- **Readers verified on `maps` side**: [builds.py](file:///C:/Users/anita/projects/maps/trainworld/tools/release/builds.py#L13), [feedback-inbox/index.html](file:///C:/Users/anita/projects/maps/trainworld/tools/feedback-inbox/index.html#L158) and [L286-L294](file:///C:/Users/anita/projects/maps/trainworld/tools/feedback-inbox/index.html#L286-L294), [feedback.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/feedback.py#L21), [analytics/index.html](file:///C:/Users/anita/projects/maps/trainworld/tools/analytics/index.html#L153-L162) and [L607-L614](file:///C:/Users/anita/projects/maps/trainworld/tools/analytics/index.html#L607-L614), [board.js](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L253) and [L473-L486](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L473-L486), [board/index.html](file:///C:/Users/anita/projects/maps/trainworld/board/index.html#L31-L41). No deletes, no off-by-default mode, no edit pricing.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L701-L703) has no goal tag on `T-6365`, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) is affected (no game changes, no new refusals or rollbacks).

CHECK: PASS WITH FIXES
