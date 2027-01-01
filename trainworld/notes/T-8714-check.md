# Plan check: T-8714 (`notes/T-8714-plan.md`)

1.
VERDICT: simplest
rule: (7) The Share dialog closes when signed out; (8) any account-scoped API response whose `accountId` changed—including from signed out to signed in—is dropped as `"moved"`; (9) continuing a cable from a station on a cable piece with one loose end goes toward that end; (10) platform click guesses at a station clear only after every in-flight click there settles and the next platform query returns; exceptions: none.
Each of 7, 8, 9, and 10 is a real fault a player can hit from the code, and each fix is the smallest:
- **7**: `ShareDialog` ([Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L504-L509)) stays open when `accountId` clears in [community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L236-L242); closing `shareAsk` when `!accountId.value` in that existing effect is 1 line.
- **8**: `api` ([account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L153-L161)) guards the `"moved"` check with `&& s`, contradicting `accountId`'s own comment ([account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L135-L136)); capturing `const who = accountId.peek()` and checking `who !== accountId.peek()` is 2 lines.
- **9**: `branch_end` ([wasm/draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L1513-L1524)) picks `dir_fwd` by dot product alone for an anchored station, refusing a >90° bend from a cable station with one loose end; checking `TrackKind::Cable` and one loose end there is ~5 lines and matches `ui-building.md:305` and [cableStart.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cableStart.ts#L35-L40).
- **10**: `settlePlatform` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L760-L775)) decrements `g.n` on every platform of the station, clearing the second click's guess when the first click settles; replacing per-platform `n` with one count per `(line, station)` is simpler and removes redundant `askPlats()` calls in the loop.
- **5 & 11 rightly closed**: opening another save reloads the page via `switchGame` / `switchNow` / `reloadIntoGame` ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L309-L350)), so #5 cannot happen across different saves; #11 is a rare 0.5-only edge case (1 stopped line in 27,637).
- **4 rightly split**: `TurnEnd::at` ([wasm/platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L169-L172)) returns `None` when trains stop on the way out (`x.side == side`) and turn past (`!turned`), and showing signs there needs a UI/R93 decision on the lit button.

2. edit time ok
#9 reads `edge_kind` and two `port_count`s on one piece; the others are UI/network only.

3. derived state: none
#10 simplifies `platGuess` from per-platform `{ on, n, asked }` to one waiting counter per `(line, station)`.

4. visible: as asked; controls: none new.

5. limits: ok
No fixed speed/memory limits, 0 track rule rows changed, #9 removes a refusal (`Issue::Cable { why: "Branch" }`) that contradicts `ui-building.md:305` and R116.

6. gaps: none
- Minor note in Readers: `account.ts:750` (`trainworld/ping`) is also a signed-out `api` call without `auth: false`/`anyAccount`, though it is fire-and-forget and already swallows errors.
- Production files block is complete (`account.ts#api`, `account.test.ts#*`, `community.ts#shareAsk`, `stopMarkers.ts#guessPlat#settlePlatform#askPlats#platGuess`, `draw.rs#branch_end`, `edit_table_tests.rs#t7883_what_a_cable_refuses`).
- Tests: #7 and #8 extend [account.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.test.ts#L165-L290); #9 extends `t7883_what_a_cable_refuses` ([edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L1461), named by R116) with an explicit premise check; #10 uses 1 game run with a 2-run fallback.
- Done commands (`npm run test:ts --prefix trainworld/app src/game/account.test.ts`, typecheck, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7883_what_a_cable_refuses`) are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279) and fit the "App logic" budget row.

## Goals (T-8714)
- No goal id in head tag; #9 advances Track 4 by removing an unwarranted cable refusal.
- goals: none further away.

CHECK: PASS
