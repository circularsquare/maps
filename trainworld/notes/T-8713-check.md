# Plan check: T-8713 (`notes/T-8713-plan.md`)

1.
VERDICT: simplest
rule: A stop remembers whether the game (Auto), Exact stops (Held), or the player (Pinned) set its platform; Exact stops only toggles between Auto and Held and never touches Pinned; exceptions: none.
Adding `Pin::Held` to `Pin` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L58-L61)) is simpler than threading `LineData::exact` into ~45 `RunStop::is_pinned()` readers, and fixes all platform picks rather than only 1-platform Terminal ends. Old saves convert once on load in `read_lrs1` / `read_lxs2` / `migrate_runs` with no second model kept beside it.

2. edit time ok
Only `set_line_exact` ([wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L153-L159)) and `RunStop::hold` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L277-L282)) check one extra enum variant on stops they already walk.

3. derived state: none
The pin state is stored once on `RunStop::pin` and `line_visits` ([wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L200-L212)) continues emitting `0`/`1` via `is_pinned()`.

4. visible: Platforms clicked while Exact stops is on stay picked after Exact stops is turned off (already flagged in "Not asked for" and waiting on Anita in `TASKS.md:94`, reversing the 2026-12-03 clause in [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L117)); controls: none new.

5. limits: ok
No fixed speed/memory numbers, no removed penalties or refusals, 0 track rule rows added/changed (R48 and R93 stay true).

6. gaps: three code/test gaps to fix before launch:
- **`send_past` clobbers `Held` to `Pinned`**: the plan updates `passed_as` ([wasm/passed_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/passed_end.rs#L25-L37)) to keep `s.pin`, but `send_past` ([wasm/passed_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/passed_end.rs#L51-L58)) discards `stop.pin` and calls `move_visit` ([wasm/platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L728-L736)), which calls `pin_to` and forces `Pin::Pinned`. On an Exact line with an unpicked (`Held`) Terminal end, clicking the arrow then taking it off and turning Exact off would leave only 1 sign lit instead of 2 (breaking `an_arrow_at_a_terminal_is_a_stop_like_any` for `clicks == 0` at [plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L1319-L1320)). Preserve `stop.pin` in `send_past` and add `trainworld/sim/src/track/wasm/passed_end.rs#send_past` to Production files.
- **Unlisted failing assertions in `exact_tests.rs`**: `t7152_exact_toggle_unrouted_and_stop_passed` asserts `rs.pin == Pin::Pinned` on stops held by `settle_auto` ([exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L1226)) and after `stop_passed` ([exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L1237)), both of which call `s.hold()` and will now be `Pin::Held`. Add both to "Expected results that change" and `trainworld/sim/src/track/wasm/exact_tests.rs#t7152_exact_toggle_unrouted_and_stop_passed` to Production files.
- **Unlisted failing assertion in `plats_tests.rs`**: `older_saves_keep_the_platforms_ends_used` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L743-L749)) sets a picked end (`Pin::Pinned`), clears `s.lit = 0`, and asserts `look(&old(&t, LIT_LEVEL - 1), l) == picked`. Because `look` compares `line_runs` (including `pin`) and `LIT_LEVEL - 1 < HELD_LEVEL` converts `lit == 0` Exact stops to `Pin::Held`, line 749 will fail. Add it to "Expected results that change".
- **Checked and ok**:
  - All other readers/writers of `pin` match the plan: saves (`write_lrs1`/`read_lrs1`/`read_lxs2` in [late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L155-L330), `migrate_runs` in [migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L490-L515)), sharing (uses `LRS1`), `copy_line` ([wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L281-L326), clones `LineData`), and undo (`Op::Line` clones `LineData`).
  - Old-save conversion does not pick platforms nobody picked: `RunStop::hold` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L278)) already strips a game-made list of 1 (`lit = 0`), and saves `< LIT_LEVEL` expand flag 32 to `u16::MAX` ([late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L297-L300)), so on `< HELD_LEVEL` saves an Exact stop only has `lit.count_ones() == 1` when the player picked it.
  - `.tw-trees/linemarks` adds `T-8689.level` ([T-8689.level](file:///C:/Users/anita/projects/maps/.tw-trees/linemarks/trainworld/sim/save-levels/T-8689.level)) with no overlap in `runs.rs`/`late.rs`.
  - Done command `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279) and matches the "Trip figures, sim" budget row.

## Goals (T-8713)
- No goal id in head tag; advances Track 6 ("Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits").
- goals: none further away.

CHECK: PASS WITH FIXES (fix `send_past` in `passed_end.rs` and add it to Production files; add `exact_tests.rs:1226,1237` and `plats_tests.rs:749` to Expected results that change, and `exact_tests.rs` to Production files; wait on Anita's yes and T-8689 landing).

---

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
