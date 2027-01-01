VERDICT: simplest

1. Simplest model: reuses `TurnEnd`, `station_platforms`, `reach_row`, `plan_click`, and `platsFrom` with no new WASM fields or parallel path ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L154-L232), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/smallfix/trainworld/app/src/map/stopMarkers.ts#L747-L763)).
   - rule: At a Terminal where trains stop on the way out and turn farther on, the platform they stop at keeps its lit arrow and every other platform gets a turn back sign, and clicking a sign moves the stop there and turns trains on it; exceptions: a Terminal with one platform gets no sign (keep — its only platform is the lit arrow that removes the stop, and turning on that platform takes two clicks only when another platform exists; settled by orchestrator 01-01).

2. edit time ok
   - One scan of `paths[1 - r]` inside `TurnEnd::at`, only when `x.side == side && terminal && !d.exact && !turned` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L168-L172)). No whole-world scan or skipped cache.

3. derived state: none
   - `TurnEnd`, `line_turn_signs`, and `station_platforms` compute on read; `guessPlat` only updates the existing optimistic click map ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/smallfix/trainworld/app/src/map/stopMarkers.ts#L747-L763)).

4. visible: as asked (keeping the lit arrow on the stop's own platform was settled by the orchestrator on 01-01 in [T-8716-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8716-plan.md#L3); no new text).
   - controls: none new

5. limits: ok
   - No fixed speed/memory numbers, no refusal or penalty loosened, 0 track rule rows added/removed (`R93` in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L137) stays true as written).

6. gaps: 4 small fixes needed before launch:
   - **`past` definition in `TurnEnd::at`**: Plan item 1 says "`past` becomes 'trains don't turn here'", but `turned` is `x.lit != 0 || turns(r)` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L170)). Define `past` as `!turned` (`made[r][i].lit == 0 && !turns(r)`), not `!turns(r)`, so an existing `x.lit != 0 && !turns(r)` stop does not flip `past` to `true`.
   - **`guessPlat` cross-side guard**: Plan "Deletes" ([T-8716-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8716-plan.md#L69)) says to delete `guessPlat`'s two separate same-side/other-side tests, whereas item 4 ([T-8716-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8716-plan.md#L28)) rightly restricts cross-side `moves` to stations with signs. Keep `const signs = rows.some((r) => !!r.turn); const goesOut = ((q.side === side || signs) && moves) || (on && !!q.turn !== !!p.turn);` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/smallfix/trainworld/app/src/map/stopMarkers.ts#L756)), or a normal two-way middle station (no signs) will dim the opposite side's lit button on a same-side move.
   - **`Production files` incomplete for `stands_at_east`**: Changing `stands_at_east`'s signature ([T-8716-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8716-plan.md#L56)) also touches its callers `an_arrow_without_room_to_turn_is_refused` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L1173)) and `an_arrow_at_a_terminal_is_a_stop_like_any` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L1275-L1336)). Either add both to `Production files` or keep `stands_at_east`'s signature unchanged and assert the 1-sign case directly in `an_arrow_stands_beside_the_signs`. (Also minor: `platforms.rs:1925` is an unlisted `TurnEnd::at` caller in the Readers table.)
   - **Done command & game-check instruction**: Since `stopMarkers.ts` is edited, add `npm run check --prefix trainworld/app` (and `agent_cargo.py wasm` before the game check) to Done ([T-8716-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8716-plan.md#L61)), and add the 2-run fallback instruction for the `guessPlat` game check. (`agent_cargo.py test --full` is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279), and extending `an_arrow_stands_beside_the_signs` under `t6901_any_marks_the_platforms_it_uses` adds 0 unnamed track tests.)

## Focus checks
- **Empty where signs show today**: Yes — `turned` excludes turning ends; where trains stop on the way back (`x.side != side`), `paths[1 - r]` starts at `s` leaving toward the rest of the line and does not arrive at `s` by `1 - x.side`. (Provided `past` is `!turned`.)
- **Through station (not a Terminal)**: Cannot get signs — gated by `terminal` (`TERMINAL` upgrade) and `run.last()` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L167-L176)).
- **Click path (undo, Exact stops, 1-platform Terminal)**: Clicking a new sign takes `TurnEnd::clicked`'s existing `past` branch (`move_visit` + `s.light(own)`) and `EditKind::Light` in `plan_click` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L225-L228), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1700-L1702)), so crossovers, `NeedCrossovers`, and undo match today's signs. Exact stops is excluded (`!d.exact`, and `platOn` ignores `guessed` in Exact mode). A 1-platform Terminal gets `clicked() == None` on its only platform, so `line_turn_signs` emits no row and no signs show.
- **Guessed look**: Matches the answer for all three clicks (lit arrow, unlit sign, unlit return arrow) once `guessPlat` keeps the `signs` guard on cross-side `moves`. (Checked against `.tw-trees/smallfix` and `.tw-trees/linemarks`; T-8689 does not change `guessPlat` or `line_turn_signs`.)
- **Production files**: Complete except for the two extra `stands_at_east` callers in `plats_tests.rs` noted above.

## Goals
- goals: none further away (Track 6 holds: a clicked sign is a picked platform; no new refusals or rule rows).

CHECK: PASS WITH FIXES
