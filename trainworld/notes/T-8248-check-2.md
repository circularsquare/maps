VERDICT: simplest

### First check points (`T-8248-check.md`)
- **T-8257 (existing track only, no second `cycle_line`):** Met. [T-8257-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8257-plan.md#L22) wraps `relay_load_lines(..., None)` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L233-L269)), which lays nothing and keeps a route only when `keeps_mend` passes (passes `check_line`, strictly quicker and shorter). The wrong "way out is kept" claim is corrected ([T-8257-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8257-plan.md#L5)).
- **T-8248 trains (single `Capacity::fill` pass, no 40-round loop, `med <= high`, `CCL`):** Met. [T-8248-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8248-plan.md#L23-L33) runs one `Capacity::fill` pass (`0.9 * fill(settled / 0.9)`, all lines level, [fill.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/fill.rs#L28-L97)), floors whole trains `>= 1` (`2` and even on two-way rings), clamps `med <= high` and `low <= med`, and leaves `CCL` at `3, 2, 1` trains.
- **T-8248 alert filter (`TroubleList.tsx` `itemsOf`):** Met. [T-8248-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8248-plan.md#L45) matches `over = m.rho > 1 || m.held` or `m.rho >= 0.9 && round(m.delayS) >= 2` ([TroubleList.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L109-L112)), reading `TrackApi::markers` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L437)).
- **T-8248 names, symbols, `save_service`, `--resave`:** Met. Symbol rules match `letterOf` ([lineLetter.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineLetter.ts#L15-L20)); `save_service` ([realauto.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.py#L1787-L1799)) strips `" first - last"` (+ optional `" express"`) using the save's own stops so `>5`-char routes recover their code; `resave` ([realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L889-L910)) also compares `line_symbol`.
- **Missing plan items (done command, budget row, docs heading):** Met in both plans ([T-8257-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8257-plan.md#L57-L59), [T-8248-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8248-plan.md#L73-L75)), with two new test-gate gaps below.

---

1. **Simplest model:**
   - **T-8257 rule:** `Each line of a real network runs its quickest round trip on the finished network; exceptions: none.`
   - **T-8248 rules:** `A new real network opens with no track over 90% full, and lines sharing a name in a city are told apart by their two end stations; exceptions: lines with 1 train (2 for a two-way ring) keep their last train (keep — otherwise the line stops); names already containing " - " or true same-end duplicates stay unchanged (keep — already disambiguated or identical).`

2. **Edit time:** `edit time ok`
   - Offline `realsave` build and `realauto.py` reporting only; no runtime edit, preview, pricing, or load path changes.

3. **Derived state:** `derived state: none`
   - Writes existing `LineData` (`path`, `back`, `trains`, `name`, `symbol`) and `_real_track.json` fields; no new cache or synced table.

4. **Visible extras:** `visible: as asked`
   - T-8257 mends the two Melbourne overshoots; T-8248 removes opening capacity alerts and disambiguates duplicate line names (Lines tab code-hiding stays in its own task).

5. **Limits / stop rules / track rules:** `limits: ok`
   - No track rule row added/rewritten, no refusal/limit loosened, no fixed speed/memory stop rule.

6. **Gaps:** `gaps: two new test-gate fixes needed`
   - **T-8257 track-test cap (gate failure):** [T-8257-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8257-plan.md#L55) puts the new Rust test in `sim/src/track/wasm/mend_tests.rs` *"under rule R21"*. Because `sim/src/track/` files are checked by `trackFile` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L152-L166)), an unnamed test fails `unnamedTrackTests`, while adding it to `R21` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L108)) fails `MAX_TESTS = 5` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11)) because `R21` already names 5 tests. **Fix:** put the test in `sim/src/real_finish.rs` (outside `sim/src/track/`, citing `// docs/architecture.md "Real networks"`) or extend an existing R21 test.
   - **T-8248 shared bullet test list:** [T-8248-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8248-plan.md#L50) says the Rust bullet copy and `letterOf` *"share one list of cases in their tests"*, but there is no `lineLetter.test.ts` on master and [T-8248-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8248-plan.md#L70-L73) lists neither a TS test file (needing a `docs/architecture.md "Real networks"` header comment per [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L182-L205)) nor `npm run test:ts --prefix trainworld/app src/game/lineLetter.test.ts` (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210)) in the done command. **Fix:** add `app/src/game/lineLetter.test.ts` and `npm run test:ts --prefix trainworld/app src/game/lineLetter.test.ts` to the plan, or drop the shared-TS-test claim.
   - *(Verified ok)* Done commands (`agent_cargo.py test --full`, `python -m unittest trainworld/pipeline/test_realauto_places.py`) are allowed for both runners ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67)); budget row **Trip figures, sim** matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L121); heading `#### Real networks` exists at [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L1073). Implementation note: in `realauto.py` `detours`, match `_real_track.json` `lines` by `"index"` rather than position, since [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L807-L858) omits non-running lines.

### Goals
- Neither `T-8257` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L567-L569)) nor `T-8248` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L378-L380)) carries a goal head tag.
- `goals: none further away` (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); no new player refusal or rollback).

CHECK: PASS WITH FIXES
