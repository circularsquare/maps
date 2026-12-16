VERDICT: simplest
- Reuses `Part::stage` ([world.rs:238-251](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L238-L251)) and the existing `put_back_run` restart path ([history.rs:682-695](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L682-L695), [history.rs:721-766](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L721-L766)) with two more stage values, and gates the split on Step 1's measurement so a dominant (>60%) sub-part gets sped up instead of split.

2. edit time ok
- No new scan, loop, or whole-save work; adds two `setTimeout(0)` yields per owed run (never in front of a click). Keyed caches (`gap_cache` at [gap_pass.rs:443-454](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L443-L454), `timing_keys`/`timing_memo` at [timing.rs:443-446](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L443-L446)) remain intact across restarts.

3. derived state: none
- Between the new stages, `gap_moves` writes derived moves via `set_eff` (stripped via `moves::player(&cur)` on re-run, [gap_pass.rs:475-478](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L475-L478)) and `timing::retime` updates variants keyed by `cluster_key` + `state` ([timing.rs:443-446](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L443-L446)); no new state must be kept in sync.

4. visible: as asked
- Later clicks on running track confirm faster with identical maps, lines, timetables, and figures; `SETTLE_PIECES` ([clockFollowUp.ts:89](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L89)) is `i18n-ignore` diagnostic text only.

4b. limits: Step 1 stop rule uses a fixed speed number ("under 15 ms natively", [T-4442-plan.md:36](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan.md#L36)) instead of comparing within the same run; no penalty, rule, or test limit is removed.
- The plan's own line 12 notes T-4449 cut native `retime` to `13-19 ms`, so a 14 ms native timing piece can still be 100+ ms in WASM. Replace the fixed 15 ms floor with a same-run relative check (e.g., timing's share of the whole owed settle or vs the other settle pieces in the same probe).

5. gaps: `answer_tests.rs:359` will break (`steps` becomes 5, not 3); `settle_owed_step` is missing from the Readers table; Step 1 omits disabling `gap_pass::CHECK`.
- **Breaking test missed:** [answer_tests.rs:355-359](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L355-L359) asserts `assert_eq!(steps, 3, "begun again: services, weekend copy, settle, then the timing");` over `while c.settle_owed_step() { steps += 1; }`. Splitting timing into 3 pieces makes `steps == 5`, contradicting the plan's "message only" ([T-4442-plan.md:68-69](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan.md#L68-L69), [T-4442-plan.md:118](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan.md#L118)) and "Every existing test passes unchanged" ([T-4442-plan.md:125](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan.md#L125)). Update the assert to `5` (and list `settle_owed_step` in the Readers table).
- **Probe guard omitted:** `gap_pass::CHECK` defaults to `true` in `#[cfg(test)]` ([gap_pass.rs:976](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L976)), running `check_whole` inside `gap_moves` ([gap_pass.rs:463-466](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L463-L466)). Explicitly require the `GapCheckGuard` (`gap_pass::CHECK = false`, as in [scan_tests.rs:73-79](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L73-L79)) in Step 1 so `rt.gap_moves` isn't inflated and falsely trips the >60% stop rule.
- Other readers (`Part::stage`, `RATES_SET`, `owed_piece`, `services_time`, `retime`, `owed_rejoins`), done command, fixture, and train charging ([edits.rs:206-225](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L206-L225)) match master; no new off-by-default mode is added.

6. goal P1 still untrue: later clicks on Asia still wait behind one timing part (50-90 ms guessed) plus any page-side/other laps, and Delete line/New line/Construct/passageways are not yet answered at once; held by T-4442, T-4451.
goals: none further away
- Checked against [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) and [TASKS.md:106-112](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L106-L112).

CHECK: PASS WITH FIXES
