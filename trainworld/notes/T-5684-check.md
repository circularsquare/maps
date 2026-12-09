1. **VERDICT: simplest** (with the Section 11 follow-up split justified).
2. **edit time ok**
3. **derived state: none**
4. **visible:** Adding or removing a stop no longer reorders other stops (including one-way stations on edits and loads), a stop click can now choose a partway reversal when it is faster in real cycle time, and Sort stops now shows on any open non-exact line whose trains reverse partway.
4b. **limits: ok**
5. **gaps:** Two real gaps (one wrong restated-test assert, one UI loop-check bug) and two minor omissions; readers, fixture, and worker done commands otherwise check out.

---

### Findings

1. **Simplest model (`VERDICT: simplest`)**
   - Storing stop order once in `d.runs` and deleting `legs::ordered`, `legs::straightened`, `legs::straighten_legs`, and `route_search::straighten` routes every simple line through the exact same stop-to-stop hint path hand-ordered lines already take ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1295-L1318)).
   - Splitting off the `autofill_in` skeleton / loop-palindrome refactor ([T-5684-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L395-L413)) is justified: combining them pushes the landing over 150 min and mixes a clean rule change with an open design question (whether `CycleInput::route`'s lap 0 reads out-and-back as a palindrome for T-1273).

2. **Edit time (`edit time ok`)**
   - No whole-world scan, loop over stops/pairs/lines, or skipped cache is introduced. Simple-line commits (`edited_stops`), priced click/hover candidates (`simple_split`), and save loads (`saves.rs:152`) each drop `legs::ordered` and/or `straighten`.
   - Guarded by comparing `edit_scans_real_nyc` ([scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L39-L104)) scan counts (`"order"`, `"drop end stop"`, `"stop hover"`, `"stop click"`) before and after in the same tree.

3. **Derived state (`derived state: none`)**
   - Removes a derived state (stop order re-derived from track on every edit and load). `LineData::hand` stays as a stored flag for Sort stops visibility after drag, not derived state.

4. **Visible changes**
   - The plan already flags the one consequence beyond Fable's two reslice asks: because T-5685 removed the 300 s reversal charge and this landing removes post-edit `straighten`, a stop click can now pick an order that reverses partway when that is genuinely quicker (e.g. `detour_fixture`), and Sort stops now appears on any open non-exact line with partway reversals ([T-5684-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L26-L30), [L417-L425](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L417-L425)). Needs the one-line ack noted in "For the orchestrator".

4b. **Limits & stop rules (`limits: ok`)**
   - No fixed speed or memory numbers: the scan stop rule compares before/after counts in the same tree, and seconds are explicitly not a stop rule ([T-5684-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L365-L367)).
   - Every removed penalty/rule/repair (`straighten`, `legs::ordered`, `straighten_legs`, `set_line_exact` hand-marking) is accounted for with what it held up and what holds it now ([T-5684-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L275-L287)); no test budget is raised.

5. **Gaps**
   - **Wrong restated-test assert in `t5420_load_repair_leaves_unrelated_unjoined_line` ([oneleg_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L1033-L1065)):** The plan ([T-5684-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L196)) says *"R and U are saved as they are, and the test asserts both load exactly as saved: stops, path, `line_back`."* That will fail on U: U is deliberately saved with `line_back = None` ([oneleg_tests.rs:1040](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L1040), [L1059](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L1059)), and load fills its missing return ([oneleg_tests.rs:1064](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L1064): `assert!(b.w.net.line_back[u as usize].is_some(), "load fill completes U's missing return")`). Assert stops, path, and `line_back` unchanged for R, and keep U's existing asserts (saved `line_path` kept, `line_back.is_some()`).
   - **UI loop check in Step 5 ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L1008)):** The plan uses `st.loop === null` ([T-5684-plan.md:142](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L142)), contradicting [LineInspector.tsx:614-615](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L614-L615) (*"every stop edit is of the plan (`plan`, `lp`, `planLoop`), never of the part its trains run (`l.stops`, `st.loop`)"*). On a partly-built loop whose running segment is open, `st.loop` is `null` while `planLoop` is `true`, and `sort_stops` ([lines.rs:101](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L101)) is a no-op on closed `d.stops`. Use `!planLoop` instead of `st.loop === null`.
   - **Minor reader omission (`REVERSAL_INSERT_M`):** Section 3 ([T-5684-plan.md:258](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5684-plan.md#L258)) omits [route_search.rs:695](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L695) (`best_slot_among`'s fast path), which reads `REVERSAL_INSERT_M` directly rather than through `order_cost`. (No code impact here since `REVERSAL_INSERT_M` stays.)
   - **Minor stale doc (`refill`):** Step 1.3 updates `removal_runs`'s doc at [lines.rs:1408-1410](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1408-L1410) but misses the matching phrase *"ordered as a stop edit orders them"* on `refill` at [lines.rs:1420](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1420).
   - **Verified clean:**
     - All other readers of `edited_stops`, `edited_stops_memo`, `legs::ordered`, `legs::straightened`, `legs::straighten_legs`, `straighten`, `keeps_order`, `hand`, and `simple_split` match `git grep` on master.
     - The other six restated tests (`stops_along_a_way_round_run_straight`, `an_exact_line_keeps_its_order`, `a_line_edited_while_exact_and_switched_back_survives_a_save`, `same_line_every_order`, `t3565_leg_end_straightened`, `a_terminus_past_a_one_way_loop_goes_as_its_stop_would`) have sound new asserts, with stop rules covering any surprise break.
     - Fixture `scenes::straight(2, 4000.0, ...)` ([scenes.rs:413-424](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L413-L424)) matches Step 6.1; `detour_fixture`, `pair`, and `pair_wide` match.
     - All done commands in Section 9 (`agent_cargo.py test`, `npm run check --prefix trainworld/app`, `node trainworld/checks/track-rules.mjs --enforce`, `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5684-plan.md`, `changelog.py add`) are permitted for a worker under [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L70-L76) (`changelog.py` is not in `REFUSED_SCRIPTS`; `track-rules.mjs` and `gates.mjs` are in `checks_scripts()`).
     - `## Deletes` (`symbols: straighten_legs`, `net lines: <= -40`) is satisfied (all 4 non-note hits of `straighten_legs` are removed; non-test source diff is roughly -90 lines), and drafted R47 (19 words, 0 conditions) satisfies [track-rules.md:46](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L46).

6. **115-minute estimate for a Neon builder:** Realistic (expect ~100–125 min). The production edits are small and mechanical on a proven path, and once the `t5420` `line_back` assert and `!planLoop` condition are fixed in the brief, there are no design calls left; most of the clock is the seven test updates, two `edit_scans_real_nyc` runs, and `agent_cargo.py test --full`.
