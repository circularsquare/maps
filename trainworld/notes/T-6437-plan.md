# T-6437 plan: lengthening a platform moves the crossovers in its way

**Her answer 12-13 ~20:10 (ask -120):** a crossover no line uses is removed by the lengthen with no refund, not laid again: "6437: ok sure can remove it."

Her answer (12-13 ~19:50) to the old-save question of the previous plan, verbatim: "yep. sorry actually lets just
try to move all crossovers, including ones players laid. that'll be simpler and i think its not that big of an issue.
if this reverses an earlier decision, thats fine."

Rewritten 12-13 against master 2623bbc7f (T-6340 and T-6410 landed). Read-only: nothing was run.
Paths are under `trainworld/sim/src/track/` unless they say otherwise. Suggested retitle: "Lengthening a platform
moves the crossovers in its way".

## Cause (unchanged from the previous plan, shortened)
- `lengthen_op` (wasm/stations.rs) already drops the crossovers a longer platform reaches and re-lays each affected
  line (`lay_line`, the shared turnback search), but only those `is_auto_turnback` finds in `placed_turnbacks`, and
  never a Terminal's scissors (`CrossoverUsers.scissors`). Anything else at the reached joint stays a junction and
  `room_issue` refuses: "The platform would reach a junction."
- Her Niigata crossovers were built before T-6340, so they reload unmarked, the same as drawn ones, and stay put.
  Middle stations hit it too: a line extended past its old end leaves the old built turnback behind.

## Simplest model and invariant
- **Invariant:** with automatic crossovers on, a lengthen never stops at a crossover. Every crossover across a track
  bundle that the longer platform reaches is removed, whoever laid it, Terminal scissors included, and each line that
  used it is re-laid by the shared search (its turnback, crossing or scissors past the new end). It refuses only when
  a line that ran would no longer run (`NoRoomForCrossovers`, as now), or at a real junction, flat crossing or station.
- "Crossover" is the network's own test, `Network::crossover_host_chain(xo).is_some()` (a single running beside a
  host bundle between two of its tracks). Tail merges and branches are not crossovers and still refuse.
- The game no longer needs to know who laid a crossover to lengthen past it, so there is no save level, no old-save
  fill and no save change. `wasm/saves.rs#load` is **not touched** (tree t6305 is clear of this task).
- **Why nothing simpler works:** the code already does the move; the only thing in the way is the filter. Removing
  the filter is the whole fix. Keeping the automatic/player split (previous plan) needed a save level and still left
  drawn crossovers refusing, which she has now dropped.
- **The automatic mark stays for its other readers**, none of them about lengthening: cleanup of unused planned game
  crossovers (`is_blueprint_turnback` in `sketch_cleanup_turnbacks`, `finalize_line_crossovers`, the edit cleanup in
  wasm/crossovers.rs), R63's drop list (`droppable`), the save's bit 9 (`TrackApi::save` `auto_xos`), and the record
  `drop_turnback_ops` uses to restore a game turnback's two-way stub and station pin. A drawn crossover has no record,
  so its drop restores nothing, which is right: the game set no ways for it.

## Steps
1. **Probe her save first (stop rule).** The orchestrator copies `C:\Users\anita\Downloads\trainsworld-niigata-day-26.save`
   to `artifacts/trainworld/scratch/t6437/` and lists it under "Her saves" in docs/test-scenes.md ("plain double
   line, island stations for 10 cars; lengthening stops at 11 cars at a crossover"). An `#[ignore]` test
   `t6437_her_niigata_save_lengthens` loads it with `mend::mend_tests::load_real` and, for each rail station, tries
   lengthening by 2 cars (undo or reload between tries), printing: refused at a joint holding only crossovers, refused
   for anything else, accepted. Run it on master before any code. **If no station is refused at a crossover, stop and
   report**: the cause is something else. After the fix, every station of the first group lengthens and every line
   that ran still runs (`runs_join`), and the second group is unchanged from master's count in that run.
2. **wasm/stations.rs `reached_turnbacks`** (rename `reached_crossovers`): keep a reached joint's port when
   `crossover_host_chain` accepts it, in place of `is_auto_turnback`.
3. **wasm/turns.rs `crossover_users`:** return the lines per crossover (a map), built in one pass over the rail
   lines: every crossover single on either stored run, plus `line_scissors` for lines with a Terminal end (the guard
   master has), so a line is re-laid when its scissors go. Delete `CrossoverUsers` and its `scissors` set.
4. **wasm/stations.rs `lengthen_op`:** drop the Terminal-scissors skip; gate on `turnbacks_enabled` (delete
   `can_move_turnbacks`, whose other half, "any automatic crossover exists", is what stopped her save from trying).
   **`platform_cost`:** the same gate swap; it already shares `lengthen_op` and `replacement_charge`.
5. **Tests,** in wasm/tests/reach_tests.rs (Fixtures below):
   - `t6437_drawn_crossover_turnback_moves` (replaces `t6315_drawn_crossover_stays_put`): `terminus_track` with an
     island End station of 10 cars (`TEMPLATE_ISLAND`, her shape) and a far station; draw a crossover just past End
     (`draw_xo`), `construct_all`, then a line. The line turns on the drawn crossover. Lengthening End by 2 cars
     succeeds; the drawn crossover is gone; the line's crossovers are all past the new end and it `runs_join`; the
     charge equals `platform_cost`'s quote.
   - `t6437_terminal_scissors_move` (replaces `t6315_terminal_scissors_stay_put`): `terminus_line(false)` with the
     TERMINAL upgrade, lengthen End to 300: succeeds, the line still has its scissors (3+ crossovers), all past 304 m,
     and runs.
   - `t6437_middle_station_drops_the_old_turnback`: double line, island stations A, B, C; the line runs A-B and is
     finalized (a built turnback past B), then A-B-C and finalized again. Lengthening B by 2 cars succeeds, the old
     turnback is gone, the line runs.
   - Unchanged and must still pass: `t6315_automatic_crossovers_off_keeps_the_planned_junction`, all `t6340_*` and
     `t6410_*`, `platform_room_refusals_name_what_is_reached`.
6. **Docs:**
   - docs/track-rules.md **E32**, rewritten: "With automatic crossovers on, lengthening removes every crossover in its
     way, the player's and Terminal scissors included, re-lays the lines that used them, charges full replacement
     price and refuses, naming the affected station or stations, only when a line that ran would no longer run."
     Code: drop `is_auto_turnback` and `wasm/saves.rs save, load`; add `compile.rs crossover_host_chain`. Check: swap
     the two t6315 tests for the three t6437 ones.
   - docs/track-and-service.md, lengthening paragraph: delete "Crossovers the player drew and Terminal scissors stay
     in place."; the E32 sentence before it says "move any crossover".
   - DECISIONS.md, Track: "2026-12-13 (Anita, on T-6437): lengthening a platform moves every crossover in its way,
     including ones players laid and Terminal scissors, in every save ('lets just try to move all crossovers,
     including ones players laid. that'll be simpler'). Reverses E32's exceptions and her 12-12 'build with it for
     now and discuss later' (a-2026-12-12-97), under which built crossovers kept refusing. A crossover no line uses is
     removed. The automatic mark stays for cleanup, R63 drops and the save." In Fares and money, the T-6340 entry's
     "a built automatic crossover" becomes "a built crossover".

## Rule rows this reverses
- E32's scope "automatic crossovers except Terminal scissors" (and `t6315_drawn_crossover_stays_put`,
  `t6315_terminal_scissors_stay_put`).
- track-and-service.md "Crossovers the player drew and Terminal scissors stay in place."
- Her 12-12 call on a-2026-12-12-97 as recorded (built crossovers keep refusing). D2 stays: a Terminal still gets its
  scissors, laid again at the new throat. E28 and R63 are untouched (a lengthen's drop is not a player removal).

## Deletes
- `can_move_turnbacks` (wasm/turns.rs), `CrossoverUsers` and its `scissors` set (and the re-export in
  wasm/crossovers.rs, the import in wasm/stations.rs), the scissors skip in `lengthen_op`, the `is_auto_turnback`
  filters in `reached_turnbacks` and `crossover_users`.
- Tests `t6315_drawn_crossover_stays_put` and `t6315_terminal_scissors_stay_put` (replaced, rule reversed).
- From the previous plan, never built: `AUTO_MARKS_LEVEL`, save-levels/T-6437.level, the old-save fill in `load`.

## Readers, from a search
- **`is_auto_turnback`** (wasm/crossovers.rs:1457), owner `TrackApi.placed_turnbacks` (wasm.rs:100):
  wasm/crossovers.rs:1454 (`is_blueprint_turnback`, stays), wasm/saves.rs:397 (save bit 9, stays),
  wasm/stations.rs:1503 (`reached_turnbacks`, changes), wasm/turns.rs:168 (`crossover_users`, changes). Tests:
  reach_tests.rs:229, :258, :276, :296, :302 (they check re-laid crossovers are the game's; still true).
- **`is_blueprint_turnback`** (unchanged): wasm/crossovers.rs:1790, :1982, :2363, :2380; wasm/turns.rs:202, :821.
- **`can_move_turnbacks`** (wasm/turns.rs:159): wasm/stations.rs:1528 (`lengthen_op`), :1899 (`platform_cost`).
- **`crossover_users` / `CrossoverUsers`** (wasm/turns.rs:164, :25): wasm/stations.rs:4, :1524, :1534, :1537
  (`users.scissors`); re-export wasm/crossovers.rs:15. Only `lengthen_op` calls it.
- **`reached_turnbacks`** (wasm/stations.rs:1489): wasm/stations.rs:1530, :1899.
- **`drop_turnback_ops`** (wasm/turns.rs:704; record read :716): wasm/stations.rs:1547, wasm/turns.rs:824.
- **`crossover_host_chain`** (compile.rs:641, read only): capacity.rs:956, compile.rs:773, net/conns.rs:262,
  net/cycle.rs:1168, net/derive.rs:422, :426, stubturn.rs:92, wasm/crossovers.rs:526, world/impact.rs:237.

## What the player will see
In any game, old or new, lengthening a platform up to a crossover now moves it instead of stopping with "The platform
would reach a junction": a crossover the game laid, one you drew, or a Terminal's scissors. Each line that used it
gets its turnback laid again past the new end, charged at full price as today. Her Niigata stations lengthen past
11 cars. A track branching off, a flat crossing or another station still stops it, and so does a line that would lose
its only turnback. No new text. One changelog item: area track, `--fix`, "Lengthening a platform moves any crossover
in its way, including ones you drew and Terminal scissors, instead of refusing" (`--note "fixes T-6340 for older
saves"`).

## Not asked for
- **A crossover no line uses** (drawn, or a turnback left behind by an extended line) is removed by the lengthen, with
  no credit for it (her 12-12 pricing). The alternative is laying it again on the same two tracks past the new end,
  which needs new placement code. OK to remove? I'd say yes and not hold the landing for it: it is the simplest
  reading of "move", and a crossover no train uses does nothing.
- Idea, not covered by this model: when a line is extended past its old end, remove the built turnback it left there
  right away (today it stays until something reaches it; `sketch_cleanup_turnbacks` takes only planned ones), with or
  without a refund?
- Terminal scissors are covered by this model (her "all crossovers"), so that idea from the previous plan is in the
  build. If `t6437_terminal_scissors_move` shows the scissors are not laid again, the worker stops and asks; the
  fallback is keeping the skip and putting the question to her.

## Edit time and derived state
- **Edit time ok.** `crossover_users` stays one pass over the rail lines' stored runs per lengthen or quote, as on
  master (which also walked `placed_turnbacks`). `crossover_host_chain` runs only on the few ports at a reached
  joint. Nothing at load, nothing per stop edit.
- **Derived state: none new.** `placed_turnbacks` keeps its owner and readers; lengthening stops reading it.

## Production files
- trainworld/sim/src/track/wasm/stations.rs#reached_turnbacks#lengthen_op#platform_cost (and its `use` line)
- trainworld/sim/src/track/wasm/turns.rs#can_move_turnbacks#crossover_users#CrossoverUsers
- trainworld/sim/src/track/wasm/crossovers.rs#CrossoverUsers (the re-export only)
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6315_drawn_crossover_stays_put#t6315_terminal_scissors_stay_put#t6437_drawn_crossover_turnback_moves#t6437_terminal_scissors_move#t6437_middle_station_drops_the_old_turnback#t6437_her_niigata_save_lengthens
- trainworld/docs/track-rules.md (E32), trainworld/docs/track-and-service.md (lengthening paragraph),
  trainworld/DECISIONS.md (Track; Fares and money T-6340 entry), trainworld/docs/test-scenes.md (orchestrator: her save)
- Read only: wasm/turns.rs `lay_line`, `drop_turnback_ops`, `terminal_scissors`; compile.rs `crossover_host_chain`;
  net/stations.rs `room_issue`. Not touched: wasm/saves.rs, save.rs, sim/save-levels/.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6437_her -- --ignored --nocapture` (before code on
  master, and after: the three counts from step 1)
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** `terminus_track`, `terminus_line`, `crossover_spots` (wasm/tests/reach_tests.rs); `draw_xo`,
  `live` (imported as `live_edges`), `meets_of` (wasm/tests/util.rs); `TEMPLATE_ISLAND` with `add_station_as` as in
  wasm/anchor_tests.rs:633 (`terminus_line` hardcodes `TEMPLATE_SIDE`, so the drawn test builds on `terminus_track`).
  Her save through `mend_tests::load_real`, as in wasm/cycle_price_tests.rs:25.
- **Budget:** "Trip figures, sim", without `--full`: nothing changes at load or in routing of an untouched line, so
  no NYC figure diff is needed. No save level, so no WASM rebuild is forced at landing. No game run.

## Estimate
- Similar: T-6410 (+2/-1 in `lengthen_op`'s neighbourhood, tests reused), T-6340 (+157/-101, which built this path).
- About 10 lines added and 25 removed in production, 110 test lines, 10 doc lines: **40-55 min, Gemini Neon**, one
  landing. Launch now: her answer settles the only gating question; the unused-crossover question need not hold it.

VERDICT: simplest
edit time ok
derived state: none new; placed_turnbacks keeps its other readers
visible: lengthening moves any crossover in its way, drawn and Terminal scissors included, in every save
