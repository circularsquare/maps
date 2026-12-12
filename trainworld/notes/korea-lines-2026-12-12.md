# Korea day-1737: the 21 broken lines that are not refused for room (read-only, 2026-12-12)

Sources: the t6299 probe log (`artifacts/trainworld/scratch/t6299/korea-probe-full.log`), T-6274's per-line mend
figures (`notes/T-6274.md`, raw `artifacts/trainworld/scratch/t6274/probe-test.log`, a tree from before T-6276), the
broken lists of every earlier Korea load, and the code in tree t6299. Nothing run.

## The premise was off: nothing was laid

All 21 print `lay=Ok(()) sketches=0`: `lay_line` laid nothing and returned Ok, so `check` is the line as it loaded,
not a check failing after new crossovers. `lay_input` (`wasm/turns.rs:322`) returns Ok whenever no candidate was
*refused*: that covers "no cycle input", "search ran out of budget" and "no cycle exists" alike. Only a room refusal
(`Err((s, s))`) is ever reported. So 21 of 30 broken lines fail silently, for reasons the mend never names.

The probe ran after the whole load, with every mended line's crossovers already laid, and still laid nothing for all
21. So mend order (a line mended later laying the turnback an earlier one needed) is ruled out as a cause for them.

## Groups (search figures from T-6274's per-line table: settled states, rounds, caps)

| Group | Lines | Evidence | Cause | Code that gives up |
|---|---|---|---|---|
| A. No search at all | 9, 23, 76, 78, 79, 117 (6) | 0 states, 0 rounds | `CycleInput::line` is None: an open two-way line with no stored run 1 (or run ends that do not match), so `lay_line` returns Ok at its first `let ... else` | `wasm/turns.rs:458`, `net/cycle.rs:114-121` |
| B. Search out of budget | 60, 61, 97, 105, 143, 153, 158, 160 (8); 6, 14 (2) | the 8: exactly 400,000 states = 2 x `CYCLE_SETTLE_MAX` (200,000), 1 round, 2 caps; 6: 4.9 M states, 10 caps; 14: 1.5 M, 2 caps | the cycle search (existing track, then with candidates) hits its 200,000-state cap without closing any cycle; `propose_cycle` gives None, read as "nothing to do" | `net/cycle.rs:720` (cap), `wasm/turns.rs:340-344` |
| C. Rings with no return lap | 125, 151, 152 (3) | NoLapBack; 364-742 states, 1 round, no cap | a both-ways ring whose lap 0 or lap 1 closes nowhere, even with candidates; E26 keeps it broken by design | `net/cycle.rs:986-1002` (`route_cycle_in`), `net/validate.rs:413-428` |
| D. Never mended | 87, 141 (2) | LinePath; no T-6274 record (not in the mend's list); broken in every Korea log, old master included | run 0's own path fails the check before any turn is looked at, and not because of a dropped off-track link, so `mend_old_cycles` never takes them | `wasm/mend.rs:68-71` (`ran`), `net/validate.rs:362-385` |

Line 9 is LinePath, yet T-6274 has it in the mend with 0 states: it is one of T-6111's link-broken lines
(`wasm/saves.rs:177-196`, an old off-track step), which also has no cycle input. Group A, not D.

### Why A has no run 1 (code path)

`migrate_runs` (`save/migrate_runs.rs:172-183`) leaves run 1 empty for a line with a path and no stored or partner
return; `keep_backs` (`perdir.rs:662`) finds no passing partner; the writer pass (`world/load.rs:51-77`) fills run 1
in a copy (`autofill_in` / `seed_empty_lap1`) but stores it only if a cycle closes on existing track, which it does
not, since these lines need a crossover. The mend then reads the stored, empty run 1. (Line 9 skips the writer pass
because its run 0 fails, `load.rs:59`.)

## Fixes

- **A** (invariant: every two-way open line the mend takes has a run 1 to search). Pull the writer pass's fill
  (`load.rs:62-68`) into one helper and call it in `mend_one` (`wasm/mend.rs:119`) before `lay_line` when
  `CycleInput::line` is None; keep the filled runs only if the mend is kept. Not in `CycleInput::of` or `migrate_runs`:
  either would change run 1 for lines that run today. Moves routes only for these six stopped lines. Not covered by
  any open task. About 45-60 min (sim median 40, plus one Korea load). Whether all six then run depends on their
  search, which may land them in B or in a room refusal.
- **B** (invariant: a search cut short by its cap is not read as "no cycle"). Depends on the probe below. If a bigger
  budget closes them: the mend (load only) retries a line whose search capped with a larger cap, once; files
  `net/cycle.rs` (`route_cycle_in`'s `cap` reachable from `propose_cycle`), `net/propose.rs`, `wasm/turns.rs#lay_input`,
  `wasm/mend.rs`. Moves routes only for lines stopped today; adds up to a few seconds per retried line to the load
  (T-6324 is the load-time task to keep in view). About 60-75 min. If no budget closes them, the probe names the stop
  the search cannot get past, and that is its own fix.
- **C** (rule question, not a crossover). An old ring whose return lap cannot be routed: keep E26 (broken, as today)
  or apply R62 at load (set One way, as closing a loop on one-way track does). A track-rules call; code small (about
  30-40 min, `wasm/mend.rs` after `mend_one`).
- **D**: not a turnback at all. Possibly broken in the 0.4 save already. The probe says.
- **All four and T-6299**: T-6299's 0.4-style turnback fallback should key on "the line still has no way back after
  the mend", not on a room refusal (`Err((s, s))`), or groups A and B get nothing from it. The cleanest form: `lay_input`
  returns why it laid nothing (no input, capped, no cycle, refused) and `MendOut.stopped` keeps it.

No open task covers A, B or D. T-6323 (walk on through turnouts) and T-6313 cover only the room refusals. T-6195 is
unrelated. T-6330 (real world starts) will likely meet the same four groups.

## The one probe that settles B, C and D (and confirms A)

One Korea day-1737 load on tree t6299, test code plus one temporary constant:
1. In `probe_turnback`, before `lay_line`: `[runs[0].len(), runs[1].len()]` and each run's first and last node,
   `line_back.is_some()`, `CycleInput::line(..).is_some()`, whether `l` is in `mend.stopped_links`, and
   `mend.stopped`'s issue for `l`. (A: expect run 1 empty or mismatched ends, no cycle input.)
2. At the cap (`net/cycle.rs:720`): print the line, the deepest layer settled against the number of layers, and that
   layer's stop node. If the deepest layer is a middle stop, that stop is unreachable (not a turnback); if it is the
   last layer or the turn, it is the budget.
3. The same load with `CYCLE_SETTLE_MAX` at 2,000,000 (`params.rs:600`, probe tree only): which of the ten B lines
   now appear under "rail lines mended".
4. Rings 125, 151, 152: `line_loop(l)`, the line's one-way setting, and whether any piece on its path is one-way.
5. Lines 87, 141: the decoded save's own broken flag for the line (the `saved` network in `load_timed`), and which
   step of `check_run` fails (`path_runs` with the first failing index, `shunt_short`, or `match_run`).
About 15 min with the build; the capped lines make the raised-cap load slower than 148 s.
