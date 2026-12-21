I read the code only. This session is read-only, so I ran no commands, tests or `worker_allowlist.py`.

**1. Simpler model**

VERDICT: simplest

- Storing `past` on the line would go stale. `rests_on_unbuilt` has to answer again after a later station edit (`wasm/turns.rs:766-774`), so one shared walker is right.
- No old model is kept beside the new one.
- The walker's inputs can be simpler (fix 1).

**2. Edit time**

edit time ok
- `stub_part` already runs over the reached pieces only (`net/derive.rs:243-244`). The new `move_ok`/`turn_ok` test runs only on a non-empty `past`.
- Shunt spans are computed only when a path has both a reversal and a past pair or an unbuilt cut.

**3. Derived state**

derived state: none new
- `StubTurns::past` already exists. It is rebuilt after the node tables compile, and `net/derive.rs:410` checks it against a fresh compile in tests.

**4. Visible to the player**

visible: Construct can build and charge a different set of waiting crossovers for a running line.
- The path is `waited_ends` -> `waits_for_stations` -> `wasm/links.rs:357`.
- T-7359 doesn't ask for this, but T-7339's goal does ("Construct builds and charges a waiting crossover exactly when..."). The plan's "Not asked for: None" should say so.

**5. Limits**

limits: ok
- There are no fixed speed or memory numbers, and no rule row is reworded.
- R33 goes from 4 named tests to 5, which is the maximum.
- The plan names what the removed `built_only` guard was holding up: the six tests.

**6. Gaps**

gaps: seven, all fixable in the plan.

1. **Three callers still use the wrong stops, so the task's bug survives in one of them.**
   - The plan gives `cycle_past` each run's own stops, but `rests_on_unbuilt`, `waited_ends` and `Frozen::capture` still pass `[stops, stops]`.
   - `shunt_at` (`shunt.rs:341-343`) rejects a shunt whose leg ends at any listed stop. A run 1 shunt ending at a stop only run 0 makes is therefore not skipped, and its pair can read as past.
   - In `Frozen::capture` that sets `was_past`. `world/impact.rs:329` ORs it into the old rank, and line 332 then accepts a slower route.
   - Fix: pass each run's own nodes (`run_stop_nodes`, `net/cycle.rs:58`) from all callers.
   - Fix: work out `is_loop` once inside the walker from `run_stops[0]`. The plan repeats `line_runs_once(l) || stops_closed(...)` in three callers, and `line_runs_once` already implies closed (`net/paths.rs:292-296`).
   - Fix: say that `e` is `shunt_m(run_stops[0])` for both runs, as in the search (`net/cycle.rs:1348`). The signature leaves it undefined.

2. **Dropping ordinary moves from `past` can hide the unbuilt station.** On the edge, because the layout is rare.
   - The `stations_only` test needs a past pair that arrives at the unbuilt station. A stub walk may be two-way in part (`stubturn.rs:304`).
   - Take crossover, one-way track, two-way track holding unbuilt station U, one-way track, turn. The pair at U is an ordinary move, so the plan drops it. The past pairs beyond U don't end at a station.
   - `rests_on_unbuilt` and `waited_ends` then say no, although constructing U ends that walk. The line could stop with no crossover brought.
   - Fix: show this shape can't be laid, or take the station from the whole stub stretch instead of the single pair. Add the case to the test.

3. **The new test can't call `waited_ends` from `tram_tests.rs`.**
   - It is a private `fn` in `wasm/turns.rs:859`, and `tram_tests` is a separate module (`wasm/tests.rs:165`).
   - Fix: put the test in `wasm/turns_tests.rs`, a child of `turns` (`turns.rs:1257-1259`), and name that file in R33. Or assert through `waits_for`.

4. **Test cases are weak or point at the wrong scene.**
   - Case C passes if both sides are simply `false`. It needs a loop whose closing pair really is past.
   - Add a line with a one-way stop for gap 1.
   - The parts of `t5249_remove_platform_with_stopping_lines` I read (lines 134-239) lay plain doubles, with no two-way corridor beside an unbuilt station. `platform_corridor(two_way, ..)` at `wasm/plats_tests.rs:404` looks closer.
   - `waypoint_row_insert...` is really `waypoint_row_insertion`.

5. **It conflicts with T-7339's plan.**
   - That plan keeps the `cycle_past` comparison limited, leaves `waited_ends` unchanged and deletes `waits_for_stations` (its lines 47, 52 and 54).
   - `View::Waiting` isn't on master (`net.rs:35-44`), so equality there is a claim nobody can test yet.
   - Fix: state the landing order, and have whichever lands second update its plan.

6. **There is no saved-game check, though the plan says a saved blueprint line's route can change on load.**
   - Fix: add `agent_cargo.py wasm` and `held-saves.mjs --landing --new trainworld/app/src/wasm/track`, as T-7339 does. Stop if a held route changes.

7. **Smaller omissions.**
   - The readers list leaves out those reached through `waits_for`: `wasm/crossovers.rs:1281` and `:1407`, `wasm/edits.rs:727`, `wasm/links.rs:357` and `:916`, `wasm/turns.rs:261`.
   - The fault seems to come from T-7319, whose changelog item is still in `next.json`. The new item needs `--note "fixes unreleased T-7319"`, or should be dropped if players never met the bug.

Checked and fine:
- The direct readers of `paths_past`, `cycle_past` and `stub_move_past` match my search.
- The loop and open-line join rule matches `runs_gap` (`invariants.rs:150-157`).
- `--area track --fix` is valid.
- By reading the allowlist rules, both done commands are allowed for Gemini. Run the tool to confirm.
- The full Rust suite fits the "Trip figures, sim" budget row.

**Goals**

- T-7359's head tag names no goal. Its own goal, "Planned lines take the quickest route their track allows", is still untrue for lines with one-way stops until gap 1 is fixed. No other task holds that.
- goals: none further away. The plan adds no refusal, rollback or undone edit.

**Fixes needed before launch:** gaps 1 to 6, plus the reader list and changelog note in gap 7.

CHECK: PASS WITH FIXES
