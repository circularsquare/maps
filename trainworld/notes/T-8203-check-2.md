Read only: nothing was run, so every point below comes from reading the code. Paths are under `trainworld/sim/src/track/` unless given in full.

**1. Simplest?**
simpler exists: decide the mode in one place, `set_line_with_service`, right after `sync_stops` (`net/edit.rs:552-576`).
- Every forward line edit passes there with the old line and the final stop list. The rule is then one call: old stored mode + pick + stops gives the new stored mode, with the cars limit beside it.
- Undo, redo and put-back use `put_line_with_service` (`net/edit.rs:581-585`), so they skip the rule without a special case.
- It replaces three pieces of the plan: step 2's rule in `fit_kind`, step 3's separate rule for new lines, and step 4's extra reset in `drop_stops`. Emptied simply means the stop list is empty.
- `family_ops` keeps only the case where tram track is converted to rail.

rule: a line's first stop sets its mode, and it keeps that mode until it has no stops. exceptions:
- A train line given a tram stop becomes a tram line: keep, but ask Anita (point 4 below).
- Track converted between rail and tram: keep.
- A line none of whose stops can take its mode is decided anew: missing from the plan, add it (gap 1).

**2. Edit time**
edit time ok. A stored read replaces a walk over the stops, the rule looks at one line's stops, and the old-save conversion runs once on load.

**3. Derived state**
derived state: none. The mode is stored.

**4. Visible**
visible: a train or Metro line that was given a tram stop stays a tram line after that stop is removed, with no train type to choose, until the player undoes it or empties the line.

**5. Limits**
limits: the `TramTrack` refusal is loosened for a tram line with no tram stop left, which is intended. The plan names the neighbouring case that is still refused (a train line over tram track) but gives no row for it in `wasm/edit_table_tests.rs`.

**6. Gaps**
1. **A train line can be stored as Train on monorail track.**
   - Take a train line with one stop at rail station A and click monorail station M. `hop_refusal` tests only tram and one-way (`wasm/lines.rs:1169-1175`), so it commits without a route (`wasm/platforms.rs:1175-1183`).
   - Remove A, and the line is a Train at a monorail station. Add a second monorail station and it routes, because `net/edit.rs:144-147` and `net/validate.rs:777` bar only busway and tram track.
   - Today that line would be Monorail. Rubber-tyred, cable and maglev have the same hole. Moving the only stop between platforms of a joined station also reaches it (`wasm/lines.rs:978-996`).
   - Plan line 11 ("their type changes only when emptied") is therefore wrong. Fix it with the third exception above, plus a test.
2. **Step 8 runs too late on load.**
   - `reload_with` derives at `world/load.rs:141-143`, which sets `line_broken` from `check_line` (`net/derive.rs:350-372`). Every old tram line is still stored as Train then, so it fails with `TramTrack`.
   - The plan writes the mode only after `home_saved` (`world/load.rs:149`) and marks nothing as touched, so the broken flag can stay.
   - Convert before the first derive. That only needs the station and piece records.
3. **The autofill search needs the mode** (`runs.rs:884`), and the plan's test cannot show it. Details are under point 3 below.
4. **Missing reader:** `added_hop_refusal` works out tram from the stops (`wasm/lines.rs:1136-1155`, at 1139). A tram line with only rail stops left would be refused a station reached over tram track.
5. **Way-back stops:** a picked tram platform only on the way back now makes the line a tram line. Today `line_type` ignores it (`tram_tests.rs:224-229`), while `check_route_with` counts it (`net/validate.rs:808`). The plan should name this change.
6. **Paste:** `wasm/copy.rs:315-343` adds the line as new, with its stored pick. A tram line with no tram stop left must keep Tram there, so the new-line rule has to honour an incoming Tram. Add a test.
7. **Count and master results:** nobody has counted the held saves with the allowed difference. The plan gives no master result for `held-saves.mjs --landing`, `load-invariants.mjs` or `edit-work.mjs`.

**The six points**
1. **Does `fit_kind` cover every way stops change?** Yes, as far as I found.
   - Stop-adding edits reach it through `wasm/crossovers.rs:304`, 951, 993 and `wasm/edits.rs:183`.
   - Batches skip it (`wasm/edits.rs:157-164`). The one non-empty batch I found on that route changes no stops (`wasm/turns.rs:1790`).
   - Station deletion only removes stops.
   - This depends on a list of call sites staying complete, which the simpler model avoids.
2. **Can opening a save, link or mod set a mode wrongly?** The new-line rule itself is safe in decode. Lines are set at `save/decode.rs:127-161`, then the saved type blocks decide. The fault is step 8's timing (gap 2). An older game refuses the new codes (`save/blocks/early.rs:93`).
3. **Does the autofill search need the mode?** Yes.
   - It runs only when a middle stop is one-way or has a stand-in (`runs.rs:849-855`). The plan's test has two ordinary stations, so it never gets there.
   - For a tram line with no tram stop left, `plain_cycle` is given no mode (`net/cycle.rs:1523-1525`), bars tram track and finds no route.
   - Pass the mode in, and test with a one-way platform.
4. **Metro given a tram stop:** it is an exception to the task's Goal, and Anita's words do not cover it.
   - The click does what it does today: the line becomes a tram line and the Metro pick is dropped (`net/edit.rs:533-543`, tests at `tram_tests.rs:98-103` and 152-154).
   - What is new is that removing the tram stop later no longer gives a train line back. Clicking the stop off straight away still restores Metro (`wasm/edits.rs:1675`).
   - I would keep it, since otherwise a train line could not be extended over tram track. Ask her in one sentence.
5. **The allowed old-save difference:** right, since such a line would otherwise break. It needs a tram stop that is only on the way back or only a platform, so I expect about none. That is a guess: counting them in the 42 held saves should be the builder's first step.
6. **Is landing 1 one builder's 90 minutes?** No: it is 23 production files, tests, a save comparison, docs and a game run. It can be cut without two sources of truth:
   - 1a: send every reader through one function, still worked out from the stops. No save change and no visible difference.
   - 1b: switch that function to the stored mode, with the save codes, the load conversion and the rule.

**Goals**
T-8203 has no goal in its head tag.
goals: none further away, once gap 2 is fixed. As written, goal Saves 1 is at risk, because old tram lines can open broken.

**Not checked:** the new save level number, the allowlist commands, and which check mode `derive` uses by default (gap 2 assumes the normal one).

VERDICT: FAIL - redo simpler: decide and store the mode once in `set_line_with_service` after `sync_stops`, one rule for new, edited and emptied lines

CHECK: FAIL
