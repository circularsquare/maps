I read the code and ran nothing. The four faults from review 3 are gone on the paths it named. Two new gaps remain, both in what gets recorded. Paths are under `trainworld/sim/src/track/`.

**The four fixes**
1. **`nearest_open`: fixed.** It is asked only for `MissingCrossover` or `NoRoom` (`save/migrate_runs.rs:63`) and uses `run_after` (78). An end without a Terminal keeps no list. No test covers this.
2. **Crossovers with the setting off: fixed.** `mend_one` never reads the setting. The `(false, true, false)` case would fail without the fix. The fix opened fault A.
3. **Recording kept lines: fixed.** Both keepers record (`wasm/mend.rs:298, 359`), including the fallback at 370 and `route_broken_lines`. Lines from `reroute_against_ways` are recorded through the relay at `saves.rs:382`. No test covers this: every bare case goes through line 359.
4. **Settling only kept lines: fixed** (`mend.rs:237`). A rolled-back laying needs no settle. No test covers this.

**Faults**

A. **Running lines now get crossovers the player switched off.** `wasm/mend.rs:298` with 208-213 and 229.
   - For saves after 0.4 and below level 116, `relay_detours` routes *running* lines with a detour again, on existing track only. `mend_on_track` now records them, so `relay_old_ends` lays crossovers for them whatever the setting.
   - The first mend ignores the setting only for lines that fail their check or lost a join. These lines ran, perhaps on one platform by choice. A crossover the player deleted by hand can also come back, since only ones dropped from a proposal are remembered.
   - Fix: with the setting off, skip lines whose only repair was that detour pass. They still belong in `relaid` for `nearest_open`. Add an off case to `check_saved_detours` with a Terminal end.

B. **The move off through tracks can change a line's end platform, and isn't recorded.** `wasm/saves.rs:404, 408`.
   - The note says these moves only shift a line off a track it passes on. `outer_plat_ops` moves *stops*, and it includes lines that end at the station (`passing.rs:133-135, 184-189`).
   - An end moved to the outer platform is then judged on that platform's pair. With no way there it drops to one platform, though the same crossover may still reach its old one. This is Helsinki's Line 27 again. I found it by reading and have no save that shows it.
   - Fix: have `move_lines_once` record what it moved and didn't put back, and correct the note.

**Your questions**
- **(a) Told:** yes. The card on opening says "1 line got free crossovers", but doesn't name the line (`ToolNotes.tsx:293` passes no lines) or mention the setting.
- **(a) Paid:** nobody pays; they are free. I didn't check their upkeep.
- **(a) Right by the rules:** yes for lines the mend had to repair. Saves 1 only asks that 0.4 lines still run, so it neither requires nor forbids a second platform. D1 allows a crossover for a platform the line uses. The setting's hover speaks only of finishing an edit to a line's stops. For fault A's lines, no: nothing needed repair.
- **(b)** Yes, through fault B. The card speaks only when a line loses over half its trains and more than 2 (`world/load.rs:43`), so exactly half goes unsaid.
- **(c)** About 10 lines can go:
  - Make `relaid` and `laid` a `BTreeSet`. That removes the sorting at `mend.rs:71-72, 206-207, 221-223, 239-242`.
  - In `nearest_open`, take the end's own platform from its settled stop instead of searching for it (line 87).
  - The second laying and `nearest_open` each cover a case the other can't, so both stay. Being over 60 lines is justified.

**Small, not counted:** `short` (`mend.rs:227`) accepts any reason, so a line turning beyond a Terminal is laid again even where the player set the platform. Skip set ends there.

VERDICT: FIX 2
